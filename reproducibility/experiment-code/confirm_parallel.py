#!/usr/bin/env python3
"""Run frozen Step 4 confirmation on multiple CPUs and reuse exact cached trials."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from typing import NamedTuple

from configuration_tuning.builds import load_registry
from configuration_tuning.common import (
    ConfigurationError, PROJECT_ROOT, SOLVERS, file_hash, json_hash, read_json,
    summarize_measurements, tree_manifest, write_json,
)
from configuration_tuning.concorde_rebuild import CONCORDE_TREE, EXACT_PRUNE_REBUILD_FILES
from configuration_tuning.confirmation import _candidate_key, _unique, load_cells
from configuration_tuning.preparation import load_prepared
from configuration_tuning.runner import MeasurementCache, assert_healthy
from configuration_tuning.spaces import base_configuration
from configuration_tuning.tuning import load_run


UNCHANGED_SOLVERS = tuple(solver for solver in SOLVERS if solver != "CONCORDE")


class Trial(NamedTuple):
    solver: str
    cutoff: float
    config_hash: str
    instance: str
    seed: int


class ReuseSource(NamedTuple):
    workspace: Path
    registry: dict
    run_sha256: str


def _reuse_source(source, workspace, name, run, spec, registry):
    source = source.resolve()
    lineage = registry.get("concorde_rebuild", {})
    if (source == workspace or str(source) != lineage.get("source_workspace") or
            not lineage.get("source_implementation_sha256")):
        raise ConfigurationError("Confirmation reuse requires the source workspace pinned by the Concorde rebuild")
    old_registry = load_registry(source, require_all=True, verify_tree=False,
        historical_implementation_sha256=lineage["source_implementation_sha256"])
    if old_registry["identity_sha256"] != lineage.get("source_registry_sha256"):
        raise ConfigurationError("Source build registry differs from the Concorde rebuild lineage")
    old_run = read_json(source / "experiments" / name / "run.json")
    old_run_sha = old_run.get("sha256")
    identity_fields = {"sha256", "registry_sha256", "implementation_sha256", "qualification_sha256"}
    if (old_run_sha != json_hash({k: v for k, v in old_run.items() if k != "sha256"}) or
            old_run_sha != lineage.get("source_run_sha256") or
            old_run["registry_sha256"] != old_registry["identity_sha256"] or
            old_run["implementation_sha256"] != old_registry["implementation"]["sha256"] or
            {k: v for k, v in old_run.items() if k not in identity_fields} !=
            {k: v for k, v in run.items() if k not in identity_fields}):
        raise ConfigurationError("Source run differs from the pinned confirmation protocol")
    old_spec = load_prepared(source / "prepared")
    if any(old_spec[key] != spec[key] for key in ("_spec_sha256", "_lock_sha256", "budgets_seconds")):
        raise ConfigurationError("Source prepared specification or deadlines differ")
    old_files, current_files = old_registry["build_files"], registry["build_files"]
    changed = {path for path in old_files.keys() | current_files.keys()
               if old_files.get(path) != current_files.get(path)}
    if (old_files.keys() != current_files.keys() or changed != EXACT_PRUNE_REBUILD_FILES or
            lineage.get("changed_files") != {path: {"before": old_files[path], "after": current_files[path]}
                                             for path in changed} or
            old_registry["system"] != registry["system"] or
            any(old_registry["solvers"][solver] != registry["solvers"][solver] for solver in UNCHANGED_SOLVERS)):
        raise ConfigurationError("Confirmation reuse requires the same four solver builds and only the expected Concorde relink")
    binary = str(Path("build") / CONCORDE_TREE / "TSP/concorde")
    if any(build["solvers"]["CONCORDE"]["binary"] != binary for build in (old_registry, registry)):
        raise ConfigurationError("Concorde registry points outside the repaired binary location")
    for root, files in ((source, old_files), (workspace, current_files)):
        actual = tree_manifest(root / "build")
        actual.pop("registry.json", None)
        if actual != files:
            raise ConfigurationError(f"Build inventory changed in confirmation workspace: {root}")
    return ReuseSource(source, old_registry, old_run_sha)


def _cohort_trials(solver, cutoff, candidate, ids, seeds):
    for instance in ids:
        for seed in seeds:
            yield Trial(solver, cutoff, candidate["configuration_sha256"], instance, seed)


def _plan(run, spec, cells):
    seeds = run["confirmation_solver_seeds"]
    ids = spec["inner_confirmation_ids"]
    if any(spec["instances"][i]["role"] != "confirmation" for i in ids):
        raise ConfigurationError("Confirmation input includes an instance from another split")
    if set(seeds) & {s for bank in run["search_solver_seed_banks"].values() for s in bank}:
        raise ConfigurationError("Confirmation and search solver seeds overlap")
    cohorts = {
        str(k): [i for i in ids if spec["instances"][i]["cluster_id"] == k]
        for k in range(spec["cluster_count"])
    }
    groups, configs, trials = {}, {}, {}
    for solver in SOLVERS:
        for cutoff in spec["budgets_seconds"]:
            base = ("base", base_configuration(solver))
            shared, global_proposals = [base], []
            proposals = {k: [] for k in cohorts}
            for seed in run["optimizer_seeds"]:
                cell = cells[solver, cutoff, seed]
                shared.append((f"shared_optimizer{seed}", cell["shared_configuration"]))
                global_proposals.append((f"global_optimizer{seed}", cell["global_configuration"]))
                for k in cohorts:
                    proposals[k].append((f"cluster{k}_optimizer{seed}", cell["cluster_configurations"][k]))
            overall = _unique(shared + global_proposals)
            groups[solver, cutoff] = (base, shared, overall, proposals)
            # Both base and every eligible fallback are already covered by the global cohort.
            inputs = [("all", overall, ids)]
            inputs.extend((f"cluster{k}", _unique(proposals[k]), cohort) for k, cohort in cohorts.items())
            for label, candidates, cohort in inputs:
                for candidate in candidates:
                    configs[candidate["configuration_sha256"]] = candidate["configuration"]
                    for trial in _cohort_trials(solver, cutoff, candidate, cohort, seeds):
                        trials.setdefault(trial, label)
    return groups, configs, trials, cohorts


def _cache_path(cache, trial, meta, config):
    # Match MeasurementCache's key, including its original CPU and null search scope.
    key = {"instance_sha256": meta["sha256"], "solver": trial.solver,
           "relative_path": meta["relative_path"], "configuration": config,
           "solver_seed": trial.seed, "cutoff_seconds": trial.cutoff,
           "registry_sha256": cache.registry["identity_sha256"], "cpu": cache.cpu,
           "reference_cost": meta["reference_cost"], "cache_scope": cache.scope}
    return cache.directory / f"{json_hash(key)}.json"


def _cached(caches, trial, meta, config, context):
    for cache in caches.values():
        if _cache_path(cache, trial, meta, config).is_file():
            result = cache.measure(trial.solver, meta, config, trial.seed, trial.cutoff, context, cached_only=True)
            if result is not None:
                return cache, result
    return None, None


def _inherited_result_sha(cache, result, path, trial, meta, config):
    if (path.resolve() != path or path.parent.parent != cache.workspace / "solver_runs" or
            not path.parent.name.startswith(f"{trial.solver}_")):
        raise ConfigurationError(f"Inherited confirmation measurement escaped its source workspace: {path}")
    raw = path.read_bytes()
    original = json.loads(raw)
    cache_fields = {"cache_key", "cache_hit", "reference_cost", "cache_record_sha256", "reused_from_scope"}
    expected = {"instance_id": trial.instance, "instance_sha256": meta["sha256"], "solver": trial.solver,
                "cutoff_seconds": trial.cutoff, "solver_seed": trial.seed, "requested_configuration": config,
                "configuration_sha256": trial.config_hash, "cpu": cache.cpu,
                "binary_sha256": cache.registry["solvers"][trial.solver]["binary_sha256"]}
    if (original != {k: v for k, v in result.items() if k not in cache_fields} or
            any(original.get(k) != v for k, v in expected.items()) or
            file_hash(path.with_name("instance.tsp")) != original["canonical_instance_sha256"]):
        raise ConfigurationError(f"Inherited confirmation measurement differs from its cached evidence: {path}")
    assert_healthy(original)
    return hashlib.sha256(raw).hexdigest()


def _measure(name, worker_cpu, caches, trial, cohort, meta, config, inherited_caches=None):
    context = {"purpose": "configuration_confirmation", "run": name, "cohort": cohort, "execution": "parallel"}
    _, result = _cached(caches, trial, meta, config, context)
    inherited_cache = None
    if result is None and inherited_caches and trial.solver in UNCHANGED_SOLVERS:
        inherited_cache, result = _cached(inherited_caches, trial, meta, config, context)
    if result is None:
        result = caches[worker_cpu].measure(trial.solver, meta, config, trial.seed, trial.cutoff, context)
    context = result["context"]
    if context.get("purpose") != "configuration_confirmation" or context.get("run") != name:
        raise ConfigurationError(f"Unexpected confirmation measurement provenance: {result['run_directory']}")
    result_path = Path(result["run_directory"]) / "result.json"
    record = {"instance_id": trial.instance, "solver_seed": trial.seed,
              "raw_cost": result["raw_cost"], "reference_cost": meta["reference_cost"],
              "outcome_status": result["outcome_status"], "measurement": str(result_path)}
    digest = (_inherited_result_sha(inherited_cache, result, result_path, trial, meta, config)
              if inherited_cache else file_hash(result_path))
    return record, digest, result["cache_hit"], context.get("execution") != "parallel", inherited_cache is not None


def _init_worker(workspace, registry, data_root, name, cpus, slots, instances, configs, reuse):
    global _worker
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cpu = slots.get()
    os.sched_setaffinity(0, {cpu})
    caches = {i: MeasurementCache(workspace, registry, data_root, cpu=i) for i in cpus}
    inherited_caches = ({i: MeasurementCache(reuse.workspace, reuse.registry, data_root, cpu=i) for i in cpus}
                        if reuse else None)
    _worker = (name, cpu, caches, instances, configs, inherited_caches)


def _work(trial, cohort):
    name, cpu, caches, instances, configs, inherited_caches = _worker
    return _measure(name=name, worker_cpu=cpu, caches=caches, trial=trial, cohort=cohort,
                    meta=instances[trial.instance], config=configs[trial.config_hash], inherited_caches=inherited_caches)


def _evaluate_trials(workspace, registry, data_root, name, cpus, frozen_cpus, instances, configs, trials, *, reuse=None):
    context = multiprocessing.get_context("spawn")
    slots = context.Queue()
    for cpu in cpus:
        slots.put(cpu)
    pool = ProcessPoolExecutor(max_workers=len(cpus), mp_context=context, initializer=_init_worker,
        initargs=(workspace, registry, data_root, name, frozen_cpus, slots, instances, configs, reuse))
    pending, results = {}, {}
    cache_hits = serial_hits = inherited_hits = 0
    jobs = iter(trials)
    last_report = time.monotonic()
    try:
        while len(results) < len(trials):
            while len(pending) < 2 * len(cpus):
                trial = next(jobs, None)
                if trial is None:
                    break
                pending[pool.submit(_work, trial, trials[trial])] = trial
            ready, _ = wait(pending, timeout=60, return_when=FIRST_COMPLETED)
            for future in ready:
                trial = pending.pop(future)
                record, digest, hit, serial, inherited = future.result()
                results[trial] = (record, digest)
                cache_hits += hit
                serial_hits += hit and serial
                inherited_hits += inherited
            if time.monotonic() - last_report >= 60 or len(results) == len(trials):
                reuse_report = f", {inherited_hits:,} inherited" if reuse else ""
                print(f"Confirmation progress {len(results):,}/{len(trials):,}; "
                      f"cached {cache_hits:,}, including {serial_hits:,} from serial confirmation{reuse_report}", flush=True)
                last_report = time.monotonic()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        slots.close()
        slots.join_thread()
    return results, cache_hits, serial_hits, inherited_hits


def _freeze(output, run, spec, registry, groups, cohorts, results, execution):
    seeds = run["confirmation_solver_seeds"]
    ids = spec["inner_confirmation_ids"]
    artifacts, table = {}, {}

    def rank(solver, cutoff, candidates, cohort, cohort_ids):
        ranking = []
        for candidate in candidates:
            rows = [results[trial] for trial in _cohort_trials(solver, cutoff, candidate, cohort_ids, seeds)]
            records = [record for record, _ in rows]
            evidence = {record["measurement"]: digest for record, digest in rows}
            scored = {**candidate, "metrics": summarize_measurements(records),
                      "cohort": cohort, "instance_count": len(cohort_ids)}
            artifact = output / f"{solver}_{cutoff:g}s_{cohort}_{candidate['configuration_sha256']}.json"
            write_json(artifact, {**scored, "run_sha256": run["sha256"], "records": records,
                                  "measurement_sha256": evidence})
            artifacts[artifact.name] = file_hash(artifact)
            ranking.append(scored)
        return sorted(ranking, key=_candidate_key)

    for (solver, cutoff), (base, shared, overall, proposals) in groups.items():
        global_ranking = rank(solver, cutoff, overall, "all", ids)
        allowed = {json_hash(config) for _, config in shared}
        fallback = next(c for c in global_ranking if c["configuration_sha256"] in allowed)
        clusters = {}
        for k, cohort in cohorts.items():
            candidates = _unique([base, ("shared_fallback", fallback["configuration"]), *proposals[k]])
            ranking = rank(solver, cutoff, candidates, f"cluster{k}", cohort)
            clusters[k] = {"selected": ranking[0], "ranking": ranking}
        table.setdefault(solver, {})[str(cutoff)] = {"base": base[1], "global": global_ranking[0],
            "global_ranking": global_ranking, "fallback": fallback, "clusters": clusters}
    frozen = {"schema_version": "srs_frozen_configurations_v1", "run_sha256": run["sha256"],
        "spec_sha256": spec["_spec_sha256"], "registry_sha256": registry["identity_sha256"],
        "protocol_sha256": spec["protocol_sha256"], "confirmation_solver_seeds": seeds,
        "confirmation_instance_ids": ids,
        "selection_rule": "failure count, conditional mean reference gap, base/shared preference, configuration hash",
        "fallback_rule": "shared-stage configurations or base only, selected on all 280 confirmation IDs",
        "clustering_model": read_json(Path(spec["_root"]) / spec["clustering_model_file"]),
        "solvers": table, "confirmation_artifact_sha256": artifacts,
        "public_outcomes_used": False, "outer_validation_outcomes_used": False,
        "confirmation_execution": execution}
    frozen["sha256"] = json_hash(frozen)
    return frozen


def _require_serial_stopped(workspace, name):
    from configuration_tuning.cli import parser

    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = os.fsdecode((proc / "cmdline").read_bytes()).split("\0")[:-1]
            for i, arg in enumerate(args[:-1]):
                if Path(arg).name != "configure_solvers.py" or args[i + 1] != "confirm":
                    continue
                active = parser().parse_args(args[i + 1:])
                if active.run == name and ((proc / "cwd").resolve(strict=True) / active.workspace).resolve() == workspace:
                    raise ConfigurationError(f"Serial confirmation PID {proc.name} is still running in this workspace")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--reuse-workspace", type=Path,
                        help="Reuse verified confirmation trials from the pinned pre-repair workspace for the four unchanged solvers.")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "cleaned_data")
    parser.add_argument("--run", required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--execute", action="store_true", help="Run confirmation. Omit to preview the workload.")
    args = parser.parse_args(argv)
    try:
        workspace, data_root = args.workspace.resolve(), args.data_root.resolve()
        run, spec, registry = load_run(workspace, args.run)
        if run["pilot"]:
            raise ConfigurationError("A pilot run cannot become the frozen production portfolio")
        if not 1 <= args.jobs <= run["workers"]:
            raise ConfigurationError(f"Choose between 1 and {run['workers']} frozen worker slots")
        cpus = run["cpu_ids"][:args.jobs]
        if not hasattr(os, "sched_getaffinity") or not set(cpus) <= os.sched_getaffinity(0):
            raise ConfigurationError(f"Frozen CPU IDs {cpus} must be available to this Linux session")
        output = workspace / "experiments" / args.run / "confirmation"
        final = output / "frozen_configurations.json"
        if final.exists():
            raise ConfigurationError(f"Configuration table already frozen at {final}")
        reuse = (_reuse_source(args.reuse_workspace, workspace, args.run, run, spec, registry)
                 if args.reuse_workspace else None)
        groups, configs, trials, cohorts = _plan(run, spec, load_cells(workspace, args.run, run, spec))
        preview = {"workers": len(cpus), "cpu_ids": cpus, "unique_trials": len(trials),
            "full_cutoff_solver_hours_before_cache": round(sum(t.cutoff for t in trials) / 3600, 2),
            "execute": args.execute}
        if reuse:
            preview["reuse_workspace"] = str(reuse.workspace)
        print(json.dumps(preview, indent=2), flush=True)
        if not args.execute:
            return 0
        _require_serial_stopped(workspace, args.run)
        output.mkdir(exist_ok=True)
        with (output / ".parallel.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if final.exists():
                raise ConfigurationError(f"Configuration table already frozen at {final}")
            instances = {i: spec["instances"][i] for i in spec["inner_confirmation_ids"]}
            results, cache_hits, serial_hits, inherited_hits = _evaluate_trials(workspace, registry, data_root, args.run,
                cpus, run["cpu_ids"], instances, configs, trials, reuse=reuse)
            execution = {"mode": "parallel", "cpu_ids": cpus, "unique_trials": len(trials),
                         "cache_hits": cache_hits, "serial_cache_hits": serial_hits,
                         "script_sha256": file_hash(__file__)}
            if reuse:
                execution.update(inherited_cache_hits=inherited_hits, cache_reuse_source={
                    "workspace": str(reuse.workspace), "run_sha256": reuse.run_sha256,
                    "registry_sha256": reuse.registry["identity_sha256"], "solvers": list(UNCHANGED_SOLVERS)})
            frozen = _freeze(output, run, spec, registry, groups, cohorts, results, execution)
            with tempfile.TemporaryDirectory(dir=output) as staging:
                staged = Path(staging) / final.name
                write_json(staged, frozen)
                os.link(staged, final)
        print(json.dumps({"configurations_frozen": True, "sha256": frozen["sha256"],
                          "table": str(final)}, indent=2))
        return 0
    except KeyboardInterrupt:
        print("Confirmation interrupted. Completed measurements are cached.", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        print(f"Parallel confirmation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
