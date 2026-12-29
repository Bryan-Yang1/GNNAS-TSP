"""SMAC 2.4.1 ask/tell searches with explicit seeds and matched policy resources."""
from __future__ import annotations

import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import time
import uuid

from .builds import load_registry
from .common import (ConfigurationError, SOLVERS, file_hash, json_hash, module_identity,
                     plain_configuration, read_json, scalar_objective, write_json)
from .preparation import load_prepared
from .qualification import load_qualification
from .runner import MeasurementCache
from .spaces import base_configuration, configuration_space


def check_smac():
    try:
        version = importlib.metadata.version("smac")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ConfigurationError("Install requirements_step4.txt in the server environment (SMAC 2.4.1 is required)") from exc
    if version != "2.4.1":
        raise ConfigurationError(f"Expected SMAC 2.4.1, found {version}")
    result = {name: importlib.metadata.version(name) for name in ["smac", "ConfigSpace", "numpy", "scipy", "scikit-learn",
        "joblib", "threadpoolctl", "psutil", "dask", "distributed", "dask-jobqueue", "pynisher", "emcee", "regex", "PyYAML"]}
    result["python"] = platform.python_version()
    return result


def fixed_seed_intensifier(scenario, seeds):
    """SMAC 2.4.1 adapter preserving native seed registration and key ordering.

    The protected seed registry is initialized inside the version-pinned subclass,
    because native racing validates every returned key against that registry.
    No fabricated evaluations or modulo-remapped seeds are introduced.
    """
    from smac.intensifier.intensifier import Intensifier

    declared = tuple(seeds)
    if (not declared or len(set(declared)) != len(declared) or
            any(type(s) is not int or not 0 < s < 2**31 for s in declared)):
        raise ConfigurationError("SMAC solver seed bank must contain distinct positive 31-bit integers")
    if not scenario.instances or len(set(scenario.instances)) != len(scenario.instances):
        raise ConfigurationError("SMAC requires distinct, explicitly declared search instances")
    if getattr(scenario, "deterministic", False) and len(declared) > 1:
        raise ConfigurationError("Multiple solver seeds require deterministic=False")

    class FixedSeedIntensifier(Intensifier):
        def __init__(self, scenario, **kwargs):
            # AbstractIntensifier.__init__ invokes the virtual reset method.
            self._declared_seed_bank = declared
            self._declared_instance_hash = json_hash(sorted(scenario.instances))
            super().__init__(scenario, **kwargs)

        def reset(self):
            super().reset()
            self._tf_seeds = list(self._declared_seed_bank)

        def __post_init__(self):
            if any(key.seed not in self._declared_seed_bank for key in self.runhistory.keys()):
                raise ConfigurationError("SMAC history contains a solver seed outside the frozen bank")
            super().__post_init__()

        @property
        def meta(self):
            return {**super().meta, "fixed_solver_seed_bank": list(self._declared_seed_bank),
                    "fixed_instance_ids_sha256": self._declared_instance_hash,
                    "fixed_seed_adapter_version": 2}

        def get_state(self):
            return {**super().get_state(), "fixed_solver_seed_bank": list(self._declared_seed_bank),
                    "fixed_instance_ids_sha256": self._declared_instance_hash}

        def set_state(self, state):
            if (state.get("fixed_solver_seed_bank") != list(self._declared_seed_bank) or
                    state.get("fixed_instance_ids_sha256") != self._declared_instance_hash):
                raise ConfigurationError("Saved SMAC state uses a different instance or solver-seed bank")
            super().set_state(state)

        def get_instance_seed_keys_of_interest(self, *, validate=False, seed=None):
            if validate:
                raise ConfigurationError("Use the separate held-out confirmation evaluator")
            # Native generation consumes the pre-registered bank, stops after N*R
            # keys, caches those keys, and returns a copy. Native reordering now
            # sees the same registered seeds instead of asserting on an empty list.
            return super().get_instance_seed_keys_of_interest(validate=False, seed=seed)

    return FixedSeedIntensifier(scenario, max_config_calls=len(scenario.instances) * len(declared), seed=scenario.seed)


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _validate_inherited_search(inherited, spec, *, pilot):
    origins = {"source_run_sha256", "source_registry_sha256", "source_spec_sha256"}
    if (pilot or not isinstance(inherited, dict) or set(inherited) != origins | {"cells"} or
            any(not _is_sha256(inherited[key]) for key in origins) or not isinstance(inherited["cells"], dict)):
        raise ConfigurationError("Invalid frozen inherited search manifest")
    expected = {f"{solver}_{cutoff:g}s_optimizer{seed}" for solver in SOLVERS if solver != "CONCORDE"
                for cutoff in spec["budgets_seconds"] for seed in spec["optimizer_seeds"]}
    if (inherited["source_spec_sha256"] != spec["_spec_sha256"] or len(expected) != 24 or
            set(inherited["cells"]) != expected or any(not _is_sha256(value) for value in inherited["cells"].values())):
        raise ConfigurationError("Inherited search must pin all 24 unaffected cells from the same prepared specification")


def expected_completion_run_sha(run, solver, completion):
    """Validate the copied bytes and retain the original identity of inherited cells."""
    if "inherited_search" not in run:
        return run["sha256"]
    inherited = run["inherited_search"]
    if not isinstance(inherited, dict) or not isinstance(inherited.get("cells"), dict):
        raise ConfigurationError("Invalid frozen inherited search manifest")
    label = completion.parent.name
    cells = inherited["cells"]
    if solver == "CONCORDE":
        if label in cells:
            raise ConfigurationError("Concorde cells must be searched under the corrected run")
        return run["sha256"]
    if not _is_sha256(cells.get(label)) or not _is_sha256(inherited.get("source_run_sha256")):
        raise ConfigurationError(f"Invalid inherited completion pin: {label}")
    if not completion.is_file() or file_hash(completion) != cells[label]:
        raise ConfigurationError(f"Inherited completion missing or changed: {completion}")
    return inherited["source_run_sha256"]


def freeze_run(workspace, name, budget_hours, workers=1, max_trials=100000, *, pilot=False, inherited_search=None):
    workspace = Path(workspace).resolve()
    spec = load_prepared(workspace / "prepared")
    registry = load_registry(workspace, require_all=True)
    qualification = load_qualification(workspace, spec, registry)
    if platform.system() != "Linux":
        raise ConfigurationError("Freeze production tuning on the Linux server; local macOS builds are development checks")
    if not {10.0, 60.0}.issubset(set(qualification["cutoffs"])):
        raise ConfigurationError("Qualify the primary 10s and 60s deadlines before freezing production tuning")
    if Path(name).name != name or name in {".", ".."}:
        raise ConfigurationError("Run name must be a single directory name")
    if not math.isfinite(budget_hours) or budget_hours <= 0 or workers < 1 or max_trials < 2:
        raise ConfigurationError("Positive resource allowance/workers and >=2 trials are required")
    cpus = sorted(os.sched_getaffinity(0))
    if workers > len(cpus):
        raise ConfigurationError(f"Requested {workers} workers, only {len(cpus)} CPUs are allocated")
    minimum_cluster_fraction = min(sum(spec["instances"][i]["cluster_id"] == c for i in spec["inner_search_ids"]) / spec["search_count"] for c in range(spec["cluster_count"]))
    if budget_hours * 3600 / 2 * minimum_cluster_fraction < 65:
        raise ConfigurationError("Smallest cluster allowance cannot fit one full 60s trial plus bookkeeping; increase budget")
    seed_banks = {str(s): [3100001 + 100 * s, 3100033 + 100 * s, 3100037 + 100 * s] for s in spec["optimizer_seeds"]}
    search_seeds = {s for bank in seed_banks.values() for s in bank}
    if search_seeds & set(spec["seed_namespaces"]["confirmation"] + spec["seed_namespaces"]["label_collection"]):
        raise ConfigurationError("Search/confirmation/collection solver seeds overlap")
    # Validate dependencies before reserving a run name. A missing package must
    # not leave an empty experiment directory that cannot be retried later.
    software = check_smac()
    frozen = {"schema_version": "srs_tuning_run_v1", "name": name,
        "spec_sha256": spec["_spec_sha256"], "prepared_lock_sha256": spec["_lock_sha256"],
        "registry_sha256": registry["identity_sha256"], "qualification_sha256": qualification["sha256"],
        "implementation_sha256": module_identity()["sha256"], "software": software,
        "budget_seconds_per_policy_cell": budget_hours * 3600,
        "shared_fraction": .5, "workers": workers, "cpu_ids": cpus[:workers], "max_trials_per_phase": max_trials,
        "optimizer_seeds": spec["optimizer_seeds"], "search_solver_seed_banks": seed_banks,
        "confirmation_solver_seeds": spec["seed_namespaces"]["confirmation"],
        "pilot": pilot, "cluster_count": spec["cluster_count"],
        "surrogate_policy": {"model": "SMAC 2.4.1 RandomForest", "pca_components": None,
                             "instance_features": "All frozen standardized training-only geometry features"},
        "search_instances": spec["inner_search_ids"], "confirmation_instances": spec["inner_confirmation_ids"],
        "resource_policy": "Shared global B/2, continue same global optimizer for <=B/2, and independent clusters sharing B/2. No final-global fallback subsidy.",
        "budget_guard_seconds": 5.0,
        "resume_policy": "Completed cells are skipped after hash validation. Explicitly archive externally interrupted cells before retry; fresh attempts use isolated search caches and retain abandoned evidence/cost.",
        "overhead": "Stage allowance includes sampling/model fitting, adapter staging, solver wall time and verification. No new full trial when remaining allowance is below cutoff+guard. Record actual usage/any overhead excess."}
    if inherited_search is not None:
        _validate_inherited_search(inherited_search, spec, pilot=pilot)
        frozen["inherited_search"] = inherited_search
    frozen["sha256"] = json_hash(frozen)
    directory = workspace / "experiments" / name
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "run.json", frozen, exclusive=True)
    return frozen


def load_run(workspace, name):
    if Path(name).name != name or name in {".", ".."}:
        raise ConfigurationError("Run name must be a single directory name")
    path = Path(workspace).resolve() / "experiments" / name / "run.json"
    run = read_json(path)
    digest = run.pop("sha256")
    if json_hash(run) != digest:
        raise ConfigurationError("Frozen tuning run changed")
    run["sha256"] = digest
    spec = load_prepared(Path(workspace) / "prepared")
    if "inherited_search" in run:
        _validate_inherited_search(run["inherited_search"], spec, pilot=run["pilot"])
    registry = load_registry(workspace, require_all=True)
    if (run["spec_sha256"] != spec["_spec_sha256"] or run["prepared_lock_sha256"] != spec["_lock_sha256"] or
            run["registry_sha256"] != registry["identity_sha256"] or run["implementation_sha256"] != module_identity()["sha256"] or run["software"] != check_smac()):
        raise ConfigurationError("Tuning preparation, binaries, implementation, or dependencies changed")
    return run, spec, registry


def _facade(directory, solver, ids, seed, seeds, warmstart=None, *, instance_features=None):
    from ConfigSpace import Configuration
    from smac import AlgorithmConfigurationFacade, Scenario
    cs = configuration_space(solver)
    # Our measured ledger owns the wall deadline. SMAC's runtime_cutoff and
    # adaptive runtime capping must remain off for tour-quality objectives.
    features = None
    if instance_features is not None:
        if any(i not in instance_features for i in ids):
            raise ConfigurationError("SMAC geometry features do not cover its search cohort")
        features = {i: [float(v) for v in instance_features[i]] for i in sorted(ids)}
        widths = {len(v) for v in features.values()}
        if len(widths) != 1 or not next(iter(widths)) or any(not math.isfinite(v) for row in features.values() for v in row):
            raise ConfigurationError("SMAC geometry features must be finite equal-length vectors")
    scenario = Scenario(cs, name="search", output_directory=Path(directory), seed=seed,
        instances=sorted(ids), instance_features=features, deterministic=False, n_trials=100000000, n_workers=1,
        crash_cost=1e30, adaptive_capping=False, runtime_cutoff=None)
    extras = [] if warmstart is None else [Configuration(cs, values=warmstart)]
    design = AlgorithmConfigurationFacade.get_initial_design(scenario, additional_configs=extras)
    # SMAC 2.4.1 trains on PCA-reduced instance features by default, but its
    # RF marginalization path combines configurations with the original features.
    # Keep the complete frozen geometry vector on both sides of that interface.
    model = AlgorithmConfigurationFacade.get_model(scenario, pca_components=None)
    smac = AlgorithmConfigurationFacade(scenario, target_function=None,
        model=model, initial_design=design, intensifier=fixed_seed_intensifier(scenario, seeds),
        overwrite=False, logging_level=30)
    return smac


def surrogate_features(spec):
    """Reuse the training-only frozen transform; never expose confirmation outcomes."""
    model = read_json(Path(spec["_root"]) / spec["clustering_model_file"])
    mean, scale = model["mean"], model["scale"]
    if len(mean) != len(scale) or not mean or any(not math.isfinite(s) or s <= 0 for s in scale):
        raise ConfigurationError("Invalid frozen geometry feature transform")
    result = {}
    for i in spec["inner_search_ids"]:
        row = spec["instances"][i]["features"]
        if len(row) != len(mean):
            raise ConfigurationError("SMAC geometry dimension differs from the frozen transform")
        result[i] = [(float(x) - m) / s for x, m, s in zip(row, mean, scale)]
    return result


def _phase(smac, *, phase, limit_seconds, maximum_trials, solver, cutoff, spec, cache, output,
           pending_trial=None, facade_setup_seconds=0.0):
    from smac.main.exceptions import ConfigurationSpaceExhaustedException
    from smac.runhistory import TrialValue
    from smac.runhistory.enumerations import StatusType
    started = time.perf_counter() - facade_setup_seconds
    records, reason = [], "resource_allowance"
    pending = pending_trial
    while len(records) < maximum_trials:
        if limit_seconds - (time.perf_counter() - started) < cutoff + 5:
            break
        sample_started = time.perf_counter()
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu_started = time.process_time() + children.ru_utime + children.ru_stime
        if pending is None:
            try:
                pending = smac.ask()
            except (StopIteration, ConfigurationSpaceExhaustedException):
                reason = "search_exhausted"
                break
        info = pending
        if info.instance not in spec["inner_search_ids"]:
            raise ConfigurationError("SMAC attempted to access a non-search instance")
        # Model fitting/acquisition optimization inside ask() is not bounded by
        # the five-second reserve. If it consumed the remaining allowance, keep
        # the real, unexecuted proposal; do not invent a target result or run a
        # shortened-quality trial. The shared proposal can move to the global
        # continuation, whose allowance pays for its full measurement.
        if limit_seconds - (time.perf_counter() - started) < cutoff + 5:
            reason = "proposal_overhead_consumed_allowance"
            break
        actual_start = time.time()
        config = plain_configuration(info.config)
        measurement = cache.measure(solver, spec["instances"][info.instance], config,
            int(info.seed), cutoff, {"purpose": "SMAC", "phase": phase})
        cost = scalar_objective(measurement["raw_cost"], spec["instances"][info.instance]["reference_cost"], spec["objective"])
        elapsed = time.perf_counter() - sample_started
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        measured_cpu = max(0, time.process_time() + children.ru_utime + children.ru_stime - cpu_started)
        # The trial's objective is numeric quality. A deadline without incumbent
        # is a completed, measured quality evaluation with a finite failure cost.
        value = TrialValue(cost=cost, time=elapsed, cpu_time=measured_cpu, status=StatusType.SUCCESS,
            starttime=actual_start, endtime=time.time(), additional_info={
                "measurement": str(Path(measurement["run_directory"]) / "result.json"),
                "outcome_status": measurement["outcome_status"], "cache_hit": measurement["cache_hit"]})
        smac.tell(info, value)
        pending = None
        records.append({"instance_id": info.instance, "solver_seed": int(info.seed), "configuration": config,
            "objective": cost, "raw_cost": measurement["raw_cost"], "outcome_status": measurement["outcome_status"],
            "elapsed_seconds": elapsed, "process_and_children_cpu_seconds": measured_cpu, "cache_hit": measurement["cache_hit"],
            "measurement": str(Path(measurement["run_directory"]) / "result.json")})
        write_json(output / f"{phase}_ledger.json", records)
    if len(records) >= maximum_trials:
        reason = "trial_cap"
    incumbent = smac.intensifier.get_incumbent()
    if incumbent is None:
        raise ConfigurationError(f"No incumbent in {phase}; increase allowance or inspect solver qualification")
    used = time.perf_counter() - started
    proposal = None if pending is None else {"configuration": plain_configuration(pending.config),
        "instance_id": pending.instance, "solver_seed": int(pending.seed),
        "budget": pending.budget if hasattr(pending, "budget") else None}
    result = {"phase": phase, "allocated_seconds": limit_seconds,
        "facade_setup_wall_seconds": facade_setup_seconds,
        "used_wall_seconds": used, "resource_excess_seconds": max(0, used - limit_seconds),
        "trials": len(records), "unexecuted_proposal": proposal,
        "received_pending_proposal": pending_trial is not None,
        "new_measurements": sum(not r["cache_hit"] for r in records),
        "stop_reason": reason, "configuration": plain_configuration(incumbent), "ledger": records}
    write_json(output / f"{phase}.json", result, exclusive=True)
    # TrialInfo contains a ConfigSpace object and is deliberately transient. Its
    # serializable description is in the saved phase artifact above.
    if pending is not None:
        result["_pending_trial"] = pending
    return result


def tune_cell(workspace, data_root, name, solver, cutoff, optimizer_seed, *, cpu=None):
    workspace = Path(workspace).resolve()
    run, spec, registry = load_run(workspace, name)
    if solver not in SOLVERS or cutoff not in spec["budgets_seconds"] or optimizer_seed not in run["optimizer_seeds"]:
        raise ConfigurationError("Unknown solver/budget/optimizer seed cell")
    cpu = run["cpu_ids"][0] if cpu is None else cpu
    if cpu not in run["cpu_ids"]:
        raise ConfigurationError("CPU is outside the frozen worker allocation")
    os.sched_setaffinity(0, {cpu})
    directory = workspace / "experiments" / name / "cells" / f"{solver}_{cutoff:g}s_optimizer{optimizer_seed}"
    completion = directory / "completion.json"
    completion_run_sha = expected_completion_run_sha(run, solver, completion)
    if completion.exists():
        saved = read_json(completion)
        digest = saved.pop("sha256", None)
        if digest is None or json_hash(saved) != digest:
            raise ConfigurationError("Completed tuning cell metadata changed")
        saved["sha256"] = digest
        if saved["run_sha256"] != completion_run_sha:
            raise ConfigurationError("Completed cell belongs to a different frozen run")
        for relative, digest in saved["artifact_sha256"].items():
            if file_hash(directory / relative) != digest:
                raise ConfigurationError(f"Completed tuning artifact changed: {relative}")
        return saved
    if directory.exists():
        raise ConfigurationError(f"Interrupted tuning cell preserved at {directory}. Use archive-incomplete with an external-interruption reason before retrying; code/solver errors require a corrected version.")
    directory.mkdir(parents=True, exist_ok=False)
    attempt_id = uuid.uuid4().hex
    write_json(directory / "attempt.json", {"attempt_id": attempt_id, "run_sha256": run["sha256"],
        "search_cache_policy": "This attempt plus its own shared stage only; abandoned-attempt outcomes are never reused as free tuning data"}, exclusive=True)
    scope_root = f"{run['sha256']}:{solver}:{cutoff}:{optimizer_seed}:{attempt_id}"
    shared_scope = f"{scope_root}:shared"
    cache = MeasurementCache(workspace, registry, data_root, cpu=cpu, scope=shared_scope)
    bank = run["search_solver_seed_banks"][str(optimizer_seed)]
    features = surrogate_features(spec)
    facade_started = time.perf_counter()
    global_optimizer = _facade(directory / "global_smac", solver, spec["inner_search_ids"], optimizer_seed, bank,
                               instance_features=features)
    global_setup = time.perf_counter() - facade_started
    half = run["budget_seconds_per_policy_cell"] / 2
    shared = _phase(global_optimizer, phase="shared", limit_seconds=half,
        maximum_trials=run["max_trials_per_phase"], solver=solver, cutoff=cutoff, spec=spec, cache=cache,
        output=directory, facade_setup_seconds=global_setup)
    # The shared incumbent is copied before continuing the SAME global optimizer.
    frozen_shared = dict(shared["configuration"])
    shared_pending = shared.pop("_pending_trial", None)
    global_result = _phase(global_optimizer, phase="global_extension", limit_seconds=half,
        maximum_trials=run["max_trials_per_phase"], solver=solver, cutoff=cutoff, spec=spec,
        cache=MeasurementCache(workspace, registry, data_root, cpu=cpu, scope=f"{scope_root}:global", read_scopes=(shared_scope,)),
        output=directory, pending_trial=shared_pending)
    # A final unused proposal stays explicitly recorded but is never told as a
    # synthetic failure and must not leak into any independent cluster search.
    global_result.pop("_pending_trial", None)
    clusters = {}
    for cluster in range(spec["cluster_count"]):
        ids = [i for i in spec["inner_search_ids"] if spec["instances"][i]["cluster_id"] == cluster]
        facade_started = time.perf_counter()
        optimizer = _facade(directory / f"cluster{cluster}_smac", solver, ids, optimizer_seed, bank, frozen_shared,
                            instance_features=features)
        setup = time.perf_counter() - facade_started
        clusters[str(cluster)] = _phase(optimizer, phase=f"cluster{cluster}",
            limit_seconds=half * len(ids) / spec["search_count"], maximum_trials=run["max_trials_per_phase"],
            solver=solver, cutoff=cutoff, spec=spec,
            cache=MeasurementCache(workspace, registry, data_root, cpu=cpu, scope=f"{scope_root}:cluster{cluster}", read_scopes=(shared_scope,)),
            output=directory, facade_setup_seconds=setup)
        clusters[str(cluster)].pop("_pending_trial", None)
    phases = [shared, global_result, *clusters.values()]
    artifacts = {p.name: file_hash(p) for p in directory.glob("*.json")}
    saved = {"schema_version": "srs_tuning_cell_v1", "run_sha256": run["sha256"],
        "attempt_id": attempt_id,
        "solver": solver, "cutoff_seconds": cutoff, "optimizer_seed": optimizer_seed, "cpu": cpu,
        "shared_configuration": frozen_shared, "global_configuration": global_result["configuration"],
        "cluster_configurations": {c: r["configuration"] for c, r in clusters.items()},
        "unique_stage_wall_seconds": sum(p["used_wall_seconds"] for p in phases),
        "global_attributed_wall_seconds": shared["used_wall_seconds"] + global_result["used_wall_seconds"],
        "cluster_attributed_wall_seconds": shared["used_wall_seconds"] + sum(r["used_wall_seconds"] for r in clusters.values()),
        "artifact_sha256": artifacts}
    saved["sha256"] = json_hash(saved)
    write_json(completion, saved, exclusive=True)
    return saved


def archive_incomplete(workspace, name, solver, cutoff, optimizer_seed, reason):
    """Preserve an externally interrupted attempt; never replace completed evidence."""
    workspace = Path(workspace).resolve()
    run, spec, _ = load_run(workspace, name)
    if solver not in SOLVERS or cutoff not in spec["budgets_seconds"] or optimizer_seed not in run["optimizer_seeds"] or not reason.strip():
        raise ConfigurationError("Supply a valid cell and an explicit external-interruption reason")
    label = f"{solver}_{cutoff:g}s_optimizer{optimizer_seed}"
    source = workspace / "experiments" / name / "cells" / label
    if not source.is_dir() or (source / "completion.json").exists():
        raise ConfigurationError("Only incomplete cells can be archived; completed experiments cannot be overwritten")
    destination = workspace / "experiments" / name / "interrupted_attempts" / f"{label}_{time.time_ns()}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.rename(destination)
    write_json(destination / "ARCHIVE_REASON.json", {"reason": reason, "run_sha256": run["sha256"],
        "cell": label, "cost_reporting": "Report abandoned execution/optimizer cost separately; no outcomes from this attempt may choose the successful attempt"}, exclusive=True)
    return {"preserved_attempt": str(destination), "retry": "Rerun tune; validated completed cells skip and this cell starts with a fresh isolated search cache"}
