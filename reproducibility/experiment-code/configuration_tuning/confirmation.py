"""Choose configurations on training-only confirmation instances and fresh seeds."""
from __future__ import annotations

from pathlib import Path
import os

from .common import (ConfigurationError, SOLVERS, file_hash, json_hash, metric_key,
                     read_json, summarize_measurements, write_json)
from .runner import MeasurementCache
from .spaces import base_configuration
from .tuning import expected_completion_run_sha, load_run


def load_cells(workspace, name, run, spec, *, solvers=None):
    result = {}
    root = Path(workspace) / "experiments" / name / "cells"
    for solver in SOLVERS if solvers is None else solvers:
        for cutoff in spec["budgets_seconds"]:
            for seed in run["optimizer_seeds"]:
                directory = root / f"{solver}_{cutoff:g}s_optimizer{seed}"
                path = directory / "completion.json"
                completion_run_sha = expected_completion_run_sha(run, solver, path)
                if not path.exists():
                    raise ConfigurationError(f"Search matrix incomplete: {path}")
                cell = read_json(path)
                digest = cell.pop("sha256")
                if json_hash(cell) != digest:
                    raise ConfigurationError(f"Search completion changed: {path}")
                cell["sha256"] = digest
                if cell["run_sha256"] != completion_run_sha or cell["solver"] != solver or cell["cutoff_seconds"] != cutoff or cell["optimizer_seed"] != seed:
                    raise ConfigurationError(f"Cell identity mismatch: {path}")
                for relative, digest in cell["artifact_sha256"].items():
                    if file_hash(directory / relative) != digest:
                        raise ConfigurationError(f"Search artifact changed: {directory / relative}")
                if (cell["shared_configuration"] != read_json(directory / "shared.json")["configuration"] or
                        cell["global_configuration"] != read_json(directory / "global_extension.json")["configuration"] or
                        any(c != read_json(directory / f"cluster{k}.json")["configuration"] for k, c in cell["cluster_configurations"].items())):
                    raise ConfigurationError(f"Completion differs from frozen phase incumbents: {path}")
                result[(solver, cutoff, seed)] = cell
    return result


def _unique(configurations):
    by_hash = {}
    for origin, config in configurations:
        digest = json_hash(config)
        if digest not in by_hash:
            by_hash[digest] = {"configuration": config, "configuration_sha256": digest, "origins": []}
        by_hash[digest]["origins"].append(origin)
    return list(by_hash.values())


def _candidate_key(candidate):
    preference = 0 if "base" in candidate["origins"] else (1 if any(o.startswith("shared") for o in candidate["origins"]) else 2)
    return (*metric_key(candidate["metrics"]), preference, candidate["configuration_sha256"])


def confirm(workspace, data_root, name, *, cpu=None):
    workspace = Path(workspace).resolve()
    run, spec, registry = load_run(workspace, name)
    if run["pilot"]:
        raise ConfigurationError("A pilot run cannot become the frozen production portfolio")
    cells = load_cells(workspace, name, run, spec)
    output = workspace / "experiments" / name / "confirmation"
    output.mkdir(exist_ok=True)
    final_path = output / "frozen_configurations.json"
    if final_path.exists():
        raise ConfigurationError("Configuration table already frozen; use its existing artifact")
    if cpu is None:
        cpu = run["cpu_ids"][0]
    if cpu not in run["cpu_ids"]:
        raise ConfigurationError("Confirmation CPU is outside frozen worker allocation")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    cache = MeasurementCache(workspace, registry, data_root, cpu=cpu)
    seeds = run["confirmation_solver_seeds"]
    search_seeds = {s for bank in run["search_solver_seed_banks"].values() for s in bank}
    if search_seeds & set(seeds):
        raise ConfigurationError("Confirmation and search solver seeds overlap")
    artifacts, table = {}, {}

    def evaluate(solver, cutoff, candidates, ids, cohort):
        ranked = []
        for candidate in candidates:
            records, evidence = [], {}
            for i in ids:
                meta = spec["instances"][i]
                if meta["role"] != "confirmation":
                    raise ConfigurationError("Candidate confirmation attempted to open search/test outcomes")
                for seed in seeds:
                    measurement = cache.measure(solver, meta, candidate["configuration"], seed, cutoff,
                        {"purpose": "configuration_confirmation", "run": name, "cohort": cohort})
                    result_path = Path(measurement["run_directory"]) / "result.json"
                    evidence[str(result_path)] = file_hash(result_path)
                    records.append({"instance_id": i, "solver_seed": seed, "raw_cost": measurement["raw_cost"],
                        "reference_cost": meta["reference_cost"], "outcome_status": measurement["outcome_status"],
                        "measurement": str(result_path)})
            metrics = summarize_measurements(records)
            scored = {**candidate, "metrics": metrics, "cohort": cohort, "instance_count": len(ids)}
            artifact = output / f"{solver}_{cutoff:g}s_{cohort}_{candidate['configuration_sha256']}.json"
            write_json(artifact, {**scored, "run_sha256": run["sha256"], "records": records,
                "measurement_sha256": evidence})
            artifacts[artifact.name] = file_hash(artifact)
            ranked.append(scored)
        return sorted(ranked, key=_candidate_key)

    for solver in SOLVERS:
        table[solver] = {}
        for cutoff in spec["budgets_seconds"]:
            base = ("base", base_configuration(solver))
            shared = [(f"shared_optimizer{seed}", cells[(solver, cutoff, seed)]["shared_configuration"]) for seed in run["optimizer_seeds"]]
            global_candidates = [(f"global_optimizer{seed}", cells[(solver, cutoff, seed)]["global_configuration"]) for seed in run["optimizer_seeds"]]
            # Shared configurations are evaluated on the same confirmation rows, but
            # final-global configurations are never eligible as a free C fallback.
            global_ranking = evaluate(solver, cutoff, _unique([base, *shared, *global_candidates]), spec["inner_confirmation_ids"], "all")
            allowed_hashes = {json_hash(c) for _, c in [base, *shared]}
            fallback_ranking = [c for c in global_ranking if c["configuration_sha256"] in allowed_hashes]
            fallback = fallback_ranking[0]
            cluster_results = {}
            for cluster in range(spec["cluster_count"]):
                ids = [i for i in spec["inner_confirmation_ids"] if spec["instances"][i]["cluster_id"] == cluster]
                proposals = [(f"cluster{cluster}_optimizer{seed}", cells[(solver, cutoff, seed)]["cluster_configurations"][str(cluster)]) for seed in run["optimizer_seeds"]]
                ranking = evaluate(solver, cutoff, _unique([base, ("shared_fallback", fallback["configuration"]), *proposals]), ids, f"cluster{cluster}")
                cluster_results[str(cluster)] = {"selected": ranking[0], "ranking": ranking}
            table[solver][str(cutoff)] = {"base": base[1], "global": global_ranking[0],
                "global_ranking": global_ranking, "fallback": fallback, "clusters": cluster_results}
    frozen = {"schema_version": "srs_frozen_configurations_v1", "run_sha256": run["sha256"],
        "spec_sha256": spec["_spec_sha256"], "registry_sha256": registry["identity_sha256"],
        "protocol_sha256": spec["protocol_sha256"], "confirmation_solver_seeds": seeds,
        "confirmation_instance_ids": spec["inner_confirmation_ids"],
        "selection_rule": "failure count, conditional mean reference gap, base/shared preference, configuration hash",
        "fallback_rule": "shared-stage configurations or base only, selected on all 280 confirmation IDs",
        "clustering_model": read_json(Path(spec["_root"]) / spec["clustering_model_file"]),
        "solvers": table, "confirmation_artifact_sha256": artifacts,
        "public_outcomes_used": False, "outer_validation_outcomes_used": False}
    frozen["sha256"] = json_hash(frozen)
    write_json(final_path, frozen, exclusive=True)
    return frozen


def load_configurations(path, *, verify_evidence=True):
    path = Path(path).resolve()
    table = read_json(path)
    digest = table.pop("sha256")
    if json_hash(table) != digest or table.get("schema_version") != "srs_frozen_configurations_v1":
        raise ConfigurationError("Frozen solver configuration table changed")
    table["sha256"] = digest
    if verify_evidence:
        for relative, expected_hash in table["confirmation_artifact_sha256"].items():
            artifact = path.parent / relative
            if file_hash(artifact) != expected_hash:
                raise ConfigurationError(f"Confirmation artifact changed: {artifact}")
            for measurement, measurement_hash in read_json(artifact)["measurement_sha256"].items():
                if file_hash(measurement) != measurement_hash:
                    raise ConfigurationError(f"Confirmation measurement changed: {measurement}")
    return table


def choose_configuration(table, solver, cutoff, policy, assignment=None):
    entry = table["solvers"][solver][str(int(cutoff))]
    if policy == "D":
        return entry["base"], "base"
    if policy == "G":
        return entry["global"]["configuration"], "global"
    if policy != "C":
        raise ConfigurationError("Policy must be D, G, or C")
    if assignment is None or assignment.get("fallback", True):
        return entry["fallback"]["configuration"], "shared_global_fallback"
    cluster = str(assignment["cluster_id"])
    if cluster not in entry["clusters"]:
        raise ConfigurationError("Cluster is absent from frozen configuration lookup")
    return entry["clusters"][cluster]["selected"]["configuration"], f"cluster{cluster}"
