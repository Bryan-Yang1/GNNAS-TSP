"""Qualify the isolated Tnm58 Concorde repair on prior development regressions."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

from configuration_tuning.builds import load_registry
from configuration_tuning.common import (ConfigurationError, confined, file_hash,
                                         json_hash, read_instance, read_json, tree_manifest, write_json)
from configuration_tuning.concorde_requalification import _check_concorde_logs
from configuration_tuning.qualification import assert_effective_parameters
from configuration_tuning.runner import assert_healthy, read_events, run_solver
from diagnose_public_concorde import BRANCH_MARKER, CONCORDE_TREE, CRASH_MESSAGE, CRASH_RUN, RELINKED_FILES, ROOT
from evaluation_protocol import load_frozen_protocol


SCHEMA = "srs_public_concorde_repair_qualification_v1"
EXACT_PRUNE = {"C": 8, "U": True, "dfs": True, "m": True}
WARM_BASIS = {"C": 12, "U": True, "dfs": True, "m": False}
COLD_BASIS = {"C": 16, "U": False, "dfs": True, "m": True}
REGRESSION_CASES = (
    ("500-5-48", 1000037, 10, EXACT_PRUNE, ("SRS_EXACT_PRUNE_REFRESH_OK", "Optimal Solution:")),
    ("1000-693", 3100001, 10, WARM_BASIS, ()),
    ("1000-693", 3100001, 60, WARM_BASIS, ("SRS_QSOPT_BRANCH_REFRESH_OK",)),
    ("1000-700", 3100001, 60, COLD_BASIS, ("SRS_QSOPT_COLD_BASIS_OK",)),
)
EVIDENCE_FILES = ("result.json", "instance.tsp", "events.jsonl", "best_tour.json", "stdout.log", "stderr.log")


def require(condition, message):
    if not condition:
        raise ConfigurationError(message)


def frozen_instance(protocol, data_root, instance_id, role):
    require(instance_id in protocol["_splits"][role], f"Unexpected split for {instance_id}")
    meta = protocol["_manifest"][instance_id]
    relative = f"{meta['source_folder']}/{meta['group']}/{instance_id}.tsp"
    path = confined(data_root, relative)
    instance = read_instance(path)
    require(instance["sha256"] == meta["instance_sha256"] and instance["dimension"] == int(meta["node_count"]),
            f"Frozen instance differs: {path}")
    return path, instance


def check_measurement(result, run_root, instance, case, binary_sha256, cpu):
    instance_id, seed, cutoff, configuration, markers = case
    directory = Path(result["run_directory"]).resolve()
    require(directory.parent == run_root.resolve(), f"Unexpected measurement directory: {directory}")
    require(result["instance_id"] == instance_id and result["solver"] == "CONCORDE"
            and result["instance_sha256"] == instance["sha256"] and result["solver_seed"] == seed
            and result["requested_configuration"] == configuration and result["cutoff_seconds"] == cutoff
            and result["binary_sha256"] == binary_sha256 and result["cpu"] == cpu
            and result == read_json(directory / "result.json"), f"Unexpected measurement identity: {directory}")
    assert_healthy(result)
    require(result["outcome_status"] == "valid_incumbent" and type(result["raw_cost"]) is int
            and result["raw_cost"] > 0, f"Measurement has no verified incumbent: {directory}")
    hashes = {name: file_hash(directory / name) for name in EVIDENCE_FILES}
    require(hashes["instance.tsp"] == result["canonical_instance_sha256"]
            and hashes["events.jsonl"] == result["event_log_sha256"] and hashes["best_tour.json"] == result["best_tour_sha256"],
            f"Measurement evidence changed: {directory}")
    _check_concorde_logs(directory)
    stdout = (directory / "stdout.log").read_text(errors="replace")
    require(all(marker in stdout for marker in markers),
            f"Expected historical regression markers {markers} in {directory / 'stdout.log'}")
    events, observed, late, errors = read_events(directory / "events.jsonl", instance, cutoff, require_commits=True)
    require(bool(events) and not errors and observed == result["observed_configurations"]
            and len(events) == result["accepted_event_count"] and late == result["rejected_late_event_count"],
            f"Committed event evidence changed: {directory}")
    assert_effective_parameters("CONCORDE", configuration, instance["dimension"], observed)
    best = min(events, key=lambda event: (event["verified_cost"], event["elapsed_wall_seconds"]))
    tour = read_json(directory / "best_tour.json")
    require(best["verified_cost"] == result["raw_cost"] == tour["verified_cost"]
            and best["commit_wall_seconds"] == result["incumbent_time_seconds"]
            and best["elapsed_wall_seconds"] == tour["elapsed_wall_seconds"]
            and best["tour"] == tour["canonical_permutation"], f"Best incumbent evidence changed: {directory}")
    return hashes


def verify_diagnostic(path, workspace, registry, protocol, inputs):
    diagnostic = read_json(path)
    require(diagnostic["passed"] is True and diagnostic["restored_strong_branching"] is True,
            f"Tnm58 repair diagnostic did not pass: {path}")
    original_folder = workspace / "solver_runs" / CRASH_RUN
    original_path = original_folder / "result.json"
    original = read_json(original_path)
    original_binary_hash = registry["solvers"]["CONCORDE"]["binary_sha256"]
    public_case = ("Tnm58", 2000039, 10, EXACT_PRUNE, (BRANCH_MARKER,))
    _, instance = frozen_instance(protocol, inputs / "public_data", "Tnm58", "test")
    require(diagnostic["source_result_sha256"] == file_hash(original_path)
            and original["instance_id"] == "Tnm58" and original["instance_sha256"] == instance["sha256"]
            and original["solver"] == "CONCORDE" and original["solver_seed"] == 2000039
            and original["requested_configuration"] == EXACT_PRUNE and original["cutoff_seconds"] == 10
            and original["outcome_status"] == "crash" and original["exit_code"] == 1 and original["timed_out"] is False
            and original["binary_sha256"] == original_binary_hash
            and file_hash(original_folder / "instance.tsp") == original["canonical_instance_sha256"]
            and CRASH_MESSAGE in (original_folder / "stderr.log").read_text(errors="replace"),
            f"Tnm58 source failure differs: {original_path}")

    repaired = path.parent / "concorde"
    build_prefix = CONCORDE_TREE.as_posix() + "/"
    before = {name.removeprefix(build_prefix): digest for name, digest in registry["build_files"].items()
              if name.startswith(build_prefix)}
    after = tree_manifest(repaired)
    require(before.keys() == after.keys() and all(name in before for name in RELINKED_FILES),
            f"Unexpected repaired build contents: {repaired}")
    changed = {name: {"before": before[name], "after": after[name]} for name in before if before[name] != after[name]}
    require(set(changed) == RELINKED_FILES and diagnostic["relinked_files"] == changed
            and before["TSP/concorde"] == original_binary_hash, f"Tnm58 repaired build differs: {repaired}")
    result = diagnostic["result"]
    require(result["canonical_instance_sha256"] == original["canonical_instance_sha256"], "Tnm58 geometry changed")
    binary = repaired / "TSP/concorde"
    binary_sha256 = after["TSP/concorde"]
    hashes = check_measurement(result, path.parent / "solver_runs", instance, public_case, binary_sha256, original["cpu"])
    return binary, binary_sha256, original["cpu"], hashes


def load_public_concorde_qualification(path, workspace, registry):
    """Verify qualified Concorde identity and its underlying replay evidence."""
    path, workspace = Path(path).resolve(), Path(workspace).resolve()
    report = read_json(path)
    digest = report.pop("sha256")
    protocol = load_frozen_protocol()
    require(report["schema_version"] == SCHEMA and report["passed"] is True and json_hash(report) == digest
            and report["workspace"] == str(workspace) and report["registry_sha256"] == registry["identity_sha256"]
            and report["protocol_sha256"] == protocol["_protocol_sha256"], f"Qualification identity differs: {path}")
    diagnostic = path.with_name("diagnostic.json")
    require(report["diagnostic_file_sha256"] == file_hash(diagnostic), f"Diagnostic changed: {diagnostic}")
    binary, binary_sha256, cpu, hashes = verify_diagnostic(diagnostic, workspace, registry, protocol, Path(report["inputs"]))
    require(report["binary"] == str(binary) and report["binary_sha256"] == binary_sha256
            and report["cpu"] == cpu and report["diagnostic_evidence_sha256"] == hashes,
            f"Qualified binary identity differs: {path}")
    run_root = Path(report["run_root"]).resolve()
    require(run_root.parent == path.parent and len(report["cases"]) == len(REGRESSION_CASES),
            f"Unexpected development replay set: {path}")
    for case, replay in zip(REGRESSION_CASES, report["cases"]):
        _, instance = frozen_instance(protocol, Path(report["development_data_root"]), case[0], "train")
        hashes = check_measurement(replay["result"], run_root, instance, case, binary_sha256, cpu)
        require(hashes == replay["evidence_sha256"], "A development replay file changed after qualification")
    return {"binary": binary, "binary_sha256": binary_sha256, "qualification_sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=ROOT / "step4_workspace_concorde_fixed_v3")
    parser.add_argument("--development-data-root", type=Path, default=ROOT / "cleaned_data")
    parser.add_argument("--inputs", type=Path, default=ROOT / "public_eval_10s_inputs")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    path = args.diagnostic.resolve()
    require(path.name == "diagnostic.json" and not path.is_relative_to(workspace),
            "Use the Tnm58 diagnostic.json from the isolated diagnostic build")
    registry = load_registry(workspace, require_all=True)
    output = path.with_name("qualification.json")
    if output.exists():
        load_public_concorde_qualification(output, workspace, registry)
        print(f"Qualification: {output}")
        return

    protocol = load_frozen_protocol()
    inputs = args.inputs.resolve()
    data_root = args.development_data_root.resolve()
    binary, binary_sha256, cpu, hashes = verify_diagnostic(path, workspace, registry, protocol, inputs)
    run = read_json(workspace / "experiments" / "main" / "run.json")
    require(hasattr(os, "sched_getaffinity") and cpu in run["cpu_ids"] and cpu in os.sched_getaffinity(0),
            f"Original pinned CPU {cpu} is unavailable for qualification")
    run_root = path.parent / f"development_qualification_{time.time_ns()}"
    run_root.mkdir(exist_ok=False)
    report = {"schema_version": SCHEMA, "scope": "Concorde repair on prior development regressions",
              "workspace": str(workspace), "registry_sha256": registry["identity_sha256"],
              "protocol_sha256": protocol["_protocol_sha256"], "binary": str(binary), "binary_sha256": binary_sha256,
              "diagnostic_file_sha256": file_hash(path), "diagnostic_evidence_sha256": hashes, "cpu": cpu,
              "run_root": str(run_root), "inputs": str(inputs), "development_data_root": str(data_root), "cases": []}
    for case in REGRESSION_CASES:
        instance_id, seed, cutoff, configuration, _ = case
        instance_path, instance = frozen_instance(protocol, data_root, instance_id, "train")
        print(f"Replaying Concorde on {instance_id}, seed {seed}, cutoff {cutoff}s (CPU {cpu}).", flush=True)
        result = run_solver("CONCORDE", instance_path, configuration, seed, cutoff, binary, run_root,
                            cpu=cpu, binary_sha256=binary_sha256,
                            context={"purpose": "public_concorde_repair_development_qualification"})
        evidence_sha256 = check_measurement(result, run_root, instance, case, binary_sha256, cpu)
        report["cases"].append({"result": result, "evidence_sha256": evidence_sha256})
        print(f"Passed {instance_id} at {cutoff}s.", flush=True)
    report["passed"] = True
    report["sha256"] = json_hash(report)
    write_json(output, report, exclusive=True)
    print(f"Qualification: {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        sys.exit(f"Concorde qualification failed: {exc}")
