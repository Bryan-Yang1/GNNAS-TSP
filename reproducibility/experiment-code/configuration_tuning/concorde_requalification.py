"""Replay QSopt failures and carry forward verified qualification evidence."""
from __future__ import annotations

from pathlib import Path
import time

from .common import ConfigurationError, SOLVERS, file_hash, json_hash, read_json, write_json
from .qualification import assert_effective_parameters, load_qualification, qualify
from .runner import assert_healthy, run_solver


def _checked_measurement(result, solver, spec, registry):
    meta = spec["instances"].get(result["instance_id"])
    if (result["solver"] != solver or not meta or result["instance_sha256"] != meta["sha256"] or
            result["binary_sha256"] != registry["solvers"][solver]["binary_sha256"]):
        raise ConfigurationError(f"Qualification measurement identity mismatch: {result['run_directory']}")
    assert_healthy(result)
    directory = Path(result["run_directory"])
    if read_json(directory / "result.json") != result:
        raise ConfigurationError(f"Qualification measurement changed: {directory}")
    return directory


def _check_concorde_logs(directory):
    stderr = (directory / "stderr.log").read_text(errors="replace")
    for marker in ("ILLlib_getrownorms", "FATAL ERROR", "QSopt_strongbranch failed",
                   "QSopt strong branching requires an optimal basis with row norms"):
        if marker in stderr:
            raise ConfigurationError(f"Concorde reported {marker} in {directory / 'stderr.log'}")


def _replay_key(source, cutoff):
    return (source["instance_id"], json_hash(source["requested_configuration"]),
            source["solver_seed"], cutoff)


def requalify_concorde(workspace, data_root, spec, registry, old_qualification, crash_result, cpu,
                       *, additional_failures=()):
    """Qualify the repaired binary and preserve evidence for the four unchanged binaries."""
    workspace, data_root = Path(workspace).resolve(), Path(data_root).resolve()
    target = workspace / "qualification.json"
    if target.exists():
        raise ConfigurationError(f"Qualification already exists: {target}")
    panel = old_qualification["search_panel_ids"]
    cutoffs = (10.0, 60.0)
    if (len(set(panel)) != 8 or len(panel) != 8 or
            tuple(old_qualification["cutoffs"]) != cutoffs or
            old_qualification["spec_sha256"] != spec["_spec_sha256"]):
        raise ConfigurationError("The original qualification panel or deadlines differ from the recovery plan")

    cases = {_replay_key(crash_result, cutoff): [crash_result] for cutoff in cutoffs}
    original_keys = set(cases)
    for source in additional_failures:
        if (source["solver"] != "CONCORDE" or source["outcome_status"] != "crash" or
                source["cutoff_seconds"] not in cutoffs):
            raise ConfigurationError("Additional replay evidence must be a Concorde crash at 10s or 60s")
        cases.setdefault(_replay_key(source, source["cutoff_seconds"]), []).append(source)

    entry = registry["solvers"]["CONCORDE"]
    replay_root = workspace / "qualification_runs" / f"concorde_replay_{time.time_ns()}"
    replays = []
    for number, (key, sources) in enumerate(cases.items(), 1):
        instance_id, _, seed, cutoff = key
        config = sources[0]["requested_configuration"]
        if instance_id not in spec["inner_search_ids"]:
            raise ConfigurationError("The crash replay instance must belong to the frozen search cohort")
        meta = spec["instances"][instance_id]
        instance_path = data_root / meta["relative_path"]
        if (any(source["instance_sha256"] != meta["sha256"] for source in sources) or
                file_hash(instance_path) != meta["sha256"]):
            raise ConfigurationError(f"The crash replay input changed: {instance_path}")
        print(f"Replaying Concorde case {number}/{len(cases)}: {instance_id} at {cutoff:g}s (seed {seed}).", flush=True)
        result = run_solver("CONCORDE", instance_path, config, seed, cutoff, workspace / entry["binary"],
                            replay_root, cpu=cpu, binary_sha256=entry["binary_sha256"],
                            context={"purpose": "concorde_crash_replay"})
        directory = _checked_measurement(result, "CONCORDE", spec, registry)
        _check_concorde_logs(directory)
        if (_replay_key(result, result["cutoff_seconds"]) != key or
                any(result["canonical_instance_sha256"] != source["canonical_instance_sha256"] for source in sources)):
            raise ConfigurationError(f"Concorde replay differs from the recorded trial: {directory}")
        assert_effective_parameters("CONCORDE", config, meta["node_count"], result["observed_configurations"])
        stdout = (directory / "stdout.log").read_text(errors="replace")
        refreshed = "SRS_QSOPT_BRANCH_REFRESH_OK" in stdout
        cold_basis = "SRS_QSOPT_COLD_BASIS_OK" in stdout
        requires_cold_basis = (instance_id == "1000-700" and cutoff == 60.0 and seed == 3100001 and
                               config == {"C": 16, "dfs": True, "m": True, "U": False})
        if key in original_keys and cutoff == 60.0 and not refreshed:
            raise ConfigurationError(f"The 60s replay did not exercise repaired strong branching: {directory}")
        if requires_cold_basis and not cold_basis:
            raise ConfigurationError(f"The 1000-700 60s replay did not exercise the repaired cold basis: {directory}")
        valid_tour = (result["outcome_status"] == "valid_incumbent" and
                      type(result["raw_cost"]) is int and result["raw_cost"] > 0)
        clean_deadline = (result["outcome_status"] == "no_incumbent_by_deadline" and
                          result["timed_out"] is True and result["raw_cost"] is None)
        if not valid_tour and (key in original_keys or requires_cold_basis or not clean_deadline):
            raise ConfigurationError(f"Concorde replay lacks a verified tour for the recorded input: {directory}")
        evidence = ["result.json", "stdout.log", "stderr.log", "events.jsonl"]
        if valid_tour:
            evidence.append("best_tour.json")
        replays.append({"measurement": result, "branch_refresh_observed": refreshed,
                        "cold_basis_observed": cold_basis,
                        "source_results": [{"result_sha256": json_hash(source),
                                            "run_directory": source.get("run_directory")} for source in sources],
                        "file_sha256": {name: file_hash(directory / name) for name in evidence}})
    replay_path = replay_root / "replay.json"
    write_json(replay_path, {"schema_version": "srs_concorde_crash_replay_v2",
                            "original_result_sha256": json_hash(crash_result),
                            "registry_sha256": registry["identity_sha256"], "replays": replays}, exclusive=True)

    print("Qualifying the rebuilt Concorde on the original panel.", flush=True)
    concorde = qualify(workspace, data_root, solvers=("CONCORDE",), cutoffs=cutoffs,
                       maximum=len(panel), cpu=cpu)
    if concorde["search_panel_ids"] != panel or tuple(concorde["cutoffs"]) != cutoffs:
        raise ConfigurationError("Repaired Concorde qualification used a different panel or deadline")
    measurements = [r for r in old_qualification["measurements"] if r["solver"] != "CONCORDE"] + concorde["measurements"]
    expected = {(solver, i, cutoff) for solver in SOLVERS for i in panel for cutoff in cutoffs}
    actual = {(r["solver"], r["instance_id"], r["cutoff_seconds"]) for r in measurements}
    if len(measurements) != len(expected) or actual != expected:
        raise ConfigurationError("The combined qualification must contain exactly 80 distinct panel measurements")
    for result in measurements:
        directory = _checked_measurement(result, result["solver"], spec, registry)
        if result["solver"] == "CONCORDE":
            _check_concorde_logs(directory)

    activation = [r for r in old_qualification["parameter_activation"] if r["solver"] != "CONCORDE"] + concorde["parameter_activation"]
    if len(activation) != len(SOLVERS) or {r["solver"] for r in activation} != set(SOLVERS):
        raise ConfigurationError("The combined qualification must contain one activation record per solver")
    smallest = min(panel, key=lambda i: spec["instances"][i]["node_count"])
    for record in activation:
        solver = record["solver"]
        result = read_json(Path(record["run_directory"]) / "result.json")
        directory = _checked_measurement(result, solver, spec, registry)
        if (str(directory) != record["run_directory"] or result["instance_id"] != smallest or
                result["cutoff_seconds"] != max(cutoffs) or result["raw_cost"] is None or
                result["context"].get("purpose") != "parameter_activation"):
            raise ConfigurationError(f"Qualification activation evidence mismatch: {directory}")
        actual_parameters = assert_effective_parameters(solver, result["requested_configuration"],
            spec["instances"][smallest]["node_count"], result["observed_configurations"])
        if actual_parameters != record["actual_parameters"]:
            raise ConfigurationError(f"Qualification activation parameters changed: {directory}")
        if solver == "CONCORDE":
            _check_concorde_logs(directory)

    report = {**old_qualification, "registry_sha256": registry["identity_sha256"],
              "measurements": measurements, "parameter_activation": activation,
              "scope": "Repaired Concorde replay and panel, with inherited qualification for unchanged binaries",
              "concorde_requalification": {
                  "source_qualification_sha256": old_qualification["sha256"],
                  "source_registry_sha256": old_qualification["registry_sha256"],
                  "concorde_panel_sha256": concorde["sha256"],
                  "replay_report": str(replay_path), "replay_report_sha256": file_hash(replay_path)}}
    report.pop("sha256")
    report["sha256"] = json_hash(report)
    write_json(target, report, exclusive=True)
    return load_qualification(workspace, spec, registry)
