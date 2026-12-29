"""Collect new configured portfolios without reading final public outcomes.

One solver cell can be scheduled independently. Assembly requires all five
completed cells and preserves each solver-seed realization as its own dataset.
The original single-trace evaluation protocol and its inputs are never edited.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

from evaluation_protocol import DEFAULT_PROTOCOL_PATH, load_frozen_protocol
from solver_labels import VALID_TRACE_STATUS, make_label_record

from .common import (ConfigurationError, PROJECT_ROOT, SOLVERS, confined, file_hash,
                     json_hash, read_instance, read_json, verify_tour, write_json)
from .confirmation import choose_configuration, load_configurations
from .features import assign_cluster, compute_features
from .runner import MeasurementCache, assert_healthy, read_events
from .tuning import load_run


def collection_root(workspace, name, policy, split, cutoff, solver_seed):
    return (Path(workspace).resolve() / "collections" / name / policy / split /
            f"{cutoff:g}s" / f"seed{solver_seed}")


def _request(policy, split, cutoff, solver_seed, solver=None):
    # Gate public access before opening any protocol, instance, or solver data.
    if split == "test":
        raise ConfigurationError("Step 4 cannot collect public outcomes: final model-selection protocol and verified-reference gates remain required")
    if policy not in {"D", "G", "C"} or split not in {"train", "validation"}:
        raise ConfigurationError("Collection requires policy D/G/C and split train/validation")
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or not math.isfinite(cutoff) or cutoff not in {10, 60}:
        raise ConfigurationError("Configured collection supports the frozen 10s/60s budgets")
    if type(solver_seed) is not int or not 0 < solver_seed < 2**31:
        raise ConfigurationError("Collection solver seed must be a positive 31-bit integer")
    if solver is not None and solver not in SOLVERS:
        raise ConfigurationError(f"Unknown solver: {solver}")


def _context(workspace, name, policy, split, cutoff, solver_seed, protocol_path):
    _request(policy, split, cutoff, solver_seed)
    run, spec, registry = load_run(workspace, name)
    if run.get("pilot"):
        raise ConfigurationError("Pilot searches cannot supply the production label collection")
    table_path = Path(workspace).resolve() / "experiments" / name / "confirmation/frozen_configurations.json"
    table = load_configurations(table_path)
    protocol = load_frozen_protocol(protocol_path)
    if (table["run_sha256"] != run["sha256"] or table["spec_sha256"] != spec["_spec_sha256"] or
            table["registry_sha256"] != registry["identity_sha256"] or
            table["protocol_sha256"] != spec["protocol_sha256"] or
            protocol["_protocol_sha256"] != spec["protocol_sha256"] or
            protocol["_splits"] != spec["outer_ids"]):
        raise ConfigurationError("Configuration table, run, source protocol, or outer split identity differs")
    if set(registry["solvers"]) != set(SOLVERS) or set(table["solvers"]) != set(SOLVERS):
        raise ConfigurationError("Collection requires the complete frozen five-solver portfolio")
    model_path = Path(spec["_root"]) / spec["clustering_model_file"]
    if json_hash(read_json(model_path)) != json_hash(table["clustering_model"]):
        raise ConfigurationError("Frozen configuration lookup uses different fitted clusters")
    allowed = spec["seed_namespaces"]["label_collection"]
    if solver_seed not in (allowed[:1] if split == "train" else allowed):
        raise ConfigurationError("Training uses the first frozen collection seed; validation uses the three frozen collection seeds")
    forbidden = {s for bank in run["search_solver_seed_banks"].values() for s in bank} | set(run["confirmation_solver_seeds"])
    if solver_seed in forbidden:
        raise ConfigurationError("Collection seed overlaps configuration search or confirmation")
    ids = list(protocol["_splits"][split])
    if len(ids) != len(set(ids)) or set(ids) & set(protocol["_splits"]["test"]):
        raise ConfigurationError("Collection cohort overlaps public data or repeats instances")
    binding = {"run_sha256": run["sha256"], "spec_sha256": spec["_spec_sha256"],
               "registry_sha256": registry["identity_sha256"], "configuration_table_sha256": table["sha256"],
               "protocol_sha256": protocol["_protocol_sha256"], "policy": policy, "split": split,
               "cutoff_seconds": cutoff, "solver_seed": solver_seed,
               "instance_ids_sha256": json_hash(ids)}
    return run, spec, registry, table, protocol, ids, binding


def _metadata(i, spec, protocol, data_root):
    row = protocol["_manifest"][i]
    relative = f"{row['source_folder']}/{row['group']}/{i}.tsp"
    path = confined(data_root, relative)
    digest = file_hash(path)
    if digest != row["instance_sha256"]:
        raise ConfigurationError(f"Collection instance changed: {i}")
    reference = protocol["_development_references"].get(i)
    if reference is None or reference["reference_kind"] != "best_observed_trace":
        raise ConfigurationError(f"Missing fixed empirical development reference: {i}")
    meta = {"relative_path": relative, "sha256": digest, "group": row["group"],
            "node_count": int(row["node_count"]), "reference_cost": reference["reference_cost"],
            "edge_weight_type": row["edge_weight_type"]}
    if i in spec["instances"] and (spec["instances"][i]["sha256"] != digest or
                                   spec["instances"][i]["reference_cost"] != meta["reference_cost"]):
        raise ConfigurationError(f"Prepared training metadata changed: {i}")
    return meta


def _assignment(i, meta, spec, table, data_root):
    started = time.perf_counter()
    features = spec["instances"][i].get("features") if i in spec["instances"] else None
    feature_error = None
    if features is None:
        try:
            features = compute_features(read_instance(confined(data_root, meta["relative_path"])))
        except (ValueError, OverflowError) as exc:
            # Missing/invalid features have a predeclared global fallback. Missing
            # scientific packages are environment errors, not a feature fallback.
            features, feature_error = None, str(exc)
    assigned = assign_cluster(features, table["clustering_model"])
    assigned.update(feature_extraction_wall_seconds=time.perf_counter() - started,
                    feature_error=feature_error)
    return assigned


def _validate_measurement(entry, meta, solver, cutoff, solver_seed, configuration):
    path = Path(entry["measurement_path"])
    if file_hash(path) != entry["measurement_sha256"]:
        raise ConfigurationError(f"Collected measurement changed: {path}")
    measurement = read_json(path)
    assert_healthy(measurement)
    expected = {"instance_id": entry["instance_id"], "instance_sha256": meta["sha256"],
                "solver": solver, "cutoff_seconds": cutoff, "solver_seed": solver_seed,
                "requested_configuration": configuration, "configuration_sha256": json_hash(configuration)}
    if any(measurement.get(key) != value for key, value in expected.items()):
        raise ConfigurationError(f"Collected measurement identity differs: {path}")
    run_dir = Path(measurement["run_directory"])
    for name, field in (("events.jsonl", "event_log_sha256"), ("best_tour.json", "best_tour_sha256")):
        if measurement.get(field) is not None and file_hash(run_dir / name) != measurement[field]:
            raise ConfigurationError(f"Collected tour/event evidence changed: {run_dir / name}")
    if measurement["raw_cost"] is not None:
        if type(measurement["raw_cost"]) is not int or measurement["raw_cost"] < 0:
            raise ConfigurationError("Individual collected tour costs must remain nonnegative integers")
    return measurement


def _load_completion(path, binding, ids, data_root, spec, protocol, table, solver):
    complete = read_json(path)
    digest = complete.pop("sha256")
    if json_hash(complete) != digest or complete["binding"] != binding or complete["solver"] != solver or complete["instance_ids"] != ids:
        raise ConfigurationError(f"Collection completion differs from frozen request: {path}")
    complete["sha256"] = digest
    directory = Path(path).parent
    if set(complete["records"]) != set(ids):
        raise ConfigurationError("Collection completion has missing/repeated instance coverage")
    for i, artifact in complete["records"].items():
        record_path = confined(directory, artifact["relative_path"])
        if file_hash(record_path) != artifact["sha256"]:
            raise ConfigurationError(f"Collection record changed: {record_path}")
        record = read_json(record_path)
        if record.get("instance_id") != i:
            raise ConfigurationError(f"Collection record instance identity differs: {record_path}")
        meta = _metadata(i, spec, protocol, data_root)
        expected_config, route = choose_configuration(table, solver, binding["cutoff_seconds"], binding["policy"], record["assignment"])
        if (record["binding_sha256"] != json_hash(binding) or record["route"] != route or
                record["requested_configuration"] != expected_config):
            raise ConfigurationError(f"Collected routing/configuration differs: {i}")
        _validate_measurement(record, meta, solver, binding["cutoff_seconds"], binding["solver_seed"], expected_config)
    return complete


def collect_cell(workspace, data_root, name, policy, split, cutoff, solver_seed, solver,
                 cpu=None, *, protocol_path=DEFAULT_PROTOCOL_PATH):
    """Run one solver over one frozen development cohort; resume by exact cache keys."""
    _request(policy, split, cutoff, solver_seed, solver)
    workspace, data_root = Path(workspace).resolve(), Path(data_root).resolve()
    run, spec, registry, table, protocol, ids, binding = _context(workspace, name, policy, split, cutoff, solver_seed, protocol_path)
    if cpu is None:
        cpu = run["cpu_ids"][0]
    if cpu not in run["cpu_ids"]:
        raise ConfigurationError("Collection CPU is outside the frozen worker allocation")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    directory = collection_root(workspace, name, policy, split, cutoff, solver_seed) / "cells" / solver
    completion = directory / "completion.json"
    if completion.exists():
        return _load_completion(completion, binding, ids, data_root, spec, protocol, table, solver)
    directory.mkdir(parents=True, exist_ok=True)
    cache = MeasurementCache(workspace, registry, data_root, cpu=cpu)
    artifacts = {}
    for i in ids:
        meta = _metadata(i, spec, protocol, data_root)
        record_path = directory / "records" / f"{json_hash(i)}.json"
        if record_path.exists():
            record = read_json(record_path)
            config, route = choose_configuration(table, solver, cutoff, policy, record["assignment"])
            if record["binding_sha256"] != json_hash(binding) or record["instance_id"] != i or record["route"] != route or record["requested_configuration"] != config:
                raise ConfigurationError(f"Interrupted collection record belongs to a different request: {record_path}")
            _validate_measurement(record, meta, solver, cutoff, solver_seed, config)
        else:
            assigned = _assignment(i, meta, spec, table, data_root)
            config, route = choose_configuration(table, solver, cutoff, policy, assigned)
            measurement = cache.measure(solver, meta, config, solver_seed, cutoff,
                {"purpose": "configured_label_collection", "policy": policy, "split": split,
                 "configuration_table_sha256": table["sha256"], "assignment": assigned, "route": route})
            result_path = Path(measurement["run_directory"]) / "result.json"
            record = {"schema_version": "srs_configured_collection_record_v1", "instance_id": i,
                "binding_sha256": json_hash(binding), "solver": solver,
                "requested_configuration": config, "configuration_sha256": json_hash(config),
                "route": route, "assignment": assigned, "metadata": meta,
                "measurement_path": str(result_path), "measurement_sha256": file_hash(result_path)}
            _validate_measurement(record, meta, solver, cutoff, solver_seed, config)
            write_json(record_path, record, exclusive=True)
        artifacts[i] = {"relative_path": str(record_path.relative_to(directory)), "sha256": file_hash(record_path)}
    completed = {"schema_version": "srs_configured_collection_cell_v1", "binding": binding,
        "solver": solver, "cpu": cpu, "instance_ids": ids, "records": artifacts,
        "completion_path": str(completion)}
    completed["sha256"] = json_hash(completed)
    write_json(completion, completed, exclusive=True)
    return completed


def _observation(i, solver, entry, measurement, instance, destination, cutoff):
    events, _, _, errors = read_events(Path(measurement["run_directory"]) / "events.jsonl", instance, cutoff, require_commits=True)
    if errors:
        raise ConfigurationError(f"Collected source event log failed re-verification: {i}/{solver}: {errors[:3]}")
    # Export a monotone incumbent trace, not every intermediate repeated tour.
    incumbents, best = [], None
    for event in sorted(events, key=lambda e: (e["commit_wall_seconds"], e["event_id"])):
        if best is None or event["verified_cost"] < best:
            best = event["verified_cost"]
            incumbents.append(event)
    if best != measurement["raw_cost"]:
        raise ConfigurationError(f"Saved cutoff cost disagrees with independently reverified commits: {i}/{solver}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(f"{e['verified_cost']} {e['commit_wall_seconds']:.17g}\n" for e in incumbents)
    destination.write_text(payload, encoding="ascii")
    raw_cost = measurement["raw_cost"]
    best_event = next((e for e in incumbents if e["verified_cost"] == raw_cost), None)
    if raw_cost is not None:
        verify_tour(instance, best_event["tour"], raw_cost)
    return {"raw_cost": raw_cost,
        "incumbent_first_time": best_event["commit_wall_seconds"] if best_event else None,
        "last_observation_time_by_cutoff": incumbents[-1]["commit_wall_seconds"] if incumbents else None,
        "cutoff_seconds": float(cutoff), "has_recorded_incumbent": raw_cost is not None,
        # An empty *qualified*, externally timed invocation is measured censoring.
        # It is not an unreadable/missing historical trace. Do not infer this status
        # by calling the legacy trace parser on the empty exported compatibility file.
        "trace_status": VALID_TRACE_STATUS,
        "outcome_status": "recorded_incumbent" if raw_cost is not None else "no_recorded_incumbent_by_cutoff",
        "first_recorded_incumbent_time": incumbents[0]["commit_wall_seconds"] if incumbents else None,
        "trace_last_event_time": incumbents[-1]["commit_wall_seconds"] if incumbents else None,
        "trace_event_count": len(incumbents), "completion_status": "optimality_not_evaluated",
        "target_status": "not_evaluated", "time_to_target": None,
        "tour_feasibility_status": "verified_hamiltonian_tour" if raw_cost is not None else "no_incumbent_to_verify",
        "source_path": str(destination.resolve()), "trace_sha256": file_hash(destination),
        "event_log_sha256": measurement["event_log_sha256"], "best_tour_sha256": measurement["best_tour_sha256"],
        "measurement_path": entry["measurement_path"], "measurement_sha256": entry["measurement_sha256"],
        "binary_sha256": measurement["binary_sha256"],
        "requested_configuration": entry["requested_configuration"],
        "effective_configuration": measurement["effective_configuration"],
        "configuration_sha256": entry["configuration_sha256"], "route": entry["route"],
        "process_outcome_status": measurement["outcome_status"], "measurement_errors": []}


def assemble_collection(workspace, data_root, protocol_path, name, policy, split, cutoff, solver_seed):
    """Join five exact-cohort cells and write versioned per-seed labels/evidence."""
    _request(policy, split, cutoff, solver_seed)
    workspace, data_root = Path(workspace).resolve(), Path(data_root).resolve()
    run, spec, registry, table, protocol, ids, binding = _context(workspace, name, policy, split, cutoff, solver_seed, protocol_path)
    root = collection_root(workspace, name, policy, split, cutoff, solver_seed)
    completions = {}
    for solver in SOLVERS:
        path = root / "cells" / solver / "completion.json"
        if not path.exists():
            raise ConfigurationError(f"Five-solver collection is incomplete: {path}")
        completions[solver] = _load_completion(path, binding, ids, data_root, spec, protocol, table, solver)
    final = root / "completion.json"
    if final.exists():
        saved = read_json(final)
        digest = saved.pop("sha256")
        if json_hash(saved) != digest or saved["binding"] != binding:
            raise ConfigurationError("Configured dataset completion changed")
        saved["sha256"] = digest
        for relative, expected in saved["artifact_sha256"].items():
            if file_hash(confined(root, relative)) != expected:
                raise ConfigurationError(f"Configured dataset artifact changed: {relative}")
        return saved
    labels, artifact_hashes = [], {}
    for i in ids:
        meta = _metadata(i, spec, protocol, data_root)
        instance = read_instance(confined(data_root, meta["relative_path"]))
        observations, source_assignments = [], {}
        for solver in SOLVERS:
            cell_dir = root / "cells" / solver
            entry = read_json(confined(cell_dir, completions[solver]["records"][i]["relative_path"]))
            config, _ = choose_configuration(table, solver, cutoff, policy, entry["assignment"])
            measurement = _validate_measurement(entry, meta, solver, cutoff, solver_seed, config)
            trace = root / "tsp_executions" / solver / meta["group"] / f"{i}.tsp.out"
            observation = _observation(i, solver, entry, measurement, instance, trace, cutoff)
            observations.append(observation)
            artifact_hashes[str(trace.relative_to(root))] = file_hash(trace)
            source_assignments[solver] = entry["assignment"]
        # Shared stable label construction remains unchanged; only its raw observation
        # provenance now includes verified permutations and actual configurations.
        label = make_label_record(observations, instance_id=i, rank_method="average", penalty_factor=1.5)
        label.update(schema_version="solver_labels_configured_v3", label_pipeline_schema="solver_labels_v2",
            policy_id=policy, solver_seed=solver_seed, split=split,
            configuration_table_sha256=table["sha256"], protocol_sha256=protocol["_protocol_sha256"],
            instance_sha256=meta["sha256"], instance_relative_path=meta["relative_path"],
            group=meta["group"], node_count=meta["node_count"],
            reference_cost=meta["reference_cost"], reference_kind="best_observed_trace",
            reference_verification_status="empirical_proxy", cluster_assignment=source_assignments["CLK"],
            solver_cluster_assignments=source_assignments,
            collection_binding_sha256=json_hash(binding), averaging_policy="none: one actual solver-seed realization per row")
        labels.append(label)
        record_path = root / "records" / f"{json_hash(i)}.json"
        write_json(record_path, label)
        artifact_hashes[str(record_path.relative_to(root))] = file_hash(record_path)
    label_path = root / "labels.jsonl"
    label_path.write_text("".join(json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for r in labels), encoding="utf-8")
    artifact_hashes["labels.jsonl"] = file_hash(label_path)
    manifest = {"schema_version": "srs_configured_dataset_manifest_v3", "binding": binding,
        "instance_ids": ids, "instance_count": len(ids), "solver_order": list(SOLVERS),
        "cell_completion_sha256": {s: c["sha256"] for s, c in completions.items()},
        "source_protocol_version": "gnnas_eval_protocol_v1", "configured_data_version": 3,
        "label_module_sha256": file_hash(PROJECT_ROOT / "solver_labels.py"),
        "dataset_role": "new configured, verified-tour raw measurements and separate training targets",
        "multi_seed_policy": "Keep each seed separate; aggregate metrics at instance level, never average integer tour costs into a fictitious tour",
        "primary_deadline": "Process-launch wall deadline; canonical input/configuration staging measured separately in each raw result",
        "tour_acceptance": "Independently valid Hamiltonian permutation/cost and complete flushed incumbent commit by cutoff",
        "empty_trace_policy": "Qualified no-incumbent outcome remains null; exported empty compatibility trace is not parsed as legacy missing measurement",
        "legacy_training_compatible": False,
        "training_interface_note": "The legacy main.py expects a single trace per solver. Integrate this configured policy/seed-aware dataset through an explicit new model-training/evaluation protocol before training; do not overwrite frozen v1 data.",
        "public_evaluation_enabled": False, "public_outcomes_used": False,
        "training_ineligible_instances": [r["instance_id"] for r in labels if not r["training_eligible"]]}
    write_json(root / "dataset_manifest.json", manifest)
    artifact_hashes["dataset_manifest.json"] = file_hash(root / "dataset_manifest.json")
    completed = {"schema_version": "srs_configured_dataset_completion_v3", "binding": binding,
        "instance_count": len(labels), "labels_path": str(label_path),
        "manifest_path": str(root / "dataset_manifest.json"), "artifact_sha256": artifact_hashes}
    completed["sha256"] = json_hash(completed)
    write_json(final, completed, exclusive=True)
    return completed
