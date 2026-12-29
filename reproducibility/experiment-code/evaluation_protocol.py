"""Portable, dependency-free checks and raw-cost metrics for the frozen study.

An empirical development reference is deliberately not an optimum/BKS certificate.
Normalized training targets and imputed training penalties never enter these metrics.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

SOLVER_ORDER = ["CLK", "EAX", "LKH", "MAOS", "CONCORDE"]
DEFAULT_PROTOCOL_PATH = Path(__file__).resolve().parent / "revision/protocol/protocol.json"
REFERENCE_FIELDS = ["instance_id", "reference_cost", "reference_kind", "reference_source",
                    "verification_status", "verification_method", "edge_weight_type", "known_optimal"]


class ProtocolError(ValueError):
    """A frozen input or evaluation assumption was violated."""


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local(root, relative):
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ProtocolError(f"Path escapes frozen directory: {relative}")
    return path


def _read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _finite(value, name, positive=False):
    if isinstance(value, bool):
        raise ProtocolError(f"{name} must be numeric")
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise ProtocolError(f"Invalid {name}: {value!r}") from exc
    if not math.isfinite(number) or (positive and number <= 0):
        raise ProtocolError(f"Invalid {name}: {value!r}")
    return number


def _reference_rows(rows, expected, metric_by_id, final):
    references = {}
    for row in rows:
        instance_id = row.get("instance_id")
        if instance_id not in expected or instance_id in references:
            raise ProtocolError(f"Unexpected/duplicate reference ID: {instance_id}")
        if not set(REFERENCE_FIELDS).issubset(row):
            raise ProtocolError("Reference CSV is missing required columns")
        value = _finite(row["reference_cost"], f"reference cost for {instance_id}", positive=True)
        if value != int(value):
            raise ProtocolError("The frozen integer-distance study requires integer reference costs")
        if row["edge_weight_type"] != metric_by_id[instance_id]:
            raise ProtocolError(f"Reference distance metric mismatch: {instance_id}")
        optimal_text = str(row["known_optimal"]).lower()
        if optimal_text not in ("true", "false"):
            raise ProtocolError(f"known_optimal must be true/false: {instance_id}")
        known_optimal = optimal_text == "true"
        if final:
            if row["reference_kind"] not in ("verified_optimum", "verified_best_known"):
                raise ProtocolError("Final evaluation requires verified optimum/BKS references; empirical proxies are forbidden")
            if row["verification_status"] != "verified":
                raise ProtocolError(f"Reference verification is pending: {instance_id}")
            if known_optimal != (row["reference_kind"] == "verified_optimum"):
                raise ProtocolError(f"Inconsistent optimum claim: {instance_id}")
        elif (row["reference_kind"] != "best_observed_trace" or
              row["verification_status"] != "empirical_proxy" or known_optimal):
            raise ProtocolError("Development references must be explicitly empirical proxies")
        if not row["reference_source"].strip() or not row["verification_method"].strip():
            raise ProtocolError(f"Missing reference provenance: {instance_id}")
        references[instance_id] = dict(row, reference_cost=int(value), known_optimal=known_optimal)
    if set(references) != set(expected):
        raise ProtocolError(f"Reference coverage mismatch: expected {len(expected)}, found {len(references)}")
    return references


def load_frozen_protocol(path=DEFAULT_PROTOCOL_PATH):
    path = Path(path).resolve()
    root = path.parent
    try:
        lock = json.loads((root / "lock.json").read_text())
        for relative, expected_hash in lock["sha256"].items():
            candidate = _local(root, relative)
            if sha256_file(candidate) != expected_hash:
                raise ProtocolError(f"Frozen file changed: {relative}")
        if path.name not in lock["sha256"]:
            raise ProtocolError("Protocol is absent from its lock manifest")
        protocol = json.loads(path.read_text())
        if protocol["schema_version"] != "gnnas_eval_protocol_v1":
            raise ProtocolError("Unsupported protocol version")
        if protocol["solver_order"] != SOLVER_ORDER:
            raise ProtocolError("Frozen solver order changed")
        # Every declared input must be in the hash lock; no editable side inputs.
        for relative in protocol["files"].values():
            if relative not in lock["sha256"]:
                raise ProtocolError(f"Unfrozen protocol input: {relative}")
            if protocol.get("frozen_file_sha256", {}).get(relative) != lock["sha256"][relative]:
                raise ProtocolError(f"Protocol identity does not bind frozen input: {relative}")
        splits = {}
        for role, key in (("train", "train_ids"), ("validation", "validation_ids"), ("test", "test_ids")):
            ids = json.loads(_local(root, protocol["files"][key]).read_text())
            if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
                raise ProtocolError(f"Invalid {role} IDs")
            if len(ids) != protocol["split_counts"][role]:
                raise ProtocolError(f"{role} split count changed")
            splits[role] = ids
        if sum(map(len, splits.values())) != len(set().union(*map(set, splits.values()))):
            raise ProtocolError("Split ID overlap")
        manifest = _read_csv(_local(root, protocol["files"]["split_manifest"]))
        if len(manifest) != sum(map(len, splits.values())):
            raise ProtocolError("Split manifest count mismatch")
        by_id = {row["instance_id"]: row for row in manifest}
        if len(by_id) != len(manifest):
            raise ProtocolError("Duplicate instance in split manifest")
        for role, ids in splits.items():
            for i in ids:
                if i not in by_id or by_id[i]["split"] != role or int(by_id[i]["node_count"]) > protocol["node_limit"]:
                    raise ProtocolError(f"Split manifest mismatch: {i}")
        protocol.update(_root=str(root), _protocol_path=str(path),
                        _protocol_sha256=sha256_file(path), _splits=splits,
                        _manifest=by_id)
        protocol["_development_references"] = _reference_rows(
            _read_csv(_local(root, protocol["files"]["development_references"])),
            set(splits["train"] + splits["validation"]),
            {i: r["edge_weight_type"] for i, r in by_id.items()}, False)
        return protocol
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"Cannot load frozen protocol: {exc}") from exc


def get_reference_map(protocol, role="development", path=None):
    if role == "development":
        if path is not None:
            raise ProtocolError("Development references are fixed by the protocol")
        return protocol["_development_references"]
    if role != "final":
        raise ProtocolError(f"Unknown reference role: {role}")
    if path is None:
        raise ProtocolError("Final evaluation requires --reference_table with verified references for all 151 test IDs")
    return _reference_rows(_read_csv(path), set(protocol["_splits"]["test"]),
                           {i: r["edge_weight_type"] for i, r in protocol["_manifest"].items()}, True)


def verify_split_data(protocol, data_root, split):
    if split not in protocol["_splits"]:
        raise ProtocolError(f"Unknown split: {split}")
    rows = _read_csv(_local(protocol["_root"], protocol["files"]["data_manifest"]))
    ids = set(protocol["_splits"][split])
    selected = [r for r in rows if r["instance_id"] in ids]
    expected_paths = set()
    for i in ids:
        meta = protocol["_manifest"][i]
        expected_paths.add(f"{meta['source_folder']}/{meta['group']}/{i}.tsp")
        expected_paths.update(f"tsp_executions/{s}/{meta['group']}/{i}.tsp.out" for s in SOLVER_ORDER)
    counts = {i: 0 for i in ids}
    seen = set()
    for row in selected:
        relative = row["relative_path"]
        if relative in seen or row["split"] != split:
            raise ProtocolError(f"Duplicate/misassigned payload: {relative}")
        seen.add(relative)
        counts[row["instance_id"]] += 1
        try:
            if sha256_file(_local(data_root, relative)) != row["sha256"]:
                raise ProtocolError(f"Cleaned payload changed: {relative}")
        except OSError as exc:
            raise ProtocolError(f"Missing/unreadable cleaned payload: {relative}") from exc
    if seen != expected_paths or any(n != 6 for n in counts.values()):
        raise ProtocolError("Each split instance must have one instance and five frozen traces")
    return {"split": split, "instances_verified": len(ids), "files_verified": len(selected)}


def _percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    return values[low] + (position - low) * (values[high] - values[low])


def evaluate_predictions(predictions, references, expected_ids=None):
    rows, gaps, regrets, seen = [], [], [], set()
    expected = set(expected_ids) if expected_ids is not None else None
    for prediction in predictions:
        i = prediction["instance_id"]
        if i in seen or (expected is not None and i not in expected) or i not in references:
            raise ProtocolError(f"Unexpected/duplicate prediction: {i}")
        seen.add(i)
        if prediction.get("solver_order", SOLVER_ORDER) != SOLVER_ORDER:
            raise ProtocolError(f"Prediction solver order mismatch: {i}")
        scores = prediction.get("pred_scores", prediction.get("pred_costs"))
        raw = prediction.get("raw_costs")
        if not isinstance(scores, (list, tuple)) or len(scores) != 5 or not isinstance(raw, (list, tuple)) or len(raw) != 5:
            raise ProtocolError(f"Expected five scores and five raw costs: {i}")
        scores = [_finite(s, "prediction score") for s in scores]
        costs = [None if c is None else _finite(c, "raw cost") for c in raw]
        if any(c is not None and (c <= 0 or c != int(c)) for c in costs):
            raise ProtocolError("Expected positive integer raw tour costs for this frozen study")
        selected = min(range(5), key=lambda j: scores[j])
        refrow = references[i]
        reference = _finite(refrow["reference_cost"], "reference cost", positive=True)
        available = [c for c in costs if c is not None]
        vbs = min(available) if available else None
        cost = costs[selected]
        gap = None if cost is None else 100 * (cost - reference) / reference
        regret = None if cost is None else 100 * (cost - vbs) / reference
        # All failed solvers tie after all observed incumbents; cost ties stay ties.
        order = sorted(range(5), key=lambda j: (costs[j] is None, costs[j] if costs[j] is not None else 0))
        ranks = [None] * 5
        for j in range(5):
            tied_positions = [k + 1 for k, solver in enumerate(order) if costs[solver] == costs[j]]
            ranks[j] = statistics.mean(tied_positions)
        if gap is not None:
            gaps.append(gap)
            regrets.append(regret)
        known_optimal = refrow.get("known_optimal", False) in (True, "true", "True")
        improved = any(c < reference for c in available)
        if known_optimal and improved:
            raise ProtocolError(f"Observed tour undercuts a verified optimum; review reference/trace: {i}")
        rows.append({"instance_id": i, "selected_solver": SOLVER_ORDER[selected],
                     "selected_index": selected, "selected_cost": cost, "reference_cost": reference,
                     "reference_kind": refrow.get("reference_kind"), "gap_pct": gap,
                     "vbs_cost": vbs, "vbs_regret_pct": regret,
                     "selected_rank": ranks[selected], "failure": cost is None,
                     "observed_reference_improvement": improved})
    if not rows or (expected is not None and seen != expected):
        raise ProtocolError("Empty/incomplete prediction coverage")
    failures = sum(row["failure"] for row in rows)
    conditional = statistics.mean(gaps) if gaps else None
    return {"n_instances": len(rows), "failure_count": failures, "failure_rate": failures / len(rows),
            "mean_gap_pct": conditional if not failures else None,
            "conditional_mean_gap_pct": conditional,
            "median_gap_pct": statistics.median(gaps) if gaps else None,
            "p90_gap_pct": _percentile(gaps, .9),
            "mean_vbs_regret_pct": statistics.mean(regrets) if regrets else None,
            "gap_summary_population": "successful_selected_incumbents_only" if failures else "all_instances",
            "reference_improvement_count": sum(r["observed_reference_improvement"] for r in rows),
            "per_instance": rows}


def checkpoint_key(metrics):
    gap = metrics["conditional_mean_gap_pct"]
    return (metrics["failure_count"], math.inf if gap is None else gap)


def verify_selection_checkpoint(protocol, selection_lock, checkpoint_path):
    """Admit only an all-seed validation-selected checkpoint, before public data reads."""
    lock_path = Path(selection_lock).expanduser().resolve()
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    try:
        lock = json.loads(lock_path.read_text())
        if lock.get("schema_version") != "gnnas_validation_selection_v1" or lock.get("protocol_sha256") != protocol["_protocol_sha256"]:
            raise ProtocolError("Selection lock belongs to a different protocol")
        if set(lock["selected"]) != {str(t) for t in protocol["primary_budgets_seconds"]}:
            raise ProtocolError("Selection lock must cover both primary budgets")
        matches = []
        checkpoint_hash = sha256_file(checkpoint_path)
        for budget, choice in lock["selected"].items():
            if sorted(r["train_seed"] for r in choice["checkpoints"]) != sorted(protocol["training_seeds"]):
                raise ProtocolError("Selection must retain all three training seeds")
            matches.extend((budget, choice, row) for row in choice["checkpoints"] if row["checkpoint_sha256"] == checkpoint_hash)
        if len(matches) != 1:
            raise ProtocolError("Checkpoint is not a unique validation-selected seed in this lock")
        budget, choice, row = matches[0]
        sidecar = checkpoint_path.with_suffix(".json")
        if sha256_file(sidecar) != row["checkpoint_metadata_sha256"]:
            raise ProtocolError("Selected checkpoint metadata changed")
        metadata = json.loads(sidecar.read_text())
        config = metadata["config"]
        if (metadata["protocol_sha256"] != protocol["_protocol_sha256"] or
                metadata["time_limit"] != float(budget) or metadata["train_seed"] != row["train_seed"] or
                config["arguments"]["candidate_id"] != choice["candidate_id"]):
            raise ProtocolError("Checkpoint metadata differs from frozen validation choice")
        for name, expected_hash in config["runtime_module_sha256"].items():
            if name not in {"solver_labels.py", "evaluation_protocol.py"} or sha256_file(Path(__file__).parent / name) != expected_hash:
                raise ProtocolError(f"Training/evaluation runtime changed: {name}")
        if set(config["runtime_module_sha256"]) != {"solver_labels.py", "evaluation_protocol.py"}:
            raise ProtocolError("Checkpoint lacks runtime module provenance")
        if sha256_file(Path(__file__).parent / "main.py") != config["script_sha256"]:
            raise ProtocolError("Training/model code changed after selection")
        return {"candidate_id": choice["candidate_id"], "train_seed": row["train_seed"],
                "time_limit": float(budget), "checkpoint_sha256": checkpoint_hash,
                "selection_lock_sha256": sha256_file(lock_path)}
    except (OSError, KeyError, ValueError, TypeError) as exc:
        if isinstance(exc, ProtocolError):
            raise
        raise ProtocolError(f"Invalid validation selection lock/checkpoint: {exc}") from exc
