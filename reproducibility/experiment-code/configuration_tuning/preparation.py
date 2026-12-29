"""Create immutable, training-only configuration inputs without reading tours.

The original evaluation protocol remains intact. This stage fits geometry on
1,400 outer-training inputs and derives a separate 1,120/280 configuration split.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import tempfile

from .features import FEATURE_NAMES, assign_cluster, feature_details, feature_specification, fit_clusters
from .spaces import SOLVER_ORDER, space_specification

INNER_SPLIT_SEED = 20261106


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _csv(path, rows, fields):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def largest_remainder_quotas(counts, target):
    """Outcome-independent exact quotas, with lexicographic remainder ties."""
    total = sum(counts.values())
    if target < 0 or target > total or total <= 0:
        raise ValueError("Invalid stratified split allocation")
    quotas = {key: target * n // total for key, n in counts.items()}
    remaining = target - sum(quotas.values())
    order = sorted(counts, key=lambda key: (-(target * counts[key] % total), key))
    for key in order[:remaining]:
        quotas[key] += 1
    return quotas


def inner_split(instances, confirmation_count=280, seed=INNER_SPLIT_SEED, minimum_cluster_confirmation=20):
    """Stratify family x size x cluster, enforcing a declared minimum per cluster."""
    strata = collections.defaultdict(list)
    for instance_id, row in sorted(instances.items()):
        strata[(int(row["cluster_id"]), row["group"], row["size_bin"])].append(instance_id)
    counts = {key: len(ids) for key, ids in strata.items()}
    quotas = largest_remainder_quotas(counts, confirmation_count)
    clusters = sorted({key[0] for key in strata})
    if confirmation_count < len(clusters) * minimum_cluster_confirmation:
        raise ValueError("Confirmation allowance cannot meet per-cluster minimum")
    # Largest remainder is the initial allocation. If a >=100-point cluster
    # happens to receive fewer than20, transfer one slot at a time from a
    # surplus cluster, minimizing change from ideal stratum quotas.
    while True:
        totals = {c: sum(quotas[s] for s in quotas if s[0] == c) for c in clusters}
        deficient = [c for c in clusters if totals[c] < minimum_cluster_confirmation]
        if not deficient:
            break
        receiver = deficient[0]
        eligible_receive = [s for s in quotas if s[0] == receiver and quotas[s] < counts[s]]
        eligible_donate = [s for s in quotas if totals[s[0]] > minimum_cluster_confirmation and quotas[s] > 0]
        if not eligible_receive or not eligible_donate:
            raise ValueError("Unable to enforce confirmation minimum")
        target = confirmation_count / len(instances)
        receive = min(eligible_receive, key=lambda s: (quotas[s] - target * counts[s], s))
        donate = min(eligible_donate, key=lambda s: (target * counts[s] - quotas[s], s))
        quotas[receive] += 1
        quotas[donate] -= 1
    rng = random.Random(seed)
    confirmation, search, allocation = [], [], []
    for key in sorted(strata):
        shuffled = sorted(strata[key])
        rng.shuffle(shuffled)
        n_confirm = quotas[key]
        confirmation.extend(shuffled[:n_confirm])
        search.extend(shuffled[n_confirm:])
        allocation.append({"cluster_id": key[0], "group": key[1], "size_bin": key[2],
                           "total": len(shuffled), "search": len(shuffled) - n_confirm,
                           "confirmation": n_confirm})
    return sorted(search), sorted(confirmation), allocation


def prepare_configuration(project_root, data_root, protocol_path, output_dir):
    from evaluation_protocol import load_frozen_protocol
    from .common import read_instance

    project_root = Path(project_root).resolve()
    data_root = Path(data_root).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError(f"Refusing to overwrite prepared configuration: {output_dir}")
    protocol = load_frozen_protocol(protocol_path)
    train_ids = protocol["_splits"]["train"]
    if len(train_ids) != 1400 or protocol["node_limit"] != 1000:
        raise ValueError("This specification requires the frozen 1,400-train, <=1,000-node experiment")
    instances, rows, feature_rows, input_manifest = {}, [], {}, []
    seen_geometry = {}
    for instance_id in sorted(train_ids):
        metadata = protocol["_manifest"][instance_id]
        relative = f"{metadata['source_folder']}/{metadata['group']}/{instance_id}.tsp"
        path = (data_root / relative).resolve()
        if not path.is_relative_to(data_root):
            raise ValueError(f"Instance path escapes data root: {instance_id}")
        actual_hash = _sha256(path)
        if actual_hash != metadata["instance_sha256"]:
            raise ValueError(f"Frozen training instance changed: {instance_id}")
        instance = read_instance(path)
        detail = feature_details(instance)
        if detail["node_count"] != int(metadata["node_count"]) or instance["edge_weight_type"] != metadata["edge_weight_type"]:
            raise ValueError(f"Instance metadata mismatch: {instance_id}")
        geometry = metadata["geometry_sha256"]
        if geometry in seen_geometry:
            raise ValueError(f"Exact geometry duplicates need grouping before inner split: {seen_geometry[geometry]}, {instance_id}")
        seen_geometry[geometry] = instance_id
        reference = protocol["_development_references"][instance_id]
        reference_cost = int(reference["reference_cost"])
        if detail["tour_upper_bound"] < reference_cost:
            raise ValueError(f"Empirical reference exceeds valid-tour upper bound: {instance_id}")
        record = {
            "relative_path": relative, "sha256": actual_hash,
            "group": metadata["group"], "size_bin": metadata["size_bin"],
            "node_count": detail["node_count"], "edge_weight_type": metadata["edge_weight_type"],
            "geometry_sha256": geometry, "reference_cost": reference_cost,
            "reference_kind": "best_observed_trace", "features": detail["features"],
            "max_edge": detail["max_edge"], "tour_upper_bound": detail["tour_upper_bound"],
        }
        instances[instance_id] = record
        feature_rows[instance_id] = detail["features"]
        input_manifest.append({"instance_id": instance_id, "relative_path": relative, "sha256": actual_hash})
    model = fit_clusters(feature_rows)
    for instance_id, row in sorted(instances.items()):
        assigned = assign_cluster(row["features"], model)
        if assigned["cluster_id"] is None or assigned["fallback_reason"] == "out_of_distribution":
            raise ValueError("Training row unexpectedly failed frozen assignment")
        row.update(cluster_id=assigned["cluster_id"], distance=assigned["distance"])
    search_ids, confirmation_ids, allocation = inner_split(instances)
    if len(search_ids) != 1120 or len(confirmation_ids) != 280:
        raise ValueError("Inner configuration split count mismatch")
    search_set = set(search_ids)
    for instance_id, row in instances.items():
        row["role"] = "search" if instance_id in search_set else "confirmation"
        rows.append({"instance_id": instance_id, "cluster_id": row["cluster_id"],
                     "role": row["role"], "group": row["group"], "node_count": row["node_count"],
                     "size_bin": row["size_bin"], "distance": row["distance"]})
    upper_bound = max(row["tour_upper_bound"] / row["reference_cost"] for row in instances.values())
    # Round the floating ratio upward once so a valid boundary success cannot
    # exceed1 from downward division rounding. Keep the integer bound per row.
    upper_bound = math.nextafter(upper_bound, math.inf)
    maximum_keys = 3 * len(search_ids)
    spec = {
        "schema_version": "srs_configuration_spec_v1", "protocol_sha256": protocol["_protocol_sha256"],
        "outer_ids": protocol["_splits"], "node_limit": 1000, "instances": instances,
        "inner_search_ids": search_ids, "inner_confirmation_ids": confirmation_ids,
        "inner_split_seed": INNER_SPLIT_SEED, "clustering_model_file": "clustering/model.json",
        "feature_specification_file": "clustering/feature_specification.json",
        "space_specification_file": "spaces.json", "solver_order": SOLVER_ORDER,
        "budgets_seconds": [10, 60], "optimizer_seeds": [0, 1, 2],
        "training_feature_count": 1400, "search_count": 1120, "confirmation_count": 280,
        "cluster_count": model["k"], "clustered_policy_enabled": not model["global_only"],
        "objective": {"U": upper_bound, "M": maximum_keys, "failure_penalty": maximum_keys + 1,
                      "success": "verified_tour_cost / (fixed_reference_cost * U)",
                      "failure": "M+1", "reference_kind": "empirical best-observed full-trace proxy, not BKS",
                      "equivalence_limit": "failure domination holds for sums/means on identical instance-seed keys; SMAC racing may use unequal subsets"},
        "seed_namespaces": {"clustering": 20261105, "inner_split": INNER_SPLIT_SEED,
                            "optimizer": [0, 1, 2], "confirmation": [1000003, 1000033, 1000037],
                            "label_collection": [2000003, 2000029, 2000039]},
        "source_protocol_files": {"protocol.json": protocol["_protocol_sha256"],
                                  "lock.json": _sha256(Path(protocol["_root"]) / "lock.json")},
        "data_root_hint": str(data_root),
        "training_input_policy": "Only selected outer-training instance payloads are read/hashed; no solver trace or validation/public instance payload is opened",
        "reference_policy": "Reuse fixed v1 empirical training references; never update denominators during tuning",
        "resource_policy": "Freeze pilot-qualified budgets/workers/builds before launch; shared B/2 plus global B/2 versus proportional cluster B/2; charge all starts, defaults and optimizer overhead",
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.preparing-", dir=output_dir.parent))
    try:
        _json(temporary / "tuning_spec.json", spec)
        _json(temporary / "clustering/model.json", model)
        _json(temporary / "clustering/feature_specification.json", feature_specification())
        _json(temporary / "spaces.json", space_specification())
        _json(temporary / "inner_search_ids.json", search_ids)
        _json(temporary / "inner_confirmation_ids.json", confirmation_ids)
        _csv(temporary / "training_instance_manifest.csv", input_manifest, ["instance_id", "relative_path", "sha256"])
        _csv(temporary / "clustering/assignments.csv", sorted(rows, key=lambda r: r["instance_id"]),
             ["instance_id", "cluster_id", "role", "group", "node_count", "size_bin", "distance"])
        _csv(temporary / "clustering/features.csv", [dict(instance_id=i, **dict(zip(FEATURE_NAMES, feature_rows[i]))) for i in sorted(feature_rows)],
             ["instance_id"] + FEATURE_NAMES)
        _csv(temporary / "inner_stratum_allocation.csv", allocation,
             ["cluster_id", "group", "size_bin", "total", "search", "confirmation"])
        frozen = {str(p.relative_to(temporary)): _sha256(p) for p in sorted(temporary.rglob("*")) if p.is_file()}
        _json(temporary / "lock.json", {"schema_version": "srs_configuration_lock_v1", "sha256": frozen})
        if output_dir.exists():
            raise ValueError(f"Prepared output appeared concurrently: {output_dir}")
        temporary.rename(output_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return load_prepared(output_dir)


def load_prepared(path):
    root = Path(path).resolve()
    if root.is_file():
        root = root.parent
    lock = json.loads((root / "lock.json").read_text(encoding="utf-8"))
    if lock.get("schema_version") != "srs_configuration_lock_v1":
        raise ValueError("Unsupported prepared configuration lock")
    for relative, expected in lock["sha256"].items():
        frozen_path = (root / relative).resolve()
        if not frozen_path.is_relative_to(root) or _sha256(frozen_path) != expected:
            raise ValueError(f"Prepared configuration input changed: {relative}")
    required = {"tuning_spec.json", "clustering/model.json", "spaces.json", "inner_search_ids.json", "inner_confirmation_ids.json", "training_instance_manifest.csv"}
    if not required.issubset(lock["sha256"]):
        raise ValueError("Prepared configuration lock omits required inputs")
    spec = json.loads((root / "tuning_spec.json").read_text(encoding="utf-8"))
    if spec.get("schema_version") != "srs_configuration_spec_v1":
        raise ValueError("Unsupported prepared tuning specification")
    search = set(spec["inner_search_ids"])
    confirmation = set(spec["inner_confirmation_ids"])
    if search & confirmation or search | confirmation != set(spec["instances"]) or len(search) != 1120 or len(confirmation) != 280:
        raise ValueError("Prepared inner split is inconsistent")
    if search | confirmation != set(spec["outer_ids"]["train"]):
        raise ValueError("Prepared rows differ from frozen outer training IDs")
    for instance_id, row in spec["instances"].items():
        if row["role"] != ("search" if instance_id in search else "confirmation"):
            raise ValueError(f"Prepared role mismatch: {instance_id}")
    spec.update(_root=str(root), _spec_sha256=lock["sha256"]["tuning_spec.json"],
                _lock_sha256=_sha256(root / "lock.json"))
    return spec
