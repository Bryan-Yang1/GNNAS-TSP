"""Verify the downloaded reference-tour campaign against the frozen public geometries."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from collect_public_reference_candidates import REFERENCE_SEEDS, pending_ids, require
from configuration_tuning.common import confined, file_hash, json_hash, read_instance, read_json, verify_tour, write_json
from configuration_tuning.spaces import base_configuration
from evaluation_protocol import load_frozen_protocol


ROOT = Path(__file__).resolve().parent
PUBLIC_ROOT = ROOT / "revision/public_eval_10s"


def audit_attempt(attempt, instance, campaign):
    instance_id, seed = instance["instance_id"], attempt["solver_seed"]
    label = f"{instance_id}, solver seed {seed}"
    require(attempt["instance_id"] == instance_id and attempt["instance_sha256"] == instance["sha256"]
            and attempt["requested_configuration"] == campaign["requested_configuration"],
            f"Attempt identity differs: {label}")
    cost, tour = attempt["verified_cost"], attempt["tour"]
    if cost is None:
        require(tour is None and attempt["status"] in
                ("no_incumbent_by_deadline", "no_incumbent_at_natural_completion"),
                f"Inconsistent empty attempt: {label}")
        return None
    require(type(cost) is int and cost > 0 and isinstance(tour, dict) and attempt["status"] == "valid_incumbent",
            f"Inconsistent feasible attempt: {label}")
    # The server writes best_tour.json using the project's stable JSON encoding.
    # Re-encode the embedded tour to check that it matches the recorded artifact hash.
    serialized = json.dumps(tour, indent=2, sort_keys=True, allow_nan=False) + "\n"
    require(sha256(serialized.encode("utf-8")).hexdigest() == attempt["tour_sha256"],
            f"Embedded tour hash differs: {label}")
    permutation = tour["canonical_permutation"]
    recomputed = verify_tour(instance, permutation, cost)
    require(tour["verified_cost"] == recomputed
            and tour["original_node_ids"] == [instance["coords"][j][0] for j in permutation],
            f"Cost or original node order differs: {label}")
    seconds = tour["elapsed_wall_seconds"]
    require(type(seconds) in (int, float) and math.isfinite(seconds) and 0 <= seconds <= campaign["cutoff_seconds"],
            f"Invalid recorded discovery time: {label}")
    return recomputed


def audit_campaign(directory, references, data_root, protocol):
    plan_path = directory / "plan.json"
    candidate_path = directory / "reference_candidates.json"
    plan, snapshot = read_json(plan_path), read_json(candidate_path)
    snapshot_hash = snapshot.pop("sha256")
    require(snapshot["schema_version"] == "srs_public_reference_candidates_v1"
            and snapshot_hash == json_hash(snapshot) and snapshot["plan_sha256"] == json_hash(plan),
            "The downloaded campaign summary or frozen plan hash differs.")
    require(file_hash(references) == plan["working_reference_sha256"],
            "Use the same working reference CSV that supplied the campaign's pending IDs.")
    ids = pending_ids(references, protocol, None)
    require(bool(ids) and plan["instances"] == ids
            and [row["instance_id"] for row in snapshot["candidates"]] == ids,
            "The campaign must cover all the pending public IDs exactly once in frozen order.")
    campaign = plan["campaign"]
    require(campaign["protocol_sha256"] == protocol["_protocol_sha256"]
            and campaign["solver"] == "LKH" and campaign["solver_seeds"] == list(REFERENCE_SEEDS)
            and campaign["requested_configuration"] == base_configuration("LKH")
            and type(campaign["cutoff_seconds"]) is int and campaign["cutoff_seconds"] > 0,
            "The campaign's solver, seed bank, settings, or geometry protocol differ.")

    audited = []
    binaries = set()
    feasible_attempts = 0
    for candidate in snapshot["candidates"]:
        instance_id = candidate["instance_id"]
        meta = protocol["_manifest"][instance_id]
        relative = f"{meta['source_folder']}/{meta['group']}/{instance_id}.tsp"
        instance = read_instance(confined(data_root, relative))
        require(instance["instance_id"] == instance_id and instance["sha256"] == meta["instance_sha256"]
                and instance["dimension"] == int(meta["node_count"]), f"Frozen geometry differs: {instance_id}")
        attempts = candidate["attempts"]
        require([attempt["solver_seed"] for attempt in attempts] == list(REFERENCE_SEEDS),
                f"Expected the three frozen reference seeds: {instance_id}")
        costs = []
        for attempt in attempts:
            binaries.add(attempt["binary_sha256"])
            cost = audit_attempt(attempt, instance, campaign)
            if cost is not None:
                costs.append((cost, attempt["solver_seed"]))
        feasible_attempts += len(costs)
        require(bool(costs) and candidate["status"] == "verified_feasible_candidate"
                and (candidate["best_cost_found"], candidate["best_solver_seed"]) == min(costs),
                f"Recorded best candidate differs from the verified attempts: {instance_id}")
        best_cost, best_seed = min(costs)
        audited.append({"instance_id": instance_id, "instance_sha256": instance["sha256"],
                        "reference_tour_cost": best_cost, "best_solver_seed": best_seed,
                        "verified_attempt_count": len(costs), "distinct_verified_costs": len({c for c, _ in costs})})
    require(len(binaries) == 1, "The campaign used multiple LKH binary hashes.")
    return {"schema_version": "srs_public_reference_candidate_audit_v1", "scope": "verified feasible campaign tours",
            "campaign": campaign, "plan_sha256": snapshot["plan_sha256"], "candidates_sha256": snapshot_hash,
            "plan_file_sha256": file_hash(plan_path), "candidates_file_sha256": file_hash(candidate_path),
            "working_reference_sha256": plan["working_reference_sha256"], "binary_sha256": binaries.pop(),
            "verified_instances": len(audited), "verified_attempts": feasible_attempts,
            "campaign_attempts": len(ids) * len(REFERENCE_SEEDS), "audited_candidates": audited}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, default=PUBLIC_ROOT / "public_reference_campaign")
    parser.add_argument("--references", type=Path, default=PUBLIC_ROOT / "public_reference_costs.csv")
    parser.add_argument("--data-root", type=Path, default=ROOT / "cleaned_data")
    args = parser.parse_args()
    protocol = load_frozen_protocol()
    audit = audit_campaign(args.campaign_dir, args.references, args.data_root, protocol)
    output = args.campaign_dir / "reference_audit.json"
    if output.exists():
        require(read_json(output) == audit, f"The existing audit reflects different inputs: {output}")
    else:
        write_json(output, audit, exclusive=True)
    print(f"Verified {audit['verified_instances']} campaign reference tours across "
          f"{audit['verified_attempts']}/{audit['campaign_attempts']} feasible attempts.")
    print(f"Audit saved to {output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"Reference audit failed: {exc}")
