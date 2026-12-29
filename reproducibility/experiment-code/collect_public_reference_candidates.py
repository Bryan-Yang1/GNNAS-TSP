"""Measure independent longer-budget LKH tours for pending public references."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
from itertools import product
import multiprocessing
import os
from pathlib import Path
import sys

from configuration_tuning.common import confined, file_hash, json_hash, read_instance, read_json, verify_tour, write_json
from configuration_tuning.qualification import assert_effective_parameters
from configuration_tuning.runner import MeasurementCache, assert_healthy
from configuration_tuning.spaces import base_configuration
from configuration_tuning.tuning import load_run
from evaluation_protocol import load_frozen_protocol


ROOT = Path(__file__).resolve().parent
REFERENCE_SEEDS = (4100003, 4100029, 4100039)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pending_ids(path, protocol, requested):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    ids = protocol["_splits"]["test"]
    require(len(rows) == len(ids) and {r["instance_id"] for r in rows} == set(ids),
            "Reference CSV must cover each frozen public ID exactly once.")
    pending = {row["instance_id"] for row in rows
               if row["verification_status"] != "verified" or not row["reference_cost"].strip()}
    if requested:
        require(len(requested) == len(set(requested)) and set(requested) <= pending,
                "Specify distinct public IDs with pending references.")
        pending = set(requested)
    return [instance_id for instance_id in ids if instance_id in pending]


def frozen_geometries(ids, protocol, data_root):
    geometries = {}
    for i in ids:
        meta = protocol["_manifest"][i]
        relative = f"{meta['source_folder']}/{meta['group']}/{i}.tsp"
        instance = read_instance(confined(data_root, relative))
        require(instance["sha256"] == meta["instance_sha256"] and instance["dimension"] == int(meta["node_count"]),
                f"Public geometry differs from frozen manifest: {i}")
        geometries[i] = dict(relative_path=relative, sha256=instance["sha256"], node_count=instance["dimension"],
                             reference_cost=None)
    return geometries


def verify_candidate(result, meta, data_root):
    assert_healthy(result)
    directory = Path(result["run_directory"])
    result_path = directory / "result.json"
    record = {
        "instance_id": result["instance_id"], "solver_seed": result["solver_seed"],
        "instance_sha256": meta["sha256"], "status": result["outcome_status"],
        "binary_sha256": result["binary_sha256"], "requested_configuration": result["requested_configuration"],
        "process_wall_seconds": result["process_wall_seconds"], "result_path": str(result_path),
        "result_sha256": file_hash(result_path), "event_log_sha256": result["event_log_sha256"],
        "verified_cost": None, "tour": None,
    }
    if result["raw_cost"] is None:
        require(result["outcome_status"] in ("no_incumbent_by_deadline", "no_incumbent_at_natural_completion"),
                f"Inconsistent empty result: {result_path}")
        return record

    require(result["outcome_status"] == "valid_incumbent", f"Invalid incumbent status: {result_path}")
    tour_path = directory / "best_tour.json"
    require(file_hash(tour_path) == result["best_tour_sha256"], f"Saved tour changed: {tour_path}")
    tour = read_json(tour_path)
    instance = read_instance(confined(data_root, meta["relative_path"]))
    require(instance["sha256"] == meta["sha256"], f"Geometry changed: {meta['relative_path']}")
    cost = verify_tour(instance, tour["canonical_permutation"], result["raw_cost"])
    require(cost > 0 and cost == tour["verified_cost"], f"Saved tour cost differs: {tour_path}")
    record.update(verified_cost=cost, tour=tour, tour_sha256=result["best_tour_sha256"])
    return record


def collect_lane(tasks, geometries, workspace, registry, data_root, cpu, campaign, stop):
    os.sched_setaffinity(0, {cpu})
    campaign_hash = json_hash(campaign)
    cache = MeasurementCache(workspace, registry, data_root, cpu=cpu,
                             scope=f"public_reference_candidates:{campaign_hash}")
    records = []
    config = campaign["requested_configuration"]
    for count, (instance_id, seed) in enumerate(tasks, 1):
        if stop.is_set():
            break
        meta = geometries[instance_id]
        measurement = cache.measure("LKH", meta, config, seed, campaign["cutoff_seconds"],
                                    {"purpose": "independent_public_reference_candidates",
                                     "campaign_sha256": campaign_hash})
        if measurement["raw_cost"] is not None or measurement.get("observed_configurations"):
            assert_effective_parameters("LKH", config, meta["node_count"], measurement["observed_configurations"])
        records.append(verify_candidate(measurement, meta, data_root))
        if count == 1 or count % 10 == 0 or count == len(tasks):
            print(f"CPU {cpu}: checked {count}/{len(tasks)} reference runs.", flush=True)
    return records


def summarize(plan, ids, records):
    attempts = {(row["instance_id"], row["solver_seed"]): row for row in records}
    require(len(attempts) == len(records) and set(attempts) == set(product(ids, REFERENCE_SEEDS)),
            "Incomplete or duplicate reference-tour attempts.")
    summaries = []
    for i in ids:
        trials = [attempts[i, seed] for seed in REFERENCE_SEEDS]
        viable = [row for row in trials if row["verified_cost"] is not None]
        best = min(viable, key=lambda row: (row["verified_cost"], row["solver_seed"])) if viable else None
        summaries.append({"instance_id": i, "attempts": trials,
                          "status": "verified_feasible_candidate" if best else "no_verified_tour",
                          "best_cost_found": best["verified_cost"] if best else None,
                          "best_solver_seed": best["solver_seed"] if best else None})
    result = {"schema_version": "srs_public_reference_candidates_v1", "plan_sha256": json_hash(plan),
              "evidence_scope": "Feasible tours and exact costs from this campaign",
              "candidates": summaries}
    result["sha256"] = json_hash(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True, help="Working reference CSV.")
    parser.add_argument("--instances", nargs="+", help="Optional subset of pending IDs for a pilot.")
    parser.add_argument("--inputs", type=Path, default=ROOT / "public_eval_10s_inputs")
    parser.add_argument("--workspace", type=Path, default=ROOT / "step4_workspace_concorde_fixed_v3")
    parser.add_argument("--run", default="main")
    parser.add_argument("--seconds", type=int, default=300, help="Maximum seconds per LKH invocation.")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "public_reference_campaign")
    parser.add_argument("--execute", action="store_true", help="Run the campaign. The default is a preview.")
    args = parser.parse_args()
    require(args.seconds > 0 and args.jobs > 0, "Use positive values for --seconds and --jobs.")

    protocol = load_frozen_protocol()
    ids = pending_ids(args.references, protocol, args.instances)
    if not ids:
        print("All references in the CSV already have a verified cost.", flush=True)
        return
    tasks = list(product(ids, REFERENCE_SEEDS))
    print(f"Reference campaign: {len(ids)} instances, {len(tasks)} LKH runs on {args.jobs} CPU slots, "
          f"at most {len(tasks) * args.seconds / 3600:.2f} aggregate CPU-hours.", flush=True)
    workspace = args.workspace.resolve()
    run, spec, registry = load_run(workspace, args.run)
    used_seeds = (set(spec["seed_namespaces"]["label_collection"]) | set(run["confirmation_solver_seeds"])
                  | {seed for bank in run["search_solver_seed_banks"].values() for seed in bank})
    require(not (set(REFERENCE_SEEDS) & used_seeds) and spec["protocol_sha256"] == protocol["_protocol_sha256"],
            "Reference solver seeds or frozen geometry protocol conflict with the tuning run.")
    require(hasattr(os, "sched_getaffinity"), "Execute the reference campaign on the Linux solver server.")
    allowed = os.sched_getaffinity(0)
    cpus = [cpu for cpu in run["cpu_ids"] if cpu in allowed][:args.jobs]
    require(len(cpus) == args.jobs, f"Only {len(cpus)} frozen CPU slots are available. Reduce --jobs.")
    data_root = (args.inputs / "public_data").resolve()
    geometries = frozen_geometries(ids, protocol, data_root)
    if not args.execute:
        print("Preview complete. Use --execute to generate reference-tour candidates.", flush=True)
        return

    campaign = {"protocol_sha256": protocol["_protocol_sha256"], "registry_sha256": registry["identity_sha256"],
                "solver": "LKH", "requested_configuration": base_configuration("LKH"),
                "solver_seeds": list(REFERENCE_SEEDS), "cutoff_seconds": args.seconds, "cpu_ids": cpus}
    plan = {"campaign": campaign, "instances": ids, "working_reference_sha256": file_hash(args.references)}
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".reference_campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = output / "plan.json"
        if plan_path.exists():
            require(read_json(plan_path) == plan, "This output directory already has a different reference plan.")
        else:
            write_json(plan_path, plan)
        result_path = output / "reference_candidates.json"
        if result_path.exists():
            existing = read_json(result_path)
            digest = existing.pop("sha256")
            require(json_hash(existing) == digest and existing["plan_sha256"] == json_hash(plan),
                    "Existing reference candidates differ from their frozen plan or hash.")
            print(f"Reference candidates already complete: {result_path}", flush=True)
            return

        ctx = multiprocessing.get_context("spawn")
        with ctx.Manager() as manager, ProcessPoolExecutor(max_workers=len(cpus), mp_context=ctx) as pool:
            stop = manager.Event()
            futures = [pool.submit(collect_lane, tasks[i::len(cpus)], geometries, workspace, registry, data_root,
                                   cpu, campaign, stop) for i, cpu in enumerate(cpus)]
            attempts = []
            try:
                for job in as_completed(futures):
                    attempts.extend(job.result())
            except BaseException:
                stop.set()
                raise
        candidates = summarize(plan, ids, attempts)
        write_json(result_path, candidates)
        verified = sum(row["status"] == "verified_feasible_candidate" for row in candidates["candidates"])
        print(f"Verified feasible candidates for {verified}/{len(ids)} instances: {result_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        sys.exit(f"Reference campaign failed: {exc}")
