"""Replay matched public solver traces after charging measured selector overhead."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import platform
from statistics import mean, median
import sys

from configuration_tuning.common import file_hash, json_hash, read_instance, read_json, write_json
from configuration_tuning.runner import assert_healthy, read_events
from evaluation_protocol import SOLVER_ORDER, _percentile, load_frozen_protocol
from public_reference_tours import load_public_references, reference_summary
from score_policy_c_public import (METHODS, PUBLIC_CUTOFFS, REPAIRED_OUTCOME_SCHEMA, SOLVER_SEEDS,
                                   _load_outcomes, load_predictions, load_selection, paired_comparisons,
                                   read_snapshot, require)


REFERENCE_RULE = "reference-tour-v2"
TIMING_METHODS = {"gnn": "gnn", "rf": "rf", "sbs": "policy_c_routing", "vbs": "policy_c_routing"}
OVERHEAD_EXHAUSTED = "overhead_exhausted_budget"
NO_INCUMBENT = "no_recorded_incumbent_by_remaining_cutoff"


@dataclass(frozen=True)
class Trace:
    staging_seconds: float
    incumbents: tuple[tuple[float, int], ...]


def valid_duration(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def load_timing(path, plan, selection, ids):
    report, digest = read_snapshot(path)
    identity = report.pop("sha256")
    require(json_hash(report) == identity and report["schema_version"] == "srs_policy_c_selector_timing_v1"
            and report["scope"] == "full", "Replay requires an intact full-cohort timing report.")
    require(report["collection_plan_sha256"] == json_hash(plan)
            and report["selection_sha256"] == selection["sha256"] and all(
        report[key] == plan[key] for key in ("predictions_sha256", "cutoff_seconds", "public_ids_sha256",
                                             "configuration_table_sha256")),
        "Timing report does not match the frozen public selection and collection.")

    registry = read_json(Path(plan["workspace"]) / "build" / "registry.json")
    registry_hash = registry.pop("identity_sha256")
    require(json_hash(registry) == registry_hash == plan["concorde_repair"]["registry_sha256"],
            "The solver build registry differs from the collection plan.")
    hardware = report["hardware"]
    require(hardware["clock"] == "CLOCK_MONOTONIC"
            and hardware["hostname"] == registry["system"]["hostname"] == platform.node()
            and type(hardware["cpu_id"]) is int and hardware["cpu_id"] in plan["cpu_ids"],
            "Replay needs timings recorded on a collection CPU on the original solver host.")
    times = {}
    timing_methods = set(TIMING_METHODS.values())
    expected_ids = set(ids)
    for row in report["rows"]:
        instance_id = row["instance_id"]
        require(instance_id in expected_ids and instance_id not in times,
                f"Unexpected or repeated timing instance: {instance_id}.")
        times[instance_id] = {method: row[method]["end_to_end_median_seconds"] for method in timing_methods}
        require(all(valid_duration(seconds) for seconds in times[instance_id].values()),
                f"Invalid end-to-end duration: {instance_id}.")
    require(set(times) == expected_ids, "Missing end-to-end timing rows for public instances.")
    return times, hardware, digest


def load_trace(evidence, instance, index, seed, cutoff, plan, plan_hash, expected_cost, expected_commit):
    solver = SOLVER_ORDER[index]
    path = Path(evidence["result_path"])
    location = f"{instance['instance_id']}, {seed}, {solver}"
    result, digest = read_snapshot(path)
    require(digest == evidence["result_sha256"], f"Solver result hash mismatch: {location}.")
    assert_healthy(result)
    recorded_status = (result["outcome_status"] == "valid_incumbent" if expected_cost is not None else
                       result["outcome_status"] in {"no_incumbent_by_deadline", "no_incumbent_at_natural_completion"})
    require(result["schema_version"] == "srs_solver_measurement_v1"
            and recorded_status and result["instance_id"] == instance["instance_id"]
            and result["instance_sha256"] == instance["sha256"] and result["solver"] == solver
            and result["solver_seed"] == seed and result["cutoff_seconds"] == cutoff
            and result["raw_cost"] == expected_cost and result["incumbent_time_seconds"] == expected_commit
            and Path(result["run_directory"]) == path.parent and evidence["cpu"] in plan["cpu_ids"]
            and all(result[key] == evidence[key] for key in ("cpu", "binary_sha256", "event_log_sha256",
                "best_tour_sha256", "requested_configuration", "effective_configuration")),
            f"Solver receipt disagrees with the matched outcome: {location}.")

    context = result["context"]
    source_hash = plan["concorde_repair"].get("source_plan_sha256")
    allowed_plans = {plan_hash}
    if source_hash is not None and solver != "CONCORDE":
        allowed_plans.add(source_hash)
    require(context["public_plan_sha256"] in allowed_plans
            and evidence["measurement_scope"] == f"public_policy_c_{cutoff}s:{context['public_plan_sha256']}"
            and context["configuration_table_sha256"] == plan["configuration_table_sha256"]
            and context["policy"] == plan["policy"] and context["split"] == "test"
            and context["route"] == evidence["route"],
            f"Solver measurement scope disagrees with the plan: {location}.")

    events_path = path.parent / "events.jsonl"
    events_hash = file_hash(events_path) if events_path.is_file() else None
    require(events_hash == evidence["event_log_sha256"], f"Solver event log hash mismatch: {location}.")
    events, _, _, errors = read_events(events_path, instance, cutoff, require_commits=True)
    require(not errors and len(events) == result["accepted_event_count"],
            f"Committed solver events failed verification: {location}. {errors[:3]}")
    if events:
        best = min(events, key=lambda row: (row["verified_cost"], row["elapsed_wall_seconds"]))
        require(best["verified_cost"] == expected_cost and best["commit_wall_seconds"] == expected_commit,
                f"Verified incumbent disagrees with the solver-only snapshot: {location}.")
    else:
        require(expected_cost is None, f"A reported incumbent has no committed trace: {location}.")

    staging = result["adapter_staging_seconds"]
    require(valid_duration(staging), f"Invalid recorded adapter staging duration: {location}.")
    incumbents = []
    for event in sorted(events, key=lambda row: (row["commit_wall_seconds"], row["event_id"])):
        cost = event["verified_cost"]
        if not incumbents or cost < incumbents[-1][1]:
            incumbents.append((event["commit_wall_seconds"], cost))
    return Trace(staging, tuple(incumbents))


def replay_trace(trace, overhead, cutoff, target):
    remaining = max(0, cutoff - overhead - trace.staging_seconds)
    cost = commit = hit = None
    for seconds, candidate in trace.incumbents:
        if remaining <= 0 or seconds > remaining:
            break
        cost, commit = candidate, seconds
        if target is not None and cost <= target and hit is None:
            hit = overhead + trace.staging_seconds + seconds
    status = "recorded_incumbent"
    if cost is None:
        status = OVERHEAD_EXHAUSTED if remaining <= 0 else NO_INCUMBENT
    return {"selected_cost": cost, "selected_status": status, "failure": cost is None,
            "selection_overhead_seconds": overhead, "adapter_staging_seconds": trace.staging_seconds,
            "solver_allowance_seconds": remaining, "incumbent_commit_seconds": commit,
            "total_time_at_incumbent_seconds": None if commit is None else overhead + trace.staging_seconds + commit,
            "time_to_verified_optimum_seconds": hit}


def replay_instance(traces, overheads, cutoff, reference, choices):
    cost = reference["reference_cost"]
    target = cost if reference["reference_kind"] == "verified_optimum" else None
    oracle = [replay_trace(trace, overheads["policy_c_routing"], cutoff, target) for trace in traces]
    oracle_choice = min(range(len(oracle)), key=lambda index: (
        oracle[index]["failure"], oracle[index]["selected_cost"],
        oracle[index]["selected_status"] == OVERHEAD_EXHAUSTED))
    oracle_cost = oracle[oracle_choice]["selected_cost"]
    rows = {}
    for method in METHODS:
        index = oracle_choice if method == "vbs" else choices[method]
        if method == "vbs":
            row = dict(oracle[index])
            hits = [arm["time_to_verified_optimum_seconds"] for arm in oracle
                    if arm["time_to_verified_optimum_seconds"] is not None]
            row["time_to_verified_optimum_seconds"] = min(hits) if hits else None
        else:
            row = replay_trace(traces[index], overheads[TIMING_METHODS[method]], cutoff, target)
        selected = row["selected_cost"]
        require(target is None or selected is None or selected >= target,
                "Replayed tour is below the verified optimum.")
        row.update(selected_solver=SOLVER_ORDER[index], reference_cost=cost, reference_kind=reference["reference_kind"],
                   gap_pct=None if selected is None else 100 * (selected - cost) / cost,
                   vbs_regret_pct=None if selected is None or oracle_cost is None else 100 * (selected - oracle_cost) / cost)
        rows[method] = row
    return rows


def summarize(rows, cutoff):
    gaps = [row["gap_pct"] for row in rows if not row["failure"]]
    regrets = [row["vbs_regret_pct"] for row in rows if row["vbs_regret_pct"] is not None]
    failures = [row for row in rows if row["failure"]]
    statuses = Counter(row["selected_status"] for row in rows)
    targets = [row["time_to_verified_optimum_seconds"] for row in rows if row["reference_kind"] == "verified_optimum"]
    return {"n_instances": len({row["instance_id"] for row in rows}), "n_instance_seed_pairs": len(rows),
            "failure_count": len(failures), "failure_rate": len(failures) / len(rows),
            "instances_with_failure": len({row["instance_id"] for row in failures}),
            "overhead_exhausted_count": statuses[OVERHEAD_EXHAUSTED], "no_incumbent_count": statuses[NO_INCUMBENT],
            "mean_gap_pct": mean(gaps) if not failures else None,
            "conditional_mean_gap_pct": mean(gaps) if gaps else None,
            "median_gap_pct": median(gaps) if gaps else None, "p90_gap_pct": _percentile(gaps, .9),
            "mean_vbs_regret_pct": mean(regrets) if regrets else None,
            "selection_counts": dict(Counter(row["selected_solver"] for row in rows)),
            "verified_optimum_target": {"n_instance_seed_pairs": len(targets),
                "reached_by_total_cutoff": sum(hit is not None for hit in targets),
                "mean_par10_seconds": mean(hit if hit is not None else 10 * cutoff for hit in targets) if targets else None}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", type=int, choices=PUBLIC_CUTOFFS, required=True)
    parser.add_argument("--inputs", type=Path, required=True, help="Public geometry bundle with selection.json.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), f"Replay output already exists: {args.output}.")

    protocol = load_frozen_protocol()
    ids = protocol["_splits"]["test"]
    selection = load_selection(args.inputs, protocol, cutoff=args.cutoff)
    predictions, prediction_hash = load_predictions(args.predictions, selection, ids)
    reference_hash = file_hash(args.references)
    references = load_public_references(protocol, args.references, REFERENCE_RULE)
    require(reference_hash == file_hash(args.references), "References changed while reading.")
    plan = read_json(args.plan)
    plan_hash = json_hash(plan)
    outcomes, outcomes_hash, repair = _load_outcomes(args.outcomes, selection, ids, prediction_hash, reference_hash,
        REFERENCE_RULE, plan["concorde_repair"]["qualification_sha256"])
    snapshot = read_json(args.outcomes)
    require(snapshot["schema_version"] == REPAIRED_OUTCOME_SCHEMA and snapshot["plan_sha256"] == plan_hash
            and repair == plan["concorde_repair"] and all(plan[key] == snapshot[key] for key in (
                "selection_sha256", "predictions_sha256", "cutoff_seconds", "public_ids_sha256",
                "configuration_table_sha256", "protocol_sha256", "reference_sha256", "policy", "reference_rule",
                "solver_seeds", "solver_order")), "Collection plan differs from the frozen outcome snapshot.")
    timings, hardware, timing_hash = load_timing(args.timing, plan, selection, ids)

    scored = {method: {} for method in METHODS}
    fixed = SOLVER_ORDER.index(selection["training_selected_sbs"])
    for count, instance_id in enumerate(ids, 1):
        meta = protocol["_manifest"][instance_id]
        geometry_path = args.inputs / "public_data" / meta["source_folder"] / meta["group"] / f"{instance_id}.tsp"
        instance = read_instance(geometry_path)
        require(instance["instance_id"] == instance_id and instance["sha256"] == meta["instance_sha256"]
                and instance["dimension"] == int(meta["node_count"]), f"Public geometry changed: {instance_id}.")
        choices = {method: predictions[method][instance_id] for method in ("gnn", "rf")}
        choices["sbs"] = fixed
        ref = references[instance_id]
        for seed in SOLVER_SEEDS:
            outcome = outcomes[instance_id, seed]
            original_costs = outcome["raw_costs"]
            original_vbs = min((cost for cost in original_costs if cost is not None), default=None)
            require(ref["reference_kind"] != "verified_optimum" or original_vbs is None
                    or original_vbs >= ref["reference_cost"], f"Verified optimum undercut: {instance_id}/{seed}.")
            traces = [load_trace(outcome["measurements"][solver], instance, index, seed, args.cutoff, plan, plan_hash,
                original_costs[index], outcome["raw_runtimes"][index]) for index, solver in enumerate(SOLVER_ORDER)]
            rows = replay_instance(traces, timings[instance_id], args.cutoff, ref, choices)
            for method, row in rows.items():
                scored[method][instance_id, seed] = dict(row, instance_id=instance_id, solver_seed=seed,
                    solver_only_cost=original_vbs if method == "vbs" else original_costs[choices[method]])
        if count % 25 == 0 or count == len(ids):
            print(f"Replayed {count}/{len(ids)} public instances", flush=True)

    counts = reference_summary(references)
    groups = {}
    for kind in counts:
        group_ids = [i for i in ids if references[i]["reference_kind"] == kind]
        groups[kind] = {"n_instances": len(group_ids),
                        "summary": {method: summarize([rows[i, seed] for i in group_ids for seed in SOLVER_SEEDS], args.cutoff)
                                    for method, rows in scored.items()},
                        "paired_comparisons": paired_comparisons(group_ids, scored, references)}
    results = {"schema_version": "srs_policy_c_total_budget_replay_v1", "cutoff_seconds": args.cutoff,
               "budget_scope": "Estimated same-host total-budget replay at the per-instance median selector latency",
               "replay_assumptions": [
                   "Each incumbent trace is prefix replayed by its original commit timestamps.",
                   "The per-instance median includes routing for both selectors. SBS and VBS use routing only.",
                   "The solver allowance also charges recorded canonical input and parameter staging per solver.",
                   "VBS takes the best cost across independent runs at their corresponding remaining allowances.",
                   "VBS target time is the fastest verified optimum hit across those runs.",
                   "This replay uses one CPU for selector timings and the original pinned CPUs for solver traces.",
                   "Selector-solver interactions and variability beyond median selector latency need joint reruns."
               ], "hardware": hardware, "solver_cpu_ids": plan["cpu_ids"], "solver_seeds": list(SOLVER_SEEDS),
               "training_selected_sbs": selection["training_selected_sbs"], "selection_sha256": selection["sha256"],
               "concorde_repair": repair, "public_ids_sha256": plan["public_ids_sha256"],
               "configuration_table_sha256": plan["configuration_table_sha256"], "predictions_sha256": prediction_hash,
               "reference_sha256": reference_hash, "reference_rule": REFERENCE_RULE, "reference_kind_counts": counts,
               "outcomes_file_sha256": outcomes_hash, "plan_sha256": plan_hash, "timing_file_sha256": timing_hash,
               "summary": {method: summarize(list(rows.values()), args.cutoff) for method, rows in scored.items()},
               "by_reference_kind": groups, "paired_comparisons": paired_comparisons(ids, scored, references),
               "per_instance_seed": {method: list(rows.values()) for method, rows in scored.items()}}
    write_json(args.output, results, exclusive=True)
    print(f"Saved total-budget replay for {len(ids)} public instances × {len(SOLVER_SEEDS)} solver seeds: {args.output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"Total-budget replay failed: {exc}")
