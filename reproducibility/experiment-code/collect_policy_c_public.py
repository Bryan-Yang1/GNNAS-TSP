"""Collect shared Policy C public solver outcomes on Linux."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
from itertools import product
import math
import multiprocessing
import os
from pathlib import Path
import sys

from configuration_tuning.common import confined, file_hash, json_hash, read_instance, read_json, write_json
from configuration_tuning.confirmation import choose_configuration, load_configurations
from configuration_tuning.features import assign_cluster, compute_features
from configuration_tuning.runner import MeasurementCache, assert_healthy
from configuration_tuning.tuning import load_run
from evaluation_protocol import SOLVER_ORDER, load_frozen_protocol
from public_reference_tours import REFERENCE_RULES, load_public_references, reference_summary
from score_policy_c_public import SOLVER_SEEDS, load_predictions, load_selection, require


ROOT = Path(__file__).resolve().parent
CUTOFF = 10


def reference_progress(path, protocol):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    ids = protocol["_splits"]["test"]
    manifest = protocol["_manifest"]
    require(len(rows) == len(ids) and {row["instance_id"] for row in rows} == set(ids),
            "Reference sheet must contain each of the 151 frozen public IDs exactly once.")
    pending = [row["instance_id"] for row in rows
               if not row["reference_cost"].strip() or row["verification_status"] != "verified"]
    counts = Counter(manifest[i]["group"] for i in pending)
    print(f"Reference rows marked verified with a cost: {len(ids) - len(pending)}/{len(ids)}.", flush=True)
    if pending:
        print(f"Pending by family: {dict(sorted(counts.items()))}. First missing IDs: {', '.join(pending[:10])}.", flush=True)
    return pending


def public_instances(data_root, protocol, references, table, cutoff=CUTOFF):
    result = {}
    for instance_id in protocol["_splits"]["test"]:
        row = protocol["_manifest"][instance_id]
        relative = f"{row['source_folder']}/{row['group']}/{instance_id}.tsp"
        instance = read_instance(confined(data_root, relative))
        require(instance["sha256"] == row["instance_sha256"] and instance["dimension"] == int(row["node_count"]),
                f"Frozen public geometry changed: {instance_id}")
        try:
            features = compute_features(instance)
        except (ValueError, OverflowError):
            features = None  # Policy C's frozen global fallback for invalid geometry features.
        assignment = assign_cluster(features, table["clustering_model"])
        routes = {solver: choose_configuration(table, solver, cutoff, "C", assignment) for solver in SOLVER_ORDER}
        meta = {"relative_path": relative, "sha256": instance["sha256"], "node_count": instance["dimension"],
                "reference_cost": references[instance_id]["reference_cost"]}
        result[instance_id] = (meta, assignment, routes)
    return result


def collect_lane(tasks, instances, workspace, registry, data_root, cpu, plan_sha, table_sha, stop, repair=None,
                 cutoff=CUTOFF):
    os.sched_setaffinity(0, {cpu})
    scope_prefix = f"public_policy_c_{cutoff}s:"
    scope = scope_prefix + plan_sha
    source_plan_sha = repair["provenance"]["source_plan_sha256"] if repair else None
    old_scopes = (scope_prefix + source_plan_sha,) if source_plan_sha else ()
    cache = MeasurementCache(workspace, registry, data_root, cpu=cpu, scope=scope, read_scopes=old_scopes)
    if repair:
        repaired_registry = {"identity_sha256": json_hash(repair["provenance"]), "solvers": {
            "CONCORDE": {"binary": str(repair["binary"]),
                         "binary_sha256": repair["provenance"]["repaired_binary_sha256"]},
        }}
        concorde_cache = MeasurementCache(repair["output"], repaired_registry, data_root, cpu=cpu, scope=scope)
    records = []
    for count, (instance_id, seed, solver) in enumerate(tasks, 1):
        if stop.is_set():
            break
        meta, assignment, routes = instances[instance_id]
        config, route = routes[solver]
        solver_cache = concorde_cache if repair and solver == "CONCORDE" else cache
        result = solver_cache.measure(solver, meta, config, seed, cutoff, {
            "purpose": "configured_label_collection", "split": "test", "policy": "C",
            "public_plan_sha256": plan_sha, "configuration_table_sha256": table_sha,
            "assignment": assignment, "route": route,
        })
        assert_healthy(result)
        cost, seconds = result["raw_cost"], result["incumbent_time_seconds"]
        if cost is None:
            require(seconds is None and result["outcome_status"] in
                    ("no_incumbent_by_deadline", "no_incumbent_at_natural_completion"),
                    f"Invalid no-incumbent measurement: {instance_id}/{seed}/{solver}")
            status = "no_recorded_incumbent_by_cutoff"
        else:
            require(type(cost) is int and cost > 0 and type(seconds) in (int, float)
                    and math.isfinite(seconds) and 0 <= seconds <= cutoff
                    and result["outcome_status"] == "valid_incumbent" and result["best_tour_sha256"],
                    f"Invalid incumbent measurement: {instance_id}/{seed}/{solver}")
            status = "recorded_incumbent"
        result_file = Path(result["run_directory"]) / "result.json"
        evidence = {"result_path": str(result_file), "result_sha256": file_hash(result_file),
                    "event_log_sha256": result["event_log_sha256"], "best_tour_sha256": result["best_tour_sha256"],
                    "binary_sha256": result["binary_sha256"], "requested_configuration": config,
                    "effective_configuration": result["effective_configuration"], "route": route, "cpu": cpu}
        if repair:
            measurement_scope = result["cache_key"]["cache_scope"]
            require(result["binary_sha256"] == repair["provenance"]["solver_binary_sha256"][solver]
                    and measurement_scope in (scope, *solver_cache.read_scopes)
                    and measurement_scope == scope_prefix + result["context"]["public_plan_sha256"],
                    f"Measurement binary or plan differs: {instance_id}/{seed}/{solver}")
            evidence["measurement_scope"] = measurement_scope
        records.append(((instance_id, seed, solver), {"cost": cost, "status": status, "seconds": seconds,
                                                    "evidence": evidence}))
        if count == 1 or count % 25 == 0 or count == len(tasks):
            print(f"CPU {cpu}: {count}/{len(tasks)} measured or verified from cache.", flush=True)
    return records


def assemble_outcomes(plan, ids, measured):
    records = dict(measured)
    require(set(records) == set(product(ids, SOLVER_SEEDS, SOLVER_ORDER)) and len(records) == len(measured),
            "Expected one outcome per frozen instance, solver seed, and solver.")
    rows = []
    for instance_id, seed in product(ids, SOLVER_SEEDS):
        ordered = [records[instance_id, seed, solver] for solver in SOLVER_ORDER]
        rows.append({"instance_id": instance_id, "solver_seed": seed, "raw_costs": [r["cost"] for r in ordered],
                     "raw_statuses": [r["status"] for r in ordered], "raw_runtimes": [r["seconds"] for r in ordered],
                     "measurements": {solver: r["evidence"] for solver, r in zip(SOLVER_ORDER, ordered)}})
    identity_keys = ("policy", "cutoff_seconds", "selection_sha256", "configuration_table_sha256", "protocol_sha256",
                     "reference_sha256", "predictions_sha256", "public_ids_sha256", "solver_order", "solver_seeds")
    snapshot = {key: plan[key] for key in identity_keys}
    snapshot.update(schema_version="srs_policy_c_public_outcomes_v1", plan_sha256=json_hash(plan), rows=rows)
    if "reference_rule" in plan:
        snapshot.update(schema_version="srs_policy_c_public_outcomes_v2", reference_rule=plan["reference_rule"])
    if "concorde_repair" in plan:
        snapshot.update(schema_version="srs_policy_c_public_outcomes_v3", concorde_repair=plan["concorde_repair"])
    snapshot["outcomes_sha256"] = json_hash(snapshot)
    return snapshot


def prepare_repair(plan, source_plan, qualification_path, workspace, registry, output):
    from qualify_public_concorde_repair import load_public_concorde_qualification

    source_plan_sha = None
    if source_plan is not None:
        require(read_json(source_plan) == plan,
                "The prior collection plan differs. Use the original inputs, workspace, CPU count, and source plan.")
        require(output.resolve() != source_plan.resolve().parent,
                "Use a separate output directory for the repaired Concorde collection.")
        source_plan_sha = json_hash(plan)
    qualification = load_public_concorde_qualification(qualification_path, workspace, registry)
    original = {solver: entry["binary_sha256"] for solver, entry in registry["solvers"].items()}
    repaired_sha = qualification["binary_sha256"]
    require(repaired_sha != original["CONCORDE"], "The repaired and original Concorde binary hashes match.")
    provenance = {"original_binary_sha256": original["CONCORDE"], "repaired_binary_sha256": repaired_sha,
                  "qualification_sha256": qualification["qualification_sha256"], "source_plan_sha256": source_plan_sha,
                  "registry_sha256": registry["identity_sha256"],
                  "solver_binary_sha256": {**original, "CONCORDE": repaired_sha}}
    return {"binary": qualification["binary"], "output": output, "provenance": provenance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", type=int, choices=(10, 60), default=CUTOFF)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--reference-rule", choices=REFERENCE_RULES, default="bks-only",
                        help="Use the verified BKS CSV or the frozen public reference-tour JSON table.")
    parser.add_argument("--check-references", action="store_true", help="Show coverage without loading solver builds.")
    parser.add_argument("--inputs", type=Path, help="Frozen public selection and inputs for this cutoff.")
    parser.add_argument("--predictions", type=Path, help="Frozen public prediction snapshot for this cutoff.")
    parser.add_argument("--workspace", type=Path, default=ROOT / "step4_workspace_concorde_fixed_v3")
    parser.add_argument("--run", default="main")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--concorde-qualification", type=Path, help="Use a qualified Concorde repair in a new collection.")
    parser.add_argument("--source-plan", type=Path, help="Prior 10s v2 plan to reuse for unchanged solvers.")
    parser.add_argument("--execute", action="store_true", help="Perform measurements. The default is a preview.")
    args = parser.parse_args()
    require(args.jobs > 0, "Provide a positive number of CPU jobs.")

    protocol = load_frozen_protocol()
    cutoff = args.cutoff
    prefix = f"public_eval_{cutoff}s"
    mixed_references = args.reference_rule == "reference-tour-v2"
    require(args.concorde_qualification is None or mixed_references,
            "Repaired Concorde collection requires --reference-rule reference-tour-v2.")
    require(args.source_plan is None or args.concorde_qualification is not None,
            "--source-plan requires --concorde-qualification.")
    if cutoff == 60:
        require(mixed_references, "60s collection requires --reference-rule reference-tour-v2.")
        require(args.check_references or args.concorde_qualification is not None,
                "60s collection requires the same Concorde qualification used for the 10s evaluation.")
        require(args.source_plan is None, "60s collection starts without a prior source plan.")
    reference_sha = file_hash(args.references)
    if not mixed_references:
        pending = reference_progress(args.references, protocol)
        if args.check_references and pending:
            return
        require(not pending, "Complete the verified reference table before collecting public outcomes.")
    references = load_public_references(protocol, args.references, args.reference_rule)
    require(file_hash(args.references) == reference_sha, "Reference file changed during validation.")
    if mixed_references:
        counts = reference_summary(references)
        print(f"Reference-tour table accepted for all {len(references)} public instances "
              f"({counts['verified_optimum']} published optima, "
              f"{counts['verified_campaign_reference_tour']} verified campaign tours).", flush=True)
    if args.check_references:
        if not mixed_references:
            print(f"Reference CSV accepted for all {len(references)} public instances.", flush=True)
        return

    ids = protocol["_splits"]["test"]
    inputs = args.inputs or ROOT / f"{prefix}_inputs"
    predictions = args.predictions or ROOT / f"{prefix}_predictions.json"
    selection = load_selection(inputs, protocol, cutoff=cutoff)
    if cutoff == 60:
        require(selection["public_reference_sha256"] == reference_sha,
                "60s public references differ from the references pinned by selection.")
    _, predictions_sha = load_predictions(predictions, selection, ids)
    workspace = args.workspace.resolve()
    run, spec, registry = load_run(workspace, args.run)
    table = load_configurations(workspace / "experiments" / args.run / "confirmation/frozen_configurations.json",
                                verify_evidence=False)
    require(not run["pilot"] and table["run_sha256"] == run["sha256"]
            and table["spec_sha256"] == spec["_spec_sha256"]
            and table["registry_sha256"] == registry["identity_sha256"]
            and table["protocol_sha256"] == protocol["_protocol_sha256"] == spec["protocol_sha256"]
            and table["sha256"] == selection["configuration_table_sha256"]
            and set(table["solvers"]) == set(registry["solvers"]) == set(SOLVER_ORDER)
            and spec["outer_ids"] == protocol["_splits"]
            and tuple(spec["seed_namespaces"]["label_collection"]) == SOLVER_SEEDS,
            "Frozen run, Policy C table, protocol, solver seeds, or model selection differ.")
    require(hasattr(os, "sched_getaffinity"), "Public solver collection requires the Linux server.")
    available = os.sched_getaffinity(0)
    cpus = [cpu for cpu in run["cpu_ids"] if cpu in available][:args.jobs]
    require(len(cpus) == args.jobs, f"Only {len(cpus)} frozen CPU slots are available. Reduce --jobs.")
    data_root = (inputs / "public_data").resolve()
    instances = public_instances(data_root, protocol, references, table, cutoff)
    tasks = list(product(ids, SOLVER_SEEDS, SOLVER_ORDER))
    plan = {"schema_version": "srs_policy_c_public_collection_plan_v1", "policy": "C", "cutoff_seconds": cutoff,
            "selection_sha256": selection["sha256"], "configuration_table_sha256": table["sha256"],
            "protocol_sha256": protocol["_protocol_sha256"], "reference_sha256": reference_sha,
            "predictions_sha256": predictions_sha, "public_ids_sha256": json_hash(ids), "solver_order": SOLVER_ORDER,
            "solver_seeds": list(SOLVER_SEEDS), "cpu_ids": cpus, "workspace": str(workspace), "run": args.run}
    default_output = ROOT / f"{prefix}_measurements"
    if mixed_references:
        plan.update(schema_version="srs_policy_c_public_collection_plan_v2", reference_rule=args.reference_rule)
        default_output = ROOT / f"{prefix}_reference_tour_v2_measurements"
    repair = None
    if args.concorde_qualification is not None:
        source_plan = (args.source_plan or default_output / "plan.json") if cutoff == 10 else None
        default_output = ROOT / f"{prefix}_concorde_repaired_measurements"
        repair = prepare_repair(plan, source_plan, args.concorde_qualification, workspace, registry,
                                (args.output_dir or default_output).resolve())
        if cutoff == 60:
            require(all(repair["provenance"][key] == selection["public_measurement_repair"][key]
                        for key in ("qualification_sha256", "repaired_binary_sha256")),
                    "60s Concorde binary or qualification differs from the repair pinned by selection.")
        plan.update(schema_version="srs_policy_c_public_collection_plan_v3", concorde_repair=repair["provenance"])
        print(f"Using the qualified repair for all {len(ids) * len(SOLVER_SEEDS)} Concorde measurements.", flush=True)
        if source_plan is not None:
            print("Reusing verified measurements for the other solvers where available.", flush=True)
    print(f"Prepared {len(tasks)} measurements on {len(cpus)} CPU slots: {len(ids)} instances × "
          f"{len(SOLVER_SEEDS)} solver seeds × {len(SOLVER_ORDER)} solvers at {cutoff}s.", flush=True)
    if not args.execute:
        print("Preview complete. Use --execute to collect the outcomes.", flush=True)
        return

    plan_sha = json_hash(plan)
    output = (args.output_dir or default_output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = output / "plan.json"
        if plan_path.exists():
            require(read_json(plan_path) == plan, "This output directory has a different frozen collection plan.")
        else:
            write_json(plan_path, plan, exclusive=True)
        outcome_path = output / f"{prefix}_outcomes.json"
        if outcome_path.exists():
            existing = read_json(outcome_path)
            digest = existing.pop("outcomes_sha256")
            require(json_hash(existing) == digest and existing["plan_sha256"] == plan_sha,
                    "Existing outcome file differs from its frozen plan or hash.")
            print(f"Collection already complete: {outcome_path}", flush=True)
            return

        ctx = multiprocessing.get_context("spawn")
        with ctx.Manager() as manager, ProcessPoolExecutor(max_workers=len(cpus), mp_context=ctx) as pool:
            stop = manager.Event()
            futures = [pool.submit(collect_lane, tasks[i::len(cpus)], instances, workspace, registry,
                                   data_root, cpu, plan_sha, table["sha256"], stop, repair, cutoff) for i, cpu in enumerate(cpus)]
            measured = []
            try:
                for job in as_completed(futures):
                    measured.extend(job.result())
            except BaseException:
                stop.set()
                raise
        write_json(outcome_path, assemble_outcomes(plan, ids, measured))
        print(f"Collected {len(measured)} shared solver measurements: {outcome_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        sys.exit(f"Public collection failed: {exc}")
