"""Measure batch-one Policy C selector latency on the solver measurement host."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import get_clock_info, perf_counter_ns

from configuration_tuning.builds import load_registry
from configuration_tuning.common import file_hash, json_hash, read_instance, read_json, write_json
from configuration_tuning.confirmation import choose_configuration, load_configurations
from configuration_tuning.features import assign_cluster, compute_features
from evaluation_protocol import SOLVER_ORDER, _percentile, load_frozen_protocol
from predict_policy_c_public import load_inputs, require
from score_policy_c_public import load_predictions


ROOT = Path(__file__).resolve().parent
SCHEMA = "srs_policy_c_selector_timing_v1"
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")


def route_policy_c(path, solver, table, cutoff):
    instance = read_instance(path)
    try:
        features = compute_features(instance)
    except (ValueError, OverflowError):
        features = None
    assignment = assign_cluster(features, table["clustering_model"])
    return choose_configuration(table, solver, cutoff, "C", assignment)


def measure_gnn(runner, instance_id, route, expected_solver, warmup, repeats):
    def select():
        selected, scores = runner.select(instance_id)
        route(selected)
        return selected, scores

    prepared = runner.prepare(instance_id)
    for _ in range(warmup):
        runner.model_only(prepared)
        runner.synchronize()
        select()
    model_times, selection_times = [], []
    for _ in range(repeats):
        runner.synchronize()
        start = perf_counter_ns()
        scores = runner.model_only(prepared)
        runner.synchronize()
        model_times.append(perf_counter_ns() - start)
        del scores
        start = perf_counter_ns()
        selected, scores = select()
        runner.synchronize()
        selection_times.append(perf_counter_ns() - start)
        require(selected == expected_solver and all(math.isfinite(value) for value in scores),
                f"GNN timing prediction differs from the frozen choice: {instance_id}")
    return as_seconds(model_times, selection_times)


def measure_routing(route, sbs, warmup, repeats):
    for _ in range(warmup):
        route(sbs)
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        route(sbs)
        times.append(perf_counter_ns() - start)
    return as_seconds(None, times)


def as_seconds(model_times, selection_times):
    require(all(type(t) is int and t > 0 for times in (model_times or [], selection_times) for t in times),
            "Latency samples must be positive nanoseconds.")
    result = {"end_to_end_seconds": [value / 1e9 for value in selection_times],
              "end_to_end_median_seconds": median(selection_times) / 1e9}
    if model_times is not None:
        result.update(model_only_seconds=[value / 1e9 for value in model_times],
                      model_only_median_seconds=median(model_times) / 1e9)
    return result


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["size_bin"]].append(row)
    summary = {}
    for label, group in [("all", rows), *sorted(groups.items())]:
        methods = {}
        for method in ("gnn", "rf", "policy_c_routing"):
            items = [row[method] for row in group]
            metrics = {}
            for stage in ("model_only", "end_to_end"):
                key = f"{stage}_median_seconds"
                if key in items[0]:
                    times = [item[key] for item in items]
                    metrics[stage] = {"median_ms": 1000 * median(times), "p95_ms": 1000 * _percentile(times, .95)}
            methods[method] = metrics
        summary[label] = {"instances": len(group), "methods": methods}
    return summary


def summarize_rf_checks(checks):
    by_feature = Counter(item['feature'] for check in checks for item in check['feature_differences'])
    return {
        'checked_instances': len(checks),
        'instances_with_feature_differences': sum(bool(check['feature_differences']) for check in checks),
        'instances_with_score_differences': sum(not check['scores_within_tolerance'] for check in checks),
        'instances_with_changed_solver_choice': [check['instance_id'] for check in checks if not check['same_solver']],
        'feature_difference_counts': dict(by_feature),
    }


def audit_rf(rf, ids, geometry, rf_features, rf_scores, selection, prediction_hash, cached_runtime, output):
    checks = [rf.check_live(instance_id, geometry[instance_id], rf_features[instance_id], rf_scores[instance_id])[1]
              for instance_id in ids]
    summary = summarize_rf_checks(checks)
    report = {'schema_version': 'srs_policy_c_rf_runtime_audit_v1', 'cutoff_seconds': selection['cutoff_seconds'],
              'selection_sha256': selection['sha256'], 'predictions_sha256': prediction_hash,
              'public_ids_sha256': selection['public_ids_sha256'], 'frozen_r_runtime': cached_runtime,
              'live_runtime': rf.metadata, 'summary': summary, 'rows': checks}
    report['sha256'] = json_hash(report)
    write_json(output, report, exclusive=True)
    changed = summary['instances_with_changed_solver_choice']
    print(f"{selection['cutoff_seconds']}s RF audit: {summary['instances_with_feature_differences']}/{len(ids)} "
          f"instances with feature differences, {len(changed)} changed solver choices.", flush=True)
    topics = Counter(summary['feature_difference_counts']).most_common(8)
    if topics:
        print(f'Most frequent differing features: {dict(topics)}', flush=True)
    for row in [row for row in checks if not row['same_solver']][:8]:
        print(f"{row['instance_id']}: frozen {row['frozen_solver']}, live {row['live_solver']}", flush=True)
    print(f'Saved RF runtime audit: {output.resolve()}', flush=True)
    require(not changed, 'RF solver choices changed. Resolve the runtime differences before replaying frozen predictions.')


def pin_cpu(plan, requested):
    require(hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"),
            "Run this benchmark on the original Linux solver host.")
    require("CLOCK_MONOTONIC" in get_clock_info("perf_counter").implementation,
            "Selector and solver times need the host monotonic clock.")
    available = [cpu for cpu in plan["cpu_ids"] if cpu in os.sched_getaffinity(0)]
    cpu = requested if requested is not None else next(iter(available), None)
    require(cpu in available, "Select an available CPU recorded in the original solver plan.")
    os.sched_setaffinity(0, {cpu})
    for name in THREAD_ENV:
        os.environ[name] = "1"
    return cpu


def hardware_metadata(cpu):
    cpuinfo = Path("/proc/cpuinfo").read_text().split("\n\n")
    info = [dict(tuple(field.strip() for field in line.split(":", 1))
                 for line in block.splitlines() if ":" in line) for block in cpuinfo]
    matching = next((row for row in info if row.get("processor") == str(cpu)), {})
    return {"hostname": platform.node(), "cpu_id": cpu, "clock": "CLOCK_MONOTONIC",
            "cpu_model": matching.get("model name", platform.processor()), "machine": platform.machine(),
            "platform": platform.platform(), "affinity": sorted(os.sched_getaffinity(0)),
            "threads_per_process": 1, "python": platform.python_version()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", type=int, choices=(10, 60), required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--gnn-checkpoint", type=Path)
    parser.add_argument("--rf-model", type=Path)
    parser.add_argument("--rscript", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Run three geometry sizes as a setup check.")
    mode.add_argument("--audit-rf", action="store_true", help="Compare fresh RF features and choices on all public instances.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(args.warmup >= 1 and args.repeats >= 2, "Use at least one warmup and two measured repetitions.")
    require(not args.output.exists(), f"Benchmark output already exists: {args.output}")

    from benchmark_policy_c_gnn import load_gnn_benchmark
    from benchmark_policy_c_rf import RFBenchmark

    cutoff = args.cutoff
    prefix = f"public_eval_{cutoff}s"
    inputs = (args.inputs or ROOT / f"{prefix}_inputs").resolve()
    predictions_path = args.predictions or ROOT / f"{prefix}_predictions.json"
    plan_path = args.plan or ROOT / f"{prefix}_concorde_repaired_measurements/plan.json"
    protocol = load_frozen_protocol()
    selection, geometry, rf_features = load_inputs(inputs, protocol, cutoff)
    ids = protocol["_splits"]["test"]
    choices, prediction_hash = load_predictions(predictions_path, selection, ids)
    raw_predictions = read_json(predictions_path)
    require(prediction_hash == file_hash(predictions_path), "Predictions changed while reading.")
    rf_scores = {row["instance_id"]: row["pred_scores"] for row in raw_predictions["rf"]}
    plan = read_json(plan_path)
    require(plan["cutoff_seconds"] == cutoff and plan["policy"] == "C"
            and plan["selection_sha256"] == selection["sha256"] and plan["predictions_sha256"] == prediction_hash
            and plan["configuration_table_sha256"] == selection["configuration_table_sha256"]
            and plan["public_ids_sha256"] == selection["public_ids_sha256"], "Solver plan differs from frozen predictions.")
    workspace = Path(plan["workspace"])
    registry = load_registry(workspace, require_all=True, verify_tree=False)
    require(registry["identity_sha256"] == plan["concorde_repair"]["registry_sha256"],
            "Run this benchmark on the host that collected the outcomes.")
    table_path = workspace / "experiments" / plan["run"] / "confirmation/frozen_configurations.json"
    table = load_configurations(table_path, verify_evidence=False)
    require(table["sha256"] == selection["configuration_table_sha256"], "Policy C routing table differs.")
    cpu = pin_cpu(plan, args.cpu)
    hardware = hardware_metadata(cpu)
    manifest = protocol["_manifest"]
    if args.smoke:
        ordered = sorted(ids, key=lambda instance_id: (int(manifest[instance_id]["node_count"]), instance_id))
        ids = [ordered[0], ordered[len(ordered) // 2], ordered[-1]]
    checkpoint = args.gnn_checkpoint or ROOT / selection["gnn"]["server_path"]
    rf_model = args.rf_model or ROOT / selection["rf"]["server_path"]
    sbs = selection["training_selected_sbs"]
    cached_runtime = read_json(inputs / 'rf_features.json')['r_runtime']
    if args.audit_rf:
        print(f"Auditing fresh RF features and choices for {len(ids)} public instances at {cutoff}s.", flush=True)
        with RFBenchmark(rf_model, selection, rscript=args.rscript) as rf:
            audit_rf(rf, ids, geometry, rf_features, rf_scores, selection, prediction_hash, cached_runtime, args.output)
        return

    rows = []
    print(f"Measuring {len(ids)} instances at {cutoff}s on CPU {cpu} ({args.repeats} repetitions).", flush=True)
    with RFBenchmark(rf_model, selection, rscript=args.rscript) as rf:
        gnn = load_gnn_benchmark(checkpoint, selection, geometry, args.device, cpu_threads=1)
        for index, instance_id in enumerate(ids, 1):
            path = geometry[instance_id]

            def route(solver):
                return route_policy_c(path, solver, table, cutoff)

            def route_rf(rf_path, solver):
                return route_policy_c(rf_path, solver, table, cutoff)

            routing = measure_routing(route, sbs, args.warmup, args.repeats)
            expected_solver = SOLVER_ORDER[choices["gnn"][instance_id]]
            gnn_timing = measure_gnn(gnn, instance_id, route, expected_solver, args.warmup, args.repeats)
            rf_timing = rf.measure(instance_id, path, rf_features[instance_id], args.warmup, args.repeats,
                                   expected_scores=rf_scores[instance_id], route_solver=route_rf)
            rows.append({"instance_id": instance_id, "size_bin": manifest[instance_id]["size_bin"],
                         "node_count": int(manifest[instance_id]["node_count"]), "gnn": gnn_timing,
                         "rf": as_seconds(rf_timing["model_only_ns"], rf_timing["end_to_end_ns"]),
                         "rf_runtime_check": rf_timing["runtime_check"],
                         "policy_c_routing": routing})
            if index == 1 or index % 10 == 0 or index == len(ids):
                print(f"{cutoff}s timing: {index}/{len(ids)} instances.", flush=True)
        method_metadata = {"gnn": gnn.metadata, "rf": {**rf.metadata, "frozen_r_runtime": cached_runtime}}
    summary = summarize(rows)
    sources = ("benchmark_policy_c_selectors.py", "benchmark_policy_c_gnn.py", "benchmark_policy_c_rf.py",
               "predict_policy_c_public.py")
    result = {"schema_version": SCHEMA, "cutoff_seconds": cutoff, "selection_sha256": selection["sha256"],
              "predictions_sha256": prediction_hash, "public_ids_sha256": selection["public_ids_sha256"],
              "configuration_table_sha256": selection["configuration_table_sha256"],
              "protocol_sha256": protocol["_protocol_sha256"], "collection_plan_sha256": json_hash(plan),
              "benchmark_sources_sha256": {name: file_hash(ROOT / name) for name in sources},
              "hardware": hardware, "model_setup": method_metadata, "scope": "smoke" if args.smoke else "full",
              "deployment": "Resident models and R worker, batch one, warm file cache, sequential selector and solver.",
              "end_to_end_scope": "Read input, build graph or extract RF features, transfer/prepare data, score, select solver, and route Policy C. Solver staging is accounted for separately.",
              "routing_scope": "Routing latency measured with the fixed training-selected solver and used for the oracle's routing overhead too.",
              "rf_runtime_check": summarize_rf_checks([row['rf_runtime_check'] for row in rows]),
              "wall_clock_units": "seconds", "warmup_repetitions": args.warmup, "measured_repetitions": args.repeats,
              "summary_population": "Median and p95 across per-instance median latencies.", "summary": summary, "rows": rows}
    result["sha256"] = json_hash(result)
    write_json(args.output, result, exclusive=True)
    for method, info in summary["all"]["methods"].items():
        elapsed = info["end_to_end"]
        print(f"{method} end-to-end median {elapsed['median_ms']:.2f} ms, p95 {elapsed['p95_ms']:.2f} ms.")
    print(f"Saved selector timing: {args.output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        sys.exit(f"Selector timing failed: {exc}")
