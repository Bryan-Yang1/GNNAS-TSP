"""Verify and summarize the repaired Policy C public evaluation for Step 8."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import math
from pathlib import Path
from statistics import mean, median, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from configuration_tuning.common import file_hash, json_hash, read_json, write_json
from evaluation_protocol import SOLVER_ORDER, _percentile, load_frozen_protocol
from public_reference_tours import load_public_references, reference_summary
from score_policy_c_public import (METHODS, SOLVER_SEEDS, _load_outcomes, compare_instances, load_predictions,
                                   load_selection, paired_comparisons, primary_inference, require, score_methods)
from score_policy_c_total_budget import TIMING_METHODS, summarize as summarize_replay


BUDGETS = (10, 60)
MODES = ("solver_only", "total_budget")
MODE_LABELS = {"solver_only": "Solver only", "total_budget": "Total-budget replay"}
METHOD_LABELS = {"gnn": "GNN", "rf": "Random forest", "sbs": "Fixed LKH", "vbs": "VBS"}
REFERENCE_LABELS = {"verified_campaign_reference_tour": "Campaign tour", "verified_optimum": "Published optimum"}
REPORT_FILES = ("public_statistics.json", "PUBLIC_RESULTS_TABLES.md")
REFERENCE_PATH = ROOT / "revision/public_eval_10s/public_reference_tours_v2.json"
TIMING_DIR = ROOT / "revision/timing/public_eval_step7"
REFERENCE_RULE = "reference-tour-v2"
MEASUREMENT_KEYS = ("selection_sha256", "predictions_sha256", "cutoff_seconds", "public_ids_sha256",
                    "configuration_table_sha256", "protocol_sha256", "reference_sha256", "reference_rule", "solver_seeds")


def record_rows(rows, keys, label):
    indexed = {(row["instance_id"], row["solver_seed"]): row for row in rows}
    require(len(rows) == len(indexed) and set(indexed) == keys, f"Outcome coverage differs for {label}.")
    return indexed


def budget_sources(cutoff):
    prefix = f"public_eval_{cutoff}s"
    public = ROOT / "revision" / prefix
    run = public / "concorde_repaired"
    return {"selection": public / "selection.json", "plan": run / "plan.json",
            "predictions": (public if cutoff == 10 else run) / f"{prefix}_predictions.json",
            "raw": run / f"{prefix}_outcomes.json", "scores": run / f"{prefix}_concorde_repaired_scores.json",
            "timing": TIMING_DIR / f"{prefix}_selector_timing.json",
            "replay": TIMING_DIR / f"{prefix}_total_budget_replay.json"}


def check_timing(report, ids, manifest):
    timing_rows = {row["instance_id"]: row for row in report["rows"]}
    require(len(report["rows"]) == len(timing_rows) and set(timing_rows) == set(ids), "Timing cohort differs.")
    require(report["scope"] == "full" and report["hardware"]["clock"] == "CLOCK_MONOTONIC"
            and report["hardware"]["threads_per_process"] == 1 and report["measured_repetitions"] > 0,
            "Expected the full single-thread wall-clock timing report.")
    require(report["rf_runtime_check"]["instances_with_changed_solver_choice"] == [], "Live RF solver choice differs.")
    by_size = defaultdict(list)
    for instance_id, row in timing_rows.items():
        size = manifest[instance_id]["size_bin"]
        require(row["size_bin"] == size, f"Timing size differs for {instance_id}.")
        by_size[size].append(row)
        for method in ("gnn", "rf", "policy_c_routing"):
            for stage in ("model_only", "end_to_end") if method != "policy_c_routing" else ("end_to_end",):
                values = row[method][f"{stage}_seconds"]
                require(len(values) == report["measured_repetitions"] and all(math.isfinite(v) and v >= 0 for v in values)
                        and math.isclose(median(values), row[method][f"{stage}_median_seconds"]),
                        f"Invalid timing repetitions for {instance_id}/{method}/{stage}.")
    by_size["all"] = list(timing_rows.values())
    for size, rows in by_size.items():
        summary = report["summary"][size]
        require(summary["instances"] == len(rows), f"Timing group count differs for {size}.")
        for method, stages in summary["methods"].items():
            for stage, stats in stages.items():
                medians = [row[method][f"{stage}_median_seconds"] for row in rows]
                require(math.isclose(stats["median_ms"], 1000 * median(medians))
                        and math.isclose(stats["p95_ms"], 1000 * _percentile(medians, .95)),
                        f"Timing summary differs for {size}/{method}/{stage}.")
    return timing_rows


def check_replay(cutoff, replay, scored, timing_rows, references):
    replay_rows = {}
    for method, baseline in scored.items():
        rows = record_rows(replay["per_instance_seed"][method], set(baseline), f"{cutoff}s replay/{method}")
        replay_rows[method] = rows
        for key, row in rows.items():
            original = baseline[key]
            old_cost, cost = original["selected_cost"], row["selected_cost"]
            overhead = timing_rows[key[0]][TIMING_METHODS[method]]["end_to_end_median_seconds"]
            staging = row["adapter_staging_seconds"]
            allowance = max(0, cutoff - overhead - staging)
            reference = references[key[0]]
            require(row["solver_only_cost"] == old_cost and row["selection_overhead_seconds"] == overhead
                    and math.isfinite(staging) and staging >= 0
                    and math.isclose(row["solver_allowance_seconds"], allowance, abs_tol=1e-12)
                    and row["failure"] == (cost is None)
                    and row["reference_cost"] == reference["reference_cost"]
                    and row["reference_kind"] == reference["reference_kind"], f"Replay evidence differs for {key}/{method}.")
            if method != "vbs":
                require(row["selected_solver"] == original["selected_solver"], f"Replay changed solver for {key}/{method}.")
            if cost is not None:
                gap = 100 * (cost - row["reference_cost"]) / row["reference_cost"]
                require(old_cost is not None and cost >= old_cost and row["incumbent_commit_seconds"] <= allowance
                        and math.isclose(row["gap_pct"], gap, abs_tol=1e-14), f"Invalid replay tour for {key}/{method}.")
            else:
                require(row["gap_pct"] is None, f"Failed replay pair has a gap for {key}/{method}.")
        require(summarize_replay(list(rows.values()), cutoff) == replay["summary"][method],
                f"Replay summary differs for {cutoff}s/{method}.")
    return replay_rows


def verify(cutoff, protocol, ids, references):
    paths = budget_sources(cutoff)
    selection = load_selection(paths["selection"].parent, protocol, cutoff=cutoff)
    predictions, predictions_hash = load_predictions(paths["predictions"], selection, ids)
    plan, raw, original, timing, replay = (read_json(paths[key]) for key in ("plan", "raw", "scores", "timing", "replay"))
    plan_hash = json_hash(plan)
    outcomes, outcomes_hash, repair = _load_outcomes(paths["raw"], selection, ids, predictions_hash,
        file_hash(REFERENCE_PATH), REFERENCE_RULE, plan["concorde_repair"]["qualification_sha256"])
    require(plan_hash == raw["plan_sha256"] == timing["collection_plan_sha256"] == replay["plan_sha256"]
            and replay["timing_file_sha256"] == file_hash(paths["timing"])
            and timing["sha256"] == json_hash({key: val for key, val in timing.items() if key != "sha256"})
            and original["outcomes_file_sha256"] == replay["outcomes_file_sha256"] == outcomes_hash
            and original["concorde_repair"] == replay["concorde_repair"] == plan["concorde_repair"] == repair
            and original["training_selected_sbs"] == replay["training_selected_sbs"] == selection["training_selected_sbs"] == "LKH"
            and original["model_training_seed"] == selection["model_training_seed"] == 0
            and all(original[key] == raw[key] == plan[key] for key in MEASUREMENT_KEYS)
            and all(replay[key] == plan[key] for key in MEASUREMENT_KEYS if key != "protocol_sha256"),
            f"Public artifact provenance differs at {cutoff}s.")
    require(timing["hardware"] == replay["hardware"] and timing["hardware"]["cpu_id"] in plan["cpu_ids"]
            and all(timing[key] == plan[key] for key in ("selection_sha256", "predictions_sha256", "cutoff_seconds",
            "public_ids_sha256", "configuration_table_sha256", "protocol_sha256")), "Timing linkage differs.")
    timing_rows = check_timing(timing, ids, protocol["_manifest"])
    summary, scored = score_methods(ids, predictions, outcomes, references, selection)
    require(summary == original["summary"] and all(list(scored[m].values()) == original["per_instance_seed"][m]
            for m in METHODS), f"Raw costs reproduce a different result at {cutoff}s.")
    replay_rows = check_replay(cutoff, replay, scored, timing_rows, references)
    score_pairs = paired_comparisons(ids, scored, references)
    replay_pairs = paired_comparisons(ids, replay_rows, references)
    require(score_pairs == original["paired_comparisons"] and replay_pairs == replay["paired_comparisons"],
            f"Paired results differ at {cutoff}s.")
    inference = primary_inference(score_pairs["gnn_vs_sbs"], cutoff=cutoff)
    saved_inference = original["primary_gnn_vs_sbs_inference"]
    require(inference["status"] == "complete" and all(inference[key] == saved_inference[key] for key in (
        "contrast", "unit", "seed", "paired_bootstrap_draws", "ci_95_gap_difference_pp",
        "paired_sign_flip_draws", "two_sided_sign_flip_p_unadjusted")), f"Paired inference differs at {cutoff}s.")
    return ({"solver_only": scored, "total_budget": replay_rows}, timing, outcomes, selection, inference,
            {key: {"path": str(path.relative_to(ROOT)), "sha256": file_hash(path)} for key, path in paths.items()},
            {"public_ids_sha256": plan["public_ids_sha256"], "reference_sha256": plan["reference_sha256"],
             "solver_seeds": plan["solver_seeds"], "solver_binaries": repair["solver_binary_sha256"],
             "qualification_sha256": repair["qualification_sha256"], "configuration_table_sha256": plan["configuration_table_sha256"],
             "reference_rule": plan["reference_rule"], "hardware": timing["hardware"]})


def performance(rows):
    n = len(rows)
    gaps = [row["gap_pct"] for row in rows if not row["failure"]]
    regrets = [row["vbs_regret_pct"] for row in rows if row["vbs_regret_pct"] is not None]
    failures = n - len(gaps)
    return {"n_instance_seed_pairs": n, "n_instances": len({row["instance_id"] for row in rows}),
            "failure_count": failures, "failure_rate": failures / n,
            "mean_gap_pct": mean(gaps) if gaps and not failures else None,
            "conditional_mean_gap_pct": mean(gaps) if gaps else None,
            "median_gap_pct": median(gaps) if gaps else None, "p90_gap_pct": _percentile(gaps, .9) if gaps else None,
            "mean_vbs_regret_pct": mean(regrets) if regrets else None}


def aggregate_pairings(ids, rows, references):
    pairs = paired_comparisons(ids, rows, references)
    return {name: {key: val for key, val in pair.items() if key != "per_instance"} for name, pair in pairs.items()}


def gap_closure(ids, rows, references, method):
    gains, headroom, closure = [], [], []
    tie_count = tie_losses = tie_failures = tie_base = 0
    for instance_id in ids:
        keys = [(instance_id, seed) for seed in SOLVER_SEEDS]
        fixed = [rows["sbs"][k]["selected_cost"] for k in keys]
        oracle = [rows["vbs"][k]["selected_cost"] for k in keys]
        selected = [rows[method][k]["selected_cost"] for k in keys]
        if None in fixed or None in oracle:
            continue
        available = sum(fixed) - sum(oracle)
        require(available >= 0, f"VBS is worse than SBS for {instance_id}.")
        tie_base += available == 0
        if None in selected:
            tie_failures += available == 0
            continue
        gained = sum(fixed) - sum(selected)
        scale = 100 / (len(SOLVER_SEEDS) * references[instance_id]["reference_cost"])
        gains.append(gained * scale)
        headroom.append(available * scale)
        if available > 0:
            closure.append(100 * gained / available)
        else:
            tie_count += 1
            tie_losses += gained < 0
    return {"n_instances": len(ids), "joint_complete_instances": len(gains), "positive_headroom_instances": len(closure),
            "sbs_vbs_tied_instances": tie_base, "joint_complete_sbs_vbs_ties": tie_count,
            "sbs_vbs_ties_with_selector_loss": tie_losses, "sbs_vbs_ties_with_selector_failure": tie_failures,
            "aggregate_mean_headroom_pp": mean(headroom) if headroom else None,
            "aggregate_mean_improvement_pp": mean(gains) if gains else None,
            "aggregate_closure_pct": 100 * math.fsum(gains) / math.fsum(headroom) if any(headroom) else None,
            "median_instance_closure_pct": median(closure) if closure else None}


def summarize_groups(groups, rows, references):
    return {name: {"n_instances": len(ids),
                   "performance": {m: performance([rows[m][i, seed] for i, seed in product(ids, SOLVER_SEEDS)])
                                   for m in METHODS},
                   "paired_comparisons": aggregate_pairings(ids, rows, references)}
            for name, ids in groups.items()}


def groups_for(ids, mapping):
    groups = defaultdict(list)
    for instance_id in ids:
        groups[mapping(instance_id)].append(instance_id)
    return dict(sorted(groups.items()))


def summarize_mode(mode, rows, ids, references, manifest, cutoff):
    per_method = {method: list(rows[method].values()) for method in METHODS}
    metrics = {method: performance(values) for method, values in per_method.items()}
    if mode == "total_budget":
        for method, values in per_method.items():
            original = summarize_replay(values, cutoff)
            for key in ("verified_optimum_target", "overhead_exhausted_count", "no_incumbent_count"):
                metrics[method][key] = original[key]
    by_seed = {str(seed): {method: performance([rows[method][i, seed] for i in ids]) for method in METHODS}
               for seed in SOLVER_SEEDS}
    choices, seed_spread = {}, {}
    for method, values in per_method.items():
        counts = Counter(row["selected_solver"] for row in values)
        seed_spread[method] = stdev(by_seed[str(seed)][method]["conditional_mean_gap_pct"] for seed in SOLVER_SEEDS)
        choices[method] = {"instance_seed_counts": {solver: counts[solver] for solver in SOLVER_ORDER}}
        if method != "vbs":
            instance_counts = Counter()
            for i in ids:
                selected = {rows[method][i, seed]["selected_solver"] for seed in SOLVER_SEEDS}
                require(len(selected) == 1, f"Selection depends on solver seed for {method}/{i}.")
                instance_counts.update(selected)
            choices[method]["instance_counts"] = {solver: instance_counts[solver] for solver in SOLVER_ORDER}
    comparisons = aggregate_pairings(ids, rows, references)
    informative = {name: {"non_tied_complete": pair["complete_paired_instances"] - pair["gap_win_tie_loss_incomplete"]["tie"],
                           "ties": pair["gap_win_tie_loss_incomplete"]["tie"],
                           "incomplete": pair["gap_win_tie_loss_incomplete"]["incomplete"]} for name, pair in comparisons.items()}
    return {"performance": metrics, "paired_comparisons": comparisons, "informative_instances": informative,
            "by_reference": summarize_groups(groups_for(ids, lambda i: references[i]["reference_kind"]), rows, references),
            "by_family": summarize_groups(groups_for(ids, lambda i: manifest[i]["group"]), rows, references),
            "by_size": summarize_groups(groups_for(ids, lambda i: manifest[i]["size_bin"]), rows, references),
            "by_solver_seed": by_seed, "solver_seed_sd_of_conditional_mean_gap_pp": seed_spread,
            "gap_closure": {method: gap_closure(ids, rows, references, method) for method in ("gnn", "rf")},
            "choice_counts": choices, "failure_ids": {m: dict(sorted(Counter(row["instance_id"] for row in values
                                                                            if row["failure"]).items()))
                                                     for m, values in per_method.items()}}


def standalone(outcomes, ids, references, scored):
    performance_by_solver, controls = {}, {}
    for index, solver in enumerate(SOLVER_ORDER):
        rows = {}
        for instance_id, seed in product(ids, SOLVER_SEEDS):
            raw = outcomes[instance_id, seed]["raw_costs"]
            cost = raw[index]
            oracle = min((c for c in raw if c is not None), default=None)
            ref = references[instance_id]["reference_cost"]
            rows[instance_id, seed] = {"instance_id": instance_id, "failure": cost is None, "selected_cost": cost,
                                       "gap_pct": None if cost is None else 100 * (cost - ref) / ref,
                                       "vbs_regret_pct": None if cost is None else 100 * (cost - oracle) / ref}
        controls[solver] = rows
        performance_by_solver[solver] = performance(list(rows.values()))
    strongest = min(SOLVER_ORDER, key=lambda solver: (performance_by_solver[solver]["failure_count"],
                     performance_by_solver[solver]["conditional_mean_gap_pct"]
                     if performance_by_solver[solver]["conditional_mean_gap_pct"] is not None else math.inf))
    diagnostic = {"solver": strongest, "comparisons": {}}
    for selector in ("gnn", "rf"):
        pair = compare_instances(selector, strongest, ids, {**scored, strongest: controls[strongest]}, references)
        diagnostic["comparisons"][selector] = {key: val for key, val in pair.items() if key != "per_instance"}
    return performance_by_solver, diagnostic


def fractional_vbs_choices(outcomes):
    counts = {solver: Fraction(0) for solver in SOLVER_ORDER}
    tied, missing = 0, 0
    for row in outcomes.values():
        observed = {solver: cost for solver, cost in zip(SOLVER_ORDER, row["raw_costs"]) if cost is not None}
        if not observed:
            missing += 1
            continue
        best = min(observed.values())
        winners = [solver for solver, cost in observed.items() if cost == best]
        tied += len(winners) > 1
        for solver in winners:
            counts[solver] += Fraction(1, len(winners))
    require(sum(counts.values()) + missing == len(outcomes), "Fractional VBS coverage differs.")
    return {"fractional_instance_seed_counts": {solver: float(credit) for solver, credit in counts.items()},
            "tied_available_minimum_instance_seed_pairs": tied, "no_available_minimum_instance_seed_pairs": missing}


def holm(inference):
    ordered = sorted(inference, key=lambda budget: inference[budget]["two_sided_sign_flip_p_unadjusted"])
    adjusted = 0.
    for index, budget in enumerate(ordered):
        raw_p = inference[budget]["two_sided_sign_flip_p_unadjusted"]
        adjusted = min(1., max(adjusted, (len(ordered) - index) * raw_p))
        inference[budget]["holm_adjusted_p"] = adjusted


def make_report():
    protocol = load_frozen_protocol()
    ids = protocol["_splits"]["test"]
    references = load_public_references(protocol, REFERENCE_PATH, REFERENCE_RULE)
    budgets, inference, sources = {}, {}, {}
    baseline = None
    for cutoff in BUDGETS:
        tag = f"{cutoff}s"
        rows, timing, outcomes, selection, estimate, files, compatibility = verify(cutoff, protocol, ids, references)
        if baseline is None:
            baseline = compatibility
        require(baseline == compatibility, "The two endpoints use different public inputs, runtime, or references.")
        report = {mode: summarize_mode(mode, rows[mode], ids, references, protocol["_manifest"], cutoff)
                  for mode in MODES}
        report["solver_only"]["choice_counts"]["vbs"].update(fractional_vbs_choices(outcomes))
        report["latency"] = timing["summary"]
        report["latency_design"] = {"warmup_repetitions": timing["warmup_repetitions"],
                                    "measured_repetitions": timing["measured_repetitions"],
                                    "trainable_parameters": timing["model_setup"]["gnn"]["trainable_parameters"],
                                    "rf_runtime_check": timing["rf_runtime_check"],
                                    "deployment": timing["deployment"]}
        report["standalone_solver_only"], report["strongest_observed_standalone"] = standalone(
            outcomes, ids, references, rows["solver_only"])
        report["selection"] = {"gnn_candidate": selection["gnn"]["candidate_id"], "gnn_epoch": selection["gnn"]["epoch"],
                               "rf_configuration_number": selection["rf"]["configuration_number"],
                               "training_selected_sbs": selection["training_selected_sbs"]}
        budgets[tag], inference[tag], sources[tag] = report, estimate, files
    holm(inference)
    return {"schema_version": "srs_policy_c_public_revision_statistics_v1", "n_instances": len(ids),
            "reference_counts": reference_summary(references), "model_training_seeds": [0],
            "solver_seeds": list(SOLVER_SEEDS), "budgets": budgets, "primary_inference": inference,
            "provenance": {"common": baseline, "by_budget": sources, "reference_file_sha256": file_hash(REFERENCE_PATH)}}


def decimal(value, places=5):
    return "NA" if value is None else f"{value:.{places}f}"


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (headers, ["---"] * len(headers), *rows))


def gap_cell(metric):
    return decimal(metric["conditional_mean_gap_pct"]) + ("*" if metric["failure_count"] else "")


def markdown(report):
    budgets = report["budgets"]
    intro = """# Policy C public evaluation tables

The 10s and 60s results cover the same 151 public instances and three solver seeds per instance. There is one model training seed, seed 0. GNN and random forest were chosen on development validation data. SBS is fixed LKH, selected on training data. The virtual best solver (VBS) is an oracle over the five configured solver outcomes.

Reference gaps are `100 × (tour cost − reference cost) / reference cost`. The references comprise 59 published optima and 92 audited campaign tours. A negative gap indicates a tour below its campaign reference cost. Solver-only budgets limit solver execution. Total-budget replay deducts measured median selection and routing time plus solver staging, then reads feasible incumbents within the remaining allowance from the same-host traces.

`NA` indicates that no unconditional gap is reported because at least one pair has no tour. An asterisk marks a successful-only mean. Every unmarked group gap includes all pairs.
"""
    sections = [intro.strip(), "## Public performance"]
    rows = []
    for budget, result in budgets.items():
        for mode in MODES:
            for method, stats in result[mode]["performance"].items():
                rows.append((budget, MODE_LABELS[mode], METHOD_LABELS[method], decimal(stats["mean_gap_pct"]),
                             gap_cell(stats), decimal(stats["median_gap_pct"]), decimal(stats["p90_gap_pct"]),
                             f"{stats['failure_count']}/{stats['n_instance_seed_pairs']}"))
    sections.append(table(("Budget", "Accounting", "Method", "Mean gap (%)", "Successful-only mean gap (%)",
                           "Median gap (%)", "p90 gap (%)", "No tour"), rows))

    sections.append("## Primary solver-only GNN versus SBS inference")
    sections.append("The prespecified paired tests use the 151 instance means across the three solver seeds. The effect is GNN minus SBS in percentage points. Confidence intervals use 10,000 paired bootstrap draws. Each two-sided randomization test uses 100,000 sign flips with a plus-one correction. The test assumes that instance differences are independent and symmetric around zero under the null. Holm correction covers the two cutoffs. The smallest raw p-value resolved by this procedure is 1/100,001. The table displays rounded estimates.")
    rows = []
    for budget, stats in report["primary_inference"].items():
        pair = budgets[budget]["solver_only"]["paired_comparisons"]["gnn_vs_sbs"]
        lower, upper = stats["ci_95_gap_difference_pp"]
        rows.append((budget, decimal(pair["mean_gap_difference_pp"]), f"[{decimal(lower)}, {decimal(upper)}]",
                     f"{stats['two_sided_sign_flip_p_unadjusted']:.1e}", f"{stats['holm_adjusted_p']:.1e}"))
    sections.append(table(("Budget", "Mean difference (pp)", "95% bootstrap CI (pp)", "Raw p", "Holm-adjusted p"), rows))

    sections.append("## Paired comparisons and informative instances")
    sections.append("Win, tie, loss and incomplete counts are out of 151. Ties use exact sums of the three raw tour costs. Gap comparisons use instances with three successful pairs for both methods. Failure losses count instances where the first method produced fewer tours than the second. The RF and total-budget comparisons are descriptive.")
    rows = []
    for budget, result in budgets.items():
        for mode in MODES:
            for pair in result[mode]["paired_comparisons"].values():
                if pair["second"] == "vbs":
                    continue
                counts = pair["gap_win_tie_loss_incomplete"]
                rows.append((budget, MODE_LABELS[mode], f"{METHOD_LABELS[pair['first']]} vs {METHOD_LABELS[pair['second']]}",
                             "/".join(str(counts[k]) for k in ("first_better", "tie", "second_better", "incomplete")),
                             counts["first_better"] + counts["second_better"], pair["failure_win_tie_loss"]["second_better"],
                             decimal(pair["conditional_mean_gap_difference_pp"])))
    sections.append(table(("Budget", "Accounting", "Contrast", "W/T/L/I", "Non-ties", "First method failure losses",
                           "Complete-pair gap difference (pp)"), rows))

    sections.append("## Headroom closed relative to SBS and VBS")
    sections.append("Aggregate closure divides the mean improvement over SBS by the mean SBS-to-VBS gap on jointly complete instances. Per-instance median closure uses jointly complete instances with strictly positive SBS-to-VBS headroom. All reference-gap means still include tied instances with tours. Negative closure denotes a loss relative to SBS.")
    rows = []
    for budget, result in budgets.items():
        for mode in MODES:
            for method, stats in result[mode]["gap_closure"].items():
                rows.append((budget, MODE_LABELS[mode], METHOD_LABELS[method], stats["joint_complete_instances"],
                             stats["positive_headroom_instances"], stats["sbs_vbs_tied_instances"],
                             decimal(stats["aggregate_mean_headroom_pp"]), decimal(stats["aggregate_closure_pct"], 2),
                             decimal(stats["median_instance_closure_pct"], 2), stats["sbs_vbs_ties_with_selector_loss"],
                             stats["sbs_vbs_ties_with_selector_failure"]))
    sections.append(table(("Budget", "Accounting", "Method", "Jointly complete", "Positive headroom", "SBS=VBS",
                           "Mean headroom (pp)", "Aggregate closure (%)", "Median closure (%)", "Losses on SBS=VBS",
                           "Failures on SBS=VBS"), rows))

    sections.append("## Training and solver seeds")
    sections.append("The source artifacts contain training seed 0. The spread across the three solver seeds describes solver repetitions and model-seed variability is unavailable. The following per-seed gaps use successful pairs only and carry an asterisk when a tour is missing.")
    rows = []
    for budget, result in budgets.items():
        for mode in MODES:
            for method in METHODS:
                values = [gap_cell(group[method]) for group in result[mode]["by_solver_seed"].values()]
                spread = result[mode]["solver_seed_sd_of_conditional_mean_gap_pp"][method]
                rows.append((budget, MODE_LABELS[mode], METHOD_LABELS[method], *values, decimal(spread)))
    sections.append(table(("Budget", "Accounting", "Method", *map(str, SOLVER_SEEDS), "Across-solver-seed SD (pp)"), rows))

    sections.append("## Solver choices and standalone controls")
    sections.append("Selector counts are out of 151 instances and sum over all choices including failures. VBS can vary by solver seed and is reported over 453 instance-seed pairs. The standalone control rows report solver-only mean reference gaps.")
    rows = []
    for budget, result in budgets.items():
        for mode in MODES:
            for method, counts in result[mode]["choice_counts"].items():
                units = "Instances" if "instance_counts" in counts else "Instance-seed pairs"
                counts = counts.get("instance_counts", counts["instance_seed_counts"])
                rows.append((budget, MODE_LABELS[mode], METHOD_LABELS[method], units, *(counts[s] for s in SOLVER_ORDER)))
    sections.append(table(("Budget", "Accounting", "Method", "Units", *SOLVER_ORDER), rows))
    sections.append("For the solver-only VBS distribution, equal minimum costs share one unit of credit per instance-seed pair. This accounts for ties in the selection-frequency figure.")
    rows = []
    for budget, result in budgets.items():
        vbs = result["solver_only"]["choice_counts"]["vbs"]
        rows.append((budget, vbs["tied_available_minimum_instance_seed_pairs"],
                     *(decimal(vbs["fractional_instance_seed_counts"][solver], 2) for solver in SOLVER_ORDER)))
    sections.append(table(("Budget", "Pairs with tied minimum", *SOLVER_ORDER), rows))
    sections.append(table(("Budget", "Solver", "Mean gap (%)", "No tour"),
                          [(budget, solver, decimal(stats["mean_gap_pct"]), f"{stats['failure_count']}/453")
                           for budget, result in budgets.items() for solver, stats in result["standalone_solver_only"].items()]))
    sections.append("The strongest observed standalone solver is a descriptive public-set control ranked by failures and mean gap. The primary comparison uses training-selected LKH.")
    rows = []
    for budget, result in budgets.items():
        diagnostic = result["strongest_observed_standalone"]
        for method, pair in diagnostic["comparisons"].items():
            counts = pair["gap_win_tie_loss_incomplete"]
            rows.append((budget, METHOD_LABELS[method], diagnostic["solver"],
                         "/".join(str(counts[k]) for k in ("first_better", "tie", "second_better", "incomplete")),
                         decimal(pair["conditional_mean_gap_difference_pp"])))
    sections.append(table(("Budget", "Selector", "Strongest observed standalone", "W/T/L/I", "Selector minus standalone (pp)"), rows))

    sections.append("## Selection latency")
    first = budgets["10s"]["latency_design"]
    sections.append(f"Both GNN checkpoints have {first['trainable_parameters']:,} trainable parameters. We measured batch-one execution on one AMD EPYC 9654 core on the experiment host, with {first['warmup_repetitions']} warmup and {first['measured_repetitions']} measured repetitions per instance. The median and p95 summarize per-instance medians. Both models were already resident. End-to-end time includes fresh feature extraction or graph construction and Policy C routing. Model-only time uses an already formed input.")
    rows = []
    for budget, result in budgets.items():
        for size, values in result["latency"].items():
            cells = []
            for method, stage in (("gnn", "model_only"), ("gnn", "end_to_end"), ("rf", "model_only"),
                                  ("rf", "end_to_end"), ("policy_c_routing", "end_to_end")):
                stats = values["methods"][method][stage]
                cells.append(f"{stats['median_ms']:.1f} / {stats['p95_ms']:.1f}")
            rows.append((budget, size, values["instances"], *cells))
    sections.append(table(("Budget", "Nodes", "n", "GNN model (ms)", "GNN end-to-end (ms)", "RF model (ms)",
                           "RF end-to-end (ms)", "Routing (ms)"), rows))

    sections.append("## Verified-optimum time to target")
    sections.append("Total-budget PAR10 covers the 59 published-optimum instances and three solver seeds. Each successful pair uses the first verified target hit. Each miss contributes ten times the budget.")
    rows = []
    for budget, result in budgets.items():
        for method, metrics in result["total_budget"]["performance"].items():
            target = metrics["verified_optimum_target"]
            rows.append((budget, METHOD_LABELS[method], f"{target['reached_by_total_cutoff']}/{target['n_instance_seed_pairs']}",
                         decimal(target["mean_par10_seconds"], 2)))
    sections.append(table(("Budget", "Method", "Target hits", "Mean PAR10 (s)"), rows))

    for family, label in (("by_reference", "Reference source"), ("by_family", "Instance family"), ("by_size", "Instance size")):
        sections.append(f"## {label}")
        rows = []
        for budget, result in budgets.items():
            for mode in MODES:
                for group, item in result[mode][family].items():
                    values = item["performance"]
                    cells = [f"{gap_cell(values[m])} ({values[m]['failure_count']})" for m in METHODS]
                    rows.append((budget, MODE_LABELS[mode], REFERENCE_LABELS.get(group, group), item["n_instances"], *cells))
        sections.append("Each method column shows mean reference gap in percent with the number of failed instance-seed pairs in parentheses.")
        sections.append(table(("Budget", "Accounting", "Group", "Instances", *METHOD_LABELS.values()), rows))
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    report = make_report()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / REPORT_FILES[0], report)
    (args.output_dir / REPORT_FILES[1]).write_text(markdown(report), encoding="utf-8")
    print(f"Verified and summarized both public budgets in {args.output_dir.resolve()}.")


if __name__ == "__main__":
    main()
