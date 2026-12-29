"""Score the locked Policy C predictions on the shared public outcomes."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import random
from statistics import mean, median
import sys

from configuration_tuning.common import file_hash, json_hash, read_json, write_json
from evaluation_protocol import SOLVER_ORDER, _percentile, evaluate_predictions, load_frozen_protocol
from public_reference_tours import CAMPAIGN_KIND, REFERENCE_RULES, load_public_references, reference_summary


SOLVER_SEEDS = (2000003, 2000029, 2000039)
PUBLIC_CUTOFFS = (10, 60)
METHODS = ("gnn", "rf", "sbs", "vbs")
REPAIRED_OUTCOME_SCHEMA = "srs_policy_c_public_outcomes_v3"
REPAIR_HASH_FIELDS = ("original_binary_sha256", "repaired_binary_sha256", "qualification_sha256",
                      "registry_sha256")
REFERENCE_GAP_LABELS = {
    "verified_optimum": "Gap to the verified optimum (%)",
    "verified_best_known": "Gap to the verified best-known cost (%)",
    CAMPAIGN_KIND: "Gap to the verified campaign reference tour (%)",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_snapshot(path):
    payload = path.read_bytes()
    return json.loads(payload), sha256(payload).hexdigest()


def load_selection(inputs, protocol, cutoff=10):
    selection = read_json(inputs / "selection.json")
    selection_hash = selection.pop("sha256")
    require(
        selection["schema_version"] == "srs_policy_c_public_predictions_v1"
        and json_hash(selection) == selection_hash
        and selection["protocol_sha256"] == protocol["_protocol_sha256"]
        and selection["public_ids_sha256"] == json_hash(protocol["_splits"]["test"])
        and cutoff in PUBLIC_CUTOFFS
        and selection["cutoff_seconds"] == cutoff
        and selection["policy"] == "C"
        and type(selection["model_training_seed"]) is int
        and selection["model_training_seed"] == 0
        and selection["solver_order"] == SOLVER_ORDER
        and selection["training_selected_sbs"] in SOLVER_ORDER,
        f"Selection does not match the frozen {cutoff}s Policy C study.",
    )
    if cutoff == 60:
        repair = selection.get("public_measurement_repair")
        require(isinstance(repair, dict)
                and valid_sha256(repair.get("qualification_sha256"))
                and valid_sha256(repair.get("repaired_binary_sha256"))
                and valid_sha256(selection.get("public_reference_sha256")),
                "The 60s selection must pin the public references and repaired Concorde measurement build.")
    return {**selection, "sha256": selection_hash}


def require_study_identity(snapshot, selection):
    require(snapshot["selection_sha256"] == selection["sha256"], "Selection hash mismatch.")
    for key in ("public_ids_sha256", "configuration_table_sha256", "cutoff_seconds", "policy", "solver_order"):
        require(snapshot[key] == selection[key], f"Study identity mismatch: {key}.")


def load_predictions(path, selection, ids):
    snapshot, digest = read_snapshot(path)
    require_study_identity(snapshot, selection)
    require(
        snapshot["schema_version"] == "srs_policy_c_public_predictions_v1"
        and snapshot["training_selected_sbs"] == selection["training_selected_sbs"]
        and snapshot["prediction_count_per_model"] == len(ids),
        "Prediction snapshot differs from the selected model scope.",
    )
    predictions = {}
    expected_ids = set(ids)
    for method in ("gnn", "rf"):
        choices = {}
        for row in snapshot[method]:
            instance_id, scores = row["instance_id"], row["pred_scores"]
            require(instance_id in expected_ids and instance_id not in choices,
                    f"Unexpected or duplicate {method} prediction: {instance_id}.")
            require(
                row["cutoff_seconds"] == selection["cutoff_seconds"] and row["solver_order"] == SOLVER_ORDER
                and isinstance(scores, list) and len(scores) == len(SOLVER_ORDER)
                and all(type(score) in (int, float) and math.isfinite(score) for score in scores),
                f"Invalid {method} prediction scores: {instance_id}.",
            )
            choice = min(range(len(scores)), key=scores.__getitem__)
            require(row["selected_solver"] == SOLVER_ORDER[choice],
                    f"{method} choice does not match score argmin: {instance_id}.")
            choices[instance_id] = choice
        require(set(choices) == expected_ids, f"{method} predictions must cover every public instance.")
        predictions[method] = choices
    return predictions, digest


def valid_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_concorde_repair(snapshot, qualification_hash):
    repair = snapshot.get("concorde_repair")
    require(isinstance(repair, dict) and all(valid_sha256(repair.get(field)) for field in REPAIR_HASH_FIELDS),
            "Repaired Concorde provenance is missing or invalid.")
    require(qualification_hash is not None, "Repaired Concorde outcomes require --concorde-repair-sha256.")
    require(qualification_hash == repair["qualification_sha256"],
            "Outcome snapshot Concorde qualification hash does not match --concorde-repair-sha256.")
    binary_hashes = repair.get("solver_binary_sha256")
    require(isinstance(binary_hashes, dict) and set(binary_hashes) == set(SOLVER_ORDER)
            and all(valid_sha256(value) for value in binary_hashes.values())
            and binary_hashes["CONCORDE"] == repair["repaired_binary_sha256"]
            and repair["repaired_binary_sha256"] != repair["original_binary_sha256"],
            "Repaired solver binary hashes do not identify exactly five solvers and a changed Concorde binary.")
    plan_hash, source_plan_hash = snapshot.get("plan_sha256"), repair.get("source_plan_sha256")
    require(valid_sha256(plan_hash), "Repaired Concorde outcomes must identify the collection plan.")
    if snapshot["cutoff_seconds"] == 60:
        require(source_plan_hash is None, "The 60s collection must use fresh measurements for every solver.")
    else:
        require(valid_sha256(source_plan_hash) and plan_hash != source_plan_hash,
                "Repaired Concorde outcomes must identify a separate collection plan.")
    return repair


def _load_outcomes(path, selection, ids, predictions_hash, reference_hash, reference_rule, concorde_repair_sha256):
    snapshot, digest = read_snapshot(path)
    content_hash = snapshot.pop("outcomes_sha256")
    require(json_hash(snapshot) == content_hash, "Outcome snapshot content hash mismatch.")
    require_study_identity(snapshot, selection)
    schema, snapshot_rule = snapshot["schema_version"], snapshot.get("reference_rule", "bks-only")
    schema_rules = {"srs_policy_c_public_outcomes_v1": "bks-only",
                    "srs_policy_c_public_outcomes_v2": "reference-tour-v2",
                    REPAIRED_OUTCOME_SCHEMA: "reference-tour-v2"}
    require(schema in schema_rules and schema_rules[schema] == snapshot_rule,
            "Outcome snapshot schema does not support its reference rule.")
    require(snapshot_rule == reference_rule, "Outcome snapshot reference rule does not match --reference-rule.")
    cutoff = selection["cutoff_seconds"]
    require(cutoff != 60 or schema == REPAIRED_OUTCOME_SCHEMA,
            "The 60s endpoint requires repaired Concorde v3 outcomes.")
    repair = None
    if schema == REPAIRED_OUTCOME_SCHEMA:
        repair = validate_concorde_repair(snapshot, concorde_repair_sha256)
    else:
        require(concorde_repair_sha256 is None and "concorde_repair" not in snapshot,
                "Repaired Concorde provenance requires a v3 outcome snapshot.")
    require(
        snapshot["protocol_sha256"] == selection["protocol_sha256"]
        and snapshot["reference_sha256"] == reference_hash
        and snapshot["predictions_sha256"] == predictions_hash
        and snapshot["solver_seeds"] == list(SOLVER_SEEDS)
        and all(type(seed) is int for seed in snapshot["solver_seeds"]),
        "Outcome snapshot does not match the frozen predictions, references, protocol, or seeds.",
    )
    required_scope = None
    if cutoff == 60:
        pinned = selection["public_measurement_repair"]
        require(repair["qualification_sha256"] == pinned["qualification_sha256"]
                and repair["repaired_binary_sha256"] == pinned["repaired_binary_sha256"]
                and reference_hash == selection["public_reference_sha256"],
                "The 60s measurements differ from the repair and references pinned by the selection.")
        required_scope = f"public_policy_c_60s:{snapshot['plan_sha256']}"

    expected = {(instance_id, seed) for instance_id in ids for seed in SOLVER_SEEDS}
    outcomes = {}
    for row in snapshot["rows"]:
        key = (row["instance_id"], row["solver_seed"])
        require(key in expected and key not in outcomes and type(key[1]) is int,
                f"Unexpected or duplicate outcome: {key}.")
        costs, statuses, timings = (row[name] for name in ("raw_costs", "raw_statuses", "raw_runtimes"))
        require(all(isinstance(column, list) and len(column) == len(SOLVER_ORDER)
                    for column in (costs, statuses, timings)), f"Expected five solver outcomes: {key}.")
        if repair:
            measurements = row.get("measurements")
            require(isinstance(measurements, dict) and set(measurements) == set(SOLVER_ORDER),
                    f"Expected binary evidence for five solver outcomes: {key}.")
        for solver, cost, status, seconds in zip(SOLVER_ORDER, costs, statuses, timings):
            if repair:
                evidence = measurements[solver]
                require(isinstance(evidence, dict)
                        and evidence.get("binary_sha256") == repair["solver_binary_sha256"][solver]
                        and (required_scope is None or evidence.get("measurement_scope") == required_scope),
                        f"Measurement binary or scope differs from the repaired evaluation plan: {key}, {solver}.")
            if status == "recorded_incumbent":
                valid = (type(cost) is int and cost > 0 and type(seconds) in (int, float)
                         and math.isfinite(seconds) and 0 <= seconds <= cutoff)
            else:
                valid = status == "no_recorded_incumbent_by_cutoff" and cost is None and seconds is None
            require(valid, f"Inconsistent status, cost, or commit time: {key}, {solver}.")
        outcomes[key] = row
    require(set(outcomes) == expected,
            f"Expected {len(expected)} public instance-seed outcomes, found {len(outcomes)}.")
    return outcomes, digest, repair


def load_outcomes(path, selection, ids, predictions_hash, reference_hash, reference_rule="bks-only", *,
                  concorde_repair_sha256=None):
    outcomes, digest, _ = _load_outcomes(path, selection, ids, predictions_hash, reference_hash, reference_rule,
                                        concorde_repair_sha256)
    return outcomes, digest


def score_methods(ids, predictions, outcomes, references, selection):
    summaries, all_rows = {}, {}
    sbs = SOLVER_ORDER.index(selection["training_selected_sbs"])
    for method in METHODS:
        scored, by_seed = {}, {}
        for seed in SOLVER_SEEDS:
            evaluator_rows = []
            for instance_id in ids:
                measured = outcomes[instance_id, seed]
                costs = measured["raw_costs"]
                if method == "vbs":
                    choice = min(range(len(costs)), key=lambda j: (costs[j] is None, costs[j]))
                else:
                    choice = sbs if method == "sbs" else predictions[method][instance_id]
                evaluator_rows.append({"instance_id": instance_id, "solver_order": SOLVER_ORDER,
                                       "raw_costs": costs, "pred_scores": [int(j != choice) for j in range(len(costs))]})
            metrics = evaluate_predictions(evaluator_rows, references, expected_ids=ids)
            for row in metrics.pop("per_instance"):
                key = (row["instance_id"], seed)
                index = row["selected_index"]
                scored[key] = {**row, "solver_seed": seed, "selected_cost": outcomes[key]["raw_costs"][index],
                               "selected_status": outcomes[key]["raw_statuses"][index],
                               "incumbent_commit_seconds": outcomes[key]["raw_runtimes"][index]}
            by_seed[str(seed)] = metrics
        valid = [row for row in scored.values() if not row["failure"]]
        gaps = [row["gap_pct"] for row in valid]
        failures = len(scored) - len(valid)
        counts = Counter(row["selected_solver"] for row in scored.values())
        summaries[method] = {
            "n_instances": len(ids), "n_instance_seed_pairs": len(scored),
            "failure_count": failures, "failure_rate": failures / len(scored),
            "instances_with_failure": len({i for (i, _), row in scored.items() if row["failure"]}),
            "mean_gap_pct": mean(gaps) if not failures else None,
            "conditional_mean_gap_pct": mean(gaps) if gaps else None,
            "gap_summary_population": "successful_selected_incumbents_only" if failures else "all_instances",
            "median_gap_pct": median(gaps) if gaps else None, "p90_gap_pct": _percentile(gaps, .9),
            "mean_vbs_regret_pct": mean(row["vbs_regret_pct"] for row in valid) if valid else None,
            "seed_level_selection_counts": {solver: counts[solver] for solver in SOLVER_ORDER},
            "per_solver_seed": by_seed,
        }
        all_rows[method] = scored
    return summaries, all_rows


def relation(difference):
    if difference < 0:
        return "first_better"
    if difference > 0:
        return "second_better"
    return "tie"


def compare_instances(first, second, ids, scored, references):
    rows, gap_counts, failure_counts = [], Counter(), Counter()
    for instance_id in ids:
        pairs = [(scored[first][instance_id, seed], scored[second][instance_id, seed]) for seed in SOLVER_SEEDS]
        first_failures = sum(left["failure"] for left, _ in pairs)
        second_failures = sum(right["failure"] for _, right in pairs)
        failure_result = relation(first_failures - second_failures)
        failure_counts[failure_result] += 1
        cost_deltas = [left["selected_cost"] - right["selected_cost"] for left, right in pairs
                       if not left["failure"] and not right["failure"]]
        gap_result = "incomplete"
        gap_delta = None
        if len(cost_deltas) == len(SOLVER_SEEDS):
            cost_delta = sum(cost_deltas)
            gap_result = relation(cost_delta)
            gap_delta = 100 * cost_delta / (len(SOLVER_SEEDS) * references[instance_id]["reference_cost"])
        gap_counts[gap_result] += 1
        rows.append({"instance_id": instance_id, "first_failures": first_failures, "second_failures": second_failures,
                     "failure_comparison": failure_result, "paired_successful_solver_seeds": len(cost_deltas),
                     "gap_comparison": gap_result, "first_minus_second_gap_pp": gap_delta})
    deltas = [row["first_minus_second_gap_pp"] for row in rows if row["first_minus_second_gap_pp"] is not None]
    return {"first": first, "second": second, "n_instances": len(ids), "complete_paired_instances": len(deltas),
            "gap_win_tie_loss_incomplete": dict.fromkeys(("first_better", "tie", "second_better", "incomplete"), 0) | dict(gap_counts),
            "failure_win_tie_loss": dict.fromkeys(("first_better", "tie", "second_better"), 0) | dict(failure_counts),
            "mean_gap_difference_pp": mean(deltas) if len(deltas) == len(ids) else None,
            "conditional_mean_gap_difference_pp": mean(deltas) if deltas else None,
            "per_instance": rows}


def paired_comparisons(ids, scored, references):
    return {f"{first}_vs_{second}": compare_instances(first, second, ids, scored, references)
            for first, second in combinations(METHODS, 2)}


def scores_by_reference_kind(ids, predictions, outcomes, references, selection, reference_counts):
    groups = {}
    for kind in reference_counts:
        group_ids = [instance_id for instance_id in ids if references[instance_id]["reference_kind"] == kind]
        if group_ids:
            summary, scored = score_methods(group_ids, predictions, outcomes, references, selection)
            groups[kind] = {
                "gap_metric_label": REFERENCE_GAP_LABELS[kind],
                "n_instances": len(group_ids),
                "summary": summary,
                "paired_comparisons": paired_comparisons(group_ids, scored, references),
            }
    return groups


def primary_inference(comparison, cutoff=10):
    if comparison["complete_paired_instances"] != comparison["n_instances"]:
        return {"status": "requires_complete_paired_incumbent_coverage"}
    values = [row["first_minus_second_gap_pp"] for row in comparison["per_instance"]]
    seed, bootstrap_draws, sign_flip_draws = 20261105, 10_000, 100_000
    rng = random.Random(seed)
    size = len(values)
    bootstrap_means = [math.fsum(rng.choices(values, k=size)) / size for _ in range(bootstrap_draws)]
    lower, upper = (_percentile(bootstrap_means, tail) for tail in (.025, .975))
    nonzero = [value for value in values if value]
    extreme = sign_flip_draws
    if nonzero:
        threshold = abs(math.fsum(nonzero))
        rng = random.Random(seed)
        extreme = sum(abs(math.fsum(value if rng.getrandbits(1) else -value for value in nonzero)) >= threshold
                      for _ in range(sign_flip_draws))
    return {"status": "complete", "contrast": "gnn_minus_sbs", "unit": "public_instance",
            "seed": seed, "paired_bootstrap_draws": bootstrap_draws, "ci_95_gap_difference_pp": [lower, upper],
            "paired_sign_flip_draws": sign_flip_draws,
            "two_sided_sign_flip_p_unadjusted": (1 + extreme) / (1 + sign_flip_draws),
            "multiple_testing": f"Combine with the {60 if cutoff == 10 else 10}s primary p-value for the prespecified Holm adjustment."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", type=int, choices=PUBLIC_CUTOFFS, default=10,
                        help="Public evaluation cutoff in seconds (default: 10).")
    parser.add_argument("--inputs", type=Path, required=True, help="Public input directory containing selection.json.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True,
                        help="Verified public reference CSV (bks-only) or reference-tour table JSON (reference-tour-v2).")
    parser.add_argument("--reference-rule", choices=REFERENCE_RULES, default="bks-only",
                        help="Reference rule bound to the solver outcome snapshot (default: bks-only).")
    parser.add_argument("--outcomes", type=Path, required=True, help="Completed public solver outcomes JSON.")
    parser.add_argument("--concorde-repair-sha256", metavar="SHA256",
                        help="Qualification hash required for repaired Concorde v3 outcomes.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), f"Evaluation output already exists: {args.output}.")

    protocol = load_frozen_protocol()
    ids = protocol["_splits"]["test"]
    selection = load_selection(args.inputs, protocol, cutoff=args.cutoff)
    predictions, predictions_hash = load_predictions(args.predictions, selection, ids)
    reference_hash = file_hash(args.references)
    references = load_public_references(protocol, args.references, args.reference_rule)
    require(file_hash(args.references) == reference_hash, "References changed while reading.")
    outcomes, outcomes_hash, repair = _load_outcomes(args.outcomes, selection, ids, predictions_hash, reference_hash,
                                                    args.reference_rule, args.concorde_repair_sha256)

    summary, scored = score_methods(ids, predictions, outcomes, references, selection)
    comparisons = paired_comparisons(ids, scored, references)
    reference_counts = reference_summary(references)
    inference = primary_inference(comparisons["gnn_vs_sbs"], cutoff=args.cutoff)
    other_cutoff = 60 if args.cutoff == 10 else 10
    results = {"schema_version": "srs_policy_c_public_scores_v1", "split": "public_test",
               "policy": selection["policy"], "cutoff_seconds": selection["cutoff_seconds"],
               "model_training_seed": selection["model_training_seed"], "solver_seeds": list(SOLVER_SEEDS),
               "clock_scope": "solver-only cutoff", "training_selected_sbs": selection["training_selected_sbs"],
               "protocol_sha256": selection["protocol_sha256"], "selection_sha256": selection["sha256"],
               "public_ids_sha256": selection["public_ids_sha256"], "predictions_sha256": predictions_hash,
               "reference_sha256": reference_hash, "reference_rule": args.reference_rule,
               "reference_kind_counts": reference_counts, "outcomes_file_sha256": outcomes_hash,
               "configuration_table_sha256": selection["configuration_table_sha256"],
               "gap_metric": {"label": "Gap to the verified optimum or best-known cost (%)",
                              "formula": "100 * (selected tour cost - reference cost) / reference cost",
                              "paired_difference_unit": "percentage points"},
               "summary": summary, "paired_comparisons": comparisons,
               "primary_gnn_vs_sbs_inference": inference,
               "per_instance_seed": {method: list(rows.values()) for method, rows in scored.items()}}
    if args.reference_rule == "reference-tour-v2":
        results["schema_version"] = "srs_policy_c_public_scores_v2"
        results["gap_metric"].update(
            label="Gap to the documented reference tour (%)",
            reference_definition="Verified published optimum or best-known cost, or a verified feasible campaign tour.",
            negative_gap_interpretation="The selected tour improved on its reference cost.",
        )
        results["by_reference_kind"] = scores_by_reference_kind(
            ids, predictions, outcomes, references, selection, reference_counts
        )
        inference["reference_rule"] = args.reference_rule
        if inference["status"] == "complete":
            inference["multiple_testing"] = (
                f"Combine with the {other_cutoff}s GNN versus SBS p-value under the same reference rule for Holm adjustment."
            )
    if repair:
        results["schema_version"] = "srs_policy_c_public_scores_v3"
        results["evaluation_variant"] = "repaired_concorde"
        results["concorde_repair"] = repair
        inference["evaluation_variant"] = results["evaluation_variant"]
        if inference["status"] == "complete":
            inference["multiple_testing"] = (
                f"Holm adjustment requires a {other_cutoff}s endpoint using the same repaired executable and reference rule."
            )
    write_json(args.output, results, exclusive=True)
    print(f"Saved matched scores for {len(ids)} public instances × {len(SOLVER_SEEDS)} solver seeds: {args.output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"Public scoring failed: {exc}")
