"""Regenerate the revised paper's Table 5 and Table A.7 from saved measurements."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from math import fsum, inf
from pathlib import Path
from random import Random
from statistics import mean

CUTOFFS = (10, 60)
SOLVER_ORDER = ("CLK", "EAX", "LKH", "MAOS", "CONCORDE")
TABLE5_COLUMNS = (
    "cutoff_seconds", "method_a", "method_b", "mean_difference_pp",
    "ci_95_low_pp", "ci_95_high_pp", "wins", "ties", "losses",
    "holm_adjusted_p", "scope",
)
APPENDIX_COLUMNS = (
    "cutoff_seconds", "rank", "objective", "candidate_id", "epoch",
    "mean_gap_pct", "lkh_choices", "validation_instances",
    "missing_tours", "validation_instance_seed_pairs",
    "sbs_mean_gap_pct", "vbs_mean_gap_pct",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def ordered_percentile(sorted_values, p):
    index = p * (len(sorted_values) - 1)
    lo = int(index)
    fraction = index - lo
    return sorted_values[lo] * (1 - fraction) + sorted_values[lo + 1] * fraction


def bootstrap_interval(gaps):
    rng = Random(20261105)
    n = len(gaps)
    draws = sorted(fsum(rng.choices(gaps, k=n)) / n for _ in range(10_000))
    return tuple(ordered_percentile(draws, p) for p in (0.025, 0.975))


def public_outcomes(revision, cutoff, ids):
    tag = f"public_eval_{cutoff}s"
    repaired = revision / tag / "concorde_repaired"
    prediction_root = revision / tag if cutoff == 10 else repaired
    outcomes = read_json(repaired / f"{tag}_outcomes.json")
    predictions = read_json(prediction_root / f"{tag}_predictions.json")
    if tuple(outcomes["solver_order"]) != SOLVER_ORDER:
        raise ValueError(f"Unexpected solver order at {cutoff} seconds")

    costs = defaultdict(dict)
    for row in outcomes["rows"]:
        instance = row["instance_id"]
        seed = row["solver_seed"]
        if seed in costs[instance] or any(type(cost) is not int for cost in row["raw_costs"]):
            raise ValueError(f"Invalid solver-only cost row at {cutoff} seconds for {instance}")
        costs[instance][seed] = row["raw_costs"]
    if set(costs) != set(ids) or any(len(costs[instance]) != 3 for instance in ids):
        raise ValueError(f"Expected three public solver seeds per instance at {cutoff} seconds")

    model_choices = {
        name: {
            row["instance_id"]: SOLVER_ORDER.index(row["selected_solver"])
            for row in predictions[name.lower()]
        }
        for name in ("GNN", "RF")
    }
    return {
        name: {
            instance: sum(
                row[choice if choices is None else choices[instance]]
                for row in costs[instance].values()
            )
            for instance in ids
        }
        for name, choice, choices in (
            ("GNN", None, model_choices["GNN"]), ("RF", None, model_choices["RF"]),
            ("LKH", SOLVER_ORDER.index("LKH"), None),
            ("Concorde", SOLVER_ORDER.index("CONCORDE"), None),
            ("EAX", SOLVER_ORDER.index("EAX"), None),
        )
    }


def paired_table(revision, statistics):
    ids = read_json(revision / "protocol" / "test_ids.json")
    reference_rows = read_json(revision / "public_eval_10s" / "public_reference_tours_v2.json")["rows"]
    references = {row["instance_id"]: row["reference_cost"] for row in reference_rows}
    if len(ids) != 151 or set(ids) != set(references):
        raise ValueError("Expected 151 matched public instances and references")
    pairs = (
        ("GNN", "LKH", "primary"), ("GNN", "RF", "exploratory"),
        ("GNN", "Concorde", "exploratory"), ("GNN", "EAX", "exploratory"),
        ("RF", "LKH", "descriptive"),
    )
    rows = []
    for cutoff in CUTOFFS:
        totals = public_outcomes(revision, cutoff, ids)
        for method_a, method_b, scope in pairs:
            differences = [totals[method_a][instance] - totals[method_b][instance] for instance in ids]
            gaps = [
                100 * difference / (3 * references[instance])
                for instance, difference in zip(ids, differences)
            ]
            interval = bootstrap_interval(gaps) if scope != "descriptive" else ("", "")
            p_value = statistics["primary_inference"][f"{cutoff}s"]["holm_adjusted_p"] if scope == "primary" else ""
            rows.append((
                cutoff, method_a, method_b, fsum(gaps) / len(gaps), *interval,
                sum(value < 0 for value in differences), differences.count(0),
                sum(value > 0 for value in differences), p_value, scope,
            ))
    return rows


def gap(cost, reference):
    return 100 * (cost - reference) / reference


def checkpoint_key(row):
    average = row["conditional_mean_gap_pct"]
    return row["failure_count"], inf if average is None else average, row["epoch"]


def objective_name(candidate):
    parts = candidate.split("_")
    return " + ".join(parts[1:])


def validation_table(revision, evidence):
    ids = read_json(revision / "protocol" / "validation_ids.json")
    with (revision / "protocol" / "development_references.csv").open(newline="", encoding="utf-8") as stream:
        references = {row["instance_id"]: int(row["reference_cost"]) for row in csv.DictReader(stream)}
    if len(ids) != 353 or tuple(evidence["solver_order"]) != SOLVER_ORDER or evidence["model_training_seed"] != 0:
        raise ValueError("Validation evidence does not match the frozen seed-0 protocol")
    lkh_index = SOLVER_ORDER.index("LKH")
    rows = []
    for cutoff in CUTOFFS:
        budget = evidence["budgets"][str(cutoff)]
        cost_by_seed = budget["raw_costs_by_seed"]
        if len(cost_by_seed) != 3 or any(set(costs) != set(ids) for costs in cost_by_seed.values()):
            raise ValueError(f"Expected three validation solver seeds at {cutoff} seconds")
        cases = [(instance, costs[instance]) for costs in cost_by_seed.values() for instance in ids]
        sbs = mean(gap(costs[lkh_index], references[instance]) for instance, costs in cases)
        vbs = mean(gap(min(cost for cost in costs if cost is not None), references[instance]) for instance, costs in cases)

        rankings = []
        for candidate, run in budget["runs"].items():
            if set(run["scores"]) != set(ids):
                raise ValueError(f"Validation score coverage differs for {candidate} at {cutoff} seconds")
            choices = {instance: min(range(len(SOLVER_ORDER)), key=run["scores"][instance].__getitem__) for instance in ids}
            observed = []
            for instance, costs in cases:
                selected_cost = costs[choices[instance]]
                if selected_cost is not None:
                    observed.append(gap(selected_cost, references[instance]))
            best = min(run["epoch_metrics"], key=checkpoint_key)
            failures = len(cases) - len(observed)
            average = mean(observed)
            if (run["best_epoch"], failures, average) != (best["epoch"], best["failure_count"], best["conditional_mean_gap_pct"]):
                raise ValueError(f"Recomputed checkpoint metrics differ for {candidate} at {cutoff} seconds")
            rankings.append((failures, average, candidate, run["best_epoch"], sum(choice == lkh_index for choice in choices.values())))

        for rank, (failures, average, candidate, epoch, lkh_count) in enumerate(sorted(rankings), 1):
            rows.append((cutoff, rank, objective_name(candidate), candidate, epoch, average, lkh_count,
                         len(ids), failures, len(cases), sbs, vbs))
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("generated"))
    parser.add_argument("--validation-evidence", type=Path,
                        default=Path(__file__).with_name("validation_evidence.json"))
    parser.add_argument("--public-statistics", type=Path,
                        help="JSON from the public report. Defaults to the archived statistics.")
    args = parser.parse_args()

    revision = args.data_root / "revision"
    stats_path = args.public_statistics if args.public_statistics is not None else revision / "analysis" / "public_statistics.json"
    paired = paired_table(revision, read_json(stats_path))
    validation = validation_table(revision, read_json(args.validation_evidence))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "table_5_paired_comparisons.csv", TABLE5_COLUMNS, paired)
    write_csv(args.output_dir / "table_A7_validation_rankings.csv", APPENDIX_COLUMNS, validation)
    print(f"Regenerated {len(paired)} paired contrasts and {len(validation)} validation rankings in {args.output_dir}.")


if __name__ == "__main__":
    main()
