"""Project archived validation runs onto the small set of inputs used in Table A.7."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

RUN_FOLDERS = {
    10: "configured_10s_seed0_20261123",
    60: "configured_60s_seed0_20261125",
}


def read_json(path):
    return json.loads(path.read_bytes())


def project_budget(source, cutoff):
    runs = {}
    shared_costs = None
    source_folder = RUN_FOLDERS[cutoff]
    for file in sorted((source / source_folder).glob("*/validation_predictions_best.json")):
        run = file.parent
        checkpoint = read_json(run / "best_checkpoint.json")
        objective = checkpoint["config"]["arguments"]["candidate_id"]
        if checkpoint["train_seed"] != 0 or checkpoint["time_limit"] != cutoff:
            raise ValueError(f"Unexpected validation run {run.name}")
        if objective in runs:
            raise ValueError(f"Duplicate objective {objective} at {cutoff} seconds")

        # Scores depend on instance geometry. The solver costs vary by solver seed.
        raw = file.read_bytes()
        snapshot = json.loads(raw)
        scores_by_seed = []
        costs = {}
        for seed, rows in snapshot.items():
            costs[seed] = {row["instance_id"]: row["raw_costs"] for row in rows}
            scores = {row["instance_id"]: row["pred_scores"] for row in rows}
            if len(scores) != 353 or len(rows) != len(scores):
                raise ValueError(f"Unexpected validation coverage for {run.name}")
            scores_by_seed.append(scores)
        if len(scores_by_seed) != 3 or any(scores != scores_by_seed[0] for scores in scores_by_seed):
            raise ValueError(f"Unexpected seed dependence of scores for {run.name}")
        if shared_costs is None:
            shared_costs = costs
        elif costs != shared_costs:
            raise ValueError(f"Solver outcomes differ across objectives at {cutoff} seconds")

        history_path = run / "history.json"
        history_raw = history_path.read_bytes()
        epochs = json.loads(history_raw)["validation"]
        epoch_metrics = [
            {
                "epoch": row["epoch"] + 1,
                "failure_count": row["metrics"]["failure_count"],
                "conditional_mean_gap_pct": row["metrics"]["conditional_mean_gap_pct"],
            }
            for row in epochs
        ]
        if [row["epoch"] for row in epoch_metrics] != list(range(1, 31)):
            raise ValueError(f"Unexpected epoch history for {run.name}")
        runs[objective] = {
            "source_run": f"{source_folder}/{run.name}",
            "validation_predictions_sha256": sha256(raw).hexdigest(),
            "history_sha256": sha256(history_raw).hexdigest(),
            "best_epoch": checkpoint["best_epoch"] + 1,
            "epoch_metrics": epoch_metrics,
            "scores": scores_by_seed[0],
        }

    if len(runs) != 15:
        raise ValueError(f"Expected 15 registered objectives at {cutoff} seconds")
    return {"raw_costs_by_seed": shared_costs, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("validation_evidence.json"))
    args = parser.parse_args()
    evidence = {
        "schema": "gnnas-validation-table-1",
        "solver_order": ["CLK", "EAX", "LKH", "MAOS", "CONCORDE"],
        "model_training_seed": 0,
        "budgets": {str(cutoff): project_budget(args.source_root, cutoff) for cutoff in RUN_FOLDERS},
    }
    args.output.write_text(json.dumps(evidence, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
