"""Regenerate the Step 8 tables and figures from the local experiment records."""

from __future__ import annotations

import argparse
from math import isclose
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter, NullLocator

from build_public_revision_tables import (
    BUDGETS, REPORT_FILES, ROOT, SOLVER_ORDER, budget_sources, make_report, markdown, read_json, require,
    table, write_json,
)
from evaluation_protocol import checkpoint_key, evaluate_predictions, load_frozen_protocol
from run_configured_sweep import verify_completion


VALIDATION_DIRS = {10: "configured_10s_seed0_20261123", 60: "configured_60s_seed0_20261125"}
METRICS = ("failure_count", "conditional_mean_gap_pct", "n_instance_seed_pairs")
METHODS = (("gnn", "GNN"), ("rf", "Random forest"), ("sbs", "Fixed LKH"), ("vbs", "VBS (tie-split)"))
INK = "#20303c"
MUTED = "#526474"
BLUE = "#235d8c"
ORANGE = "#a34e11"


def validation_table():
    protocol = load_frozen_protocol()
    ids = protocol["_splits"]["validation"]
    references = protocol["_development_references"]
    registry_path = Path(protocol["_root"]) / protocol["files"]["candidate_registry"]
    registry = read_json(registry_path)
    candidates = {row["candidate_id"]: row for row in registry["candidates"]}
    epochs = registry["fixed_base_configuration"]["epochs"]
    rows = []
    for cutoff in BUDGETS:
        frozen = read_json(budget_sources(cutoff)["selection"])
        winner = frozen["gnn"]
        runs = {}
        for path in sorted((ROOT / VALIDATION_DIRS[cutoff]).glob("*/completion.json")):
            run = path.parent
            config = read_json(run / "run_config.json")
            arguments = config["arguments"]
            candidate = arguments.get("candidate_id")
            if candidate is None or arguments.get("train_seed") != 0 or arguments.get("time_limit") != cutoff:
                continue
            require(candidate in candidates and candidate not in runs, f"Unexpected validation run {run}.")
            verify_completion(run, {"max_epochs": epochs, "time_limit": cutoff, "train_seed": 0},
                              protocol["_protocol_sha256"])
            portfolio = config["configured_portfolio"]
            require(portfolio["policy"] == "C" and
                    portfolio["configuration_table_sha256"] == frozen["configuration_table_sha256"] and
                    all(arguments.get(key) == value for key, value in candidates[candidate].items()),
                    f"Validation settings differ for {run}.")
            checkpoint = read_json(run / "best_checkpoint.json")
            history = read_json(run / "history.json")["validation"]
            best = min(history, key=lambda entry: (checkpoint_key(entry["metrics"]), entry["epoch"]))
            metrics = checkpoint["validation_metrics"]
            require(len(history) == epochs and checkpoint["config"] == config and
                    best["epoch"] == checkpoint["best_epoch"] and best["metrics"] == metrics,
                    f"Checkpoint selection differs for {run}.")
            predictions = read_json(run / "validation_predictions_best.json")
            require(set(map(int, predictions)) == set(portfolio["validation_solver_seeds"]),
                    f"Validation seeds differ for {run}.")
            results = []
            for seed, predictions_for_seed in predictions.items():
                scored = evaluate_predictions(predictions_for_seed, references, ids)
                saved = metrics["per_solver_seed"][seed]
                results.extend(scored.pop("per_instance"))
                require(scored == saved, f"Validation metrics differ for {run}, solver seed {seed}.")
            gaps = [row["gap_pct"] for row in results if row["gap_pct"] is not None]
            recomputed = (len(results) - len(gaps), mean(gaps) if gaps else None, len(results))
            require(recomputed == tuple(metrics[key] for key in METRICS), f"Combined validation metrics differ for {run}.")
            runs[candidate] = (recomputed[0], recomputed[1], best["epoch"] + 1)

        require(runs.keys() == candidates.keys(), f"Expected {len(candidates)} complete {cutoff}s validation runs.")
        ranking = sorted(runs, key=lambda name: (runs[name][0], runs[name][1] if runs[name][1] is not None else float("inf"), name))
        require(ranking[0] == winner["candidate_id"] and runs[ranking[0]][2] == winner["epoch"],
                f"Validation winner differs from the frozen {cutoff}s public selector.")
        for rank, name in enumerate(ranking, 1):
            failures, gap, epoch = runs[name]
            rows.append((f"{cutoff}s", rank, f"`{name}`", epoch, failures, "NA" if gap is None else f"{gap:.8f}"))
    heading = "# GNN loss objectives on the development validation split\n\n"
    context = ("Each row is the best checkpoint for a registered 30-epoch run at model seed 0. "
               "The table averages empirical-reference gaps over 353 validation instances and three solver seeds. "
               "Checkpoint and objective selection prioritize the count of outcomes without a tour, then the conditional mean gap. "
               "These are development results. Rank 1 at each cutoff determines the GNN carried forward to the public evaluation.\n\n")
    return heading + context + table(("Cutoff", "Rank", "Objective", "Epoch", "Failures / 1,059", "Mean gap (%)"), rows) + "\n"


def selection_figure(report):
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 2.8), sharey=True, layout="constrained")
    images = []
    for index, (cutoff, ax) in enumerate(zip(BUDGETS, axes)):
        counts = report["budgets"][f"{cutoff}s"]["solver_only"]["choice_counts"]
        denominator = report["n_instances"] * len(report["solver_seeds"])
        values = []
        for method, _ in METHODS:
            key = "fractional_instance_seed_counts" if method == "vbs" else "instance_seed_counts"
            values.append([100 * counts[method][key][solver] / denominator for solver in SOLVER_ORDER])
        require(all(isclose(sum(row), 100) for row in values), f"Selection shares do not sum to 100 at {cutoff}s.")
        images.append(ax.imshow(values, vmin=0, vmax=100, cmap="Blues", aspect="auto"))
        for row_index, row in enumerate(values):
            for column, value in enumerate(row):
                ax.text(column, row_index, f"{value:.1f}", ha="center", va="center",
                        color="white" if value >= 65 else INK, fontsize=9)
        ax.set_xticks(range(len(SOLVER_ORDER)), ["Concorde" if s == "CONCORDE" else s for s in SOLVER_ORDER])
        ax.set_yticks(range(len(METHODS)), [label for _, label in METHODS])
        ax.set_title(f"({'ab'[index]}) {cutoff} s solver cutoff", loc="left", pad=9, fontweight="semibold")
        ax.tick_params(axis="both", length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.colorbar(images[0], ax=axes, ticks=[0, 25, 50, 75, 100], label="Share of instance–seed pairs (%)",
                 shrink=0.91, pad=0.025)
    return fig


def latency_figure(report):
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.8), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.29, top=0.89, wspace=0.16)
    for index, (cutoff, ax) in enumerate(zip(BUDGETS, axes)):
        summary = report["budgets"][f"{cutoff}s"]["latency"]
        sizes = [key for key in summary if key != "all"]
        x = range(len(sizes))
        for method, label, marker, color in (("gnn", "GNN", "o", BLUE), ("rf", "Random forest", "s", ORANGE)):
            for statistic, style, description in (("median_ms", "-", "median"), ("p95_ms", "--", "p95")):
                seconds = [summary[size]["methods"][method]["end_to_end"][statistic] / 1000 for size in sizes]
                ax.plot(x, seconds, linestyle=style, marker=marker, color=color, markersize=4.0, linewidth=1.45,
                        markerfacecolor=color if style == "-" else "white", label=f"{label} {description}")
        ax.set_yscale("log")
        ax.set_ylim(0.015, 21)
        ax.set_yticks([0.02, 0.1, 0.5, 2, 10])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        labels = [f"{size.lstrip('0').replace('-', '–')}\n(n={summary[size]['instances']})" for size in sizes]
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_title(f"({'ab'[index]}) {cutoff} s selector", loc="left", fontweight="semibold")
        ax.set_xlabel("Cities per instance")
        ax.grid(axis="y", color="#d7dfe5", linewidth=0.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("End-to-end selection time (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.01))
    return fig


def diagram_canvas(height):
    fig, ax = plt.subplots(figsize=(9.2, height))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    return fig, ax


def diagram_box(ax, x, y, width, height, title, detail, color):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.007,rounding_size=0.02",
                                facecolor=color, edgecolor="#b5c4d0", linewidth=0.9))
    ax.text(x + width / 2, y + height * 0.71, title, ha="center", va="center", weight="semibold", fontsize=9.5)
    ax.text(x + width / 2, y + height * 0.32, detail, ha="center", va="center", fontsize=8.1, linespacing=1.25)


def diagram_arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": MUTED,
                                                     "linewidth": 1.1, "shrinkA": 0, "shrinkB": 0})


def evaluation_figure():
    fig, ax = diagram_canvas(2.65)
    ax.text(0.022, 0.87, "Training, validation and public evaluation at 10 s and 60 s", fontsize=10.5,
            weight="semibold")
    stages = [
        ("Train on 1,400 synthetic instances", "Tune the solver portfolio\nFit GNN objectives and random forests\nChoose the fixed solver", "#edf5fa"),
        ("Validate on 353 synthetic instances", "Score all candidates on shared outcomes\nChoose the GNN objective and checkpoint\nChoose the random-forest settings", "#edf5fa"),
        ("Evaluate on 151 public instances", "Predict from geometry with frozen models\nScore with shared solver outcomes\nCompare quality, failures and latency", "#fcf5eb"),
    ]
    for index, (title, detail, color) in enumerate(stages):
        left = 0.022 + index * 0.325
        diagram_box(ax, left, 0.285, 0.29, 0.46, title, detail, color)
        if index:
            diagram_arrow(ax, (left - 0.026, 0.515), (left - 0.008, 0.515))
    ax.text(0.022, 0.115, "Shared solver portfolio includes CLK, EAX, LKH, MAOS and Concorde", fontsize=8.8, color=MUTED)
    return fig


def model_figure():
    fig, ax = diagram_canvas(3.8)

    nodes = [
        ("TSP graph", "Standardized coordinates\nand edge distances"),
        ("Graph encoder", "TransformerConv\nand ResGatedGCN"),
        ("Attention pooling", "Pool nodes and edges\nand concatenate"),
        ("MLP decoder", "Five solver scores\nfrom a single head"),
        ("Solver choice", "Select the solver\nwith the lowest score"),
    ]
    ax.text(0.022, 0.90, "Prediction", weight="semibold", fontsize=11)
    for index, (title, detail) in enumerate(nodes):
        left = 0.022 + 0.196 * index
        diagram_box(ax, left, 0.55, 0.169, 0.25, title, detail, "#edf5fa")
        if index:
            diagram_arrow(ax, (left - 0.022, 0.675), (left - 0.008, 0.675))

    ax.text(0.022, 0.39, "Training supervision", weight="semibold", fontsize=11)
    training = [
        (0.022, 0.205, "Solver outcomes", "One portfolio and cutoff"),
        (0.264, 0.242, "Cost and rank targets", "Standardized costs and tied ranks"),
        (0.545, 0.273, "Training objective", "Regression, ranking or 50/50 mix"),
    ]
    for left, width, title, detail in training:
        diagram_box(ax, left, 0.075, width, 0.235, title, detail, "#fcf5eb")
    diagram_arrow(ax, (0.236, 0.193), (0.256, 0.193))
    diagram_arrow(ax, (0.514, 0.193), (0.537, 0.193))
    diagram_arrow(ax, (0.695, 0.54), (0.695, 0.32))
    ax.text(0.709, 0.42, "Predicted\nscores", va="center", fontsize=8.1, color=MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    report = make_report()
    validation = validation_table()
    figures = args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / REPORT_FILES[0], report)
    (args.output_dir / REPORT_FILES[1]).write_text(markdown(report), encoding="utf-8")
    (args.output_dir / "VALIDATION_OBJECTIVES.md").write_text(validation, encoding="utf-8")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    for name, figure in (("solver_selection_frequency", selection_figure(report)),
                         ("selector_latency_by_size", latency_figure(report)),
                         ("evaluation_workflow", evaluation_figure()),
                         ("model_score_pipeline", model_figure())):
        figure.savefig(figures / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        plt.close(figure)
    print(f"Verified both budgets and regenerated Step 8 tables and figures in {args.output_dir.resolve()}.")


if __name__ == "__main__":
    main()
