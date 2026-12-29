"""Replot the archived solver-only paired contrasts on one order per deadline."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("workspace", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
analysis = args.workspace / "revision"

published = "#367968"
campaign = "#416E93"
random_forest = "#B94D1B"
foreground = "#202A39"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#8793A2",
    "axes.labelcolor": foreground,
    "axes.titlecolor": foreground,
    "xtick.color": foreground,
    "ytick.color": foreground,
    "text.color": foreground,
})

fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.45), sharey=True)
fig.subplots_adjust(left=0.084, right=0.982, bottom=0.235, top=0.88, wspace=0.105)
for cutoff, panel, ax in zip((10, 60), ("a", "b"), axes):
    folder = analysis / f"public_eval_{cutoff}s" / "concorde_repaired"
    with (folder / f"public_eval_{cutoff}s_concorde_repaired_scores.json").open() as source:
        scores = json.load(source)
    comparisons = scores["paired_comparisons"]
    lkh = comparisons["gnn_vs_sbs"]
    rf = comparisons["gnn_vs_rf"]
    gnn_reference = {
        row["instance_id"]: row["reference_kind"]
        for row in scores["per_instance_seed"]["gnn"]
    }

    def gaps(comparison):
        return {
            row["instance_id"]: row["first_minus_second_gap_pp"]
            for row in comparison["per_instance"]
        }

    lkh_gaps = gaps(lkh)
    rf_gaps = gaps(rf)
    assert len(lkh_gaps) == len(rf_gaps) == 151
    assert lkh_gaps.keys() == rf_gaps.keys() == gnn_reference.keys()
    assert math.isclose(mean(lkh_gaps.values()), lkh["mean_gap_difference_pp"])
    assert math.isclose(mean(rf_gaps.values()), rf["mean_gap_difference_pp"])

    order = sorted(lkh_gaps, key=lambda instance: (lkh_gaps[instance], instance))
    ranks = range(1, len(order) + 1)
    lkh_colors = [
        published if gnn_reference[instance] == "verified_optimum" else campaign
        for instance in order
    ]
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D7DFE5", linewidth=0.55)
    ax.axhline(0, color="#455464", linewidth=0.65, zorder=2)
    ax.bar(ranks, [lkh_gaps[instance] for instance in order], width=0.91,
           color=lkh_colors, zorder=3)
    ax.axhline(lkh["mean_gap_difference_pp"], color="#21364E", linestyle="--",
               linewidth=0.8, zorder=4)
    ax.scatter(ranks, [rf_gaps[instance] for instance in order], s=8.2,
               color=random_forest, linewidths=0, alpha=0.95, zorder=5)

    ax.set_xlim(0, len(order) + 1)
    ax.set_ylim(-0.146, 0.158)
    ax.set_xticks([1, 30, 60, 90, 120, 151])
    ax.set_yticks([-0.10, -0.05, 0, 0.05, 0.10, 0.15])
    ax.tick_params(length=3)
    ax.set_title(f"({panel}) {cutoff} s solver-only", loc="left", weight="bold", pad=6)
    ax.set_xlabel("Instance rank by GNN − LKH")

    ci_low, ci_high = scores["primary_gnn_vs_sbs_inference"]["ci_95_gap_difference_pp"]
    counts = lkh["gap_win_tie_loss_incomplete"]
    wins, ties, losses = (counts[key] for key in ("first_better", "tie", "second_better"))
    label = (
        f"GNN − LKH mean: {lkh['mean_gap_difference_pp']:.4f} pp\n"
        f"95% CI [{ci_low:.4f}, {ci_high:.4f}]\n"
        f"Win / tie / loss: {wins} / {ties} / {losses}"
    )
    ax.text(0.028, 0.82, label, transform=ax.transAxes, ha="left", va="top",
            fontsize=7.7, linespacing=1.3, zorder=6,
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "white",
                  "edgecolor": "#B5C2CD", "linewidth": 0.65})

axes[0].set_ylabel("Paired reference-gap difference (pp)")
fig.legend(
    handles=[
        Patch(facecolor=campaign, label="GNN − LKH, campaign tour"),
        Patch(facecolor=published, label="GNN − LKH, published optimum"),
        Line2D([], [], marker="o", markersize=4, linestyle="none",
               color=random_forest, label="GNN − RF"),
    ],
    loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=3, frameon=False,
    handlelength=1.38, handletextpad=0.45, columnspacing=2.1,
)
fig.savefig(args.output, metadata={"Title": "Paired solver-only differences by deadline",
                                  "Author": None, "CreationDate": None})
