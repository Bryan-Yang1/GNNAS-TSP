"""Replot the revised paper's public-performance, solver-choice and latency figures."""

import argparse
import json
from math import isclose
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator


BUDGETS = (10, 60)
SOLVERS = ("CLK", "EAX", "LKH", "MAOS", "CONCORDE")
SIZE_BINS = ("001-100", "101-250", "251-500", "501-750", "751-1000")
METHODS = (
    ("vbs", "VBS (oracle)", "#617289", "D"),
    ("gnn", "GNN", "#235d8c", "o"),
    ("rf", "Random forest", "#ba4c16", "s"),
    ("sbs", "Fixed LKH (SBS)", "#bb1719", "^"),
)
INK = "#202a39"
GRID = "#d7dfe5"
STANDALONE_CONCORDE = "#297b61"


def size_labels(counts):
    labels = ["1–100", "101–250", "251–500", "501–750", "751–1,000"]
    return [f"{label}\n(n={count})" for label, count in zip(labels, counts)]


def tidy_axis(axis):
    axis.grid(axis="y", color=GRID, linewidth=0.65)
    axis.set_axisbelow(True)
    for name in ("top", "right"):
        axis.spines[name].set_visible(False)


def subgroup_figure(report):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.9), sharey=True)
    fig.subplots_adjust(left=0.096, right=0.974, top=0.94, bottom=0.16, wspace=0.12, hspace=0.46)
    for column, cutoff in enumerate(BUDGETS):
        budget = report["budgets"][f"{cutoff}s"]
        solver_only = budget["solver_only"]
        optimum = solver_only["by_reference"]["verified_optimum"]
        campaign = solver_only["by_reference"]["verified_campaign_reference_tour"]
        by_reference = [solver_only["performance"], optimum["performance"], campaign["performance"]]
        reference_axis, size_axis = axes[:, column]
        for offset, (method, _, color, marker) in zip((-.24, -.09, .09, .24), METHODS):
            values = [metrics[method]["mean_gap_pct"] for metrics in by_reference]
            positions = [index + offset for index in range(len(values))]
            reference_axis.vlines(positions, 0, values, color=color, linewidth=0.55, alpha=.47)
            reference_axis.scatter(positions, values, color=color, marker=marker, s=23, zorder=3)
        concorde = budget["standalone_solver_only"]["CONCORDE"]["mean_gap_pct"]
        reference_axis.vlines(0, 0, concorde, color=STANDALONE_CONCORDE, linewidth=0.55, alpha=.47)
        reference_axis.scatter(0, concorde, color=STANDALONE_CONCORDE, marker="x", s=38, zorder=4)
        reference_labels = [
            f"All public\n(n={report['n_instances']})",
            f"Published opt.\n(n={optimum['n_instances']})",
            f"Campaign tour\n(n={campaign['n_instances']})",
        ]
        reference_axis.set_xticks(range(3), reference_labels)
        reference_axis.set_xlim(-.36, 2.36)
        reference_axis.set_title(f"({'ab'[column]}) {cutoff} s solver-only: by reference origin",
                                 loc="left", fontweight="bold")

        by_size = solver_only["by_size"]
        for method, _, color, marker in METHODS:
            values = [by_size[size]["performance"][method]["mean_gap_pct"] for size in SIZE_BINS]
            size_axis.plot(range(len(SIZE_BINS)), values, color=color, marker=marker, markersize=4.5,
                           linestyle=":" if method == "vbs" else "-", linewidth=1.45)
        size_axis.set_xticks(range(len(SIZE_BINS)), size_labels([by_size[size]["n_instances"] for size in SIZE_BINS]))
        size_axis.set_xlabel("Cities per instance")
        size_axis.set_title(f"({'cd'[column]}) {cutoff} s solver-only: by instance size",
                            loc="left", fontweight="bold")
        if cutoff == 60:
            small = by_size[SIZE_BINS[0]]
            small_gap = small["performance"]["gnn"]["mean_gap_pct"]
            size_axis.annotate(f"GNN chooses CLK\non all {small['n_instances']} small cases",
                               xy=(0, small_gap), xytext=(.58, .026), fontsize=8.2, color=METHODS[1][2],
                               arrowprops={"arrowstyle": "->", "color": METHODS[1][2]})
        for axis in (reference_axis, size_axis):
            tidy_axis(axis)
            axis.axhline(0, color=INK, linestyle="--", linewidth=0.55, alpha=.65)
            axis.set_ylim(-.06, .036)
            axis.set_yticks([-.06, -.04, -.02, 0, .02])
        if column == 0:
            reference_axis.set_ylabel("Mean reference gap (%)")
            size_axis.set_ylabel("Mean reference gap (%)")

    legend = [Line2D([], [], color=color, marker=marker, linestyle="none", label=label)
              for _, label, color, marker in METHODS]
    legend.append(Line2D([], [], color=STANDALONE_CONCORDE, marker="x", linestyle="none",
                         label="Fixed Concorde (All)"))
    fig.legend(handles=legend, ncol=len(legend), loc="lower center", bbox_to_anchor=(.5, .025),
               frameon=False, columnspacing=1.35)
    return fig


def selection_figure(report):
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 2.95), sharey=True)
    fig.subplots_adjust(left=.130, right=.880, top=.88, bottom=.13, wspace=.025)
    methods = (("gnn", "GNN"), ("rf", "Random forest"), ("sbs", "Fixed LKH"), ("vbs", "VBS (tie-split)"))
    denominator = report["n_instances"] * len(report["solver_seeds"])
    for index, (cutoff, axis) in enumerate(zip(BUDGETS, axes)):
        counts = report["budgets"][f"{cutoff}s"]["solver_only"]["choice_counts"]
        values = []
        for method, _ in methods:
            key = "fractional_instance_seed_counts" if method == "vbs" else "instance_seed_counts"
            shares = [100 * counts[method][key][solver] / denominator for solver in SOLVERS]
            if not isclose(sum(shares), 100):
                raise ValueError(f"Solver choice shares do not total 100 for {cutoff}s {method}.")
            values.append(shares)
        image = axis.imshow(values, vmin=0, vmax=100, cmap="Blues", aspect="auto")
        for row, shares in enumerate(values):
            for column, share in enumerate(shares):
                axis.text(column, row, f"{share:.1f}", ha="center", va="center",
                          color="white" if share >= 65 else INK,
                          fontweight="bold" if share >= 30 else "normal")
        axis.set_xticks(range(len(SOLVERS)), ["CLK", "EAX", "LKH", "MAOS", "Concorde"])
        axis.set_yticks(range(len(methods)), [label for _, label in methods])
        axis.set_title(f"({'ab'[index]}) {cutoff} s solver cutoff", loc="left", fontweight="bold")
        axis.tick_params(axis="both", length=0, pad=5)
        for spine in axis.spines.values():
            spine.set_visible(False)
    color_axis = fig.add_axes((.900, .17, .012, .67))
    fig.colorbar(image, cax=color_axis, ticks=[0, 25, 50, 75, 100], label="Solver selection share (%)")
    return fig


def latency_figure(report):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), sharey=True)
    fig.subplots_adjust(left=.095, right=.98, bottom=.29, top=.89, wspace=.13)
    for index, (cutoff, axis) in enumerate(zip(BUDGETS, axes)):
        summary = report["budgets"][f"{cutoff}s"]["latency"]
        for method, label, marker, color in (("gnn", "GNN", "o", METHODS[1][2]),
                                             ("rf", "Random forest", "s", METHODS[2][2])):
            for statistic, style, suffix in (("median_ms", "-", "median"), ("p95_ms", "--", "p95")):
                seconds = [summary[size]["methods"][method]["end_to_end"][statistic] / 1000
                           for size in SIZE_BINS]
                axis.plot(range(len(SIZE_BINS)), seconds, linestyle=style, marker=marker, color=color,
                          markersize=4, linewidth=1.5, markerfacecolor="white" if suffix == "p95" else color,
                          label=f"{label} {suffix}")
        axis.set_yscale("log")
        axis.set_ylim(.015, 21)
        axis.set_yticks([.02, .1, .5, 2, 10])
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.yaxis.set_minor_locator(NullLocator())
        axis.set_xticks(range(len(SIZE_BINS)), size_labels([summary[size]["instances"] for size in SIZE_BINS]))
        axis.set_xlabel("Cities per instance")
        axis.set_title(f"({'ab'[index]}) {cutoff} s selector", loc="left", fontweight="bold")
        tidy_axis(axis)
        if cutoff == 10:
            axis.axhline(10, color=METHODS[3][2], linestyle=":", linewidth=1.15)
            axis.text(.06, 12.5, "10 s total budget limit", color=METHODS[3][2], fontweight="bold", fontsize=8.25)
    axes[0].set_ylabel("End-to-end selection time (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .035))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-statistics", type=Path,
                        default=Path("revision/analysis/public_statistics.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.public_statistics.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.75, "text.color": INK,
                         "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.edgecolor": "#8793a2",
                         "xtick.color": "#526474", "ytick.color": "#526474", "pdf.fonttype": 42})
    for filename, draw in (
        ("public_performance_subgroups.pdf", subgroup_figure),
        ("solver_selection_frequency.pdf", selection_figure),
        ("selector_latency_by_size.pdf", latency_figure),
    ):
        figure = draw(report)
        figure.savefig(args.output_dir / filename, metadata={"CreationDate": None, "ModDate": None})
        plt.close(figure)
        print(args.output_dir / filename)


if __name__ == "__main__":
    main()
