# Revised GNNAS-TSP results

This package accompanies *Graph Neural Network-Based Algorithm Selection for the Traveling Salesman Problem under Fixed Time Budgets*. It reproduces the revised paper's 10 s and 60 s tables and plots from saved evaluation records for the 151 public test instances.

Use the [repository overview](../../README.md) to find the experiment code and documentation.

## Rebuild the tables

Run these commands from `reproducibility/revised-paper/`. Python 3.13.5 was used to verify this package. The table scripts use the Python standard library.

```bash
shasum -a 256 -c SHA256SUMS
python3 -B revision/analysis/build_public_revision_tables.py --output-dir rebuilt
python3 -B scripts/build_final_tables.py --data-root . \
  --public-statistics rebuilt/public_statistics.json \
  --validation-evidence reference_reports/validation_evidence.json \
  --output-dir rebuilt
```

On Linux, `sha256sum -c SHA256SUMS` is equivalent. Compare the rebuilt files with the checked-in references:

```bash
(
  set -e
  for file in PUBLIC_RESULTS_TABLES.md public_statistics.json \
    table_5_paired_comparisons.csv table_A7_validation_rankings.csv; do
    cmp "rebuilt/$file" "reference_reports/$file"
  done
)
```

The first script validates the saved predictions, solver outcomes, public tour references, timing measurements, and total-budget replay before recomputing the public results. The second produces the 10 paired comparisons for Table 5 and the 30 validation rankings for Table A.7.

## Rebuild the plots

Install Matplotlib 3.11.2 in your Python environment, then run these commands after rebuilding the tables.

```bash
python3 -m pip install matplotlib==3.11.2
python3 -B scripts/plot_public_results.py \
  --public-statistics rebuilt/public_statistics.json --output-dir rebuilt/figures
python3 -B scripts/plot_paired_differences.py . rebuilt/figures/paired_gap_distributions.pdf
```

[Submitted PDFs](manuscript/figures/) include the three workflow diagrams and the four experiment plots. The regenerated Figure 5 matched the submitted PDF byte for byte in the verification environment. Figures 4, 6, and 7 regenerate the plotted values with some layout differences.

## Find the evidence

| Manuscript item | Supporting files |
| --- | --- |
| Table 1, dataset and split | [Data manifest](revision/protocol/data_manifest.csv), [split manifest](revision/protocol/split_manifest.csv), and [evaluation protocol](revision/protocol/PROTOCOL.md) |
| Table 2, model and optimization settings | [Candidate specification](revision/protocol/candidates.json), [10 s model configuration](reference_reports/selected_10s_gnn_run_config.json), and [60 s model configuration](reference_reports/selected_60s_gnn_run_config.json) |
| Tables 3, 4, and 6, solver quality and total budgets | [Public results](reference_reports/PUBLIC_RESULTS_TABLES.md), [statistics JSON](reference_reports/public_statistics.json), and [selector timing and replay](revision/timing/public_eval_step7/) |
| Table 5, paired statistics | [Paired comparisons CSV](reference_reports/table_5_paired_comparisons.csv) |
| Table A.7, validation rankings | [Rankings CSV](reference_reports/table_A7_validation_rankings.csv), [validation evidence](reference_reports/validation_evidence.json), and [objective summaries](reference_reports/VALIDATION_OBJECTIVES.md) |
| Table B.8, Policy C configuration | [Frozen solver configuration parameters](step4_workspace_concorde_fixed_v3/experiments/main/confirmation/frozen_configurations.json) and [search spaces](step4_workspace_concorde_fixed_v3/prepared/spaces.json) |
| Tables C.9–C.11, breakdowns, solver seeds, and latency | [Public results](reference_reports/PUBLIC_RESULTS_TABLES.md) and [statistics JSON](reference_reports/public_statistics.json) |
| Figures 4–7 | [Size and reference groups](manuscript/figures/public_performance_subgroups.pdf), [paired gaps](manuscript/figures/paired_gap_distributions.pdf), [solver choice](manuscript/figures/solver_selection_frequency.pdf), and [selector latency](manuscript/figures/selector_latency_by_size.pdf) |

The public results use model-training seed 0. The three solver seeds (2000003, 2000029, and 2000039) are repeated solver runs for the frozen selectors. The validation evidence contains the best-checkpoint scores, solver costs, and epoch metrics from the 30 objective runs.

## Provenance and scope

This public copy replaces the original server root with `${EXPERIMENT_ROOT}` and the machine hostname with `experiment-host`. The source layout beneath the root is retained for traceability. The linked checksums for the sanitized records were rebuilt, including their campaign, selection, plan, prediction, outcome, and timing references. The frozen configuration table keeps the original identity under `source_sha256`. Scientific results and source solver, model, and trace fingerprints were retained.

The reporting commands use saved evidence. The configuration, sweep, and raw collection scripts also need the data, software, checkpoints, and solver traces described in the repository's experiment documentation. The bundled candidate evidence includes generated tour orderings and measured costs for the TNM reference campaign. The input geometries are identified by instance IDs and checksums.
