# GNNAS-TSP

Graph neural network–based algorithm selection for the Traveling Salesman Problem under fixed time budgets. The selector predicts solver performance for a TSP instance and chooses among CLK, EAX, LKH, MAOS, and Concorde.

## Start here

| What you want to do | Where to go |
| --- | --- |
| Read the revised 10 s and 60 s results | [Public evaluation tables](reproducibility/revised-paper/reference_reports/PUBLIC_RESULTS_TABLES.md) |
| Inspect the paired comparisons and model rankings | [Table 5 CSV](reproducibility/revised-paper/reference_reports/table_5_paired_comparisons.csv) · [Table A.7 CSV](reproducibility/revised-paper/reference_reports/table_A7_validation_rankings.csv) |
| Regenerate the paper tables and plots | [Reporting guide](reproducibility/revised-paper/README.md) · [Paper figures](reproducibility/revised-paper/manuscript/figures/) |
| Download the inputs and reproduce predictions | [Artifact downloads and verification](docs/reproduction-artifacts.md) |
| Configure solvers and train on your own Linux host | [Fresh-compute guide](docs/fresh-solver-runs.md) |
| Inspect training, prediction, and solver evaluation code | [Revised experiment code and runbook](reproducibility/experiment-code/README.md) |
| Run the original experiments | [Original setup and commands](docs/original-experiments.md) · [Data](data/README.md) · [Analysis notebooks](results_analysis/README.md) |

## Rebuild the public results

From a clone of this repository, run the commands below with Python 3. They summarize the archived predictions, solver outcomes, reference tours, selector timings, and total-budget replay records for 151 public instances at each cutoff.

```bash
cd reproducibility/revised-paper
python3 revision/analysis/build_public_revision_tables.py --output-dir rebuilt
python3 scripts/build_final_tables.py --data-root . \
  --public-statistics rebuilt/public_statistics.json \
  --validation-evidence reference_reports/validation_evidence.json \
  --output-dir rebuilt
```

The [reporting guide](reproducibility/revised-paper/README.md) includes checksum and output comparisons, figure commands, and a map from manuscript tables to their inputs. The [artifact guide](docs/reproduction-artifacts.md) has download, input assembly, and inference commands for the frozen models.

## Acknowledgements and license

This project began as part of the Summer Research Scholarship at Duke Kunshan University. See the [MIT License](LICENSE).
