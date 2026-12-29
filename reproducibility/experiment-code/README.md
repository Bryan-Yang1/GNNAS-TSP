# Revised experiment code

Start with the [paper reporting guide](../revised-paper/README.md) to regenerate the published tables and plots. This directory contains the training, inference, solver configuration, and timing code for the revised 10-second and 60-second Policy C study.

Use the [artifact downloads](../../docs/reproduction-artifacts.md) to run the released pretrained models. The [fresh-compute guide](../../docs/fresh-solver-runs.md) covers solver setup, tuning, label collection, and training on a Linux host you control.

## Code map

| Workflow | Entry points |
| --- | --- |
| Train the GNN and run the objective sweep | [main.py](main.py), [run_configured_sweep.py](run_configured_sweep.py) |
| Train the random forest or generate predictions with frozen models | [run_rf_baseline.py](run_rf_baseline.py), [predict_policy_c_public.py](predict_policy_c_public.py) |
| Configure and qualify the solver portfolio | [configure_solvers.py](configure_solvers.py), [configuration_tuning/](configuration_tuning/), [confirm_parallel.py](confirm_parallel.py) |
| Collect and score public solver runs | [collect_policy_c_public.py](collect_policy_c_public.py), [score_policy_c_public.py](score_policy_c_public.py) |
| Collect and check empirical reference tours | [collect_public_reference_candidates.py](collect_public_reference_candidates.py), [audit_public_reference_candidates.py](audit_public_reference_candidates.py), [public_reference_tours.py](public_reference_tours.py) |
| Benchmark selector latency and replay the total budget | [benchmark_policy_c_selectors.py](benchmark_policy_c_selectors.py), [score_policy_c_total_budget.py](score_policy_c_total_budget.py), [run_policy_c_step7.sh](run_policy_c_step7.sh) |

The revised study used training seed `0` for all 30 GNN development runs, with 15 loss objectives per cutoff. The solver seeds `2000003`, `2000029`, and `2000039` identify repeated solver executions. The locked protocol describes the original study plan. Use the revised study's runs and [supported results](../revised-paper/reference_reports/) for the final analysis.

## Inspect the command-line tools

The following help commands run from this directory using Python 3 on Linux or macOS. Training also imports PyTorch and PyTorch Geometric before showing help.

```bash
python3 -B configure_solvers.py --help
python3 -B run_configured_sweep.py --help
python3 -B predict_policy_c_public.py --help
python3 -B score_policy_c_total_budget.py --help
```

## Use the locked inputs

The scripts check hashes for the protocol, geometries, selected models, and solver evidence. Work from a separate copy and supply the artifacts for your workflow. The [artifact downloads](../../docs/reproduction-artifacts.md) provide the frozen models, the public input assembly commands, and the original solver file indexes. Replaying the original raw runs requires the original solver workspace and evidence.

Run these commands from the repository root to prepare a working copy with the protocol in the location the scripts expect.

```bash
work="$(mktemp -d)"
cp -R reproducibility/experiment-code "$work/experiment-code"
mkdir -p "$work/experiment-code/revision"
cp -R reproducibility/revised-paper/revision/protocol \
  "$work/experiment-code/revision/protocol"
cd "$work/experiment-code"
```

If supplying additional artifacts, use this layout. The model filenames shown here are local filenames passed explicitly to the predictor.

```text
experiment-code/
├── artifacts/
│   └── models/
│       ├── gnn-10s.pth
│       ├── gnn-60s.pth
│       ├── rf-10s.joblib
│       └── rf-60s.joblib
├── public_eval_10s_inputs/
├── public_eval_60s_inputs/
├── cleaned_data/
│   ├── tsp_instances_training/
│   ├── tsp_instances_testing/
│   └── tsp_executions/
├── revision/
│   └── protocol/
└── step4_workspace_concorde_fixed_v3/
    ├── build/
    ├── collections/main/C/
    ├── experiments/main/
    └── prepared/
```

### Generate predictions with the frozen models

The recorded model environment used Python 3.10.18, PyTorch 2.5.1 with CUDA 12.1, PyTorch Geometric 2.6.1, NumPy 2.0.1, scikit-learn 1.7.1, and joblib 1.5.1. Use the PyTorch 2.5.1 build for your platform and install the [remaining inference dependencies](requirements-inference.txt) in the same environment. CPU inference uses the cached RF features in each public input bundle. Fresh RF feature extraction uses R 4.5.1 and `salesperson` 1.0.0.

Follow the [artifact guide](../../docs/reproduction-artifacts.md) to assemble `public_eval_10s_inputs/` and `public_eval_60s_inputs/` under your working directory. Each directory supplies `selection.json`, `public_data/`, and `rf_features.json`. Verify the four selected model files and place them at the paths shown above. Then run from the working directory.

The benchmark maintainers provide the source instances and generation information. The frozen bundles also pin the exact cleaned file bytes and feature cache. [TNM dataset](https://bonndata.uni-bonn.de/dataset.xhtml?persistentId=doi:10.60507/FK2/ESZ1QZ) · [TNM instances and generator](https://www.or.uni-bonn.de/~hougardy/HardTSPInstances.html) · [TSPLIB](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/) · [VLSI](https://www.math.uwaterloo.ca/tsp/vlsi/)

```bash
python -m pip install -r requirements-inference.txt
mkdir -p outputs/predictions
for cutoff in 10 60; do
  python predict_policy_c_public.py \
    --inputs "public_eval_${cutoff}s_inputs" \
    --cutoff "$cutoff" \
    --gnn-checkpoint "artifacts/models/gnn-${cutoff}s.pth" \
    --rf-model "artifacts/models/rf-${cutoff}s.joblib" \
    --device cpu \
    --output "outputs/predictions/public_eval_${cutoff}s_predictions.json"
done
```

Each output has GNN and RF scores and a selected solver for each of the 151 public instances. Compare the selections by instance ID with the published predictions. Runtime and hardware may affect floating-point scores.

### Retrain and rerun solvers

- **GNN sweep.** Obtain the cleaned geometries and the original frozen configuration table, `prepared/tuning_spec.json`, and all eight Policy C label collections under `collections/main/C/` from the same workspace. The trainer checks that their recorded identities agree. On a Linux host with three CUDA GPUs, preview the final 30-job queue with `python run_configured_sweep.py --gpus 0 1 2`. Add `--execute` when the runtime and inputs are available.
- **Random forest.** Use the same cleaned geometries and Policy C workspace. The entry point is `python run_rf_baseline.py --mode full --cutoff 10`. Repeat with `--cutoff 60`. The default feature cache path is `outputs/random_forest/features.json`. To create features, the runtime needs R and the matching `salesperson` package.
- **Solver configuration and execution.** Use a separate Python 3.11 environment with [requirements_step4.txt](requirements_step4.txt), a Linux C/C++ toolchain and JDK, and the original CLK, EAX, LKH, MAOS, Concorde, and compatible QSopt inputs. Supply the third-party source and library paths to `configure_solvers.py build`. The repository contains the experiment adapters but the third-party source trees and compiled executables are separate.
- **Total-budget replay.** It requires the original plans, registries, timing records, and raw run receipts, event streams, and tours. The replay checks the measurement host and CPU for clock comparability. The optional RF hull compatibility helper used for timed feature extraction requires the separately supplied `step7_hull_compat/rf_hull_compat.c` and its license notices. Select the solver environment with `SRS_STEP7_SOLVER_PYTHON` when running the shell launcher.

## Source provenance

The trainer, solver-label module, and protocol reader are exact copies of the frozen sources so the original GNN identity checks can succeed. The public prediction script gives a portable dependency error message. The timing launcher reads `SRS_STEP7_SOLVER_PYTHON` and defaults to the active `python`. The original timing report retains the hashes of the code used for the recorded experiment.
