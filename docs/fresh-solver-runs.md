# Run a new Policy C experiment on your own compute

A new run uses the paper's locked split, solver order, deadlines, and seed schedule. Build and measure on a Linux host you control. The scripts create a new solver registry, configuration table, labels, and models for that host. To regenerate the published numbers from the original saved records, use the [reporting guide](../reproducibility/revised-paper/README.md).

## 1. Prepare a fresh Linux workspace

From a clone of the repository, run the following in Bash. Use an unused directory and keep the workspace and QSopt paths free of whitespace.

```bash
work="$HOME/gnnas-tsp-fresh"
mkdir "$work"
cp -R reproducibility/experiment-code/. "$work/"
mkdir "$work/revision"
cp -R reproducibility/revised-paper/revision/protocol "$work/revision/"
cd "$work"
workspace="$PWD/step4_workspace_local"
data_root="$PWD/cleaned_data"
```

Place the geometry files under `cleaned_data/tsp_instances_training/` and `cleaned_data/tsp_instances_testing/`, preserving the family and file names in `revision/protocol/split_manifest.csv`. The locked hashes identify 1,400 training, 353 validation, and 151 public test instances. Verify that files from the [repository's dataset link](../data/README.md) have the exact geometry hashes before using them. The [artifact download guide](reproduction-artifacts.md) assembles the 151 public geometries. Copy its completed `public_data/tsp_instances_testing/` tree into `cleaned_data/`. Historical solver traces from the dataset are separate from the fresh Policy C labels generated in step 2.

Obtain the compatible source snapshots from the maintainers under their respective terms and place them in a separate directory. The builder expects `concorde/` for Concorde and CLK, `LKH-2.0.9-master/`, `Edge-Assembly-Crossover-master/`, and `MAOS-TSP-master/`. It patches those snapshots and rejects incompatible source layouts. Supply a host-compatible QSopt pair named `qsopt.a` and `qsopt.h`. Install a C/C++ compiler, Make, and a full JDK with development headers. [Concorde and CLK](https://www.math.uwaterloo.ca/tsp/concorde/downloads/downloads.htm) · [LKH](https://keldhelsgaun.github.io/LKH/LKH/) · [EAX](https://github.com/british-sense/Edge-Assembly-Crossover) · [MAOS](https://github.com/wiomax/MAOS-TSP) · [QSopt](https://www.math.uwaterloo.ca/~bico/qsopt/downloads/downloads.htm)

From the fresh working directory, verify all geometry bytes against the locked split.

```bash
python3 - <<'VERIFY'
from pathlib import Path

from evaluation_protocol import load_frozen_protocol, sha256_file

root = Path("cleaned_data")
protocol = load_frozen_protocol()
for instance_id, row in protocol["_manifest"].items():
    path = root / row["source_folder"] / row["group"] / f"{instance_id}.tsp"
    if not path.is_file() or sha256_file(path) != row["instance_sha256"]:
        raise SystemExit(f"Missing or changed geometry: {path}")
print(f"Verified {len(protocol['_manifest'])} geometry files.")
VERIFY
```

## 2. Build, qualify, tune, and collect new labels

Use a single Linux allocation with reserved CPU cores. The build registry and CPU allocation are checked when later stages run. Install the pinned Python 3.11 solver dependencies in their own environment. Replace the source and QSopt paths with your actual paths.

```bash
python3.11 -m venv .venv-solvers
source .venv-solvers/bin/activate
python -m pip install -r requirements_step4.txt

sources=/path/to/solver-sources
qsopt=/path/to/qsopt
step4() {
  local command="$1"
  shift
  python configure_solvers.py "$command" \
    --workspace "$workspace" --data-root "$data_root" "$@"
}

step4 doctor --qsopt-dir "$qsopt" --strict
python configure_solvers.py smac-smoke
python configure_solvers.py smac-model-smoke
step4 prepare
step4 build --source-root "$sources" --qsopt-dir "$qsopt" --jobs 8
step4 qualify --cutoffs 10 60 --panel-size 8
```

After qualification passes, freeze a run on your allocated cores. The paper's recorded tuning configuration used six core-hours per policy cell, eight workers, and a limit of 100,000 trials per phase. Choose the worker count to fit your allocation. A smaller time budget changes the search. The paper's final workspace reused some validated search evidence from earlier builds, while the commands below run the fresh matrix on your host.

```bash
workers=8
step4 freeze-run --run main --budget-hours 6 \
  --workers "$workers" --max-trials 100000
step4 tune --run main
step4 tune --run main --execute
step4 status --run main
step4 confirm --run main
step4 collect --run main --policies C
step4 collect --run main --policies C --execute
```

The two previews show the tuning and collection jobs before execution. Preserve the resulting `prepared/`, `build/registry.json`, `experiments/main/`, `collections/main/C/`, and raw `solver_runs/` and measurement records. The new `prepared/tuning_spec.json` and configuration table are hash-bound to this workspace. The protocol uses optimizer seeds 0, 1, and 2, confirmation solver seeds 1000003, 1000033, and 1000037, and development collection solver seeds 2000003, 2000029, and 2000039. Training labels use the first collection seed. Validation uses all three.

## 3. Train new selectors

Use a separate Python 3.10 environment with PyTorch 2.5.1 and the pinned `requirements-inference.txt` packages. The recorded training environment used Python 3.10.18 and the PyTorch CUDA 12.1 build. Choose the wheel for your host and intended device. [PyTorch 2.5.1 installation options](https://pytorch.org/get-started/previous-versions/#v251)

```bash
deactivate
python3.10 -m venv .venv-models
source .venv-models/bin/activate
torch_build=cu121  # Use cpu for a CPU-only environment.
python -m pip install torch==2.5.1 --index-url "https://download.pytorch.org/whl/$torch_build"
python -m pip install -r requirements-inference.txt
```

For three allocated CUDA GPUs, use the sweep launcher with their three distinct IDs.

```bash
python run_configured_sweep.py --configured-workspace "$workspace" --gpus 0 1 2
python run_configured_sweep.py --configured-workspace "$workspace" --gpus 0 1 2 --execute
```

For one GPU or CPU execution, call `main.py` in development mode once per cutoff and candidate from `revision/protocol/candidates.json`. The production sweep's options are model seed 0, 30 epochs, validation every epoch, and the fixed base configuration from that registry. This example runs one of the 30 cases. Set `--device cuda` if using a CUDA GPU.

```bash
PYTHONHASHSEED=0 python main.py --mode development --device cpu \
  --configured_workspace "$workspace" --configured_run main --data_root "$data_root" \
  --time_limit 60 --train_seed 0 --candidate_id cost_Huber \
  --cost_loss Huber --rank_loss ListNet --loss_weight 1.0 \
  --max_epochs 30 --validate_every 1 --learning_rate 0.001 --decay_rate 1.2 --decay_every 5 \
  --hidden_dim 128 --num_layers 3 --mlp_layers 2 --num_neighbors -1 \
  --node_limit 1000 --rank_method average --no_tour_penalty_factor 1.5
```

Train the RF at each cutoff with its pinned scikit-learn 1.7.1 environment. To reuse the archived features, copy `rf-development-features.json` from the release to `outputs/random_forest/features.json` in the working directory. The runner verifies the cache against the frozen geometries. Fresh feature extraction requires R 4.5.1 with `salesperson` 1.0.0 and `Rscript` on `PATH`. [Artifact downloads](reproduction-artifacts.md)

```bash
for cutoff in 10 60; do
  python run_rf_baseline.py --mode full --cutoff "$cutoff" \
    --workspace "$workspace" --data-root "$data_root"
done
```

Freeze each GNN candidate's best validation checkpoint using failure count first, conditional mean gap second, and earliest epoch for ties. Rank candidates independently for each cutoff by those two metrics and candidate ID for exact ties. The RF runner records its validation choice and identifies the single best solver from training data.

## 4. Evaluate the new selectors

The public evaluation tools need new selection manifests binding your trained models, feature cache, and local configuration table. Assembling these manifests is a manual step. Use `predict_policy_c_public.py --help` and the saved selection schema as the interface when producing those bundles. Freeze the selection from development results before inspecting the public outcomes.

The revised public evaluation also requires the verified reference-tour table and a locally generated Concorde repair qualification. The 60 s selection pins both the reference SHA-256 and the repaired Concorde binary and qualification. The repair scripts validate the regression evidence produced on the same workspace. The available collection entry point is `collect_policy_c_public.py`. Once these local prerequisites exist, its preview validates the inputs before `--execute` starts the 151-instance, three-seed, five-solver measurements. Use `score_policy_c_public.py` for solver-only results.

For the total-budget comparison, record selector timing on the same Linux host and pinned CPU allocation used for new solver runs with `benchmark_policy_c_selectors.py`. Run `score_policy_c_total_budget.py` against those new same-host records. Keep the new raw outcomes, timings, and toolchain details together. Deadline-based search and measured runtime depend on the hardware and software environment.
