# Download the reproduction artifacts

Start with this guide to regenerate the frozen 10 s and 60 s GNN and random-forest (RF) predictions on your own compute. Use the [reporting guide](../reproducibility/revised-paper/README.md) to regenerate the paper's tables and figures from the saved results. Use the [fresh-compute guide](fresh-solver-runs.md) to configure and train on a new Linux workspace.

## Download

The [versioned GitHub release](https://github.com/Bryan-Yang1/GNNAS-TSP/releases/tag/rerun-artifacts-v1) contains the following files.

| Asset | Contents |
| --- | --- |
| `public-inputs.tar.gz` | Exact TNM geometries and RF feature caches, with selection records bound to the public checkpoints |
| `gnn-10s.pth`, `gnn-60s.pth` | GNN checkpoints with identifying path metadata replaced and tensor storage bytes preserved |
| `rf-10s.joblib`, `rf-60s.joblib` | Original fitted RF model files |
| `rf-development-features.json` | Original RF feature cache for the 1,753 development geometries |
| `MODEL-PROVENANCE.json`, `SHA256SUMS` | Original and public model identities, selection digests, and release file checksums |
| `gnnas-tsp-raw-run-indexes.tar.gz` | Original run and build indexes, available checksums, and an export tool for an authorized operator |

The input assembler downloads 18 TSPLIB and 15 VLSI instances directly from the maintainers, then verifies all 151 geometry files and the RF feature cache for each cutoff. The TNM attribution is in `BENCHMARKS.md` inside the input archive. [TSPLIB](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/) · [VLSI](https://www.math.uwaterloo.ca/tsp/vlsi/) · [TNM](https://doi.org/10.60507/FK2/ESZ1QZ)

## Assemble the frozen inputs

Run the following in Bash from the root of a clone. The setup uses Python 3 with `curl` and `tar`.

```bash
repo="$PWD"
work="$(mktemp -d)"
downloads="$work/downloads"
mkdir -p "$downloads"

release=https://github.com/Bryan-Yang1/GNNAS-TSP/releases/download/rerun-artifacts-v1
for file in public-inputs.tar.gz gnn-10s.pth gnn-60s.pth rf-10s.joblib rf-60s.joblib rf-development-features.json \
  MODEL-PROVENANCE.json gnnas-tsp-raw-run-indexes.tar.gz SHA256SUMS; do
  curl -fL --retry 2 "$release/$file" -o "$downloads/$file" || exit 1
done

(
  cd "$downloads"
  if command -v sha256sum >/dev/null; then
    sha256sum -c SHA256SUMS
  else
    shasum -a 256 -c SHA256SUMS
  fi
) && tar -xzf "$downloads/public-inputs.tar.gz" -C "$work" &&
  python3 "$repo/reproducibility/experiment-code/assemble_public_inputs.py" \
    --input-root "$work"
```

The assembler can use the local files from an extracted `tsp_instances_testing/` directory. Pass its path with `--testing-data` to verify the same hashes. [Historical dataset downloads](../data/README.md)

## Run the frozen models

The study used Python 3.10.18, PyTorch 2.5.1 with CUDA 12.1, PyTorch Geometric 2.6.1, and scikit-learn 1.7.1. On Linux, choose the PyTorch 2.5.1 CPU wheel or the CUDA build supported by your GPU. Use `--device cuda` for GPU inference. [PyTorch 2.5.1 installation options](https://pytorch.org/get-started/previous-versions/#v251)

On Apple silicon, create a CPU environment with Python 3.11 and use the SciPy wheel below. This SciPy version loads on recent macOS releases. [SciPy compatibility issue](https://github.com/scipy/scipy/issues/25635)

```bash
python3.11 -m venv "$work/venv"
source "$work/venv/bin/activate"
python -m pip install torch==2.5.1 scipy==1.17.1
```

With your model environment active, install the remaining inference dependencies and make a working copy of the code with the locked protocol.

```bash
python -m pip install -r "$repo/reproducibility/experiment-code/requirements-inference.txt"
cp -R "$repo/reproducibility/experiment-code" "$work/code"
mkdir -p "$work/code/revision"
cp -R "$repo/reproducibility/revised-paper/revision/protocol" "$work/code/revision/"

device=cpu
for cutoff in 10 60; do
  python "$work/code/predict_policy_c_public.py" \
    --inputs "$work/public_eval_${cutoff}s_inputs" --cutoff "$cutoff" \
    --gnn-checkpoint "$downloads/gnn-${cutoff}s.pth" \
    --rf-model "$downloads/rf-${cutoff}s.joblib" --device "$device" \
    --output "$work/public_eval_${cutoff}s_predictions.json" || exit 1
done
printf 'Prediction files are in %s\n' "$work"
```

The script checks the locked protocol, every input geometry, the feature cache, the model files, and the checkpoint-bound source. Outputs contain five solver scores and one selected solver per model and instance. Compare rows by instance ID and allow for floating-point differences across runtimes. [10 s saved predictions](../reproducibility/revised-paper/revision/public_eval_10s/public_eval_10s_predictions.json) · [60 s saved predictions](../reproducibility/revised-paper/revision/public_eval_60s/concorde_repaired/public_eval_60s_predictions.json)

## New solver runs and the original evidence

The original raw solver receipts, event streams, tours, and registry are held on the experiment server. The release includes their relative indexes and available checksums. The original total-budget replay uses the original solver and selector timing records. Readers running on their own compute should tune, collect, and benchmark together on their Linux host and record its hardware and software versions. [Fresh-compute guide](fresh-solver-runs.md) · [Code and exact replay prerequisites](../reproducibility/experiment-code/README.md)
