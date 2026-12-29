"""Run the frozen Policy C GNN and RF on public geometries."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from time import perf_counter_ns

from configuration_tuning.common import confined, file_hash, json_hash, read_json, write_json
from evaluation_protocol import SOLVER_ORDER, load_frozen_protocol


ROOT = Path(__file__).resolve().parent
GNN_SAMPLE_TENSORS = ("edge_matrix", "edge_values", "node_coords")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_inputs(directory, protocol, cutoff=10):
    selection = read_json(directory / "selection.json")
    selection_digest = selection.pop("sha256")
    ids = protocol["_splits"]["test"]
    require(selection["schema_version"] == "srs_policy_c_public_predictions_v1"
            and json_hash(selection) == selection_digest
            and selection["protocol_sha256"] == protocol["_protocol_sha256"]
            and selection["public_ids_sha256"] == json_hash(ids)
            and selection["cutoff_seconds"] == cutoff and selection["policy"] == "C"
            and selection["model_training_seed"] == 0 and selection["solver_order"] == SOLVER_ORDER,
            f"Public prediction selection does not match the frozen {cutoff}s Policy C inputs.")
    selection["sha256"] = selection_digest

    geometry = {}
    for instance_id in ids:
        meta = protocol["_manifest"][instance_id]
        relative = f"{meta['source_folder']}/{meta['group']}/{instance_id}.tsp"
        path = confined(directory / "public_data", relative)
        require(file_hash(path) == meta["instance_sha256"], f"Public geometry changed: {instance_id}")
        geometry[instance_id] = path

    feature_path = directory / "rf_features.json"
    require(file_hash(feature_path) == selection["rf_feature_cache_sha256"], "Public RF cache hash mismatch.")
    cache = read_json(feature_path)
    names = cache["feature_names"]
    rows = cache["rows"]
    require(cache["schema_version"] == "srs_salesperson_features_v1"
            and cache["extractor_sha256"] == selection["rf"]["feature_extractor_sha256"]
            and names == selection["rf"]["feature_names"] and set(rows) == set(ids),
            "Public RF cache schema or instance coverage differs from the selection record.")
    for instance_id, row in rows.items():
        meta = protocol["_manifest"][instance_id]
        require(row["instance_sha256"] == meta["instance_sha256"]
                and row["geometry_sha256"] == meta["geometry_sha256"] and len(row["features"]) == len(names),
                f"Public RF row does not match the frozen geometry: {instance_id}")
    return selection, geometry, rows


def predict_rf(path, selection, ids, feature_rows):
    import joblib
    import numpy as np
    import sklearn

    identity = selection["rf"]
    require(file_hash(path) == identity["model_sha256"], "RF bundle hash mismatch.")
    require(sklearn.__version__ == identity["scikit_learn"],
            f"RF bundle uses scikit-learn {identity['scikit_learn']}. Found {sklearn.__version__}. "
            "Install the version required by the frozen model.")
    model = joblib.load(path)
    require(model["schema_version"] == "srs_policy_c_rf_model_v1" and model["mode"] == "full"
            and model["cutoff_seconds"] == selection["cutoff_seconds"] and model["solver_order"] == SOLVER_ORDER
            and model["portfolio"]["configuration_table_sha256"] == selection["configuration_table_sha256"]
            and model["portfolio"]["protocol_sha256"] == selection["protocol_sha256"]
            and model["portfolio"]["policy"] == selection["policy"]
            and model["feature_names"] == identity["feature_names"] and len(model["models"]) == len(SOLVER_ORDER),
            "RF bundle does not match the selected portfolio or feature schema.")
    features = np.asarray([feature_rows[i]["features"] for i in ids], dtype=np.float64)
    features[~np.isfinite(features)] = np.nan
    matrix = model["imputer"].transform(features[:, model["keep_mask"]])
    scores = np.column_stack([forest.predict(matrix) for forest in model["models"]])
    print(f"RF predicted {len(ids)} public instances.", flush=True)
    return dict(zip(ids, scores.tolist()))


def load_frozen_gnn(path, selection, device_name, *, cpu_threads=None):
    import torch

    import main as trainer

    identity = selection["gnn"]
    require(file_hash(path) == identity["checkpoint_sha256"], "GNN checkpoint hash mismatch.")
    require(file_hash(ROOT / "main.py") == identity["trainer_sha256"], "GNN trainer source differs from the checkpoint.")
    for name, digest in identity["runtime_modules"].items():
        require(file_hash(confined(ROOT, name)) == digest, f"GNN runtime module changed: {name}")
    if cpu_threads is not None:
        torch.set_num_threads(cpu_threads)
    trainer.seed_everything(selection["model_training_seed"])
    device = trainer.resolve_device(device_name)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = perf_counter_ns()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = payload["config"]
    require(payload["schema_version"] == "gnn_configured_checkpoint_v1"
            and payload["time_limit"] == selection["cutoff_seconds"]
            and payload["train_seed"] == selection["model_training_seed"]
            and payload["best_epoch"] == identity["best_epoch_index"]
            and payload["protocol_sha256"] == selection["protocol_sha256"]
            and payload["split_ids_sha256"]["test"] == selection["test_ids_file_sha256"]
            and config["arguments"]["candidate_id"] == identity["candidate_id"]
            and config["configured_portfolio"]["policy"] == selection["policy"]
            and config["configured_portfolio"]["configuration_table_sha256"] == selection["configuration_table_sha256"],
            "GNN checkpoint identity differs from the selected model.")

    model_config = payload["model_config"]
    neighbors = model_config["num_neighbors"]
    model = trainer.ResidualGatedGCNModel(len(SOLVER_ORDER), model_config["hidden_dim"],
                                        model_config["num_layers"], model_config["mlp_layers"], neighbors)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device).eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return model, device, model_config, perf_counter_ns() - started


def predict_gnn(path, selection, geometry, device_name):
    import torch

    import main as trainer

    model, device, model_config, _ = load_frozen_gnn(path, selection, device_name)
    neighbors = model_config["num_neighbors"]
    records = {i: (str(geometry_path), {"training_eligible": False}) for i, geometry_path in geometry.items()}
    dataset = trainer.TSPDataset([], {}, SOLVER_ORDER, selection["cutoff_seconds"], neighbors,
                                 configured_records=records, include_ineligible=True)
    scores = {}
    with torch.inference_mode():
        for count, index in enumerate(range(len(dataset)), 1):
            sample = dataset[index]
            inputs = [sample[key].unsqueeze(0).to(device) for key in GNN_SAMPLE_TENSORS]
            scores[sample["instance_id"]] = model.predict_scores(*inputs).cpu().tolist()[0]
            if count == 1 or count % 25 == 0 or count == len(dataset):
                print(f"GNN predicted {count}/{len(dataset)} public instances on {device}.", flush=True)
    return scores


def prediction_rows(scores, ids, cutoff):
    require(set(scores) == set(ids), "Prediction IDs differ from the frozen public split.")
    results = []
    for instance_id in ids:
        values = scores[instance_id]
        require(len(values) == len(SOLVER_ORDER) and all(math.isfinite(value) for value in values),
                f"Expected five finite solver scores for {instance_id}.")
        selected = min(range(len(values)), key=values.__getitem__)
        results.append({"instance_id": instance_id, "cutoff_seconds": cutoff, "solver_order": SOLVER_ORDER,
                        "pred_scores": values, "selected_solver": SOLVER_ORDER[selected]})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Extracted public input bundle directory.")
    parser.add_argument("--cutoff", type=int, choices=(10, 60), default=10)
    parser.add_argument("--gnn-checkpoint", type=Path)
    parser.add_argument("--rf-model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="GNN device. RF uses CPU.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), f"Prediction output already exists: {args.output}")

    protocol = load_frozen_protocol()
    selection, geometry, features = load_inputs(args.inputs, protocol, args.cutoff)
    ids = protocol["_splits"]["test"]
    rf_path = args.rf_model or ROOT / selection["rf"]["server_path"]
    gnn_path = args.gnn_checkpoint or ROOT / selection["gnn"]["server_path"]
    rf = predict_rf(rf_path, selection, ids, features)
    gnn = predict_gnn(gnn_path, selection, geometry, args.device)
    cutoff = selection["cutoff_seconds"]
    output = {"schema_version": "srs_policy_c_public_predictions_v1", "selection_sha256": selection["sha256"],
              "public_ids_sha256": selection["public_ids_sha256"], "configuration_table_sha256": selection["configuration_table_sha256"],
              "policy": selection["policy"], "cutoff_seconds": cutoff, "prediction_count_per_model": len(ids),
              "solver_order": SOLVER_ORDER, "training_selected_sbs": selection["training_selected_sbs"],
              "gnn": prediction_rows(gnn, ids, cutoff), "rf": prediction_rows(rf, ids, cutoff)}
    write_json(args.output, output, exclusive=True)
    print(f"Saved {len(ids)} geometry-only predictions per model: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        sys.exit(f"Public prediction failed: {exc}")
