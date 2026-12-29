"""GNN timing adapter for the frozen Policy C public selections."""

from pathlib import Path

from evaluation_protocol import SOLVER_ORDER
from predict_policy_c_public import GNN_SAMPLE_TENSORS, load_frozen_gnn, require


class GNNBenchmark:
    def __init__(self, model, device, dataset, geometry, metadata):
        import torch

        self.device = device
        self.dataset = dataset
        self.indices = {instance_id: index for index, (instance_id, _) in enumerate(dataset.instances)}
        require(len(dataset) == len(self.indices) and set(self.indices) == set(geometry),
                "GNN benchmark dataset differs from the verified geometry list.")
        self.torch = torch
        self.metadata = metadata
        self._predict_scores = torch.inference_mode()(model.predict_scores)

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def graph(self, instance_id):
        return self.dataset[self.indices[instance_id]]

    def to_device(self, sample):
        return tuple(sample[key].unsqueeze(0).to(self.device) for key in GNN_SAMPLE_TENSORS)

    def prepare(self, instance_id):
        with self.torch.inference_mode():
            return self.to_device(self.graph(instance_id))

    def model_only(self, prepared):
        return self._predict_scores(*prepared)

    def select(self, instance_id):
        scores = self.model_only(self.prepare(instance_id)).cpu().tolist()[0]
        return SOLVER_ORDER[min(range(len(scores)), key=scores.__getitem__)], scores


def load_gnn_benchmark(checkpoint_path, selection, geometry, device_name="cpu", cpu_threads=1):
    import torch
    import torch_geometric

    import main as trainer

    require(device_name in ("cpu", "cuda"), "GNN timing supports CPU or CUDA.")
    torch.set_num_interop_threads(cpu_threads)
    model, device, model_config, setup_ns = load_frozen_gnn(
        checkpoint_path, selection, device_name, cpu_threads=cpu_threads,
    )
    records = {i: (str(path), {"training_eligible": False}) for i, path in geometry.items()}
    dataset = trainer.TSPDataset([], {}, SOLVER_ORDER, selection["cutoff_seconds"], model_config["num_neighbors"],
                                 configured_records=records, include_ineligible=True)
    parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    metadata = {
        "trainable_parameters": parameters,
        "checkpoint_size_bytes": Path(checkpoint_path).stat().st_size,
        "checkpoint_sha256": selection["gnn"]["checkpoint_sha256"],
        "candidate_id": selection["gnn"]["candidate_id"],
        "best_epoch_index": selection["gnn"]["best_epoch_index"],
        "model_setup_ns": setup_ns,
        "model_setup_scope": "Checkpoint load, model construction, weights, evaluation mode, and device transfer after runtime initialization.",
        "model_only_scope": "Model forward with prepared batch-one tensors on the model device.",
        "selection_scope": "Read TSP geometry, construct graph and tensors, transfer inputs, forward, copy scores to CPU, and choose solver.",
        "torch": str(torch.__version__),
        "torch_geometric": str(torch_geometric.__version__),
        "device": str(device),
        "torch_cpu_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }
    if device.type == "cuda":
        metadata["cuda"] = torch.version.cuda
        metadata["device_name"] = torch.cuda.get_device_name(device)
    return GNNBenchmark(model, device, dataset, geometry, metadata)
