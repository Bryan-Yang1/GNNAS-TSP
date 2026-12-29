"""Frozen-protocol GNN development and explicitly gated final evaluation."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from datetime import datetime, timezone
import uuid

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch_geometric.nn import TransformerConv, GlobalAttention

from solver_labels import SOLVER_ORDER, cost_ranks, labels_for_instance
from evaluation_protocol import (
    DEFAULT_PROTOCOL_PATH, ProtocolError, load_frozen_protocol, get_reference_map,
    evaluate_predictions, checkpoint_key, verify_split_data, verify_selection_checkpoint,
)

SCRIPT_ROOT = Path(__file__).resolve().parent
MODEL_FIELDS = (
    "hidden_dim", "num_layers", "mlp_layers", "num_neighbors", "node_limit",
    "cost_loss", "rank_loss", "loss_weight", "rank_method", "no_tour_penalty_factor",
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['development', 'test'], default='development')
    parser.add_argument('--protocol', type=str, default=str(DEFAULT_PROTOCOL_PATH))
    parser.add_argument('--checkpoint', type=str)
    parser.add_argument('--reference_table', type=str)
    parser.add_argument('--selection_lock', type=str)
    parser.add_argument('--time_limit', type=float, default=None)
    parser.add_argument('--train_seed', type=int, default=0)
    parser.add_argument('--candidate_id', type=str, default=None)
    parser.add_argument('--num_neighbors', type=int, default=-1)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--mlp_layers', type=int, default=2)
    parser.add_argument('--node_limit', type=int, default=1000)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--decay_rate', type=float, default=1.2)
    parser.add_argument('--max_epochs', type=int, default=30)
    parser.add_argument('--decay_every', type=int, default=5)
    parser.add_argument('--validate_every', type=int, default=1)
    parser.add_argument('--rank_method', choices=['dense', 'max', 'average'], default='average')
    parser.add_argument('--no_tour_penalty_factor', type=float, default=1.5)
    parser.add_argument('--cost_loss', choices=['MSE', 'MAE', 'Huber'], default='MSE')
    parser.add_argument('--rank_loss', choices=['RankNet', 'ListNet', 'LambdaRank'], default='ListNet')
    parser.add_argument('--loss_weight', type=float, default=0.5)
    parser.add_argument('--train_ids_json', type=str)
    parser.add_argument('--valid_ids_json', type=str)
    parser.add_argument('--test_ids_json', type=str)
    parser.add_argument('--data_root', type=str, default=str(SCRIPT_ROOT / 'cleaned_data'))
    parser.add_argument('--configured_workspace', type=str, help='Step 4 workspace with assembled policy C labels')
    parser.add_argument('--configured_run', type=str, default='main')
    parser.add_argument('--instance_training_dir', type=str)
    parser.add_argument('--instance_testing_dir', type=str)
    parser.add_argument('--execution_dir', type=str)
    parser.add_argument('--results_root', type=str)
    parser.add_argument('--results_suffix', type=str, default='')
    parser.add_argument('--run_id', type=str)
    parser.add_argument('--device', choices=['auto', 'cuda', 'mps', 'cpu'], default='auto')
    # Retained only to reject accidental reuse of the old mixed-split interface.
    parser.add_argument('--valid_ratio', type=float)
    parser.add_argument('--auto_train_ratio', type=float)
    parser.add_argument('--split_seed', type=int)
    return parser


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protocol_file(protocol, key):
    return (Path(protocol['_root']) / protocol['files'][key]).resolve()


def seed_everything(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(device_name):
    if device_name == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    if device_name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is not available.')
    if device_name == 'mps' and (not hasattr(torch.backends, 'mps') or not torch.backends.mps.is_available()):
        raise RuntimeError('MPS was requested but is not available.')
    return torch.device(device_name)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def assert_dataset_ids(dataset, expected_ids, role):
    actual = [entry[0] for entry in dataset.instances]
    if len(actual) != len(set(actual)) or set(actual) != set(expected_ids):
        raise ProtocolError(
            f'{role} dataset differs from frozen IDs: '
            f'missing={sorted(set(expected_ids) - set(actual))[:10]}, '
            f'extra={sorted(set(actual) - set(expected_ids))[:10]}'
        )
    if not actual:
        raise ProtocolError(f'{role} dataset is empty')


def load_configured_development(workspace, run_name, data_root, protocol, cutoff):
    """Load verified policy C labels for one cutoff and the frozen development IDs."""
    from configuration_tuning.common import json_hash
    from configuration_tuning.confirmation import load_configurations

    if Path(run_name).name != run_name or run_name in {'.', '..'}:
        raise ProtocolError('configured_run must be a single directory name.')
    if cutoff not in (10, 60) or cutoff not in protocol['primary_budgets_seconds']:
        raise ProtocolError('Configured development requires a frozen 10s or 60s cutoff.')
    workspace, data_root = Path(workspace).resolve(), Path(data_root).resolve()
    try:
        table_path = workspace / 'experiments' / run_name / 'confirmation' / 'frozen_configurations.json'
        table = load_configurations(table_path, verify_evidence=False)
        spec_path = workspace / 'prepared' / 'tuning_spec.json'
        spec = json.loads(spec_path.read_text(encoding='utf-8'))
        seeds = spec['seed_namespaces']['label_collection']
        if (table['protocol_sha256'] != protocol['_protocol_sha256'] or
                table['spec_sha256'] != file_sha256(spec_path) or
                spec['protocol_sha256'] != protocol['_protocol_sha256'] or
                spec['outer_ids'] != protocol['_splits'] or
                len(seeds) != 3 or len(set(seeds)) != 3 or
                any(type(seed) is not int or seed <= 0 for seed in seeds)):
            raise ProtocolError('Configured portfolio differs from the frozen development protocol.')
        portfolio_binding = {key: table[key] for key in ('run_sha256', 'spec_sha256', 'registry_sha256', 'protocol_sha256')}
        portfolio_binding.update(configuration_table_sha256=table['sha256'], policy='C')
        datasets, verified = {}, {}
        for split, split_seeds in (('train', seeds[:1]), ('validation', seeds)):
            ids = protocol['_splits'][split]
            instances = {}
            for instance_id in ids:
                meta = protocol['_manifest'][instance_id]
                relative = f"{meta['source_folder']}/{meta['group']}/{instance_id}.tsp"
                path = (data_root / relative).resolve()
                if not path.is_relative_to(data_root) or file_sha256(path) != meta['instance_sha256']:
                    raise ProtocolError(f'Configured instance payload changed: {instance_id}')
                instances[instance_id] = (path, relative, meta['instance_sha256'])
            datasets[split] = {}
            groups = {}
            for seed in split_seeds:
                root = workspace / 'collections' / run_name / 'C' / split / f'{cutoff:g}s' / f'seed{seed}'
                completion = json.loads((root / 'completion.json').read_text(encoding='utf-8'))
                digest = completion.pop('sha256')
                binding = completion['binding']
                binding_sha256 = json_hash(binding)
                expected = dict(portfolio_binding, split=split, cutoff_seconds=cutoff,
                                solver_seed=seed, instance_ids_sha256=json_hash(ids))
                if (completion['schema_version'] != 'srs_configured_dataset_completion_v3' or
                        digest != json_hash(completion) or binding != expected or
                        completion['instance_count'] != len(ids)):
                    raise ProtocolError(f'Invalid configured dataset completion: {root}')
                hashes = completion['artifact_sha256']
                manifest_path, labels_path = root / 'dataset_manifest.json', root / 'labels.jsonl'
                for path in (manifest_path, labels_path):
                    if file_sha256(path) != hashes[path.name]:
                        raise ProtocolError(f'Configured dataset artifact changed: {path}')
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                if (manifest['schema_version'] != 'srs_configured_dataset_manifest_v3' or
                        json_hash(manifest['binding']) != binding_sha256 or manifest['instance_ids'] != ids or
                        manifest['instance_count'] != len(ids) or manifest['solver_order'] != list(SOLVER_ORDER) or
                        manifest['public_outcomes_used'] is not False):
                    raise ProtocolError(f'Configured dataset manifest differs from the frozen split: {root}')
                records = {}
                with labels_path.open(encoding='utf-8') as labels:
                    for line in labels:
                        row = json.loads(line)
                        i = row['instance_id']
                        if i not in instances or i in records:
                            raise ProtocolError(f'Unexpected/duplicate configured label: {i}')
                        path, relative, instance_hash = instances[i]
                        if (row['schema_version'] != 'solver_labels_configured_v3' or
                                row['collection_binding_sha256'] != binding_sha256 or
                                row['instance_relative_path'] != relative or row['instance_sha256'] != instance_hash or
                                row['split'] != split or row['policy_id'] != 'C' or row['solver_seed'] != seed or
                                row['cutoff_seconds'] != cutoff or row['solver_order'] != list(SOLVER_ORDER) or
                                row['reference_cost'] != protocol['_development_references'][i]['reference_cost'] or
                                row['rank_method'] != protocol['rank_method'] or
                                row['penalty_policy']['factor'] != protocol['training_penalty_factor']):
                            raise ProtocolError(f'Configured label identity differs: {i} in {root}')
                        records[i] = (str(path), row)
                if set(records) != set(ids):
                    raise ProtocolError(f'Incomplete configured label coverage: {root}')
                datasets[split][seed] = records
                groups[str(seed)] = {'completion_sha256': digest, 'manifest_sha256': hashes[manifest_path.name],
                                     'labels_sha256': hashes[labels_path.name],
                                     'ineligible_label_ids': [i for i in ids if not records[i][1]['training_eligible']]}
            verified[split] = {'instances_verified': len(ids), 'groups_by_solver_seed': groups}
        return datasets, verified, dict(portfolio_binding, workspace=str(workspace), run=run_name,
                                         training_solver_seed=seeds[0], validation_solver_seeds=seeds)
    except ProtocolError:
        raise
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ProtocolError(f'Cannot load configured development datasets: {exc}') from exc


def save_predictions(predictions, epoch):
    pred_path = os.path.join(results_dir, f'predictions_epoch{epoch + 1}.json')
    with open(pred_path, 'w') as stream:
        json.dump(predictions, stream, indent=2, allow_nan=False)


def model_config(args):
    return {key: getattr(args, key) for key in MODEL_FIELDS}


def validate_options(args, protocol):
    if args.valid_ratio is not None or args.auto_train_ratio is not None:
        raise ProtocolError('Frozen protocol requires explicit splits; ratio/mixed splits are disabled.')
    if args.split_seed is not None and args.split_seed != protocol['split_seed']:
        raise ProtocolError('The frozen split seed cannot be changed.')
    if args.train_seed not in protocol['training_seeds']:
        raise ProtocolError('Training seed must be one of the frozen training_seeds.')
    budgets = protocol['primary_budgets_seconds'] + protocol['supplementary_budgets_seconds']
    if args.time_limit not in budgets:
        raise ProtocolError(f'Budget must be one of {budgets}.')
    for option, expected in [
        ('node_limit', protocol['node_limit']), ('rank_method', protocol['rank_method']),
        ('no_tour_penalty_factor', protocol['training_penalty_factor']),
    ]:
        if getattr(args, option) != expected:
            raise ProtocolError(f'{option} must equal the frozen value {expected!r}.')
    if not math.isfinite(args.no_tour_penalty_factor) or args.no_tour_penalty_factor <= 1:
        raise ProtocolError('No-tour penalty factor must be finite and greater than one.')
    if args.hidden_dim <= 0 or args.hidden_dim % 2 or min(args.num_layers, args.mlp_layers) < 1:
        raise ProtocolError('Use a positive even hidden_dim and positive layer counts.')
    if args.num_neighbors == 0 or args.num_neighbors < -1:
        raise ProtocolError('num_neighbors must be -1 or positive.')
    if not 0 <= args.loss_weight <= 1:
        raise ProtocolError('loss_weight must be in [0, 1].')
    if min(args.max_epochs, args.decay_every, args.validate_every) < 1:
        raise ProtocolError('Epoch counts and validation intervals must be positive.')
    if not all(math.isfinite(value) and value > 0 for value in [args.learning_rate, args.decay_rate]):
        raise ProtocolError('Learning rate and decay rate must be finite and positive.')
    if tuple(protocol['solver_order']) != tuple(SOLVER_ORDER):
        raise ProtocolError('Frozen solver order differs from model outputs.')
    if args.candidate_id:
        registry = json.loads(protocol_file(protocol, 'candidate_registry').read_text())
        candidate = next((c for c in registry['candidates'] if c['candidate_id'] == args.candidate_id), None)
        if candidate is None or any(getattr(args, key) != candidate[key] for key in ['cost_loss', 'rank_loss', 'loss_weight']):
            raise ProtocolError('candidate_id and requested loss configuration do not match the frozen registry.')


def split_path(protocol, role, override=None):
    key = {'train': 'train_ids', 'validation': 'validation_ids', 'test': 'test_ids'}[role]
    frozen = protocol_file(protocol, key)
    if override is None:
        return frozen
    path = Path(override).expanduser().resolve()
    if json.loads(path.read_text()) != protocol['_splits'][role]:
        raise ProtocolError(f'{role} ID override must exactly match the frozen manifest, including order.')
    return path


def create_run_directory(args):
    suffix = ''.join(c if c.isalnum() or c in '._-' else '_' for c in args.results_suffix)
    label = args.candidate_id or f'{args.cost_loss}_{args.rank_loss}_w{args.loss_weight:g}'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    name = args.run_id or f'{args.mode}_{label}_{args.time_limit:g}s_seed{args.train_seed}_{stamp}_{uuid.uuid4().hex[:8]}{suffix}'
    if Path(name).name != name or name in {'.', '..'}:
        raise ProtocolError('run_id must be a single directory name.')
    destination = Path(args.results_root).expanduser().resolve() / name
    destination.mkdir(parents=True, exist_ok=False)
    return destination


def is_number(s):
    try:
        float(s)
        return True
    except:
        return False

def compute_rank(costs, runtimes=None):
    """Return objective-only tie-aware ranks; runtime is retained for API compatibility."""
    return np.asarray(cost_ranks(costs, method=rank_method), dtype=np.float32)

# --- Cost Loss Functions ---
def mse_loss(y_pred, y_true):
    return F.mse_loss(y_pred, y_true)

def mae_loss(y_pred, y_true):
    return F.l1_loss(y_pred, y_true)

def huber_loss(y_pred, y_true, delta=1.0):
    return F.huber_loss(y_pred, y_true, delta=delta)

# --- Ranking Loss Functions ---
def ranknet_loss(y_pred, y_true_rank):
    """
    RankNet loss: pairwise ranking loss using 0/1 labels
    - y_pred: [B, num_algorithms] predicted scores (lower = better, like cost)
    - y_true_rank: [B, num_algorithms] true ranks (1 = best, lower is better)
    - S_ij = 1 if rank_i < rank_j (i is better), 0 otherwise
    - P_ij = sigmoid(s_i - s_j) = probability that i ranks higher than j
    """
    y_pred = y_pred.squeeze()
    y_true_rank = y_true_rank.squeeze()
    if y_pred.ndim == 1:
        y_pred = y_pred.unsqueeze(0)
        y_true_rank = y_true_rank.unsqueeze(0)
    
    B, n = y_pred.shape
    
    # Compute pairwise score differences (negate since lower is better)
    # When rank_i < rank_j, we want y_pred_i to be smaller, so s_i - s_j should be negative
    # Therefore we use -(y_pred_i - y_pred_j) = y_pred_j - y_pred_i
    pred_diff = -(y_pred.unsqueeze(-1) - y_pred.unsqueeze(-2))  # [B, n, n]
    rank_diff = y_true_rank.unsqueeze(-1) - y_true_rank.unsqueeze(-2)  # [B, n, n]
    
    # S_ij = 1 if rank_i < rank_j (i is better), 0 otherwise
    S_ij = (rank_diff < 0).float()  # [B, n, n]
    
    # P_ij = sigmoid(s_i - s_j) = probability that i ranks higher than j
    P_ij = torch.sigmoid(pred_diff)
    
    # RankNet cross-entropy loss
    loss = -S_ij * torch.log(P_ij + 1e-8) - (1 - S_ij) * torch.log(1 - P_ij + 1e-8)
    
    # Only consider valid pairs (where ranks differ)
    mask = (rank_diff != 0).float()
    loss = (loss * mask).sum() / (mask.sum() + 1e-8)

    return loss

def listnet_loss(y_pred, y_true_cost):
    """
    ListNet loss: learns to match the ranking distribution
    - y_pred: [B, num_algorithms] predicted costs (lower = better)
    - y_true_cost: [B, num_algorithms] true costs (lower = better)
    - Convert both to probability distributions using softmax and compute KL divergence
    - Using cost directly preserves relative differences better than using ranks
    """
    y_pred = y_pred.squeeze()
    y_true_cost = y_true_cost.squeeze()
    if y_pred.ndim == 1:
        y_pred = y_pred.unsqueeze(0)
        y_true_cost = y_true_cost.unsqueeze(0)
    
    # Convert both cost values to probability distributions
    # Use negative values so that lower costs get higher probabilities
    pred_prob = F.softmax(-y_pred, dim=-1)      # lower pred -> higher prob
    true_prob = F.softmax(-y_true_cost, dim=-1) # lower cost -> higher prob
    
    # KL divergence: -sum(true_prob * log(pred_prob))
    return -torch.sum(true_prob * torch.log(pred_prob + 1e-8), dim=-1).mean()

def lambdarank_loss(y_pred, y_true_rank, k=3, sigma=1.0):
    """
    Static true-rank-weighted RankNet surrogate (historical LambdaRank label)
    - y_pred: [B, num_algorithms] predicted scores (lower = better, like cost)
    - y_true_rank: [B, num_algorithms] true ranks (1 = best, lower is better)
    - k: compute gradients based on NDCG@k (only pairs affecting top-k)
    - sigma: temperature parameter for pairwise sigmoid
    """
    y_pred = y_pred.squeeze()
    y_true_rank = y_true_rank.squeeze()
    if y_pred.ndim == 1:
        y_pred = y_pred.unsqueeze(0)
        y_true_rank = y_true_rank.unsqueeze(0)
    
    B, n = y_pred.shape
    device = y_pred.device
    
    # Convert ranks to relevance scores (higher = better)
    rel = (n - y_true_rank + 1.0).to(torch.float32)  # [B, n]
    gains = torch.pow(2.0, rel) - 1.0  # [B, n]
    
    # Compute ideal DCG@k
    gains_sorted, _ = torch.sort(gains, dim=1, descending=True)
    positions = torch.arange(1, n + 1, device=device).float()
    discounts = torch.log2(positions + 1.0)  # [n]
    
    topk = min(k, n)
    idcg = (gains_sorted[:, :topk] / discounts[:topk]).sum(dim=1, keepdim=True)  # [B, 1]
    
    # Compute pairwise differences (negate since lower pred score is better)
    pred_diff = -(y_pred.unsqueeze(-1) - y_pred.unsqueeze(-2))  # [B, n, n]
    rank_diff = y_true_rank.unsqueeze(-1) - y_true_rank.unsqueeze(-2)  # [B, n, n]
    
    # Compute ΔNDCG_ij: the change in NDCG when swapping positions i and j
    # Strict swap-based formulation: ΔDCG = (g_i/d_j + g_j/d_i) - (g_i/d_i + g_j/d_j)
    # Approximate positions by current ranks
    pos_i = y_true_rank.unsqueeze(-1)  # [B, n, 1]
    pos_j = y_true_rank.unsqueeze(-2)  # [B, 1, n]
    discount_i = torch.log2(pos_i + 1.0)  # [B, n, 1]
    discount_j = torch.log2(pos_j + 1.0)  # [B, 1, n]
    
    gains_i = gains.unsqueeze(-1)  # [B, n, 1]
    gains_j = gains.unsqueeze(-2)  # [B, 1, n]
    
    # ΔNDCG = |ΔDCG| / IDCG
    swap_delta = (gains_i / discount_j + gains_j / discount_i) - (gains_i / discount_i + gains_j / discount_j)
    delta_ndcg = torch.abs(swap_delta) / (idcg.unsqueeze(-1) + 1e-8)
    
    # Top-k mask: only consider pairs where at least one is in top-k
    topk_mask_i = (pos_i <= topk).float()  # [B, n, 1]
    topk_mask_j = (pos_j <= topk).float()  # [B, 1, n]
    topk_mask = torch.maximum(topk_mask_i, topk_mask_j)  # [B, n, n]: 1 if i or j in top-k
    
    # S_ij: 1 if i is better than j (rank_i < rank_j)
    S_ij = (rank_diff < 0).float()  # [B, n, n]
    
    # RankNet-style pairwise loss weighted by ΔNDCG
    P_ij = torch.sigmoid(sigma * pred_diff)
    pairwise_loss = -S_ij * torch.log(P_ij + 1e-8) - (1 - S_ij) * torch.log(1 - P_ij + 1e-8)
    
    # Apply ΔNDCG weights, top-k mask, and valid pairs mask
    valid_mask = (rank_diff != 0).float()
    weighted_loss = pairwise_loss * delta_ndcg * topk_mask * valid_mask
    
    loss = weighted_loss.sum() / (valid_mask.sum() + 1e-8)
    return loss

class TSPDataset(Dataset):
    def __init__(self, instance_dirs, execution_dirs, algorithms, time_limit, num_neighbors, filtered_ids_json=None,
                 *, configured_records=None, include_ineligible=False):
        if isinstance(instance_dirs, str):
            instance_dirs = [instance_dirs]

        self.allowed_ids = None
        if filtered_ids_json is not None:
            with open(filtered_ids_json, 'r') as f:
                self.allowed_ids = set(json.load(f))
        self.algorithms = list(algorithms)
        if tuple(self.algorithms) != tuple(SOLVER_ORDER):
            raise ValueError(f"Solver order must match {SOLVER_ORDER}")
        self.instances = []
        self.label_records = {}
        self.time_limit = time_limit
        self.num_neighbors = num_neighbors
        if configured_records is not None:
            self.label_records = {i: row for i, (_, row) in configured_records.items()}
            self.instances = sorted((i, path) for i, (path, row) in configured_records.items()
                                    if include_ineligible or row['training_eligible'])
            print(f'Configured dataset: {len(self.instances)} of {len(configured_records)} instances included')
            return
        skipped_size = 0
        skipped_reasons = {}
        observed_ids = set()

        for inst_dir in instance_dirs:
            for root, _, files in os.walk(inst_dir):
                for file in files:
                    if not file.endswith('.tsp'):
                        continue
                    # Remove only the final suffix; generated IDs can contain '.tsp'.
                    iid = file[:-4]
                    if self.allowed_ids is not None and iid not in self.allowed_ids:
                        continue
                    if iid in observed_ids:
                        raise ValueError(f"Duplicate candidate instance ID: {iid}")
                    observed_ids.add(iid)
                    path = os.path.join(root, file)
                    if len(self._read_coords(path)) > node_limit:
                        skipped_size += 1
                        continue
                    record = labels_for_instance(
                        instance_id=iid,
                        group=os.path.basename(root),
                        execution_dirs=execution_dirs,
                        cutoff=time_limit,
                        rank_method=rank_method,
                        penalty_factor=no_tour_penalty_factor,
                    )
                    self.label_records[iid] = record
                    if not record['training_eligible']:
                        reason = record['eligibility_reason']
                        skipped_reasons[reason] = skipped_reasons.get(reason, 0) + 1
                        continue
                    self.instances.append((iid, path))

        self.instances.sort(key=lambda entry: entry[0])
        print(
            f"Dataset labels: {len(self.instances)} eligible; "
            f"{sum(skipped_reasons.values())} ineligible {skipped_reasons}; "
            f"{skipped_size} above node limit"
        )
        if self.allowed_ids is not None:
            missing_ids = self.allowed_ids - observed_ids
            if missing_ids:
                print(f"Requested instance IDs absent from candidate folders: {len(missing_ids)}")

    def __len__(self):
        return len(self.instances)

    def __getitem__(self, idx):
        instance_id, tsp_path = self.instances[idx]
        coords = self._read_coords(tsp_path)  # V x 2

        # node coords z-score standardization
        coords = np.array(coords, dtype=np.float32)
        coords_mean = coords.mean(axis=0, keepdims=True)
        coords_std = coords.std(axis=0, keepdims=True) + 1e-8
        coords_norm = (coords - coords_mean) / coords_std

        # distance matrix z-score standardization
        diff = coords_norm[:, None, :] - coords_norm[None, :, :]
        dist_matrix = np.linalg.norm(diff, axis=-1)
        dist_mean = dist_matrix.mean()
        dist_std = dist_matrix.std() + 1e-8
        dist_matrix_norm = (dist_matrix - dist_mean) / dist_std

        record = self.label_records[instance_id]

        V = len(coords)
        # adjacency matrix: fully connected or kNN
        if self.num_neighbors == -1:
            adj = np.ones((V, V), dtype=np.int64)
        else:
            adj = np.zeros((V, V), dtype=np.int64)
            dist = dist_matrix.copy()
            np.fill_diagonal(dist, np.inf)
            knn_idx = np.argpartition(dist, self.num_neighbors, axis=-1)[:, :self.num_neighbors]
            for i in range(V):
                adj[i, knn_idx[i]] = 1
            # undirected graph
            adj = np.maximum(adj, adj.T)
        np.fill_diagonal(adj, 2)  # self-loop as 2
        sample = {
            'node_coords': torch.tensor(coords_norm, dtype=torch.float32),
            'edge_matrix': torch.tensor(adj, dtype=torch.long),  # adjacency matrix
            'edge_values': torch.tensor(dist_matrix_norm, dtype=torch.float32),  # standardized distance matrix
            'label_metadata_json': json.dumps(record, allow_nan=False),
            'instance_id': instance_id
        }
        if record['training_eligible']:
            sample['label_cost'] = torch.tensor(record['label_costs'], dtype=torch.float32)
            sample['label_rank'] = torch.tensor(record['label_ranks'], dtype=torch.float32)
        return sample

    def _read_coords(self, tsp_path):
        coords = []
        in_section = False
        with open(tsp_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line == 'NODE_COORD_SECTION':
                    in_section = True
                    continue
                if line == 'EOF':
                    break
                if in_section:
                    parts = line.split()
                    if len(parts) >= 3:
                        coords.append([float(parts[1]), float(parts[2])])
        return coords

    def _compute_dist_matrix(self, coords):
        coords = np.array(coords)
        diff = coords[:, None, :] - coords[None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        return dists

class BatchNormNode(nn.Module):
    def __init__(self, hidden_dim):
        super(BatchNormNode, self).__init__()
        self.batch_norm = nn.BatchNorm1d(hidden_dim, track_running_stats=False)

    def forward(self, x):
        x_trans = x.transpose(1, 2).contiguous() 
        x_trans_bn = self.batch_norm(x_trans)
        x_bn = x_trans_bn.transpose(1, 2).contiguous() 
        return x_bn

class BatchNormEdge(nn.Module):
    def __init__(self, hidden_dim):
        super(BatchNormEdge, self).__init__()
        self.batch_norm = nn.BatchNorm2d(hidden_dim, track_running_stats=False)

    def forward(self, e):
        e_trans = e.transpose(1, 3).contiguous() 
        e_trans_bn = self.batch_norm(e_trans)
        e_bn = e_trans_bn.transpose(1, 3).contiguous() 
        return e_bn
    
class MLP(nn.Module):
    def __init__(self, hidden_dim, output_dim, L=2):
        super(MLP, self).__init__()
        self.L = L
        U = []
        for layer in range(self.L - 1):
            U.append(nn.Linear(hidden_dim, hidden_dim, True))
        self.U = nn.ModuleList(U)
        self.V = nn.Linear(hidden_dim, output_dim, True)

    def forward(self, x):
        Ux = x
        for U_i in self.U:
            Ux = U_i(Ux)  # B x H
            Ux = F.relu(Ux)  # B x H
        y = self.V(Ux)  # B x O
        return y

class NodeFeatures(nn.Module):
    def __init__(self, hidden_dim, aggregation="mean"):
        super(NodeFeatures, self).__init__()
        self.aggregation = aggregation
        self.U = nn.Linear(hidden_dim, hidden_dim, True)
        self.V = nn.Linear(hidden_dim, hidden_dim, True)
    def forward(self, x, edge_gate):
        Ux = self.U(x)  # B x V x H
        Vx = self.V(x)  # B x V x H
        Vx = Vx.unsqueeze(1)  # extend Vx from "B x V x H" to "B x 1 x V x H"
        gateVx = edge_gate * Vx  # B x V x V x H
        if self.aggregation=="mean":
            x_new = Ux + torch.sum(gateVx, dim=2) / (1e-20 + torch.sum(edge_gate, dim=2))  # B x V x H
        elif self.aggregation=="sum":
            x_new = Ux + torch.sum(gateVx, dim=2)  # B x V x H
        return x_new

class EdgeFeatures(nn.Module):
    def __init__(self, hidden_dim):
        super(EdgeFeatures, self).__init__()
        self.U = nn.Linear(hidden_dim, hidden_dim, True)
        self.V = nn.Linear(hidden_dim, hidden_dim, True)

    def forward(self, x, e):
        Ue = self.U(e)
        Vx = self.V(x)
        Wx = Vx.unsqueeze(1)  # extend Vx from "B x V x H" to "B x V x 1 x H"
        Vx = Vx.unsqueeze(2)  # extend Vx from "B x V x H" to "B x 1 x V x H"
        e_new = Ue + Vx + Wx
        return e_new

class ResidualGatedGCNLayer(nn.Module):
    def __init__(self, hidden_dim, aggregation="sum"):
        super(ResidualGatedGCNLayer, self).__init__()
        self.node_feat = NodeFeatures(hidden_dim, aggregation)
        self.edge_feat = EdgeFeatures(hidden_dim)
        self.bn_node = BatchNormNode(hidden_dim)
        self.bn_edge = BatchNormEdge(hidden_dim)

    def forward(self, x, e):
        e_in = e
        x_in = x
        # Edge convolution
        e_tmp = self.edge_feat(x_in, e_in)  # B x V x V x H
        # Compute edge gates
        edge_gate = torch.sigmoid(e_tmp)
        # Node convolution
        x_tmp = self.node_feat(x_in, edge_gate)
        # Batch normalization
        e_tmp = self.bn_edge(e_tmp)
        x_tmp = self.bn_node(x_tmp)
        # ReLU Activation
        e = F.relu(e_tmp)
        x = F.relu(x_tmp)
        # Residual connection
        x_new = x_in + x
        e_new = e_in + e
        return x_new, e_new

class ResidualGatedGCNModel(nn.Module):
    def __init__(self, num_algorithms, hidden_dim, num_layers, mlp_layers, num_neighbors):
        super(ResidualGatedGCNModel, self).__init__()
        self.num_algorithms = num_algorithms
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.mlp_layers = mlp_layers
        self.num_neighbors = num_neighbors
        self.nodes_coord_embedding = TransformerConv(2, self.hidden_dim)
        self.edges_values_embedding = nn.Linear(1, self.hidden_dim // 2, bias=False)
        self.edges_embedding = nn.Embedding(3, self.hidden_dim // 2)
        gcn_layers = []
        for layer in range(self.num_layers):
            gcn_layers.append(ResidualGatedGCNLayer(self.hidden_dim, 'mean'))
        self.gcn_layers = nn.ModuleList(gcn_layers)
        # Global attention pooling for node and edge features
        self.node_pool = GlobalAttention(gate_nn=nn.Sequential(
            nn.Linear(self.hidden_dim, 1)
        ))
        self.edge_pool = GlobalAttention(gate_nn=nn.Sequential(
            nn.Linear(self.hidden_dim, 1)
        ))
        self.mlp = MLP(self.hidden_dim * 2, self.num_algorithms, self.mlp_layers) 

    def forward(self, x_edges, x_edges_values, x_nodes_coord, label_cost, label_rank):
        scores = self.predict_scores(x_edges, x_edges_values, x_nodes_coord)
        return scores, self.supervised_loss(scores, label_cost, label_rank)

    def predict_scores(self, x_edges, x_edges_values, x_nodes_coord):
        # x_edges: (B, V, V) adjacency, x_edges_values: (B, V, V), x_nodes_coord: (B, V, 2)
        node_coords = x_nodes_coord.squeeze(0)  # (V, 2)
        adj = x_edges.squeeze(0)  # (V, V)
        edge_index = adj.nonzero(as_tuple=False).t().contiguous()  # [2, num_edges]
        x = self.nodes_coord_embedding(node_coords, edge_index)
        x = x.unsqueeze(0)  # (1, V, H)
        # edge embedding
        e_vals = self.edges_values_embedding(x_edges_values.unsqueeze(3))  # (B, V, V, H//2)
        e_tags = self.edges_embedding(x_edges)  # (B, V, V, H//2)
        e = torch.cat((e_vals, e_tags), dim=3)  # (B, V, V, H)
        # GCN layers
        for layer in range(self.num_layers):
            x, e = self.gcn_layers[layer](x, e)  # B x V x H, B x V x V x H

        # flatten edge features for pooling: [B, V, V, H] -> [B, V*V, H]
        B, V, _, H = e.shape
        e_flat = e.view(B, V*V, H)
        graph_feature_node = self.node_pool(x)  # [B, H]
        graph_feature_edge = self.edge_pool(e_flat)  # [B, H]
        graph_feature = torch.cat([graph_feature_node, graph_feature_edge], dim=-1)  # [B, 2H]
        return self.mlp(graph_feature).view(-1, self.num_algorithms)

    def supervised_loss(self, y_pred, label_cost, label_rank):
        loss_cost = self.loss_costs(y_pred, label_cost)
        loss_rank = self.loss_rank(y_pred, label_cost, label_rank)
        return loss_weight * loss_cost + (1 - loss_weight) * loss_rank

    def loss_costs(self, y_pred, y_true):
        if cost_loss_type == 'MSE':
            return mse_loss(y_pred, y_true)
        elif cost_loss_type == 'MAE':
            return mae_loss(y_pred, y_true)
        elif cost_loss_type == 'Huber':
            return huber_loss(y_pred, y_true)
        else:
            raise ValueError(f"Unknown cost loss type: {cost_loss_type}")

    def loss_rank(self, y_pred, y_true_cost, y_true_rank):
        if rank_loss_type == 'RankNet':
            return ranknet_loss(y_pred, y_true_rank)
        elif rank_loss_type == 'ListNet':
            return listnet_loss(y_pred, y_true_cost)
        elif rank_loss_type == 'LambdaRank':
            return lambdarank_loss(y_pred, y_true_rank, k=3, sigma=1.0)
        else:
            raise ValueError(f"Unknown rank loss type: {rank_loss_type}")

def train_one_epoch(net, optimizer):
    net.train()
    total = 0.0
    started = time.perf_counter()
    for batch in train_loader:
        optimizer.zero_grad()
        _, loss = net.forward(
            batch['edge_matrix'].to(device), batch['edge_values'].to(device),
            batch['node_coords'].to(device), batch['label_cost'].to(device), batch['label_rank'].to(device),
        )
        loss = loss.mean()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return time.perf_counter() - started, total / len(train_loader)


def validate_one_epoch(net, references, expected_ids):
    net.eval()
    total = 0.0
    predictions = []
    with torch.no_grad():
        for batch in valid_loader:
            label_cost = batch['label_cost'].to(device)
            label_rank = batch['label_rank'].to(device)
            scores, loss = net.forward(
                batch['edge_matrix'].to(device), batch['edge_values'].to(device),
                batch['node_coords'].to(device), label_cost, label_rank,
            )
            total += loss.mean().item()
            values = scores.cpu().numpy()
            for index in range(values.shape[0]):
                predictions.append({
                    **json.loads(batch['label_metadata_json'][index]),
                    'pred_scores': values[index].tolist(), 'pred_costs': values[index].tolist(),
                })
    metrics = evaluate_predictions(predictions, references, expected_ids=expected_ids)
    return total / len(valid_loader), metrics, predictions


def evaluate_configured_predictions(predictions_by_seed, references, expected_ids):
    """Score raw outcomes by seed and aggregate paired outcomes per instance."""
    from statistics import mean

    if len(predictions_by_seed) != 3 or not expected_ids:
        raise ProtocolError('Configured validation requires three solver seeds on one nonempty instance split.')
    per_seed = {}
    by_instance = {i: [] for i in expected_ids}
    for seed, predictions in predictions_by_seed.items():
        metrics = evaluate_predictions(predictions, references, expected_ids=expected_ids)
        for row in metrics.pop('per_instance'):
            by_instance[row['instance_id']].append(row)
        per_seed[seed] = metrics

    rows = []
    gaps, regrets = [], []
    for i, outcomes in by_instance.items():
        if any(row['selected_index'] != outcomes[0]['selected_index'] for row in outcomes):
            raise ProtocolError(f'Configured validation changed the solver choice across seeds: {i}')
        valid_gaps = [row['gap_pct'] for row in outcomes if not row['failure']]
        gaps.extend(valid_gaps)
        regrets.extend(row['vbs_regret_pct'] for row in outcomes if not row['failure'])
        failures = len(outcomes) - len(valid_gaps)
        rows.append({'instance_id': i, 'selected_solver': outcomes[0]['selected_solver'],
                     'failure_count': failures, 'failure_rate': failures / len(outcomes),
                     'conditional_mean_gap_pct': mean(valid_gaps) if valid_gaps else None})
    failures = sum(row['failure_count'] for row in rows)
    n_trials = len(rows) * len(per_seed)
    instance_gaps = [row['conditional_mean_gap_pct'] for row in rows if row['conditional_mean_gap_pct'] is not None]
    return {'n_instances': len(rows), 'n_instance_seed_pairs': n_trials, 'failure_count': failures,
            'failure_rate': failures / n_trials, 'mean_gap_pct': None if failures else mean(gaps),
            'conditional_mean_gap_pct': mean(gaps) if gaps else None,
            'instance_mean_conditional_gap_pct': mean(instance_gaps) if instance_gaps else None,
            'mean_vbs_regret_pct': mean(regrets) if regrets else None,
            'instances_with_any_failure': sum(row['failure_count'] > 0 for row in rows),
            'per_solver_seed': per_seed, 'per_instance': rows}


def validate_configured_epoch(net, references, expected_ids, records_by_seed):
    net.eval()
    core = net.module if hasattr(net, 'module') else net
    scores_by_id, losses = {}, []
    with torch.no_grad():
        for batch in valid_loader:
            scores = core.predict_scores(batch['edge_matrix'].to(device), batch['edge_values'].to(device),
                                         batch['node_coords'].to(device))
            if 'label_cost' in batch:
                loss = core.supervised_loss(scores, batch['label_cost'].to(device), batch['label_rank'].to(device))
                losses.append(loss.mean().item())
            scores_by_id.update(zip(batch['instance_id'], scores.cpu().numpy().tolist()))
    predictions = {
        str(seed): [{**records[i][1], 'pred_scores': scores_by_id[i], 'pred_costs': scores_by_id[i]}
                    for i in expected_ids]
        for seed, records in records_by_seed.items()
    }
    metrics = evaluate_configured_predictions(predictions, references, expected_ids)
    return sum(losses) / len(losses) if losses else None, metrics, predictions


def test(net, save_pred=False, epoch=None):
    # Set evaluation mode
    net.eval()

    # Initialize running data
    running_loss = 0.0
    running_nb_data = 0
    predictions = []

    with torch.no_grad():
        start_test = time.time()
        for batch in test_loader:
            # Convert batch to torch Variables
            x_edges = batch['edge_matrix'].to(device)
            x_edges_values = batch['edge_values'].to(device)
            x_nodes_coord = batch['node_coords'].to(device)
            label_cost = batch['label_cost'].to(device)
            label_rank = batch['label_rank'].to(device)
            # Forward pass
            y_preds, loss = net.forward(x_edges, x_edges_values, x_nodes_coord, label_cost, label_rank)
            loss = loss.mean()

            # Update running data
            running_nb_data += 1
            running_loss += loss.data.item()

            if save_pred:
                # detach and move to cpu for saving
                pred_np = y_preds.cpu().numpy()
                label_cost_np = label_cost.cpu().numpy()
                label_rank_np = label_rank.cpu().numpy()
                for i in range(pred_np.shape[0]):
                    predictions.append({
                        "instance_id": batch["instance_id"][i],
                        "pred_costs": pred_np[i].tolist(),
                        "pred_scores": pred_np[i].tolist(),
                        "label_costs": label_cost_np[i].tolist(),
                        "label_ranks": label_rank_np[i].tolist(),
                        **json.loads(batch["label_metadata_json"][i])
                    })

    loss = running_loss/ running_nb_data

    if save_pred and epoch is not None:
        save_predictions(predictions, epoch)

    return time.time() - start_test, loss

def main(argv=None):
    global time_limit, num_neighbors, hidden_dim, num_layers, mlp_layers, node_limit
    global num_algorithms, rank_method, no_tour_penalty_factor, cost_loss_type, rank_loss_type, loss_weight
    global device, results_dir, train_loader, valid_loader, test_loader
    args = build_parser().parse_args(argv)
    configured = args.configured_workspace is not None
    if configured and args.mode != 'development':
        raise ProtocolError('Configured collections are supported in development mode only.')
    if args.results_root is None:
        args.results_root = str(SCRIPT_ROOT / 'outputs' / ('configured' if configured else 'protocol'))
    protocol = load_frozen_protocol(args.protocol)
    checkpoint = None
    selection_verification = None
    if args.mode == 'test':
        if not args.checkpoint or not args.reference_table or not args.selection_lock:
            raise ProtocolError('Final test requires --checkpoint, --selection_lock, and a verified --reference_table.')
        if args.train_ids_json or args.valid_ids_json:
            raise ProtocolError('Test mode does not accept development split overrides.')
        for key in ['checkpoint', 'reference_table', 'selection_lock']:
            setattr(args, key, str(Path(getattr(args, key)).expanduser().resolve()))
        selection_verification = verify_selection_checkpoint(protocol, args.selection_lock, args.checkpoint)
        checkpoint = torch.load(Path(args.checkpoint).expanduser().resolve(), map_location='cpu', weights_only=True)
        if checkpoint.get('schema_version') != 'gnn_frozen_checkpoint_v1':
            raise ProtocolError('Checkpoint was not produced by the frozen protocol runtime.')
        if checkpoint.get('protocol_sha256') != protocol['_protocol_sha256']:
            raise ProtocolError('Checkpoint belongs to a different frozen protocol.')
        expected_hashes = {role: file_sha256(protocol_file(protocol, key)) for role, key in [
            ('train', 'train_ids'), ('validation', 'validation_ids'), ('test', 'test_ids'),
        ]}
        if checkpoint.get('split_ids_sha256') != expected_hashes:
            raise ProtocolError('Checkpoint split hashes differ from the frozen protocol.')
        if args.time_limit is not None and args.time_limit != checkpoint['time_limit']:
            raise ProtocolError('Requested test budget differs from the checkpoint budget.')
        args.time_limit = checkpoint['time_limit']
        args.train_seed = checkpoint['train_seed']
        for key in MODEL_FIELDS:
            setattr(args, key, checkpoint['model_config'][key])
        args.candidate_id = checkpoint['config']['arguments'].get('candidate_id')
        references = get_reference_map(protocol, role='final', path=args.reference_table)
    else:
        if args.checkpoint or args.reference_table or args.selection_lock or args.test_ids_json:
            raise ProtocolError('Development does not accept a checkpoint, selection lock, final references, or test-ID override.')
        args.time_limit = 60 if args.time_limit is None else args.time_limit
        references = get_reference_map(protocol, role='development')
    validate_options(args, protocol)
    data_root = Path(args.data_root).expanduser().resolve()
    folders = {
        'instance_training_dir': data_root / 'tsp_instances_training',
        'instance_testing_dir': data_root / 'tsp_instances_testing',
        'execution_dir': data_root / 'tsp_executions',
    }
    for key, expected in folders.items():
        requested = getattr(args, key)
        if requested and Path(requested).expanduser().resolve() != expected:
            raise ProtocolError(f'{key} must match --data_root layout so data verification cannot be bypassed.')
        setattr(args, key, str(expected))
    roles = ['test'] if args.mode == 'test' else ['train', 'validation']
    if configured:
        datasets, verified_data, portfolio = load_configured_development(
            args.configured_workspace, args.configured_run, data_root, protocol, args.time_limit,
        )
        args.configured_workspace = portfolio['workspace']
    else:
        verified_data = {role: verify_split_data(protocol, data_root, role) for role in roles}
    paths = {}
    for role in roles:
        override = getattr(args, {'train': 'train_ids_json', 'validation': 'valid_ids_json', 'test': 'test_ids_json'}[role])
        paths[role] = split_path(protocol, role, override)
    seed_everything(args.train_seed)
    device = resolve_device(args.device)
    time_limit, num_neighbors = args.time_limit, args.num_neighbors
    hidden_dim, num_layers, mlp_layers = args.hidden_dim, args.num_layers, args.mlp_layers
    node_limit, num_algorithms = args.node_limit, len(SOLVER_ORDER)
    rank_method, no_tour_penalty_factor = args.rank_method, args.no_tour_penalty_factor
    cost_loss_type, rank_loss_type, loss_weight = args.cost_loss, args.rank_loss, args.loss_weight
    results_dir = str(create_run_directory(args))
    run_config = {
        'schema_version': 'gnn_configured_run_v1' if configured else 'gnn_frozen_run_v1',
        'mode': args.mode, 'arguments': vars(args),
        'protocol_path': protocol['_protocol_path'], 'protocol_sha256': protocol['_protocol_sha256'],
        'split_ids_sha256': {role: file_sha256(protocol_file(protocol, key)) for role, key in [
            ('train', 'train_ids'), ('validation', 'validation_ids'), ('test', 'test_ids'),
        ]},
        'verified_data': verified_data, 'data_root': str(data_root), 'device': str(device),
        'model_config': model_config(args), 'solver_order': list(SOLVER_ORDER),
        'script_path': str(Path(__file__).resolve()), 'script_sha256': file_sha256(__file__),
        'runtime_module_sha256': {name: file_sha256(SCRIPT_ROOT / name) for name in ['solver_labels.py', 'evaluation_protocol.py']},
        'pythonhashseed_environment': os.environ.get('PYTHONHASHSEED'),
        'python_version': sys.version, 'torch_version': str(torch.__version__), 'numpy_version': str(np.__version__),
        'determinism': 'seeded Python/NumPy/Torch/CUDA; deterministic algorithms warn_only; sorted IDs',
        'checkpoint_selection': 'lexicographic selected-no-incumbent count then conditional mean raw reference gap; earliest exact tie',
        'lambda_rank_implementation': 'static true-rank-weighted RankNet surrogate; not prediction-position LambdaRank',
    }
    if configured:
        run_config['configured_portfolio'] = portfolio
        run_config['checkpoint_selection'] = (
            'selected-no-incumbent count across all instance/solver-seed pairs, then conditional mean raw reference gap; '
            'earliest exact tie. Native validation loss uses the first solver seed.'
        )
    if args.mode == 'test':
        run_config['checkpoint_sha256'] = file_sha256(args.checkpoint)
        run_config['reference_table_sha256'] = file_sha256(args.reference_table)
        run_config['selection_lock_sha256'] = file_sha256(args.selection_lock)
        run_config['selection_verification'] = selection_verification
    write_json(Path(results_dir) / 'run_config.json', run_config)
    net = ResidualGatedGCNModel(num_algorithms, hidden_dim, num_layers, mlp_layers, num_neighbors)
    if device.type == 'cuda' and torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)
    net = net.to(device)
    core = net.module if hasattr(net, 'module') else net
    execution_dirs = {solver: str(folders['execution_dir'] / solver) for solver in SOLVER_ORDER}

    if args.mode == 'test':
        core.load_state_dict(checkpoint['model_state_dict'])
        test_dataset = TSPDataset(
            str(folders['instance_testing_dir']), execution_dirs, list(SOLVER_ORDER), time_limit,
            num_neighbors, str(paths['test']),
        )
        assert_dataset_ids(test_dataset, protocol['_splits']['test'], 'test')
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
        epoch = checkpoint['best_epoch']
        elapsed, native_loss = test(net, save_pred=True, epoch=epoch)
        predictions = json.loads((Path(results_dir) / f'predictions_epoch{epoch + 1}.json').read_text())
        metrics = evaluate_predictions(predictions, references, expected_ids=protocol['_splits']['test'])
        write_json(Path(results_dir) / 'test_metrics.json', {**metrics, 'native_loss': native_loss, 'evaluation_wall_seconds': elapsed})
        print(f'Final test completed: {results_dir}')
        return results_dir

    if configured:
        label_seed = portfolio['training_solver_seed']
        train_records = datasets['train'][label_seed]
        valid_records = datasets['validation']
        train_dataset = TSPDataset([], {}, list(SOLVER_ORDER), time_limit, num_neighbors,
                                   configured_records=train_records)
        valid_dataset = TSPDataset([], {}, list(SOLVER_ORDER), time_limit, num_neighbors,
                                   configured_records=valid_records[label_seed], include_ineligible=True)
        assert_dataset_ids(train_dataset, [i for i, (_, row) in train_records.items() if row['training_eligible']], 'train')
    else:
        # Source training files supply both development partitions.
        train_dataset = TSPDataset(
            str(folders['instance_training_dir']), execution_dirs, list(SOLVER_ORDER), time_limit,
            num_neighbors, str(paths['train']),
        )
        valid_dataset = TSPDataset(
            str(folders['instance_training_dir']), execution_dirs, list(SOLVER_ORDER), time_limit,
            num_neighbors, str(paths['validation']),
        )
        assert_dataset_ids(train_dataset, protocol['_splits']['train'], 'train')
    assert_dataset_ids(valid_dataset, protocol['_splits']['validation'], 'validation')
    generator = torch.Generator().manual_seed(args.train_seed)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, generator=generator)
    valid_loader = DataLoader(valid_dataset, batch_size=1, shuffle=False)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.learning_rate)
    best_key = None
    history = {'train': [], 'validation': []}
    for epoch in range(args.max_epochs):
        elapsed, train_loss = train_one_epoch(net, optimizer)
        history['train'].append({'epoch': epoch, 'native_loss': train_loss, 'wall_seconds': elapsed})
        if epoch % args.decay_every == 0 and epoch > 0:
            for group in optimizer.param_groups:
                group['lr'] /= args.decay_rate
        if epoch % args.validate_every == 0 or epoch == args.max_epochs - 1:
            if configured:
                valid_loss, metrics, predictions = validate_configured_epoch(net, references, protocol['_splits']['validation'], valid_records)
            else:
                valid_loss, metrics, predictions = validate_one_epoch(net, references, protocol['_splits']['validation'])
            key = checkpoint_key(metrics)
            improved = best_key is None or key < best_key
            history['validation'].append({'epoch': epoch, 'native_loss': valid_loss, 'metrics': metrics, 'improved': improved})
            if improved:
                best_key = key
                payload = {
                    'schema_version': 'gnn_configured_checkpoint_v1' if configured else 'gnn_frozen_checkpoint_v1',
                    'model_state_dict': core.state_dict(),
                    'model_config': model_config(args), 'config': run_config,
                    'protocol_sha256': protocol['_protocol_sha256'], 'split_ids_sha256': run_config['split_ids_sha256'],
                    'train_seed': args.train_seed, 'time_limit': time_limit, 'best_epoch': epoch,
                    'validation_metrics': metrics,
                }
                torch.save(payload, Path(results_dir) / 'best_checkpoint.pth')
                write_json(Path(results_dir) / 'best_checkpoint.json', {key: value for key, value in payload.items() if key != 'model_state_dict'})
                write_json(Path(results_dir) / 'validation_predictions_best.json', predictions)
            loss_text = 'unavailable' if valid_loss is None else f'{valid_loss:.6g}'
            print(f'Epoch {epoch + 1}: train_loss={train_loss:.6g}, validation_loss={loss_text}, selection={key}, best={improved}')
        write_json(Path(results_dir) / 'history.json', history)
    write_json(Path(results_dir) / 'completion.json', {
        'schema_version': 'gnn_configured_development_completion_v1' if configured else 'gnn_development_completion_v1',
        'mode': 'development',
        'protocol_sha256': protocol['_protocol_sha256'], 'train_seed': args.train_seed,
        'time_limit': time_limit, 'epochs_completed': len(history['train']),
        'max_epochs': args.max_epochs, 'checkpoint_file': 'best_checkpoint.pth',
        'checkpoint_sha256': file_sha256(Path(results_dir) / 'best_checkpoint.pth'),
        'run_config_sha256': file_sha256(Path(results_dir) / 'run_config.json'),
        'history_sha256': file_sha256(Path(results_dir) / 'history.json'),
    })
    print(f'Development completed without test evaluation: {results_dir}')
    return results_dir


if __name__ == '__main__':
    main()
