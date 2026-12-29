"""Shared, loss-independent labels from original-scale solver measurements.

All raw cost arithmetic uses Python binary64 floats. Only the final normalized
model targets are rounded to float32. Penalties are separate training values;
an absent recorded incumbent remains null in the raw data. No completion,
feasibility, optimality, or target-reaching claim is inferred from these logs.
"""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path


SOLVER_ORDER = ("CLK", "EAX", "LKH", "MAOS", "CONCORDE")
SCHEMA_VERSION = "solver_labels_v2"
NORMALIZATION_EPSILON = 1e-8
TIE_ABSOLUTE_TOLERANCE = 0.0  # Audited EUC_2D/CEIL_2D/ATT/GEO tour costs are integers.
VALID_TRACE_STATUS = "readable_timed_trace"


def _float32(value: float) -> float:
    return struct.unpack("!f", struct.pack("!f", value))[0]


def cost_ranks(costs, method="average") -> list[float]:
    """Cost-only tied ranks; never separate equal tour lengths by trace time."""
    if method not in {"average", "dense", "max"}:
        raise ValueError("rank method must be average, dense, or max")
    values = [float(value) for value in costs]
    if not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Rank inputs must be finite nonnegative costs")
    result = [0.0] * len(values)
    order = sorted(range(len(values)), key=values.__getitem__)
    position = 0
    dense_rank = 1
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        rank = (position + 1 + end) / 2 if method == "average" else (end if method == "max" else dense_rank)
        for index in order[position:end]:
            result[index] = float(rank)
        position = end
        dense_rank += 1
    return result


def standardized_costs(costs) -> dict:
    """Stable population z-scores, with exact zero for constant input vectors.

    Centering offsets around the first value before fsum avoids losing small
    within-instance differences when computing a mean of large tour lengths.
    No tolerance converts different integer objective values into ties.
    """
    values = [float(value) for value in costs]
    if not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Normalization inputs must be finite nonnegative costs")
    anchor = values[0]
    offsets = [value - anchor for value in values]
    mean_offset = math.fsum(offsets) / len(values)
    centered = [offset - mean_offset for offset in offsets]
    equal = all(value == anchor for value in values)
    scale = max(abs(value) for value in centered)
    # A scaled sum of squares avoids overflow even for finite large values.
    std = 0.0 if scale == 0.0 else scale * math.sqrt(math.fsum((v / scale) ** 2 for v in centered) / len(values))
    denominator = std + NORMALIZATION_EPSILON
    scores64 = [0.0] * len(values) if equal else [value / denominator for value in centered]
    scores32 = [_float32(value) for value in scores64]
    collapsed_pairs = sum(values[i] != values[j] and scores32[i] == scores32[j] for i in range(len(values)) for j in range(i + 1, len(values)))
    return {
        "label_costs": scores32,
        "normalized_costs_float64": scores64,
        "normalization": {
            "mean": anchor + mean_offset,
            "std": std,
            "epsilon": NORMALIZATION_EPSILON,
            "zero_variance": equal,
            "arithmetic": "binary64_centered_offsets_fsum_population_std",
            "target_dtype": "float32",
            "tie_absolute_tolerance": TIE_ABSOLUTE_TOLERANCE,
            "float32_collapsed_distinct_cost_pairs": collapsed_pairs,
        },
    }


def read_trace_at_cutoffs(path, cutoffs) -> dict[float, dict]:
    """Read a cleaned trace once, exposing observations without inventing data."""
    path = Path(path)
    cutoffs = sorted(set(float(value) for value in cutoffs))
    if not cutoffs or any(not math.isfinite(value) or value <= 0 for value in cutoffs):
        raise ValueError("Cutoffs must be finite positive seconds")
    snapshots = {cutoff: {"raw_cost": None, "incumbent_first_time": None, "last_observation_time_by_cutoff": None} for cutoff in cutoffs}
    source_sha = None
    event_count = 0
    first_time = last_time = last_cost = None
    errors = []
    status = VALID_TRACE_STATUS
    try:
        raw = path.read_bytes()
        source_sha = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8")
        for line_number, line in enumerate(text.splitlines(), 1):
            parts = line.strip().split()
            if not parts:
                continue
            try:
                cost = float(parts[0])
            except ValueError:
                if "Exception" in line or "Traceback (most recent call last)" in line:
                    errors.append({"line": line_number, "reason": "trace_exception"})
                continue
            try:
                if len(parts) != 2:
                    raise ValueError("numeric event must have cost and time")
                runtime = float(parts[1])
                if not math.isfinite(cost) or not math.isfinite(runtime) or cost < 0 or runtime < 0:
                    raise ValueError("non-finite or negative event")
                if not cost.is_integer():
                    raise ValueError("audited TSPLIB tour costs must be integer-valued")
                if last_time is not None and runtime < last_time:
                    raise ValueError("timestamp regression; use the audited cleaned trace")
                if last_cost is not None and cost > last_cost:
                    raise ValueError("incumbent cost increases")
            except ValueError as error:
                errors.append({"line": line_number, "reason": str(error)})
                continue
            event_count += 1
            if first_time is None:
                first_time = runtime
            last_time, last_cost = runtime, cost
            for cutoff in cutoffs:
                if runtime <= cutoff:
                    observation = snapshots[cutoff]
                    observation["last_observation_time_by_cutoff"] = runtime
                    if observation["raw_cost"] is None or cost < observation["raw_cost"]:
                        observation["raw_cost"] = cost
                        observation["incumbent_first_time"] = runtime
        if errors:
            status = "invalid_trace"
        elif not event_count:
            status = "no_usable_timed_events"
    except FileNotFoundError:
        status = "missing_trace"
    except (OSError, UnicodeDecodeError) as error:
        status = "unreadable_trace"
        errors.append({"line": None, "reason": type(error).__name__})
    result = {}
    for cutoff, snapshot in snapshots.items():
        if status != VALID_TRACE_STATUS:
            snapshot = {"raw_cost": None, "incumbent_first_time": None, "last_observation_time_by_cutoff": None}
        available = snapshot["raw_cost"] is not None
        result[cutoff] = {
            **snapshot,
            "cutoff_seconds": cutoff,
            "has_recorded_incumbent": available,
            "trace_status": status,
            "outcome_status": ("recorded_incumbent" if available else "no_recorded_incumbent_by_cutoff") if status == VALID_TRACE_STATUS else "measurement_unavailable",
            "first_recorded_incumbent_time": first_time,
            "trace_last_event_time": last_time,
            "trace_event_count": event_count,
            "completion_status": "unknown_from_incumbent_trace",
            "target_status": "not_evaluated",
            "time_to_target": None,
            "source_path": str(path.resolve()),
            "trace_sha256": source_sha,
            "measurement_errors": errors[:10],
        }
    return result


def make_label_record(observations, *, instance_id=None, solver_order=SOLVER_ORDER, rank_method="average", penalty_factor=1.5) -> dict:
    """Derive training-only costs, targets, and ranks without changing raw data."""
    if len(observations) != len(solver_order):
        raise ValueError("One observation is required for each solver")
    if not math.isfinite(penalty_factor) or penalty_factor <= 1:
        raise ValueError("No-tour training penalty factor must be finite and greater than 1")
    if rank_method not in {"average", "dense", "max"}:
        raise ValueError("Unsupported tie-aware rank method")
    cutoffs = {o["cutoff_seconds"] for o in observations}
    if len(cutoffs) != 1:
        raise ValueError("Solver observations must share a cutoff")
    raw_costs = [o["raw_cost"] for o in observations]
    raw_runtimes = [o["incumbent_first_time"] for o in observations]
    finite = [value for value in raw_costs if value is not None]
    measurements_valid = all(o["trace_status"] == VALID_TRACE_STATUS for o in observations)
    eligible = measurements_valid and bool(finite)
    reason = "eligible" if eligible else ("measurement_unavailable" if not measurements_valid else "no_solver_has_recorded_incumbent")
    training_costs = [None] * len(observations)
    penalty_mask = [False] * len(observations)
    penalty_value = None
    normalized = {"label_costs": [None] * len(observations), "normalized_costs_float64": [None] * len(observations), "normalization": None}
    ranks = [None] * len(observations)
    if eligible:
        maximum = max(finite)
        # Preserve the historical 1.5x rule for normal tour lengths; ensure a
        # strictly worse penalty for valid zero/small integer tour costs too.
        if any(value is None for value in raw_costs):
            penalty_value = max(penalty_factor * maximum, maximum + 1.0)
            if not math.isfinite(penalty_value) or penalty_value <= maximum:
                raise ValueError("Training penalty is not representable above finite costs")
        penalty_mask = [value is None for value in raw_costs]
        training_costs = [penalty_value if value is None else value for value in raw_costs]
        normalized = standardized_costs(training_costs)
        ranks = cost_ranks(training_costs, rank_method)
    return {
        "schema_version": SCHEMA_VERSION,
        "instance_id": instance_id,
        "solver_order": list(solver_order),
        "cutoff_seconds": next(iter(cutoffs)),
        "raw_costs": raw_costs,
        "raw_runtimes": raw_runtimes,
        "raw_statuses": [o["outcome_status"] for o in observations],
        "training_costs": training_costs,
        "penalty_mask": penalty_mask,
        "penalty_value": penalty_value,
        "penalty_policy": {"role": "training_only", "factor": penalty_factor, "rule": "max(factor * worst_recorded_cost, worst_recorded_cost + 1)", "not_an_observed_tour_cost": True},
        "rank_method": rank_method,
        "rank_tie_break": "cost_only_no_runtime_tiebreak",
        "label_ranks": ranks,
        "training_eligible": eligible,
        "eligibility_reason": reason,
        **normalized,
        "observations": [{"solver": solver, **o} for solver, o in zip(solver_order, observations)],
    }


def labels_for_instance(instance_id, group, execution_dirs, cutoff, rank_method="average", penalty_factor=1.5) -> dict:
    observations = [read_trace_at_cutoffs(Path(execution_dirs[solver]) / group / f"{instance_id}.tsp.out", [cutoff])[float(cutoff)] for solver in SOLVER_ORDER]
    return make_label_record(observations, instance_id=instance_id, rank_method=rank_method, penalty_factor=penalty_factor)
