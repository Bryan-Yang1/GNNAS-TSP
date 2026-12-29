"""Small portable primitives shared by the configuration experiment."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

SOLVERS = ("CLK", "EAX", "LKH", "MAOS", "CONCORDE")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ConfigurationError(ValueError):
    pass


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def plain_configuration(config):
    """ConfigSpace/NumPy scalar values become portable Python scalar parameters."""
    values = {key: (value.item() if type(value).__module__.startswith("numpy") and hasattr(value, "item") else value)
              for key, value in dict(config).items()}
    json.dumps(values, allow_nan=False)  # Reject arrays, custom objects and nonfinite values.
    return values


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(payload)
        return
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def tree_manifest(root):
    root = Path(root).resolve()
    return {str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.name != ".DS_Store" and "__pycache__" not in p.parts and ".git" not in p.parts}


def module_identity():
    root = Path(__file__).resolve().parent
    manifest = tree_manifest(root)
    for name in ("configure_solvers.py", "evaluation_protocol.py", "solver_labels.py", "requirements_step4.txt"):
        path = PROJECT_ROOT / name
        if path.is_file():
            manifest[f"@root/{name}"] = file_hash(path)
    return {"sha256": json_hash(manifest), "files": manifest}


def confined(root, relative):
    root = Path(root).resolve()
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root):
        raise ConfigurationError(f"Path escapes root: {relative}")
    return candidate


def read_instance(path):
    """Read coordinates without changing TSPLIB rounding or original node order."""
    path = Path(path)
    headers, coords, started = {}, [], False
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line == "EOF":
            break
        if line == "NODE_COORD_SECTION":
            started = True
            continue
        if started:
            fields = line.split()
            if len(fields) != 3:
                raise ConfigurationError(f"Invalid coordinate line in {path}: {line}")
            try:
                node, x, y = int(fields[0]), float(fields[1]), float(fields[2])
            except ValueError as exc:
                raise ConfigurationError(f"Invalid coordinates: {path}") from exc
            if not math.isfinite(x) or not math.isfinite(y):
                raise ConfigurationError(f"Non-finite coordinates: {path}")
            coords.append((node, x, y))
        else:
            if ":" in line:
                key, value = line.split(":", 1)
            else:
                fields = line.split(maxsplit=1)
                if len(fields) != 2:
                    continue
                key, value = fields
            headers[key.strip()] = value.strip()
    try:
        dimension = int(headers["DIMENSION"])
    except (KeyError, ValueError) as exc:
        raise ConfigurationError(f"Missing/invalid DIMENSION: {path}") from exc
    if headers.get("EDGE_WEIGHT_TYPE") != "EUC_2D" or headers.get("TYPE", "TSP") != "TSP":
        raise ConfigurationError(f"This study supports symmetric EUC_2D TSP only: {path}")
    if dimension != len(coords) or dimension < 3 or len({p[0] for p in coords}) != dimension:
        raise ConfigurationError(f"Node count/identity mismatch: {path}")
    return {"instance_id": path.name.removesuffix(".tsp"), "coords": coords,
            "edge_weight_type": "EUC_2D", "dimension": dimension,
            "sha256": file_hash(path), "path": str(path.resolve())}


def canonical_instance(instance, destination):
    """Canonical header/node IDs; all original coordinates are preserved in binary64."""
    lines = ["NAME : instance", "COMMENT : SRS canonical EUC_2D adapter input", "TYPE : TSP",
             f"DIMENSION : {len(instance['coords'])}", "EDGE_WEIGHT_TYPE : EUC_2D", "NODE_COORD_SECTION"]
    lines.extend(f"{j + 1} {x:.17g} {y:.17g}" for j, (_, x, y) in enumerate(instance["coords"]))
    Path(destination).write_text("\n".join(lines) + "\nEOF\n", encoding="ascii")


def verify_tour(instance, permutation, reported_cost=None):
    n = len(instance["coords"])
    if (not isinstance(permutation, list) or len(permutation) != n or
            any(type(j) is not int for j in permutation) or set(permutation) != set(range(n))):
        raise ConfigurationError("Incumbent is not a Hamiltonian permutation of canonical node indices")
    total = 0
    coords = instance["coords"]
    for a, b in zip(permutation, permutation[1:] + permutation[:1]):
        _, x, y = coords[a]
        _, xx, yy = coords[b]
        total += math.floor(math.hypot(x - xx, y - yy) + .5)
    if reported_cost is not None:
        if isinstance(reported_cost, bool) or not isinstance(reported_cost, (int, float)) or not math.isfinite(reported_cost) or reported_cost != total:
            raise ConfigurationError(f"Reported/verified tour costs differ: {reported_cost!r} versus {total}")
    return int(total)


def system_information():
    data = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "logical_cpus": os.cpu_count(), "hostname": platform.node()}
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        data["cpu_model"] = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines() if line.startswith("model name")), "unknown")
    if hasattr(os, "sched_getaffinity"):
        data["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    for command in (["cc", "--version"], ["c++", "--version"], ["java", "-version"], ["make", "--version"]):
        try:
            run = subprocess.run(command, capture_output=True, text=True, timeout=10)
            data[command[0]] = (run.stdout + run.stderr)[:2000]
        except (OSError, subprocess.TimeoutExpired) as exc:
            data[command[0]] = str(exc)
    return data


def scalar_objective(raw_cost, reference_cost, objective):
    if raw_cost is None:
        return float(objective["failure_penalty"])
    ratio = raw_cost / reference_cost
    bound = objective["U"]
    if not math.isfinite(ratio) or ratio < 0 or ratio > bound + 1e-10:
        raise ConfigurationError("Verified cost exceeds the frozen feasible-tour objective bound")
    return float(ratio / bound)


def summarize_measurements(records):
    """Failure-first raw quality on a fixed instance × solver-seed cohort."""
    import statistics
    if not records:
        raise ConfigurationError("Cannot score an empty confirmation cohort")
    if len({(r["instance_id"], r["solver_seed"]) for r in records}) != len(records):
        raise ConfigurationError("Repeated instance-seed confirmation key")
    gaps = [100 * (r["raw_cost"] - r["reference_cost"]) / r["reference_cost"] for r in records if r["raw_cost"] is not None]
    failures = sum(r["raw_cost"] is None for r in records)
    return {"n_instance_seed_keys": len(records), "failure_count": failures,
            "failure_rate": failures / len(records),
            "conditional_mean_gap_pct": statistics.mean(gaps) if gaps else None,
            "mean_gap_pct": statistics.mean(gaps) if gaps and not failures else None}


def metric_key(metrics):
    gap = metrics["conditional_mean_gap_pct"]
    return metrics["failure_count"], math.inf if gap is None else gap
