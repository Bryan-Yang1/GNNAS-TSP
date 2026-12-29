"""Development-only adapter checks required before SMAC resources are frozen."""
from __future__ import annotations

import math
from pathlib import Path
import platform
import time

from .builds import load_registry
from .common import ConfigurationError, SOLVERS, file_hash, json_hash, read_json, write_json
from .preparation import load_prepared
from .runner import assert_healthy, run_solver
from .spaces import DOMAINS, base_configuration, validate_configuration


def panel_ids(spec, maximum=8):
    """Deterministic family/size coverage from search IDs, never confirmation/test."""
    if maximum < 1:
        raise ConfigurationError("Panel size must be positive")
    by_family = {}
    for i in spec["inner_search_ids"]:
        by_family.setdefault(spec["instances"][i]["group"], []).append(i)
    result = []
    for group in sorted(by_family):
        ids = sorted(by_family[group], key=lambda i: (spec["instances"][i]["node_count"], i))
        result.extend([ids[0], ids[-1]])
    return list(dict.fromkeys(result))[:maximum]


def _alternate(solver):
    result = base_configuration(solver)
    for key, domain in DOMAINS[solver].items():
        result[key] = next(v for v in domain if v != result[key])
    return result


def assert_effective_parameters(solver, requested, n_nodes, observed):
    if not observed:
        raise ConfigurationError(f"{solver} did not emit resolved runtime parameters")
    actual = {}
    for row in observed:
        actual.update(row)
    expected = validate_configuration(solver, requested, n_nodes)
    for key, value in expected.items():
        if key == "PATCH_PROFILE":
            continue
        if key not in actual or (isinstance(value, float) and not math.isclose(actual[key], value, rel_tol=1e-12)) or (not isinstance(value, float) and actual[key] != value):
            raise ConfigurationError(f"{solver} parameter {key} inactive/mismatched: expected {value!r}, observed {actual.get(key)!r}")
    return actual


def qualify(workspace, data_root, *, solvers=SOLVERS, cutoffs=(2.0, 10.0, 60.0), maximum=8, cpu=None):
    workspace, data_root = Path(workspace).resolve(), Path(data_root).resolve()
    spec = load_prepared(workspace / "prepared")
    registry = load_registry(workspace)
    if any(s not in registry["solvers"] for s in solvers):
        raise ConfigurationError("Requested solver is not built")
    if any(not math.isfinite(t) or t <= 0 for t in cutoffs):
        raise ConfigurationError("Qualification cutoffs must be finite positive")
    panel = panel_ids(spec, maximum)
    stamp = time.time_ns()
    output = workspace / "qualification_runs" / str(stamp)
    results, activation = [], []
    for solver in solvers:
        entry = registry["solvers"][solver]
        for i in panel:
            meta = spec["instances"][i]
            if file_hash(data_root / meta["relative_path"]) != meta["sha256"]:
                raise ConfigurationError(f"Panel instance changed: {i}")
            for cutoff in cutoffs:
                result = run_solver(solver, data_root / meta["relative_path"], base_configuration(solver),
                    104729, cutoff, workspace / entry["binary"], output,
                    cpu=cpu, binary_sha256=entry["binary_sha256"], context={"purpose": "qualification"})
                assert_healthy(result)
                if result["raw_cost"] is not None:
                    assert_effective_parameters(solver, base_configuration(solver), meta["node_count"], result["observed_configurations"])
                results.append(result)
        # Test actual parameter activation on the smallest panel case with a full cutoff.
        smallest = min(panel, key=lambda i: spec["instances"][i]["node_count"])
        meta = spec["instances"][smallest]
        alternate = _alternate(solver)
        result = run_solver(solver, data_root / meta["relative_path"], alternate, 104743,
            max(cutoffs), workspace / entry["binary"], output, cpu=cpu,
            binary_sha256=entry["binary_sha256"], context={"purpose": "parameter_activation"})
        assert_healthy(result)
        if result["raw_cost"] is None:
            raise ConfigurationError(f"No alternate-configuration incumbent for {solver}; inspect {result['run_directory']}")
        activation.append({"solver": solver, "actual_parameters": assert_effective_parameters(solver, alternate, meta["node_count"], result["observed_configurations"]), "run_directory": result["run_directory"]})
        if not any(r["raw_cost"] is not None for r in results if r["solver"] == solver):
            raise ConfigurationError(f"No validated incumbent from {solver}; qualify a sufficient deadline before tuning")
    report = {"schema_version": "srs_adapter_qualification_v1", "spec_sha256": spec["_spec_sha256"],
        "registry_sha256": registry["identity_sha256"], "solvers": list(solvers),
        "platform": platform.system(), "search_panel_ids": panel, "cutoffs": list(cutoffs),
        "measurements": results, "parameter_activation": activation,
        "all_five_qualified": set(solvers) == set(SOLVERS),
        "scope": "Valid costs/tours, actual parameter activation, cutoff capture, isolated invocations; concurrency throughput still needs the resource pilot"}
    report["sha256"] = json_hash(report)
    write_json(output / "qualification.json", report, exclusive=True)
    if report["all_five_qualified"]:
        write_json(workspace / "qualification.json", report)
    return report


def load_qualification(workspace, spec, registry):
    report = read_json(Path(workspace) / "qualification.json")
    digest = report.pop("sha256")
    if json_hash(report) != digest or report["registry_sha256"] != registry["identity_sha256"] or report["spec_sha256"] != spec["_spec_sha256"] or not report["all_five_qualified"]:
        raise ConfigurationError("Qualification is incomplete, changed, or from a different build/preparation")
    report["sha256"] = digest
    for result in report["measurements"]:
        path = Path(result["run_directory"]) / "result.json"
        if not path.exists() or read_json(path) != result:
            raise ConfigurationError("Qualification evidence changed or disappeared")
    return report
