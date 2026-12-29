"""Inventory and compile separate instrumented solver trees."""
from __future__ import annotations

from pathlib import Path
import platform

from .common import (ConfigurationError, SOLVERS, file_hash, json_hash, module_identity,
                     read_json, system_information, tree_manifest, write_json)


def build_workspace(workspace, source_root, qsopt_dir=None, jobs=1):
    from .native_solvers import prepare_native_sources, build_native
    from .eax_maos import prepare_managed_sources, build_managed
    workspace, source_root = Path(workspace).resolve(), Path(source_root).resolve()
    if any(c.isspace() for c in str(workspace)) or (qsopt_dir is not None and any(c.isspace() for c in str(Path(qsopt_dir).resolve()))):
        raise ConfigurationError("Legacy Concorde/LKH build files require workspace and QSopt paths without whitespace; use --workspace /scratch/srs_step4")
    build = workspace / "build"
    build.mkdir(parents=True, exist_ok=True)
    original_manifest = tree_manifest(source_root)
    native_sources = prepare_native_sources(source_root, build / "native")
    managed_sources = prepare_managed_sources(source_root, build / "managed")
    native = build_native(build / "native", qsopt_dir, jobs)
    managed = build_managed(build / "managed", jobs)
    binaries = {**native["binaries"], **managed}
    # Hash runtime source/settings/native libraries, as well as executables. Generated
    # run directories live outside this tree, so normal evaluations cannot mutate it.
    runtime = tree_manifest(build)
    runtime.pop("registry.json", None)
    result = {"schema_version": "srs_solver_build_v1", "system": system_information(),
        "implementation": module_identity(), "original_source_sha256": json_hash(original_manifest),
        "original_source_files": original_manifest, "native_preparation": native_sources,
        "managed_preparation": managed_sources, "native_build": native,
        "solvers": {s: {"binary": str(Path(p).resolve().relative_to(workspace)), "binary_sha256": file_hash(p)} for s, p in binaries.items()},
        "build_files": runtime, "build_root": "build",
        "missing_solvers": sorted(set(SOLVERS) - set(binaries)),
        "clock": "External CLOCK_MONOTONIC, process launch through parsing/preprocessing/search; canonical staging measured separately",
        "original_sources_unchanged": original_manifest == tree_manifest(source_root)}
    if not result["original_sources_unchanged"]:
        raise ConfigurationError("Source inventory changed during instrumented-copy build")
    result["identity_sha256"] = json_hash(result)
    write_json(build / "registry.json", result)
    return result


def load_registry(workspace, *, require_all=False, verify_tree=True, historical_implementation_sha256=None):
    workspace = Path(workspace).resolve()
    registry = read_json(workspace / "build/registry.json")
    identity = registry.pop("identity_sha256")
    if json_hash(registry) != identity:
        raise ConfigurationError("Build registry changed")
    registry["identity_sha256"] = identity
    if registry["system"].get("hostname") != platform.node() or registry["system"]["machine"] != platform.machine():
        raise ConfigurationError("This build/qualification belongs to another host. Build and qualify inside the allocated server node.")
    expected = historical_implementation_sha256 or module_identity()["sha256"]
    if (registry["implementation"]["sha256"] != expected or
            json_hash(registry["implementation"]["files"]) != expected):
        raise ConfigurationError("Configuration experiment code changed after build; use a new workspace/build and requalify")
    if require_all and set(registry["solvers"]) != set(SOLVERS):
        raise ConfigurationError(f"All five solvers are required. Missing {registry['missing_solvers']}. Exact Concorde needs --qsopt-dir.")
    for solver, entry in registry["solvers"].items():
        if file_hash(workspace / entry["binary"]) != entry["binary_sha256"]:
            raise ConfigurationError(f"Compiled {solver} changed after registration")
    if verify_tree:
        for relative, digest in registry["build_files"].items():
            if file_hash(workspace / "build" / relative) != digest:
                raise ConfigurationError(f"Instrumented build/runtime file changed: {relative}")
    return registry
