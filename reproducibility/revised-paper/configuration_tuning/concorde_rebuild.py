"""Relink only Concorde in a copy of a frozen build."""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import shlex
import shutil
import subprocess

from .common import (ConfigurationError, SOLVERS, confined, file_hash, json_hash,
                     module_identity, read_json, tree_manifest, write_json)
from .qsopt import validate_qsopt


CONCORDE_TREE = Path("native/sources/concorde")
REBUILD_FILES = {str(CONCORDE_TREE / name) for name in (
    "LP/lpqsopt.c", "LP/lpqsopt.o", "LP/lp.a", "TSP/concorde",
)}
EXACT_PRUNE_REBUILD_FILES = {str(CONCORDE_TREE / name) for name in (
    "TSP/bcontrol.c", "TSP/bcontrol.o", "TSP/tsp.a", "TSP/concorde",
)}


def _make_variables(path):
    variables = {}
    for line in path.read_text().splitlines():
        if not line.startswith(("#", "\t")) and "=" in line:
            key, value = line.split("=", 1)
            variables[key.strip()] = value.strip()
    return variables


def _check_build_recipe(source_build, old_registry, qsopt_dir):
    old_native = old_registry["native_build"]
    recipe = read_json(source_build / "native/native_recipe.json")
    if recipe != old_native["build_recipe"]:
        raise ConfigurationError("The native compiler recipe differs from the source build registry")
    compiler = Path(recipe["compiler_path"])
    if (not compiler.is_absolute() or not os.access(compiler, os.X_OK) or
            file_hash(compiler) != recipe["compiler_sha256"]):
        raise ConfigurationError("The source build's compiler is unavailable or has changed")

    if qsopt_dir != Path(old_native["qsopt_dir"]).resolve():
        raise ConfigurationError("Use the original QSopt directory embedded in the source Makefiles")
    validate_qsopt(qsopt_dir)
    qsopt_hashes = {name: file_hash(qsopt_dir / name) for name in ("qsopt.a", "qsopt.h")}
    if qsopt_hashes != old_native["qsopt_input_sha256"] or qsopt_hashes != recipe["qsopt_input_sha256"]:
        raise ConfigurationError("The QSopt archive or header differs from the source build")

    lp, tsp = (_make_variables(source_build / CONCORDE_TREE / name / "Makefile")
               for name in ("LP", "TSP"))
    if any(m.get("SRCROOT") != ".." or m.get("BLDROOT") != ".." or m.get("srcdir") != "."
           for m in (lp, tsp)):
        raise ConfigurationError("Expected relative source/build paths in the copied Concorde Makefiles")
    if (lp.get("LPSOLVER_INTERFACE") != "lpqsopt.c" or
            f"-I{qsopt_dir}" not in shlex.split(lp.get("CFLAGS", "")) or
            tsp.get("LPSOLVER_LIB") != str(qsopt_dir / "qsopt.a")):
        raise ConfigurationError("The Concorde Makefiles do not select the frozen QSopt adapter and library")
    return compiler


def rebuild_concorde(source_workspace, target_workspace, old_registry, qsopt_dir, *,
                     exact_prune=False, source_run_sha256=None):
    """Copy a validated build and publish a new registry for the repaired binary."""
    from .native_solvers import _patch_dfs_exact_prune, _patch_qsopt_strongbranch, _run

    rebuild_files = EXACT_PRUNE_REBUILD_FILES if exact_prune else REBUILD_FILES

    source_workspace = Path(source_workspace).resolve()
    target_workspace = Path(target_workspace).resolve()
    qsopt_dir = Path(qsopt_dir).resolve()
    if (source_workspace.is_relative_to(target_workspace) or
            target_workspace.is_relative_to(source_workspace)):
        raise ConfigurationError("Use a separate target workspace for the Concorde rebuild")
    if any(ch.isspace() for ch in str(target_workspace)):
        raise ConfigurationError("The Concorde build path must not contain whitespace")
    source_build, target_build = source_workspace / "build", target_workspace / "build"
    if target_build.exists() or target_build.is_symlink():
        raise ConfigurationError("The Concorde recovery build directory already exists")
    if source_build.is_symlink() or any(path.is_symlink() for path in source_build.rglob("*")):
        raise ConfigurationError("The source build must contain regular files and directories")
    if read_json(source_build / "registry.json") != old_registry:
        raise ConfigurationError("The source registry changed before the Concorde rebuild")
    source_files = old_registry["build_files"]
    if not rebuild_files <= source_files.keys() or set(old_registry["solvers"]) != set(SOLVERS):
        raise ConfigurationError("The source build must include all five solvers and the Concorde objects")
    compiler = _check_build_recipe(source_build, old_registry, qsopt_dir)

    def omit_source_registry(directory, names):
        return {"registry.json"} if Path(directory) == source_build else set()

    shutil.copytree(source_build, target_build, ignore=omit_source_registry)
    if tree_manifest(target_build) != source_files:
        raise ConfigurationError("The copied build differs from the frozen source inventory")
    concorde = target_build / CONCORDE_TREE
    if exact_prune:
        _patch_dfs_exact_prune(concorde / "TSP/bcontrol.c")
    else:
        _patch_qsopt_strongbranch(concorde / "LP/lpqsopt.c")

    logs = target_workspace / "recovery_logs"
    if logs.is_symlink():
        raise ConfigurationError("The recovery log directory must not be a symlink")
    logs.mkdir(exist_ok=True)
    log = logs / "concorde-rebuild.log"
    log.touch(exist_ok=False)
    env = {key: value for key, value in os.environ.items()
           if key not in {"MAKEFLAGS", "MFLAGS", "GNUMAKEFLAGS", "MAKEOVERRIDES"}}
    compile_command = ["make", "-j1", f"CC={shlex.quote(str(compiler))}"]
    commands = [] if exact_prune else [compile_command + ["-C", "LP", "lp.a"]]
    commands.append(compile_command + ["-C", "TSP", "concorde"])
    try:
        for command in commands:
            _run(command, concorde, log, env)
    except subprocess.CalledProcessError as exc:
        raise ConfigurationError(f"Concorde relink failed. See {log}") from exc

    build_files = tree_manifest(target_build)
    changed = {path for path in source_files.keys() | build_files.keys()
               if source_files.get(path) != build_files.get(path)}
    if changed != rebuild_files or source_files.keys() != build_files.keys():
        raise ConfigurationError(f"Unexpected Concorde rebuild inventory. Changed files: {sorted(changed)}")
    registry = deepcopy(old_registry)
    registry.pop("identity_sha256")
    registry["implementation"] = module_identity()
    registry["build_files"] = build_files
    for solver, entry in registry["solvers"].items():
        binary = confined(target_workspace, entry["binary"])
        digest = file_hash(binary)
        if solver == "CONCORDE":
            if binary != concorde / "TSP/concorde":
                raise ConfigurationError("The source registry points to an unexpected Concorde binary")
            entry["binary_sha256"] = digest
        elif digest != entry["binary_sha256"]:
            raise ConfigurationError(f"The retained {solver} binary changed")

    native = registry["native_build"]
    for solver in native["binaries"]:
        entry = registry["solvers"][solver]
        native["binaries"][solver] = str(target_workspace / entry["binary"])
        native["binary_sha256"][solver] = entry["binary_sha256"]
    registry["concorde_rebuild"] = {
        "repair": "exact_prune" if exact_prune else "qsopt_basis",
        "source_workspace": str(source_workspace),
        "source_registry_sha256": old_registry["identity_sha256"],
        "source_implementation_sha256": old_registry["implementation"]["sha256"],
        "source_native_build_sha256": json_hash(old_registry["native_build"]),
        "source_binary_sha256": old_registry["solvers"]["CONCORDE"]["binary_sha256"],
        "changed_files": {path: {"before": source_files[path], "after": build_files[path]}
                          for path in sorted(changed)},
        "commands": commands,
        "log": str(log),
    }
    if source_run_sha256 is not None:
        registry["concorde_rebuild"]["source_run_sha256"] = source_run_sha256
    registry["identity_sha256"] = json_hash(registry)
    write_json(target_build / "registry.json", registry, exclusive=True)
    return registry
