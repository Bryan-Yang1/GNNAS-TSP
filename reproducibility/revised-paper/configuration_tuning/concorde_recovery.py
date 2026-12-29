"""Recover Step 4 after the Concorde exact-pruning crash during confirmation."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys

from recover_smac_rf import active_project_jobs, source_run, validate_target

from .builds import load_registry
from .common import ConfigurationError, PROJECT_ROOT, SOLVERS, file_hash, module_identity, read_json, write_json
from .confirmation import load_cells
from .concorde_rebuild import rebuild_concorde
from .concorde_requalification import _check_concorde_logs, requalify_concorde
from .preparation import load_prepared
from .qualification import assert_effective_parameters, load_qualification
from .runner import assert_healthy, run_solver
from .spaces import validate_configuration
from .tuning import check_smac, freeze_run, load_run


# Identity of the released RF-fixed package. Only this recorded implementation
# can supply measurements to the new experiment.
SOURCE_IMPLEMENTATION = "2982467587aa69ef4219dffad0dbbad2e30bc2988bd6c41f2ffd4851222f1db6"
FAILED_IMPLEMENTATION = "d44bdb19209c4b609852deffa8132701af7787cebaadcf9f7cdee0b98b0f0f5f"
CONFIRMATION_IMPLEMENTATION = "585266b686449b86910fe311619aa194ef53c5e9139f22270a94516067a02e15"
UNCHANGED_SOLVERS = tuple(solver for solver in SOLVERS if solver != "CONCORDE")
CHANGED_MODULES = {
    "builds.py", "bundle.py", "confirmation.py", "tuning.py", "native_solvers.py", "hotfix.py",
    "native/qsopt_strongbranch.c", "concorde_rebuild.py", "concorde_requalification.py",
    "concorde_recovery.py", "concorde_repair.py", "native/concorde_dfs_prune.c", "runner.py",
}
CRASH_DIRECTORY = "CONCORDE_0cdd73b4baad4dfb9f18a9210d296842"
CONFIRMATION_CRASH_DIRECTORY = "CONCORDE_2b587f3f1c16421c8fb9f529357a0ccd"


def _verified_source(source):
    run = source_run(source)
    if run.get("inherited_search") is not None or run["implementation_sha256"] != SOURCE_IMPLEMENTATION:
        raise ConfigurationError("Recovery requires the original RF-fixed production run")
    registry = load_registry(source, require_all=True, historical_implementation_sha256=SOURCE_IMPLEMENTATION)
    old_files = registry["implementation"]["files"]
    current_files = module_identity()["files"]
    changed = {name for name in old_files.keys() | current_files.keys()
               if old_files.get(name) != current_files.get(name)}
    if not changed <= CHANGED_MODULES:
        raise ConfigurationError(f"Unexpected implementation changes: {sorted(changed - CHANGED_MODULES)}")
    spec = load_prepared(source / "prepared")
    qualification = load_qualification(source, spec, registry)
    if (run["spec_sha256"] != spec["_spec_sha256"] or run["prepared_lock_sha256"] != spec["_lock_sha256"] or
            run["registry_sha256"] != registry["identity_sha256"] or run["qualification_sha256"] != qualification["sha256"] or
            run["software"] != check_smac() or spec["budgets_seconds"] != [10, 60]):
        raise ConfigurationError("The source run's preparation, qualification, dependencies or deadlines differ")
    if sorted(os.sched_getaffinity(0))[:run["workers"]] != run["cpu_ids"]:
        raise ConfigurationError("Use the same CPU allocation as the original production run")
    cells = load_cells(source, "main", run, spec, solvers=UNCHANGED_SOLVERS)
    return run, registry, spec, qualification, cells


def _copy_completed_cells(source, target, cells):
    original = source / "experiments/main/cells"
    staged = target / ".inherited_cells"
    staged.mkdir()
    pins = {}
    for (solver, cutoff, seed), cell in cells.items():
        label = f"{solver}_{cutoff:g}s_optimizer{seed}"
        old, new = original / label, staged / label
        new.mkdir()
        completion = old / "completion.json"
        if read_json(completion) != cell:
            raise ConfigurationError(f"Source completion changed during recovery: {completion}")
        pins[label] = file_hash(completion)
        for name, digest in {**cell["artifact_sha256"], "completion.json": pins[label]}.items():
            if Path(name).name != name or not name.endswith(".json"):
                raise ConfigurationError(f"Unexpected completion artifact: {name}")
            shutil.copy2(old / name, new / name)
            if file_hash(new / name) != digest:
                raise ConfigurationError(f"Inherited artifact changed while copying: {old / name}")
    return staged, pins


def _failed_trials(workspace, source_run_record, spec):
    run = source_run(workspace)
    registry = load_registry(workspace, require_all=True, historical_implementation_sha256=FAILED_IMPLEMENTATION)
    if (run["implementation_sha256"] != FAILED_IMPLEMENTATION or
            run["registry_sha256"] != registry["identity_sha256"] or
            run["inherited_search"]["source_run_sha256"] != source_run_record["sha256"] or
            run["spec_sha256"] != spec["_spec_sha256"] or run["prepared_lock_sha256"] != spec["_lock_sha256"] or
            run["search_solver_seed_banks"] != source_run_record["search_solver_seed_banks"]):
        raise ConfigurationError("Failed Concorde run does not match the original experiment")
    binary_sha = registry["solvers"]["CONCORDE"]["binary_sha256"]
    solver_runs = workspace / "solver_runs"
    prefix = "Step 4 failed: Solver qualification/infrastructure failure (crash): "
    trials, evidence = [], {}
    for cutoff in spec["budgets_seconds"]:
        for optimizer_seed in run["optimizer_seeds"]:
            label = f"CONCORDE_{cutoff:g}s_optimizer{optimizer_seed}"
            log = workspace / "experiments/main/logs" / f"{label}.log"
            lines = log.read_text(errors="replace").splitlines()
            failure = next((line for line in reversed(lines) if line.startswith("Step 4 failed:")), "")
            if not failure.startswith(prefix):
                raise ConfigurationError(f"Expected a recorded native crash for {label}\n" + "\n".join(lines[-8:]))
            folder = Path(failure.removeprefix(prefix)).resolve()
            if folder.parent != solver_runs or not folder.name.startswith("CONCORDE_"):
                raise ConfigurationError(f"Unexpected trial directory for {label}: {folder}")
            result_path = folder / "result.json"
            trial = read_json(result_path)
            instance = spec["instances"].get(trial["instance_id"])
            if (not instance or instance["role"] != "search" or trial["instance_sha256"] != instance["sha256"] or
                    trial["solver"] != "CONCORDE" or trial["binary_sha256"] != binary_sha or
                    trial["cutoff_seconds"] != cutoff or trial["solver_seed"] not in run["search_solver_seed_banks"][str(optimizer_seed)] or
                    trial["outcome_status"] != "crash" or trial["timed_out"] or not trial["exit_code"] or
                    trial["context"].get("purpose") != "SMAC" or Path(trial["run_directory"]).resolve() != folder or
                    trial["canonical_instance_sha256"] != file_hash(folder / "instance.tsp")):
                raise ConfigurationError(f"Failed trial does not match its frozen cell: {result_path}")
            validate_configuration("CONCORDE", trial["requested_configuration"], instance["node_count"])
            trials.append(trial)
            evidence[label] = {"log_sha256": file_hash(log), "result_path": str(result_path),
                               "result_sha256": file_hash(result_path), "stderr_sha256": file_hash(folder / "stderr.log")}
    if len(trials) != 6 or not any(t["instance_id"] == "1000-700" and t["solver_seed"] == 3100001 and
            t["cutoff_seconds"] == 60 and t["requested_configuration"] == {"C": 16, "U": False, "dfs": True, "m": True}
            for t in trials):
        raise ConfigurationError("The six crash logs must include the reported 1000-700 basis failure")
    return trials, evidence


def _confirmation_failure(workspace, original, spec):
    run = source_run(workspace)
    registry = load_registry(workspace, require_all=True, historical_implementation_sha256=CONFIRMATION_IMPLEMENTATION)
    prior_spec = load_prepared(workspace / "prepared")
    if (run["implementation_sha256"] != CONFIRMATION_IMPLEMENTATION or
            run["registry_sha256"] != registry["identity_sha256"] or
            run["inherited_search"]["source_run_sha256"] != original["sha256"] or
            prior_spec["_spec_sha256"] != spec["_spec_sha256"] or
            prior_spec["_lock_sha256"] != spec["_lock_sha256"] or
            run["prepared_lock_sha256"] != spec["_lock_sha256"] or
            run["spec_sha256"] != spec["_spec_sha256"] or run["software"] != check_smac() or
            run["confirmation_solver_seeds"] != original["confirmation_solver_seeds"]):
        raise ConfigurationError("The v2 confirmation run differs from the frozen source experiment")
    load_cells(workspace, "main", run, prior_spec)
    path = workspace / "solver_runs" / CONFIRMATION_CRASH_DIRECTORY / "result.json"
    result = read_json(path)
    meta = spec["instances"]["500-5-48"]
    if (result["solver"] != "CONCORDE" or result["instance_id"] != "500-5-48" or
            result["instance_sha256"] != meta["sha256"] or meta["role"] != "confirmation" or
            result["requested_configuration"] != {"C": 8, "U": True, "dfs": True, "m": True} or
            result["solver_seed"] != 1000037 or result["cutoff_seconds"] != 10 or
            result["outcome_status"] != "crash" or result["exit_code"] != 1 or result["timed_out"] or
            result["cpu"] not in run["cpu_ids"] or result["context"].get("purpose") != "configuration_confirmation" or
            result["context"].get("run") != "main" or Path(result["run_directory"]).resolve() != path.parent or
            result["binary_sha256"] != registry["solvers"]["CONCORDE"]["binary_sha256"] or
            "exact pricing could not prune the search" not in path.with_name("stderr.log").read_text(errors="replace")):
        raise ConfigurationError("Saved trial does not match the reported confirmation crash")
    return run, registry, result, path


def _replay_exact_prune(target, spec, registry, crash):
    data_root = PROJECT_ROOT / "cleaned_data"
    meta = spec["instances"][crash["instance_id"]]
    instance = data_root / meta["relative_path"]
    if file_hash(instance) != crash["instance_sha256"]:
        raise ConfigurationError("The exact-pruning diagnostic instance changed")
    binary = registry["solvers"]["CONCORDE"]
    root = target / "qualification_runs/concorde_exact_prune_diagnostic"
    replays = []
    for cutoff in (10.0, 60.0):
        print(f"Replaying the exact-pruning failure at {cutoff:g}s.", flush=True)
        result = run_solver("CONCORDE", instance, crash["requested_configuration"], crash["solver_seed"], cutoff,
                            target / binary["binary"], root, cpu=crash["cpu"], binary_sha256=binary["binary_sha256"],
                            context={"purpose": "concorde_exact_prune_diagnostic", "instance_role": "confirmation"})
        assert_healthy(result)
        folder = Path(result["run_directory"])
        _check_concorde_logs(folder)
        stdout = (folder / "stdout.log").read_text(errors="replace")
        if (result["canonical_instance_sha256"] != crash["canonical_instance_sha256"] or
                result["outcome_status"] != "valid_incumbent" or result["exit_code"] != 0 or
                "SRS_EXACT_PRUNE_REFRESH_OK" not in stdout or "Optimal Solution:" not in stdout):
            raise ConfigurationError(f"Exact-pruning replay did not complete with a fresh certificate: {folder}")
        assert_effective_parameters("CONCORDE", crash["requested_configuration"], meta["node_count"],
                                    result["observed_configurations"])
        replays.append({"result": result, "result_sha256": file_hash(folder / "result.json"),
                        "stdout_sha256": file_hash(folder / "stdout.log")})
    report = root / "replay.json"
    write_json(report, {"registry_sha256": registry["identity_sha256"],
                        "use": "Implementation diagnosis on an internal confirmation instance. Excluded from search and confirmation caches.",
                        "replays": replays}, exclusive=True)
    return report


def recover(source, target, failed, confirmation):
    if platform.system() != "Linux":
        raise ConfigurationError("Run Concorde recovery on the original Linux server")
    source, target, failed, confirmation = (Path(path).resolve() for path in (source, target, failed, confirmation))
    validate_target(PROJECT_ROOT, source, target)
    validate_target(PROJECT_ROOT, failed, target)
    validate_target(PROJECT_ROOT, confirmation, target)
    if active_project_jobs(PROJECT_ROOT):
        raise ConfigurationError("A project command is still active. Check its process before recovery")
    print("[1/4] Verifying the original run and 24 completed cells", flush=True)
    old, old_registry, spec, old_qualification, cells = _verified_source(source)
    trials, trial_evidence = _failed_trials(failed, old, spec)
    confirmation_run, confirmation_registry, confirmation_crash, confirmation_path = _confirmation_failure(confirmation, old, spec)
    crash_path = source / "solver_runs" / CRASH_DIRECTORY / "result.json"
    crash = read_json(crash_path)
    if (crash["solver"] != "CONCORDE" or crash["instance_id"] != "1000-693" or
            crash["requested_configuration"] != {"C": 12, "U": True, "dfs": True, "m": False} or
            crash["solver_seed"] != 3100001 or crash["cutoff_seconds"] != 10 or crash["outcome_status"] != "crash" or
            crash["exit_code"] != 1 or crash["timed_out"] or crash["cpu"] not in old["cpu_ids"] or
            crash["binary_sha256"] != old_registry["solvers"]["CONCORDE"]["binary_sha256"] or
            "error in ILLlib_getrownorms" not in crash_path.with_name("stderr.log").read_text(errors="replace")):
        raise ConfigurationError("The source failure does not match the recorded QSopt basis crash")
    target.mkdir(parents=True, exist_ok=False)
    state_path = target / "recovery_state.json"
    state = {"status": "running", "source_workspace": str(source), "workspace": str(target),
             "source_run_sha256": old["sha256"], "source_crash_sha256": file_hash(crash_path),
             "source_crash_stderr_sha256": file_hash(crash_path.with_name("stderr.log")),
             "failed_workspace": str(failed), "failed_concorde_trials": trial_evidence,
             "confirmation_workspace": str(confirmation), "confirmation_crash_sha256": file_hash(confirmation_path)}
    write_json(state_path, state, exclusive=True)
    try:
        shutil.copytree(source / "prepared", target / "prepared")
        copied_spec = load_prepared(target / "prepared")
        if copied_spec["_lock_sha256"] != spec["_lock_sha256"]:
            raise ConfigurationError("Copied preparation differs from the original run")
        print("[2/4] Rebuilding only Concorde's DFS code and executable", flush=True)
        qsopt = confirmation_registry["native_build"]["qsopt_dir"]
        registry = rebuild_concorde(confirmation, target, confirmation_registry, qsopt, exact_prune=True,
                                    source_run_sha256=confirmation_run["sha256"])
        print("[3/4] Replaying the recorded Concorde failures and qualifying at 10s and 60s", flush=True)
        replay = _replay_exact_prune(target, copied_spec, registry, confirmation_crash)
        state.update(exact_prune_replay=str(replay), exact_prune_replay_sha256=file_hash(replay))
        write_json(state_path, state)
        qualification = requalify_concorde(target, PROJECT_ROOT / "cleaned_data", copied_spec,
                                          registry, old_qualification, crash, crash["cpu"], additional_failures=trials)
        print("[4/4] Freezing the replacement run and inheriting the 24 completed cells", flush=True)
        staged, pins = _copy_completed_cells(source, target, cells)
        inherited = {"source_run_sha256": old["sha256"], "source_registry_sha256": old_registry["identity_sha256"],
                     "source_spec_sha256": spec["_spec_sha256"], "cells": pins}
        run = freeze_run(target, "main", old["budget_seconds_per_policy_cell"] / 3600,
                         old["workers"], old["max_trials_per_phase"], inherited_search=inherited)
        # The new identity covers the repaired binary and the inherited-cell pins.
        identity_fields = {"sha256", "registry_sha256", "qualification_sha256", "implementation_sha256", "inherited_search"}
        if {k: v for k, v in run.items() if k not in identity_fields} != {k: v for k, v in old.items() if k not in identity_fields}:
            raise ConfigurationError("The replacement run changed a frozen search policy")
        identity_fields.remove("inherited_search")
        if {k: v for k, v in run.items() if k not in identity_fields} != {
                k: v for k, v in confirmation_run.items() if k not in identity_fields}:
            raise ConfigurationError("The replacement run does not match the v2 confirmation protocol and inherited cells")
        staged.rename(target / "experiments/main/cells")
        loaded_run, loaded_spec, _ = load_run(target, "main")
        load_cells(target, "main", loaded_run, loaded_spec, solvers=UNCHANGED_SOLVERS)
        command = [sys.executable, str(PROJECT_ROOT / "configure_solvers.py"), "tune",
                   "--workspace", str(target), "--run", "main", "--execute"]
        confirm_command = [sys.executable, str(PROJECT_ROOT / "confirm_parallel.py"), "--workspace", str(target),
                           "--run", "main", "--jobs", str(old["workers"]), "--reuse-workspace", str(confirmation), "--execute"]
        state.update(status="ready", inherited_cells=len(pins), new_run_sha256=run["sha256"],
                     qualification_sha256=qualification["sha256"], launch_command=shlex.join(command),
                     confirmation_command=shlex.join(confirm_command))
        write_json(state_path, state)
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        state.update(status="failed", error=str(exc))
        write_json(state_path, state)
        raise
    print("Concorde recovery checks passed. Inherited 24 completed cells.", flush=True)
    print("Run inside tmux to tune the six Concorde cells", flush=True)
    print(state["launch_command"], flush=True)
    print("After all 30 cells complete, run confirmation with the original cache", flush=True)
    print(state["confirmation_command"], flush=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-workspace", type=Path, default=PROJECT_ROOT / "step4_workspace_rf_fixed")
    parser.add_argument("--failed-workspace", type=Path, default=PROJECT_ROOT / "step4_workspace_concorde_fixed")
    parser.add_argument("--confirmation-workspace", type=Path, default=PROJECT_ROOT / "step4_workspace_concorde_fixed_v2")
    parser.add_argument("--workspace", type=Path, default=PROJECT_ROOT / "step4_workspace_concorde_fixed_v3")
    args = parser.parse_args()
    try:
        recover(args.source_workspace, args.workspace, args.failed_workspace, args.confirmation_workspace)
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Concorde recovery stopped: {exc}\n")


if __name__ == "__main__":
    main()
