"""Test a Concorde basis repair on the recorded Tnm58 crash in an isolated build."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import time

from configuration_tuning.builds import load_registry
from configuration_tuning.common import ConfigurationError, confined, file_hash, read_instance, read_json, tree_manifest, write_json
from configuration_tuning.concorde_rebuild import CONCORDE_TREE, _check_build_recipe
from configuration_tuning.native_solvers import _run
from configuration_tuning.qualification import assert_effective_parameters
from configuration_tuning.runner import run_solver
from evaluation_protocol import load_frozen_protocol


ROOT = Path(__file__).resolve().parent
CRASH_RUN = "CONCORDE_79195e38972142a8bfc84660623a7490"
CRASH_MESSAGE = "QSopt strong branching requires an optimal basis with row norms (status 1)"
BRANCH_MARKER = "SRS_QSOPT_EXPLICIT_ROW_NORMS_OK"
SOURCE = Path("LP/lpqsopt.c")
RELINKED_FILES = {SOURCE.as_posix(), "LP/lpqsopt.o", "LP/lp.a", "TSP/concorde"}


def patch_row_norms(path):
    source = path.read_text()
    state = "    static int reported_cold = 0;\n"
    guard = "    if (status != QS_LP_OPTIMAL || QStest_row_norms (lp->p) != 1) {\n"
    success = '    CCcheck_rval (rval, "QSopt_strongbranch failed");\n'
    if any(source.count(anchor) != 1 for anchor in (state, guard, success)) or BRANCH_MARKER in source:
        raise ConfigurationError("The recorded QSopt adapter differs from the expected v3 source.")

    recompute = '''    if (status == QS_LP_OPTIMAL && QStest_row_norms (lp->p) == 0) {
        /* An optimal solve may finish before creating dual pricing norms. */
        rval = QScompute_row_norms (lp->p);
        CCcheck_rval (rval, "QSopt explicit row-norm computation failed");
        rebuilt_norms = 1;
    }
'''
    marker = f'''    if (rebuilt_norms && !reported_norms) {{
        printf ("{BRANCH_MARKER}\\n");
        fflush (stdout);
        reported_norms = 1;
    }}
'''
    source = source.replace(state, state + "    static int reported_norms = 0;\n    int rebuilt_norms = 0;\n")
    source = source.replace(guard, recompute + guard)
    path.write_text(source.replace(success, success + marker))


def build_candidate(workspace, registry, output):
    source_build = workspace / "build"
    source = source_build / CONCORDE_TREE
    qsopt = Path(registry["native_build"]["qsopt_dir"]).resolve()
    compiler = _check_build_recipe(source_build, registry, qsopt)
    before = tree_manifest(source)
    copied = output / "concorde"
    shutil.copytree(source, copied)
    patch_row_norms(copied / SOURCE)

    env = {key: value for key, value in os.environ.items()
           if key not in {"MAKEFLAGS", "MFLAGS", "GNUMAKEFLAGS", "MAKEOVERRIDES"}}
    make = ["make", "-j1", f"CC={shlex.quote(str(compiler))}"]
    log = output / "rebuild.log"
    try:
        _run(make + ["-C", "LP", "lp.a"], copied, log, env)
        _run(make + ["-C", "TSP", "concorde"], copied, log, env)
    except subprocess.CalledProcessError as exc:
        raise ConfigurationError(f"Concorde relink failed. See {log}") from exc
    after = tree_manifest(copied)
    changed = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    if tree_manifest(source) != before or changed != RELINKED_FILES:
        raise ConfigurationError(f"Unexpected Concorde build changes: {sorted(changed)}")
    return copied / "TSP/concorde", {name: {"before": before[name], "after": after[name]} for name in sorted(changed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT / "step4_workspace_concorde_fixed_v3")
    parser.add_argument("--inputs", type=Path, default=ROOT / "public_eval_10s_inputs")
    args = parser.parse_args()
    if platform.system() != "Linux":
        raise ConfigurationError("Run this diagnostic on the original Linux solver host.")
    workspace = args.workspace.resolve()
    registry = load_registry(workspace, require_all=True)
    entry = registry["solvers"]["CONCORDE"]
    crash_dir = workspace / "solver_runs" / CRASH_RUN
    original = read_json(crash_dir / "result.json")
    if not (original["instance_id"] == "Tnm58" and original["solver"] == "CONCORDE"
            and original["solver_seed"] == 2000039 and original["cutoff_seconds"] == 10
            and original["requested_configuration"] == {"C": 8, "U": True, "dfs": True, "m": True}
            and original["binary_sha256"] == entry["binary_sha256"]
            and original["outcome_status"] == "crash" and original["exit_code"] == 1 and not original["timed_out"]
            and CRASH_MESSAGE in (crash_dir / "stderr.log").read_text(errors="replace")):
        raise ConfigurationError("The recorded failure does not match the expected Tnm58 QSopt crash.")
    cpu = original["cpu"]
    if cpu not in os.sched_getaffinity(0):
        raise ConfigurationError(f"Original measurement CPU {cpu} is unavailable.")

    protocol = load_frozen_protocol()
    meta = protocol["_manifest"][original["instance_id"]]
    data_root = (args.inputs / "public_data").resolve()
    instance_path = confined(data_root, f"{meta['source_folder']}/{meta['group']}/Tnm58.tsp")
    instance = read_instance(instance_path)
    if original["instance_sha256"] != instance["sha256"] or instance["sha256"] != meta["instance_sha256"]:
        raise ConfigurationError("The geometry differs from the original Tnm58 measurement.")

    output = ROOT / "public_concorde_diagnostics" / f"Tnm58_{time.time_ns()}"
    if output.is_relative_to(workspace) or output.is_relative_to(args.inputs.resolve()):
        raise ConfigurationError("The diagnostic directory must be outside the study workspace and inputs.")
    output.mkdir(parents=True, exist_ok=False)
    print(f"Building the candidate Concorde in {output}", flush=True)
    binary, changed = build_candidate(workspace, registry, output)
    config = original["requested_configuration"]
    result = run_solver("CONCORDE", instance_path, config, original["solver_seed"], original["cutoff_seconds"],
                        binary, output / "solver_runs", cpu=cpu, binary_sha256=changed["TSP/concorde"]["after"],
                        context={"purpose": "public_concorde_diagnostic", "source_crash": str(crash_dir)})
    logs = Path(result["run_directory"])
    branch_restored = BRANCH_MARKER in (logs / "stdout.log").read_text(errors="replace").splitlines()
    passed = (result["outcome_status"] == "valid_incumbent" and branch_restored
              and result["canonical_instance_sha256"] == original["canonical_instance_sha256"])
    if passed:
        assert_effective_parameters("CONCORDE", config, instance["dimension"], result["observed_configurations"])
    report = output / "diagnostic.json"
    write_json(report, {"source_result_sha256": file_hash(crash_dir / "result.json"), "relinked_files": changed,
                        "restored_strong_branching": branch_restored, "passed": passed, "result": result})
    print(f"Diagnostic: {result['outcome_status']}, exit={result['exit_code']}, restored_branching={branch_restored}")
    print(f"Report: {report}")
    if not passed:
        raise ConfigurationError(f"The candidate did not pass the Tnm58 diagnostic. Logs: {logs}")
    print("Tnm58 repair diagnostic passed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        sys.exit(f"Concorde diagnostic failed: {exc}")
