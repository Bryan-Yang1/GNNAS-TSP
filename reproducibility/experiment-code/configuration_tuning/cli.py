"""A portable CLI; expensive stages are explicit and matrix launch defaults to preview."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile

from .common import ConfigurationError, PROJECT_ROOT, SOLVERS, plain_configuration, system_information, write_json


def _common():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--workspace", type=Path, default=PROJECT_ROOT / "step4_workspace")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "cleaned_data")
    parser.add_argument("--protocol", type=Path, default=PROJECT_ROOT / "revision/protocol/protocol.json")
    return parser


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="command", required=True)
    common = _common()
    p = sub.add_parser("doctor", parents=[common], help="Read-only environment/dependency inventory")
    p.add_argument("--qsopt-dir", type=Path)
    p.add_argument("--strict", action="store_true")
    sub.add_parser("verify-upload", help="Check every upload payload against its manifest").add_argument("--root", type=Path, default=PROJECT_ROOT)
    sub.add_parser("prepare", parents=[common], help="Hash training inputs; freeze clusters and inner split")
    p = sub.add_parser("build", parents=[common], help="Build separate instrumented copies")
    p.add_argument("--source-root", type=Path, default=PROJECT_ROOT / "source code for five solvers")
    p.add_argument("--qsopt-dir", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--allow-partial-build", action="store_true", help="Development only: permit four solvers without exact Concorde")
    p = sub.add_parser("qualify", parents=[common], help="Actual parameter/tour/deadline checks on training cases")
    p.add_argument("--solvers", choices=SOLVERS, nargs="+", default=list(SOLVERS))
    p.add_argument("--cutoffs", type=float, nargs="+", default=[10, 60])
    p.add_argument("--panel-size", type=int, default=8)
    p.add_argument("--cpu", type=int)
    p = sub.add_parser("freeze-run", parents=[common], help="Freeze qualified resource/search specification")
    p.add_argument("--run", required=True)
    p.add_argument("--budget-hours", required=True, type=float)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-trials", type=int, default=100000)
    p.add_argument("--pilot", action="store_true")
    for command in ["tune", "tune-cell", "confirm", "collect", "collect-cell", "assemble", "status", "archive-incomplete"]:
        p = sub.add_parser(command, parents=[common])
        p.add_argument("--run", required=True)
        if command in {"tune-cell", "collect-cell", "archive-incomplete"}:
            p.add_argument("--solver", required=True, choices=SOLVERS)
            p.add_argument("--cutoff", required=True, type=float, choices=[10, 60])
            if command != "archive-incomplete":
                p.add_argument("--cpu", type=int)
        if command in {"tune-cell", "archive-incomplete"}:
            p.add_argument("--optimizer-seed", required=True, type=int, choices=[0, 1, 2])
        if command == "archive-incomplete":
            p.add_argument("--reason", required=True)
        if command in {"tune", "collect"}:
            p.add_argument("--execute", action="store_true")
            p.add_argument("--jobs", type=int)
        if command in {"collect-cell", "assemble"}:
            p.add_argument("--policy", required=True, choices=["D", "G", "C"])
            p.add_argument("--split", required=True, choices=["train", "validation"])
            p.add_argument("--solver-seed", required=True, type=int)
        if command == "assemble":
            p.add_argument("--cutoff", required=True, type=float, choices=[10, 60])
        if command == "collect":
            p.add_argument("--policies", choices=["D", "G", "C"], nargs="+", default=["D", "G", "C"])
            p.add_argument("--splits", choices=["train", "validation"], nargs="+", default=["train", "validation"])
        if command == "confirm":
            p.add_argument("--cpu", type=int)
    p = sub.add_parser("smac-smoke", help="Test real pinned SMAC ask/tell API without running a TSP solver")
    p.add_argument("--output", type=Path)
    p = sub.add_parser("smac-model-smoke", help="Exercise all five real SMAC models beyond initialization with full geometry dimensions")
    p.add_argument("--output", type=Path)
    p = sub.add_parser("bundle", help="Create the small, self-contained server upload archive")
    p.add_argument("--output", type=Path, default=PROJECT_ROOT / "configuration_optimization.tar.gz")
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "cleaned_data")
    return result


def doctor(qsopt_dir=None):
    from .qsopt import resolve_qsopt_dir, validate_qsopt
    qsopt_dir = resolve_qsopt_dir(qsopt_dir)
    result = {"system": system_information(), "tools": {n: shutil.which(n) for n in ["cc", "c++", "make", "javac", "java", "jar"]}, "packages": {}, "issues": []}
    for name in ["smac", "ConfigSpace", "numpy", "scipy", "scikit-learn"]:
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = None
            result["issues"].append(f"Missing Python dependency: {name}")
    if platform.system() != "Linux":
        result["issues"].append("Production tuning must be built/qualified/frozen on the Linux server")
    result["issues"].extend(f"Missing compiler/JDK tool: {n}" for n, path in result["tools"].items() if path is None)
    if qsopt_dir:
        result["qsopt"] = {n: str((qsopt_dir / n).resolve()) if (qsopt_dir / n).is_file() else None for n in ["qsopt.a", "qsopt.h"]}
        result["issues"].extend(f"Missing exact-Concorde LP dependency: {n}" for n, path in result["qsopt"].items() if path is None)
        if all(result["qsopt"].values()):
            try:
                result["qsopt_compatibility"] = validate_qsopt(qsopt_dir)
            except (ValueError, OSError) as exc:
                result["issues"].append(str(exc))
    else:
        result["issues"].append("Provide a host-compatible directory containing qsopt.a and qsopt.h for exact Concorde")
    return result


def smac_smoke(output=None):
    from .tuning import _facade, check_smac
    from smac.runhistory import TrialValue
    check_smac()

    def run(root):
        optimizer = _facade(root, "CLK", ["training_fixture_a", "training_fixture_b"], 0, [1729, 1733, 1741],
            instance_features={"training_fixture_a": [50.0, .1], "training_fixture_b": [100.0, .8]})
        for _ in range(18):
            info = optimizer.ask()
            if info.instance not in {"training_fixture_a", "training_fixture_b"} or info.seed not in {1729, 1733, 1741}:
                raise ConfigurationError("SMAC seed/instance adapter contract failed")
            cost = float(dict(info.config)["K"]) + (0 if info.instance.endswith("a") else .01)
            optimizer.tell(info, TrialValue(cost=cost, time=.001, cpu_time=.001))
        incumbent = optimizer.intensifier.get_incumbent()
        if incumbent is None:
            raise ConfigurationError("SMAC did not select an incumbent")
        return {"real_smac_api_passed": True, "trials": 18, "incumbent": plain_configuration(incumbent),
                "registered_solver_seeds": list(optimizer.intensifier._tf_seeds),
                "instance_features_enabled": True, "TSP_solvers_executed": False}
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        return run(output)
    with tempfile.TemporaryDirectory(prefix="srs-real-smac-smoke-") as temporary:
        return run(Path(temporary))


def smac_model_smoke(output=None):
    """Validate the production RF/selection path, not just initial ask/tell calls."""
    import math
    import numpy as np
    from smac.main.exceptions import ConfigurationSpaceExhaustedException
    from smac.runhistory import TrialValue
    from .features import FEATURE_NAMES
    from .tuning import _facade, check_smac

    software = check_smac()
    width = len(FEATURE_NAMES)
    features = {f"geometry_fixture_{i:02d}":
                [math.sin((i + 1) * (j + 1)) + i / (j + 2) for j in range(width)]
                for i in range(12)}
    seeds = [1729, 1733, 1741]

    def run(root):
        results = {}
        for solver in SOLVERS:
            optimizer = _facade(root / solver, solver, sorted(features), 0, seeds,
                                instance_features=features)
            # This instrumentation observes the pinned SMAC implementation; it
            # leaves training, acquisition, racing and predictions unchanged.
            model = optimizer._model
            original_train, original_predict = model.train, model.predict_marginalized
            training_rows, predictions = [], []

            def train(X, Y, _original=original_train):
                training_rows.append(int(X.shape[0]))
                return _original(X, Y)

            def predict(X, _original=original_predict):
                predictions.append(int(X.shape[0]))
                return _original(X)

            model.train, model.predict_marginalized = train, predict
            trials = 0
            exhausted = False
            while trials < 256:
                try:
                    info = optimizer.ask()
                except ConfigurationSpaceExhaustedException:
                    exhausted = True
                    break
                if info.instance not in features or info.seed not in seeds:
                    raise ConfigurationError(f"SMAC model fixture seed/instance violation: {solver}")
                encoded = np.nan_to_num(info.config.get_array(), nan=0.0)
                cost = float(1. + np.dot(encoded, encoded) + .001 * features[info.instance][0])
                optimizer.tell(info, TrialValue(cost=cost, time=.001, cpu_time=.001))
                trials += 1
                if trials >= 80 and any(n > 4 for n in training_rows) and predictions:
                    break
            expected_width = len(optimizer.scenario.configspace) + width
            forest_width = None if model._rf is None else int(model._rf.n_features_in_)
            if (trials < 8 or not any(n > 4 for n in training_rows) or not predictions or
                    model._apply_pca or forest_width != expected_width or
                    optimizer.intensifier.get_incumbent() is None):
                raise ConfigurationError(f"SMAC model-based feature contract not exercised/passed: {solver}")
            results[solver] = {"trials": trials, "model_training_calls": len(training_rows),
                               "max_training_rows": max(training_rows),
                               "marginalized_prediction_calls": len(predictions),
                               "configuration_and_instance_feature_width": forest_width,
                               "native_finite_space_exhaustion": exhausted,
                               "pca_enabled": bool(model._apply_pca)}
            print(f"Model smoke passed: {solver} ({trials} trials, {len(training_rows)} model fits)",
                  file=sys.stderr, flush=True)
        return {"real_smac_model_api_passed": True, "smac_version": software["smac"],
                "instance_feature_count": width, "all_five_solver_spaces": results,
                "total_trials": sum(v["trials"] for v in results.values()),
                "TSP_solvers_executed": False}

    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        return run(output)
    with tempfile.TemporaryDirectory(prefix="srs-real-smac-model-smoke-") as temporary:
        return run(Path(temporary))


def _base_command(args, command):
    return [sys.executable, str(PROJECT_ROOT / "configure_solvers.py"), command,
            "--workspace", str(args.workspace.resolve()), "--data-root", str(args.data_root.resolve()),
            "--protocol", str(args.protocol.resolve()), "--run", args.run]


def dispatch(args):
    command = args.command
    if command == "doctor":
        report = doctor(args.qsopt_dir)
        print(json.dumps(report, indent=2))
        if args.strict and report["issues"]:
            raise ConfigurationError("Resolve the listed environment issues before production tuning")
        return None
    if command == "verify-upload":
        from .bundle import verify_upload
        return verify_upload(args.root)
    if command == "prepare":
        from .preparation import prepare_configuration
        p = prepare_configuration(PROJECT_ROOT, args.data_root, args.protocol, args.workspace / "prepared")
        return {"prepared": p["_root"], "cluster_count": p["cluster_count"], "search_count": p["search_count"], "confirmation_count": p["confirmation_count"], "spec_sha256": p["_spec_sha256"]}
    if command == "build":
        from .builds import build_workspace
        from .qsopt import resolve_qsopt_dir
        qsopt_dir = resolve_qsopt_dir(args.qsopt_dir)
        if qsopt_dir is None and not args.allow_partial_build:
            raise ConfigurationError("No compatible bundled QSopt found for this host. Use --qsopt-dir with a matching library. Partial builds are development-only.")
        p = build_workspace(args.workspace, args.source_root, qsopt_dir, args.jobs)
        return {"built_solvers": list(p["solvers"]), "missing_solvers": p["missing_solvers"], "registry_sha256": p["identity_sha256"]}
    if command == "qualify":
        from .qualification import qualify
        cpu = args.cpu
        if cpu is None and hasattr(os, "sched_getaffinity"):
            cpu = min(os.sched_getaffinity(0))
        p = qualify(args.workspace, args.data_root, solvers=args.solvers, cutoffs=args.cutoffs, maximum=args.panel_size, cpu=cpu)
        return {"all_five_qualified": p["all_five_qualified"], "measurements": len(p["measurements"]), "sha256": p["sha256"]}
    if command == "freeze-run":
        from .tuning import freeze_run
        p = freeze_run(args.workspace, args.run, args.budget_hours, args.workers, args.max_trials, pilot=args.pilot)
        return {"run": p["name"], "sha256": p["sha256"], "workers": p["workers"], "budget_hours_per_policy_cell": args.budget_hours, "pilot": p["pilot"]}
    if command == "tune-cell":
        from .tuning import tune_cell
        return tune_cell(args.workspace, args.data_root, args.run, args.solver, args.cutoff, args.optimizer_seed, cpu=args.cpu)
    if command == "archive-incomplete":
        from .tuning import archive_incomplete
        return archive_incomplete(args.workspace, args.run, args.solver, args.cutoff, args.optimizer_seed, args.reason)
    if command == "tune":
        from .tuning import load_run
        from .scheduling import execute_jobs
        run, spec, _ = load_run(args.workspace, args.run)
        jobs = args.jobs or run["workers"]
        if not 1 <= jobs <= run["workers"]:
            raise ConfigurationError("Jobs must fit the frozen worker count")
        commands = []
        for solver in SOLVERS:
            for cutoff in spec["budgets_seconds"]:
                for seed in run["optimizer_seeds"]:
                    commands.append((f"{solver}_{cutoff:g}s_optimizer{seed}", _base_command(args, "tune-cell") +
                        ["--solver", solver, "--cutoff", str(cutoff), "--optimizer-seed", str(seed)]))
        return execute_jobs(commands, run["cpu_ids"][:jobs], args.workspace / "experiments" / args.run / "logs", execute=args.execute)
    if command == "confirm":
        from .confirmation import confirm
        p = confirm(args.workspace, args.data_root, args.run, cpu=args.cpu)
        return {"configurations_frozen": True, "sha256": p["sha256"], "public_outcomes_used": False}
    if command == "collect-cell":
        from .collection import collect_cell
        return collect_cell(args.workspace, args.data_root, args.run, args.policy, args.split, args.cutoff, args.solver_seed, args.solver, cpu=args.cpu, protocol_path=args.protocol)
    if command == "assemble":
        from .collection import assemble_collection
        return assemble_collection(args.workspace, args.data_root, args.protocol, args.run, args.policy, args.split, args.cutoff, args.solver_seed)
    if command == "collect":
        from .tuning import load_run
        from .scheduling import execute_jobs
        from .collection import assemble_collection
        from .confirmation import load_configurations
        run, spec, _ = load_run(args.workspace, args.run)
        load_configurations(args.workspace / "experiments" / args.run / "confirmation/frozen_configurations.json")
        jobs = args.jobs or run["workers"]
        if not 1 <= jobs <= run["workers"]:
            raise ConfigurationError("Collection jobs must fit frozen worker allocation")
        groups, commands = [], []
        for policy in args.policies:
            for split in args.splits:
                seeds = spec["seed_namespaces"]["label_collection"][:1] if split == "train" else spec["seed_namespaces"]["label_collection"]
                for cutoff in spec["budgets_seconds"]:
                    for seed in seeds:
                        groups.append((policy, split, cutoff, seed))
                        for solver in SOLVERS:
                            commands.append((f"{policy}_{split}_{cutoff:g}s_seed{seed}_{solver}", _base_command(args, "collect-cell") +
                                ["--policy", policy, "--split", split, "--cutoff", str(cutoff), "--solver-seed", str(seed), "--solver", solver]))
        result = execute_jobs(commands, run["cpu_ids"][:jobs], args.workspace / "collection_logs" / args.run, execute=args.execute)
        if args.execute:
            for policy, split, cutoff, seed in groups:
                assemble_collection(args.workspace, args.data_root, args.protocol, args.run, policy, split, cutoff, seed)
        return result
    if command == "status":
        from .tuning import load_run
        run, spec, _ = load_run(args.workspace, args.run)
        cells = list((args.workspace / "experiments" / args.run / "cells").glob("*/completion.json"))
        return {"run": args.run, "completed_search_cells": len(cells), "expected_search_cells": len(SOLVERS)*len(spec["budgets_seconds"])*len(run["optimizer_seeds"]),
                "configuration_table_exists": (args.workspace / "experiments" / args.run / "confirmation/frozen_configurations.json").exists(),
                "collection_groups": len(list((args.workspace / "collections" / args.run).glob("*/*/*/seed*/completion.json")))}
    if command == "smac-smoke":
        return smac_smoke(args.output)
    if command == "smac-model-smoke":
        return smac_model_smoke(args.output)
    if command == "bundle":
        from .bundle import make_bundle
        return make_bundle(args.output, data_root=args.data_root)
    raise ConfigurationError(f"Unknown command: {command}")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = dispatch(args)
        if result is not None:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    except (ConfigurationError, ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        print(f"Step 4 failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
