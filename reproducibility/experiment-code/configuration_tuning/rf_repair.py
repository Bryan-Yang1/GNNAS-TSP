#!/usr/bin/env python3
"""Entry point copied into the RF patch; validate, install, then recover safely."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    package = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=package.parent)
    parser.add_argument("--source-workspace", type=Path)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--apply-only", action="store_true", help="Install/verify code without rebuilding a workspace")
    args = parser.parse_args()
    root = args.project_root.resolve()
    source = (args.source_workspace or root / "step4_workspace").resolve()
    target = (args.workspace or root / "step4_workspace_rf_fixed").resolve()
    try:
        metadata = json.loads((package / "PATCH_MANIFEST.json").read_text())
        helper_path = package / "files/recover_smac_rf.py"
        if hashlib.sha256(helper_path.read_bytes()).hexdigest() != metadata["files"]["recover_smac_rf.py"]["new_sha256"]:
            raise ValueError("Corrupt recovery helper; no project files changed")
        helper = module_from_file("srs_rf_recovery_payload", helper_path)
        active = helper.active_project_jobs(root)
        if active:
            raise ValueError(f"Project CLI jobs are active; no files changed: {active}")
        if not args.apply_only:
            helper.source_run(source)
            helper.validate_target(root, source, target)
        installer_path = package / "apply.py"
        if hashlib.sha256(installer_path.read_bytes()).hexdigest() != metadata["installer_sha256"]:
            raise ValueError("Corrupt patch installer; no project files changed")
        installer = module_from_file("srs_rf_patch_installer", installer_path)
        installer.apply(root, package)
        verify = subprocess.run([sys.executable, str(root / "configure_solvers.py"), "verify-upload"], cwd=root)
        if verify.returncode:
            raise ValueError("Patched upload verification failed; recovery has not started")
        if args.apply_only:
            print("RF code fix installed and verified; no experiment workspace was changed.")
            return
        result = subprocess.run([sys.executable, str(root / "recover_smac_rf.py"),
            "--project-root", str(root), "--source-workspace", str(source), "--workspace", str(target)], cwd=root)
        if result.returncode:
            raise ValueError("Recovery checks stopped; see the stage error above. Existing experiments are preserved.")
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"SMAC RF repair stopped: {exc}\n")


if __name__ == "__main__":
    main()
