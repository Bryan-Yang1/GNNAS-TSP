"""Install the Concorde recovery package and prepare the replacement run."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys


def main():
    package = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=package.parent)
    parser.add_argument("--source-workspace", type=Path)
    parser.add_argument("--failed-workspace", type=Path)
    parser.add_argument("--confirmation-workspace", type=Path)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--apply-only", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    source = (args.source_workspace or root / "step4_workspace_rf_fixed").resolve()
    failed = (args.failed_workspace or root / "step4_workspace_concorde_fixed").resolve()
    confirmation = (args.confirmation_workspace or root / "step4_workspace_concorde_fixed_v2").resolve()
    target = (args.workspace or root / "step4_workspace_concorde_fixed_v3").resolve()
    try:
        metadata = json.loads((package / "PATCH_MANIFEST.json").read_text())
        support = root / "recover_smac_rf.py"
        if hashlib.sha256(support.read_bytes()).hexdigest() != metadata["recovery_support_sha256"]:
            raise ValueError("Installed recovery support differs from the RF-fixed release")
        helpers = runpy.run_path(str(support))
        if helpers["active_project_jobs"](root):
            raise ValueError("Project CLI jobs are still active")
        if not args.apply_only:
            helpers["source_run"](source)
            helpers["source_run"](failed)
            helpers["source_run"](confirmation)
            helpers["validate_target"](root, source, target)
            helpers["validate_target"](root, failed, target)
            helpers["validate_target"](root, confirmation, target)
        installer = package / "apply.py"
        if hashlib.sha256(installer.read_bytes()).hexdigest() != metadata["installer_sha256"]:
            raise ValueError("Corrupt patch installer")
        with ExitStack() as stack:
            lock_path = confirmation / "experiments/main/confirmation/.parallel.lock"
            if lock_path.is_file():
                lock = stack.enter_context(lock_path.open("r+"))
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ValueError("Parallel confirmation is still active in the v2 workspace") from exc
            runpy.run_path(str(installer))["apply"](root, package)
            subprocess.run([sys.executable, str(root / "configure_solvers.py"), "verify-upload"], cwd=root, check=True)
            if not args.apply_only:
                subprocess.run([sys.executable, "-m", "configuration_tuning.concorde_recovery",
                                "--source-workspace", str(source), "--failed-workspace", str(failed),
                                "--confirmation-workspace", str(confirmation), "--workspace", str(target)],
                               cwd=root, check=True)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Concorde repair stopped: {exc}\n")


if __name__ == "__main__":
    main()
