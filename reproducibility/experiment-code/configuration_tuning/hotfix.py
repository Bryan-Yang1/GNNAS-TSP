#!/usr/bin/env python3
"""Install the bundled, hash-checked SMAC hotfix without touching experiment data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Patch path escapes project: {relative}")
    return path


def apply(project_root, package_root=None):
    root = Path(project_root).resolve()
    package = Path(package_root or Path(__file__).resolve().parent).resolve()
    metadata = json.loads((package / "PATCH_MANIFEST.json").read_text())
    label = metadata.get("label", "SMAC fix")
    if not (root / "configure_solvers.py").is_file():
        raise ValueError("Use --project-root pointing to the folder containing configure_solvers.py")
    manifest_path = root / "UPLOAD_MANIFEST.json"
    if not manifest_path.is_file() or digest(manifest_path) not in {
            metadata["old_upload_manifest_sha256"], metadata["new_upload_manifest_sha256"]}:
        raise ValueError("This patch does not match the installed release; use the complete updated archive in a fresh folder")
    pending = []
    for relative, hashes in metadata["files"].items():
        target, source = local(root, relative), local(package / "files", relative)
        if digest(source) != hashes["new_sha256"]:
            raise ValueError(f"Corrupt patch payload: {relative}")
        actual = digest(target) if target.is_file() else None
        if actual == hashes["new_sha256"]:
            continue
        if actual != hashes["old_sha256"]:
            raise ValueError(f"Installed file differs from the expected release: {relative}; nothing was replaced")
        pending.append(relative)
    if not pending:
        print(f"{label} already applied; no files changed.")
        return {"installed": [], "backup": None}
    backup = root / "smac_fix_backups" / str(time.time_ns())
    backup.mkdir(parents=True, exist_ok=False)
    # Publish the new upload manifest last, after all its changed payloads exist.
    pending.sort(key=lambda name: (name == "UPLOAD_MANIFEST.json", name))
    for relative in pending:
        target, source = local(root, relative), local(package / "files", relative)
        if target.exists():
            old = local(backup, relative)
            old.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, old)
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".smac-fix-", dir=target.parent)
        os.close(descriptor)
        try:
            shutil.copy2(source, temporary)
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    report = {"installed": pending, "backup": str(backup)}
    (backup / "APPLIED.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{label} applied. Backups: {backup}")
    if not metadata.get("automated_recovery_follows", False):
        print("Run: python configure_solvers.py verify-upload")
        print("Run: python configure_solvers.py smac-smoke")
        if (root / "step4_workspace/build/registry.json").exists():
            print("An older build exists: preserve it and use --workspace step4_workspace_smac_fixed for prepare/build/qualify/tuning.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        apply(args.project_root)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"SMAC patch not applied: {exc}\n")


if __name__ == "__main__":
    main()
