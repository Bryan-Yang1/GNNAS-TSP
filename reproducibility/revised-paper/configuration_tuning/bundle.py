"""Create an auditable upload archive containing code, sources and selected inputs."""
from __future__ import annotations

from pathlib import Path
import shutil
import tarfile
import tempfile

from .common import ConfigurationError, PROJECT_ROOT, file_hash, tree_manifest, write_json


def make_bundle(destination, project_root=PROJECT_ROOT, data_root=None):
    from evaluation_protocol import load_frozen_protocol
    from .qsopt import validate_qsopt
    project_root = Path(project_root).resolve()
    data_root = Path(data_root or project_root / "cleaned_data").resolve()
    destination = Path(destination).resolve()
    if destination.exists():
        raise ConfigurationError(f"Refusing to replace existing upload archive: {destination}")
    protocol = load_frozen_protocol(project_root / "revision/protocol/protocol.json")
    qsopt_root = project_root / "dependencies/qsopt"
    qsopt = validate_qsopt(qsopt_root / "linux-x86_64", system="Linux", machine="x86_64", bits=64)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="srs-step4-bundle-", dir=destination.parent) as temporary:
        root = Path(temporary) / "srs_step4"
        root.mkdir()
        for relative in ["configure_solvers.py", "evaluation_protocol.py", "solver_labels.py", "requirements_step4.txt",
                         "STEP4_SERVER_RUN.md", "STEP4_SMAC_CLUSTER_CONFIGURATION_PLAN.md", "SMAC_SERVER_FIX.md",
                         "SMAC_RF_SERVER_FIX.md", "CONCORDE_SERVER_RECOVERY.md", "recover_smac_rf.py",
                         "confirm_parallel.py"]:
            shutil.copy2(project_root / relative, root / relative)
        shutil.copytree(project_root / "configuration_tuning", root / "configuration_tuning",
                        ignore=shutil.ignore_patterns("__pycache__", ".DS_Store", "*.pyc"))
        shutil.copytree(project_root / "source code for five solvers", root / "source code for five solvers",
                        ignore=shutil.ignore_patterns(".DS_Store", ".git", "*.o"))
        shutil.copytree(project_root / "revision/protocol", root / "revision/protocol")
        shutil.copytree(qsopt_root, root / "dependencies/qsopt",
                        ignore=shutil.ignore_patterns(".DS_Store", "__pycache__"))
        tests = root / "tests"
        tests.mkdir()
        for test in sorted((project_root / "tests").glob("test_configuration_*.py")):
            shutil.copy2(test, tests / test.name)
        ids = protocol["_splits"]["train"] + protocol["_splits"]["validation"]
        for instance_id in ids:
            metadata = protocol["_manifest"][instance_id]
            relative = Path(metadata["source_folder"]) / metadata["group"] / f"{instance_id}.tsp"
            original = data_root / relative
            if file_hash(original) != metadata["instance_sha256"]:
                raise ConfigurationError(f"Selected upload instance changed: {instance_id}")
            target = root / "cleaned_data" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, target)
        write_json(root / "UPLOAD_MANIFEST.json", {"schema_version": "srs_step4_upload_v2",
            "protocol_sha256": protocol["_protocol_sha256"], "instance_count": len(ids),
            "included": "All 1,753 synthetic training/validation coordinate files; original solver sources; tuning code; immutable v1 protocol metadata; Linux x86-64 QSopt static library/header",
            "bundled_qsopt": {"directory": "dependencies/qsopt/linux-x86_64", "system": "Linux", "architecture": "x86_64", "bits": 64,
                              "library_sha256": qsopt["archive"]["sha256"], "header_sha256": qsopt["header_sha256"]},
            "excluded": "Public instance payloads, old solver traces, paper/results, old model checkpoints, generated builds and large historical archives",
            "files": tree_manifest(root)})
        with tarfile.open(destination, "w:gz") as archive:
            archive.add(root, arcname="srs_step4")
    return {"archive": str(destination), "sha256": file_hash(destination), "size_bytes": destination.stat().st_size,
            "instances": len(ids)}


def verify_upload(root):
    from .common import read_json, confined
    root = Path(root).resolve()
    manifest = read_json(root / "UPLOAD_MANIFEST.json")
    for relative, expected in manifest["files"].items():
        if file_hash(confined(root, relative)) != expected:
            raise ConfigurationError(f"Upload file missing/changed: {relative}")
    return {"files_verified": len(manifest["files"]), "instances": manifest["instance_count"],
            "protocol_sha256": manifest["protocol_sha256"]}
