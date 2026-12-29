"""Run the frozen Policy C candidates with model seed 0, 10s before 60s."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
from queue import SimpleQueue
import subprocess
import sys
from uuid import uuid4

from configuration_tuning.confirmation import load_configurations
from evaluation_protocol import load_frozen_protocol, sha256_file


ROOT = Path(__file__).resolve().parent
TRAINER = ROOT / "main.py"
CUTOFFS = (10, 60)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def matches_run(config, options, identity):
    return (config["schema_version"] == "gnn_configured_run_v1"
            and config["mode"] == "development"
            and config["protocol_sha256"] == identity["protocol_sha256"]
            and config["script_sha256"] == identity["script_sha256"]
            and config["runtime_module_sha256"] == identity["runtime_module_sha256"]
            and config["configured_portfolio"]["configuration_table_sha256"] == identity["table_sha256"]
            and config["configured_portfolio"]["policy"] == "C"
            and all(config["arguments"].get(key) == value for key, value in options.items()))


def verify_completion(directory, options, protocol_sha256):
    completion = read_json(directory / "completion.json")
    if (completion["schema_version"] != "gnn_configured_development_completion_v1"
            or completion["mode"] != "development"
            or completion["protocol_sha256"] != protocol_sha256
            or completion["time_limit"] != options["time_limit"]
            or completion["train_seed"] != options["train_seed"]
            or completion["epochs_completed"] != options["max_epochs"]
            or completion["max_epochs"] != options["max_epochs"]
            or completion["checkpoint_file"] != "best_checkpoint.pth"):
        raise RuntimeError(f"Invalid completion record in {directory}")
    for filename, key in (("best_checkpoint.pth", "checkpoint_sha256"),
                          ("run_config.json", "run_config_sha256"),
                          ("history.json", "history_sha256")):
        if sha256_file(directory / filename) != completion[key]:
            raise RuntimeError(f"Hash mismatch for {directory / filename}")
    for filename in ("best_checkpoint.json", "validation_predictions_best.json"):
        if not (directory / filename).is_file():
            raise RuntimeError(f"Missing {directory / filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs=3, required=True, metavar="GPU")
    parser.add_argument("--configured-workspace", type=Path, default=ROOT / "step4_workspace_concorde_fixed_v3")
    parser.add_argument("--results-root", type=Path, default=ROOT / "outputs" / "configured")
    parser.add_argument("--execute", action="store_true", help="Start jobs. The default prints the queue.")
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus) or any(not gpu or "," in gpu for gpu in args.gpus):
        parser.error("Provide three distinct GPU IDs or UUIDs, separated by spaces.")

    workspace = args.configured_workspace.resolve()
    results = args.results_root.resolve()
    protocol = load_frozen_protocol()
    table = load_configurations(workspace / "experiments/main/confirmation/frozen_configurations.json",
                                verify_evidence=False)
    if table["protocol_sha256"] != protocol["_protocol_sha256"]:
        raise RuntimeError("The configured portfolio uses a different frozen protocol.")
    identity = {
        "protocol_sha256": protocol["_protocol_sha256"],
        "table_sha256": table["sha256"],
        "script_sha256": sha256_file(TRAINER),
        "runtime_module_sha256": {
            name: sha256_file(ROOT / name) for name in ("solver_labels.py", "evaluation_protocol.py")
        },
    }
    registry = read_json(Path(protocol["_root"]) / protocol["files"]["candidate_registry"])
    base = registry["fixed_base_configuration"]
    base_options = dict(train_seed=0, max_epochs=base["epochs"], validate_every=1,
                        learning_rate=base["lr"], decay_rate=base["decay_rate"],
                        decay_every=base["decay_every_epochs"], hidden_dim=base["hidden_dim"],
                        num_layers=base["num_layers"], mlp_layers=base["mlp_layers"],
                        num_neighbors=base["num_neighbors"], node_limit=protocol["node_limit"],
                        rank_method=protocol["rank_method"], no_tour_penalty_factor=protocol["training_penalty_factor"])
    jobs = {(cutoff, candidate["candidate_id"]): dict(base_options, **candidate, time_limit=cutoff)
            for cutoff in CUTOFFS for candidate in registry["candidates"]}

    if args.execute:
        results.mkdir(parents=True, exist_ok=True)
    lock = (results / ".configured_sweep.lock").open("a") if args.execute else nullcontext()
    with lock as handle:
        if args.execute:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("A configured sweep is already running for this output directory.") from None

        completed = {}
        for marker in sorted(results.glob("*/completion.json")):
            config = read_json(marker.with_name("run_config.json"))
            saved = config["arguments"]
            key = (saved.get("time_limit"), saved.get("candidate_id"))
            if key in jobs and matches_run(config, jobs[key], identity):
                verify_completion(marker.parent, jobs[key], identity["protocol_sha256"])
                if key in completed:
                    raise RuntimeError(f"Multiple matching completed runs for {key}")
                completed[key] = marker.parent
                print(f"Reuse {key[0]:g}s {key[1]}: {marker.parent.name}", flush=True)

        pending = {cutoff: [options for key, options in jobs.items() if key[0] == cutoff and key not in completed]
                   for cutoff in CUTOFFS}
        for cutoff in CUTOFFS:
            print(f"{cutoff}s: {len(pending[cutoff])} pending of {len(registry['candidates'])} variants", flush=True)
            for options in pending[cutoff]:
                print(f"  {options['candidate_id']}", flush=True)
        if not args.execute or not any(pending.values()):
            return

        slots = SimpleQueue()
        for gpu in args.gpus:
            env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu, "PYTHONHASHSEED": "0"}
            subprocess.run([sys.executable, "-c", "import torch, torch_geometric; "
                            "assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(0))"],
                           env=env, check=True)
            slots.put((gpu, env))

        logs = results / "launcher_logs"
        logs.mkdir(exist_ok=True)

        def run_job(options):
            gpu, env = slots.get()
            try:
                cutoff, candidate = options["time_limit"], options["candidate_id"]
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                name = f"development_{candidate}_{cutoff}s_seed0_{timestamp}_{uuid4().hex[:8]}"
                log = logs / f"{name}.log"
                command = [sys.executable, "-u", str(TRAINER), "--mode", "development", "--device", "cuda",
                           "--configured_workspace", str(workspace), "--configured_run", "main",
                           "--results_root", str(results), "--run_id", name]
                for key, value in options.items():
                    command.extend((f"--{key}", str(value)))
                print(f"Start {cutoff}s {candidate} on GPU {gpu}: {log}", flush=True)
                with log.open("x", encoding="utf-8") as output:
                    status = subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT)
                if status.returncode:
                    raise RuntimeError(f"{cutoff}s {candidate} exited {status.returncode}. See {log}")
                directory = results / name
                if not matches_run(read_json(directory / "run_config.json"), options, identity):
                    raise RuntimeError(f"Unexpected run configuration in {directory}")
                verify_completion(directory, options, identity["protocol_sha256"])
                print(f"Finished {cutoff}s {candidate} on GPU {gpu}", flush=True)
            finally:
                slots.put((gpu, env))

        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            for cutoff in CUTOFFS:
                failures = []
                stage = [pool.submit(run_job, options) for options in pending[cutoff]]
                for job in as_completed(stage):
                    try:
                        job.result()
                    except Exception as exc:
                        failures.append(str(exc))
                        print(f"Failed: {exc}", file=sys.stderr, flush=True)
                if failures:
                    raise SystemExit(f"{cutoff}s phase had {len(failures)} failure(s). Rerun to resume pending jobs.")
                print(f"{cutoff}s phase complete.", flush=True)


if __name__ == "__main__":
    main()
