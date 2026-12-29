"""Bounded single-host scheduling; one child job pinned to each allocated CPU."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import shlex
import subprocess
import threading

from .common import ConfigurationError


def execute_jobs(commands, cpus, log_root, *, execute=False):
    log_root = Path(log_root)
    for label, command in commands:
        print(f"[{label}] {shlex.join([str(c) for c in command])}", flush=True)
    if not execute:
        print(f"Dry run: {len(commands)} jobs; no solver/tuning job executed.", flush=True)
        return {"jobs": len(commands), "executed": False}
    if not cpus or len(set(cpus)) != len(cpus):
        raise ConfigurationError("Provide distinct allocated CPU slots")
    log_root.mkdir(parents=True, exist_ok=True)
    pending = queue.Queue()
    for item in commands:
        pending.put(item)
    failures, lock, stop = [], threading.Lock(), threading.Event()

    def worker(cpu):
        while not stop.is_set():
            try:
                label, command = pending.get_nowait()
            except queue.Empty:
                return
            path = log_root / f"{label}.log"
            # No shell interpolation. The CLI child pins its own process before
            # running SMAC; all solver descendants inherit that allocation.
            try:
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"command": command, "cpu": cpu}) + "\n")
                    handle.flush()
                    run = subprocess.run([str(c) for c in command] + ["--cpu", str(cpu)],
                        stdout=handle, stderr=subprocess.STDOUT,
                        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
                if run.returncode:
                    raise ConfigurationError(f"Child exited with code {run.returncode}")
            except Exception as exc:
                with lock:
                    failures.append({"job": label, "error": str(exc), "log": str(path)})
                stop.set()
                return
            finally:
                pending.task_done()
    threads = [threading.Thread(target=worker, args=(cpu,), daemon=False) for cpu in cpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failures:
        raise ConfigurationError(f"A server job failed; new jobs stopped, already running jobs finished. See {failures}")
    return {"jobs": len(commands), "executed": True}
