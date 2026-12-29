"""One isolated solver invocation, an external deadline, and independent tour checks."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

from .common import (ConfigurationError, canonical_instance, file_hash, json_hash,
                     read_instance, read_json, verify_tour, write_json)
from .spaces import validate_configuration


def _clock_ns():
    # The instrumented native solvers use clock_gettime(CLOCK_MONOTONIC).
    # Python monotonic_ns() has a different epoch on some macOS installations.
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


def _child_affinity(cpu):
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})


def read_events(path, instance, cutoff, *, require_commits=False):
    accepted, configurations, rejected_late, errors = [], [], 0, []
    path = Path(path)
    if not path.exists():
        return accepted, configurations, rejected_late, errors
    lines = path.read_bytes().splitlines(keepends=True)
    previous = -math.inf
    commits = {}
    seen_ids = set()
    for number, raw in enumerate(lines, 1):
        try:
            event = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            if number == len(lines) and not raw.endswith(b"\n"):
                continue  # A killed write may leave an incomplete terminal fragment.
            errors.append(f"Invalid complete event line {number}")
            continue
        if not isinstance(event, dict):
            errors.append(f"Event {number} is not a JSON object")
            continue
        if event.get("event") == "configuration":
            configurations.append(event.get("effective_parameters", {}))
            continue
        if event.get("event") == "commit":
            event_id, committed = event.get("event_id"), event.get("elapsed_wall_seconds")
            if type(event_id) is not int or event_id in commits or isinstance(committed, bool) or not isinstance(committed, (int, float)) or not math.isfinite(committed) or committed < 0:
                errors.append(f"Invalid/duplicate commit at event {number}")
            else:
                commits[event_id] = committed
            continue
        elapsed = event.get("elapsed_wall_seconds")
        if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
            errors.append(f"Invalid wall timestamp at event {number}")
            continue
        if elapsed < previous:
            errors.append(f"Wall timestamps regressed at event {number}")
        previous = elapsed
        if elapsed > cutoff:
            rejected_late += 1
            continue
        try:
            if event.get("reported_cost") is None:
                raise ConfigurationError("Missing reported tour cost")
            value = verify_tour(instance, event.get("tour"), event.get("reported_cost"))
        except ConfigurationError as exc:
            errors.append(f"Event {number}: {exc}")
            continue
        if require_commits:
            event_id = event.get("event_id")
            if type(event_id) is not int or event_id in seen_ids:
                errors.append(f"Missing/duplicate incumbent event_id at event {number}")
                continue
            seen_ids.add(event_id)
        accepted.append({**event, "verified_cost": value})
    if require_commits:
        finalized = []
        for event in accepted:
            committed = commits.get(event["event_id"])
            if committed is None:
                continue  # Conservatively drop a tour interrupted before commit.
            if committed < event["elapsed_wall_seconds"]:
                errors.append(f"Commit precedes discovery for event {event['event_id']}")
            elif committed > cutoff:
                rejected_late += 1
            else:
                finalized.append({**event, "commit_wall_seconds": committed})
        accepted = finalized
    return accepted, configurations, rejected_late, errors


def run_solver(solver, instance_path, configuration, solver_seed, cutoff_seconds, binary,
               output_root, *, cpu=None, binary_sha256=None, context=None):
    """Return raw measurements; never invent a tour cost for an unavailable result."""
    if not math.isfinite(cutoff_seconds) or cutoff_seconds <= 0:
        raise ConfigurationError("Cutoff must be positive finite wall seconds")
    if type(solver_seed) is not int or not 0 <= solver_seed < 2**31:
        raise ConfigurationError("Solver seed must be an integer in [0, 2**31)")
    if cpu is not None and (not hasattr(os, "sched_setaffinity") or cpu not in os.sched_getaffinity(0)):
        raise ConfigurationError(f"CPU {cpu} is not available to this process")
    binary = Path(binary).resolve()
    if solver == "LKH" and any(c.isspace() for c in str(Path(output_root).resolve())):
        raise ConfigurationError("LKH parameter-file paths require a workspace without whitespace")
    actual_binary_hash = file_hash(binary)
    if binary_sha256 and actual_binary_hash != binary_sha256:
        raise ConfigurationError(f"Solver binary changed: {binary}")
    instance = read_instance(instance_path)
    effective = validate_configuration(solver, configuration, n_nodes=instance["dimension"])
    directory = Path(output_root).resolve() / f"{solver}_{uuid.uuid4().hex}"
    directory.mkdir(parents=True, exist_ok=False)
    canonical = directory / "instance.tsp"
    prep_started = time.perf_counter()
    canonical_instance(instance, canonical)
    if solver in {"CLK", "LKH", "CONCORDE"}:
        from .native_solvers import command_for_native
        command = command_for_native(solver, binary, canonical, effective, solver_seed, directory)
    else:
        from .eax_maos import command_for_managed
        command = command_for_managed(solver, binary, canonical, effective, solver_seed, directory)
    # Canonicalization/parameter staging is measured separately. It is performed for every
    # arm. Solver startup/parsing/preprocessing/search are all inside the deadline.
    staging_seconds = time.perf_counter() - prep_started
    event_path = directory / "events.jsonl"
    start_ns = _clock_ns()
    environment = {**os.environ, "SRS_EVENT_LOG": str(event_path),
                   "SRS_START_MONOTONIC_NS": str(start_ns), "SRS_SOLVER_SEED": str(solver_seed),
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    deadline = start_ns / 1e9 + cutoff_seconds
    timed_out, launch_error, process = False, None, None
    with (directory / "stdout.log").open("wb") as stdout, (directory / "stderr.log").open("wb") as stderr:
        try:
            process = subprocess.Popen(command, cwd=directory, env=environment,
                stdout=stdout, stderr=stderr, start_new_session=True,
                preexec_fn=(lambda: _child_affinity(cpu)) if cpu is not None else None)
            try:
                process.wait(timeout=max(0, deadline - _clock_ns() / 1e9))
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        except OSError as exc:
            launch_error = str(exc)
        finally:
            # Clean up any child group even when the group leader exited early.
            if process is not None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    elapsed = (_clock_ns() - start_ns) / 1e9
    verification_started = time.perf_counter()
    events, observed_configs, late_count, errors = read_events(event_path, instance, cutoff_seconds, require_commits=True)
    best = min(events, key=lambda e: (e["verified_cost"], e["elapsed_wall_seconds"])) if events else None
    if errors:
        status = "measurement_error"
    elif launch_error:
        status = "launch_error"
    elif process.returncode != 0 and not timed_out:
        status = "crash"
    elif best:
        status = "valid_incumbent"
    else:
        status = "no_incumbent_by_deadline" if timed_out else "no_incumbent_at_natural_completion"
    best_path = None
    if best is not None:
        best_path = directory / "best_tour.json"
        write_json(best_path, {"canonical_permutation": best["tour"],
            "original_node_ids": [instance["coords"][j][0] for j in best["tour"]],
            "verified_cost": best["verified_cost"], "elapsed_wall_seconds": best["elapsed_wall_seconds"]})
    raw_cost = best["verified_cost"] if best else None
    result = {"schema_version": "srs_solver_measurement_v1", "instance_id": instance["instance_id"],
        "instance_sha256": instance["sha256"], "solver": solver,
        "requested_configuration": configuration, "effective_configuration": effective,
        "configuration_sha256": json_hash(configuration), "observed_configurations": observed_configs,
        "solver_seed": solver_seed, "cutoff_seconds": cutoff_seconds,
        "raw_cost": raw_cost, "outcome_status": status, "timed_out": timed_out,
        "incumbent_time_seconds": best.get("commit_wall_seconds", best["elapsed_wall_seconds"]) if best else None,
        "accepted_event_count": len(events), "rejected_late_event_count": late_count,
        "measurement_errors": errors, "launch_error": launch_error,
        "exit_code": process.returncode if process else None, "process_wall_seconds": elapsed,
        "adapter_staging_seconds": staging_seconds,
        "verification_wall_seconds": time.perf_counter() - verification_started,
        "binary_sha256": actual_binary_hash, "canonical_instance_sha256": file_hash(canonical),
        "best_tour_sha256": file_hash(best_path) if best_path else None,
        "event_log_sha256": file_hash(event_path) if event_path.exists() else None,
        "run_directory": str(directory), "command": [str(c) for c in command], "cpu": cpu,
        "context": context or {}}
    write_json(directory / "result.json", result)
    return result


def assert_healthy(result):
    if result["outcome_status"] in {"measurement_error", "launch_error", "crash"}:
        raise ConfigurationError(f"Solver qualification/infrastructure failure ({result['outcome_status']}): {result['run_directory']}")


class MeasurementCache:
    """Exact-key cache; used only within a recorded experimental environment."""
    def __init__(self, workspace, registry, data_root, *, cpu=None, scope=None, read_scopes=()):
        self.workspace, self.registry, self.data_root = Path(workspace), registry, Path(data_root)
        self.cpu = cpu
        self.scope, self.read_scopes = scope, tuple(read_scopes)
        self.directory = self.workspace / "measurements"

    def measure(self, solver, meta, configuration, seed, cutoff, context=None, *, cached_only=False):
        """Validate an exact cache hit, or measure on a miss unless read-only."""
        def validate_runtime(result):
            if context and context.get("purpose") in {"SMAC", "configuration_confirmation", "configured_label_collection"}:
                if result["raw_cost"] is not None or result.get("observed_configurations"):
                    from .qualification import assert_effective_parameters
                    n_nodes = meta["node_count"] if "node_count" in meta else read_instance(self.data_root / meta["relative_path"])["dimension"]
                    assert_effective_parameters(solver, configuration, n_nodes,
                        result.get("observed_configurations", []))
        entry = self.registry["solvers"][solver]
        binary = Path(entry["binary"])
        if not binary.is_absolute():
            binary = self.workspace / binary
        instance_path = self.data_root / meta["relative_path"]
        if file_hash(instance_path) != meta["sha256"]:
            raise ConfigurationError(f"Instance changed: {instance_path}")
        if file_hash(binary) != entry["binary_sha256"]:
            raise ConfigurationError(f"Solver binary changed: {binary}")
        key = {"instance_sha256": meta["sha256"], "solver": solver,
               "relative_path": meta["relative_path"],
               "configuration": configuration, "solver_seed": seed, "cutoff_seconds": cutoff,
               "registry_sha256": self.registry["identity_sha256"], "cpu": self.cpu,
               "reference_cost": meta["reference_cost"], "cache_scope": self.scope}
        identity = json_hash(key)
        cache_path = self.directory / f"{identity}.json"
        # Searches may share only the common-stage evidence explicitly paid by
        # both policies. A global-extension query cannot subsidize cluster search.
        for allowed_scope in (self.scope, *self.read_scopes):
            lookup_key = {**key, "cache_scope": allowed_scope}
            lookup_path = self.directory / f"{json_hash(lookup_key)}.json"
            if lookup_path.exists():
                result = read_json(lookup_path)
                recorded_hash = result.pop("cache_record_sha256", None)
                if recorded_hash is None or json_hash(result) != recorded_hash:
                    raise ConfigurationError("Cached measurement metadata changed")
                result["cache_record_sha256"] = recorded_hash
                if result["cache_key"] != lookup_key:
                    raise ConfigurationError("Cache identity collision")
                tour = Path(result["run_directory"]) / "best_tour.json"
                if result["best_tour_sha256"] is not None and (not tour.exists() or file_hash(tour) != result["best_tour_sha256"]):
                    raise ConfigurationError("Cached tour evidence changed or disappeared")
                event_log = Path(result["run_directory"]) / "events.jsonl"
                if result["event_log_sha256"] is not None and (not event_log.exists() or file_hash(event_log) != result["event_log_sha256"]):
                    raise ConfigurationError("Cached event log changed or disappeared")
                validate_runtime(result)
                result["cache_hit"] = True
                result["reused_from_scope"] = allowed_scope
                return result
        if cached_only:
            return None
        import fcntl
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / f"{identity}.lock").open("a") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            if cache_path.exists():
                return self.measure(solver, meta, configuration, seed, cutoff, context)
            result = run_solver(solver, instance_path, configuration, seed, cutoff, binary,
                self.workspace / "solver_runs", cpu=self.cpu, binary_sha256=entry["binary_sha256"], context=context)
            result.update(cache_key=key, cache_hit=False, reference_cost=meta["reference_cost"])
            assert_healthy(result)
            validate_runtime(result)
            result["cache_record_sha256"] = json_hash(result)
            write_json(cache_path, result, exclusive=True)
            return result
