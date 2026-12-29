"""Fit the five-solver Policy C random forest baseline on CPU."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import platform
import shutil
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from configuration_tuning.common import confined, file_hash, json_hash, read_json, write_json
from configuration_tuning.confirmation import load_configurations
from evaluation_protocol import SOLVER_ORDER, checkpoint_key, evaluate_predictions, load_frozen_protocol

ROOT = Path(__file__).resolve().parent
PORTFOLIO_KEYS = ("policy", "configuration_table_sha256", "protocol_sha256",
                  "registry_sha256", "run_sha256", "spec_sha256")
FEATURE_COUNT = 167

R_WORKER = r'''args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) {
  stop("Usage: Rscript --vanilla worker.R INPUT_TSV OUTPUT_TSV RUNTIME_TXT", call. = FALSE)
}
if (!requireNamespace("salesperson", quietly = TRUE)) {
  stop("R package salesperson 1.0.0 is required to extract features.", call. = FALSE)
}
if (as.character(utils::packageVersion("salesperson")) != "1.0.0") {
  stop("The feature specification requires salesperson 1.0.0.", call. = FALSE)
}

instances <- utils::read.delim(args[[1L]], colClasses = "character", quote = '"',
                               comment.char = "", na.strings = NULL, check.names = FALSE,
                               fileEncoding = "UTF-8")
if (!identical(names(instances), c("instance_id", "path")) || nrow(instances) < 1L ||
    anyNA(instances) || any(!nzchar(instances$instance_id)) || any(!nzchar(instances$path)) ||
    anyDuplicated(instances$instance_id)) {
  stop("Expected a nonempty TSV with unique instance_id and path columns.", call. = FALSE)
}

read_coordinates <- function(path) {
  lines <- trimws(readLines(path, warn = FALSE, encoding = "UTF-8"))
  section <- which(lines == "NODE_COORD_SECTION")
  if (length(section) != 1L || section == length(lines)) {
    stop("Missing NODE_COORD_SECTION data.", call. = FALSE)
  }
  end <- which(lines == "EOF" & seq_along(lines) > section)
  last <- if (length(end)) end[[1L]] - 1L else length(lines)
  if (last <= section) {
    stop("Empty NODE_COORD_SECTION.", call. = FALSE)
  }
  rows <- lines[seq.int(section + 1L, last)]
  fields <- strsplit(rows[nzchar(rows)], "[[:space:]]+")
  if (length(fields) < 3L || any(lengths(fields) != 3L)) {
    stop("Expected one node index and two coordinates per node.", call. = FALSE)
  }
  values <- matrix(as.numeric(unlist(fields, use.names = FALSE)), ncol = 3L, byrow = TRUE)
  if (any(!is.finite(values)) || anyDuplicated(values[, 1L])) {
    stop("Invalid node index or nonfinite coordinates.", call. = FALSE)
  }
  values[, 2:3, drop = FALSE]
}

feature_values <- matrix(NA_real_, nrow = nrow(instances), ncol = 167L)
feature_seconds <- numeric(nrow(instances))
feature_names <- NULL
for (i in seq_len(nrow(instances))) {
  features <- tryCatch({
    started <- proc.time()[["elapsed"]]
    coordinates <- read_coordinates(instances$path[[i]])
    set.seed(0)
    values <- unlist(salesperson::getFeatureSet(
      salesperson::makeNetwork(coordinates),
      black.list = "VRP", include.costs = FALSE, normalize = FALSE, drop.duplicates = TRUE
    ))
    feature_seconds[[i]] <- proc.time()[["elapsed"]] - started
    values
  }, error = function(error) {
    stop(sprintf("Feature extraction failed for %s: %s", instances$instance_id[[i]],
                 conditionMessage(error)), call. = FALSE)
  })
  observed_names <- names(features)
  if (!is.numeric(features) || length(features) != 167L || length(observed_names) != 167L ||
      any(!nzchar(observed_names)) || anyDuplicated(observed_names)) {
    stop(sprintf("Expected 167 uniquely named numeric features for %s.", instances$instance_id[[i]]),
         call. = FALSE)
  }
  if (is.null(feature_names)) feature_names <- observed_names
  if (!identical(feature_names, observed_names)) {
    stop(sprintf("Feature schema changed at %s.", instances$instance_id[[i]]), call. = FALSE)
  }
  features[!is.finite(features)] <- NA_real_
  feature_values[i, ] <- features
  if (i == 1L || i %% 25L == 0L || i == nrow(instances)) {
    cat(sprintf("Extracted %d/%d instances\n", i, nrow(instances)), file = stderr())
  }
}

colnames(feature_values) <- feature_names
output <- data.frame(instance_id = instances$instance_id, feature_seconds = feature_seconds,
                     feature_values, check.names = FALSE)
utils::write.table(output, file = args[[2L]], sep = "\t", quote = TRUE, qmethod = "double", row.names = FALSE,
                   na = "", fileEncoding = "UTF-8")
packages <- sort(loadedNamespaces())
versions <- vapply(packages, function(p) as.character(utils::packageVersion(p)), character(1))
writeLines(c(R.version.string, paste0(packages, "=", versions)), args[[3L]])'''


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expected_binding(portfolio, cutoff, split, seed, ids):
    return dict(portfolio, cutoff_seconds=float(cutoff), split=split, solver_seed=seed,
                instance_ids_sha256=json_hash(ids))


def instance_relative_path(meta, instance_id):
    return f"{meta['source_folder']}/{meta['group']}/{instance_id}.tsp"


def verify_label_rows(rows, protocol, binding):
    ids = protocol["_splits"][binding["split"]]
    require([row["instance_id"] for row in rows] == ids, f"Label IDs or order differ: {binding['split']}")
    binding_hash = json_hash(binding)
    for row in rows:
        instance_id = row["instance_id"]
        meta = protocol["_manifest"][instance_id]
        require(
            row["schema_version"] == "solver_labels_configured_v3"
            and row["collection_binding_sha256"] == binding_hash
            and row["instance_relative_path"] == instance_relative_path(meta, instance_id)
            and row["instance_sha256"] == meta["instance_sha256"]
            and row["split"] == binding["split"]
            and row["policy_id"] == binding["policy"]
            and row["configuration_table_sha256"] == binding["configuration_table_sha256"]
            and row["protocol_sha256"] == binding["protocol_sha256"]
            and row["cutoff_seconds"] == binding["cutoff_seconds"]
            and row["solver_seed"] == binding["solver_seed"]
            and row["solver_order"] == SOLVER_ORDER
            and row["reference_cost"] == protocol["_development_references"][instance_id]["reference_cost"]
            and row["rank_method"] == protocol["rank_method"]
            and row["penalty_policy"]["factor"] == protocol["training_penalty_factor"],
            f"Label provenance differs: {binding['split']} / seed {binding['solver_seed']} / {instance_id}",
        )


def load_label_collection(directory, protocol, binding):
    completion = read_json(directory / "completion.json")
    digest = completion.pop("sha256")
    ids = protocol["_splits"][binding["split"]]
    require(
        completion["schema_version"] == "srs_configured_dataset_completion_v3"
        and completion["binding"] == binding and digest == json_hash(completion)
        and completion["instance_count"] == len(ids),
        f"Invalid dataset completion: {directory}",
    )
    hashes = completion["artifact_sha256"]
    for filename in ("dataset_manifest.json", "labels.jsonl"):
        require(file_hash(directory / filename) == hashes[filename], f"Hash mismatch: {directory / filename}")
    manifest = read_json(directory / "dataset_manifest.json")
    require(
        manifest["schema_version"] == "srs_configured_dataset_manifest_v3"
        and manifest["binding"] == binding and manifest["instance_ids"] == ids
        and manifest["instance_count"] == len(ids) and manifest["solver_order"] == SOLVER_ORDER
        and manifest["public_outcomes_used"] is False,
        f"Invalid dataset manifest: {directory}",
    )
    with (directory / "labels.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    verify_label_rows(rows, protocol, binding)
    evidence = {
        "completion_sha256": digest,
        "manifest_sha256": hashes["dataset_manifest.json"],
        "labels_sha256": hashes["labels.jsonl"],
    }
    return rows, evidence


def load_development_labels(args, protocol):
    train_ids, validation_ids = (protocol["_splits"][name] for name in ("train", "validation"))
    collection_root = args.workspace / "collections" / args.configured_run / "C"

    if args.validation_run_dir:
        run_config_path = args.validation_run_dir / "run_config.json"
        config = read_json(run_config_path)
        completion = read_json(args.validation_run_dir / "completion.json")
        require(
            config["schema_version"] == "gnn_configured_run_v1" and config["mode"] == "development"
            and config["arguments"]["time_limit"] == args.cutoff
            and completion["schema_version"] == "gnn_configured_development_completion_v1"
            and completion["mode"] == "development" and completion["time_limit"] == args.cutoff
            and completion["protocol_sha256"] == config["protocol_sha256"]
            and completion["run_config_sha256"] == file_hash(run_config_path)
            and completion["epochs_completed"] == completion["max_epochs"],
            f"Invalid configured development export: {args.validation_run_dir}",
        )
        configured = config["configured_portfolio"]
        portfolio = {key: configured[key] for key in PORTFOLIO_KEYS}
        seeds = configured["validation_solver_seeds"]
        train_seed = configured["training_solver_seed"]
    else:
        experiment = args.workspace / "experiments" / args.configured_run
        table = load_configurations(experiment / "confirmation/frozen_configurations.json", verify_evidence=False)
        spec_path = args.workspace / "prepared/tuning_spec.json"
        spec = read_json(spec_path)
        require(
            table["spec_sha256"] == file_hash(spec_path)
            and table["protocol_sha256"] == spec["protocol_sha256"] == protocol["_protocol_sha256"]
            and spec["outer_ids"] == protocol["_splits"],
            f"Frozen portfolio and tuning specification differ: {args.workspace}",
        )
        seeds = spec["seed_namespaces"]["label_collection"]
        train_seed = seeds[0]
        portfolio = {key: table[key] for key in PORTFOLIO_KEYS if key not in ("policy", "configuration_table_sha256")}
        portfolio.update(policy="C", configuration_table_sha256=table["sha256"])

    require(
        portfolio["policy"] == "C" and portfolio["protocol_sha256"] == protocol["_protocol_sha256"]
        and len(seeds) == len(set(seeds)) == 3 and train_seed == seeds[0]
        and all(type(seed) is int and seed > 0 for seed in seeds),
        "Expected Policy C with one training solver seed and three frozen validation solver seeds.",
    )
    train_dir = args.training_label_dir or collection_root / "train" / f"{args.cutoff}s" / f"seed{train_seed}"
    train_binding = expected_binding(portfolio, args.cutoff, "train", train_seed, train_ids)
    train_rows, train_evidence = load_label_collection(train_dir, protocol, train_binding)
    validation = {}

    if args.validation_run_dir:
        verified = config["verified_data"]
        recorded_train = verified["train"]["groups_by_solver_seed"][str(train_seed)]
        require(
            verified["train"]["instances_verified"] == len(train_ids)
            and verified["validation"]["instances_verified"] == len(validation_ids)
            and all(recorded_train[key] == digest for key, digest in train_evidence.items()),
            "Training labels differ from the ones bound to the validation export.",
        )
        exported = read_json(args.validation_run_dir / "validation_predictions_best.json")
        require(set(exported) == {str(seed) for seed in seeds}, "Validation export has different solver seeds.")
        validation_evidence = verified["validation"]["groups_by_solver_seed"]
        for seed in seeds:
            rows = [{key: value for key, value in row.items() if key not in ("pred_scores", "pred_costs")}
                    for row in exported[str(seed)]]
            binding = expected_binding(portfolio, args.cutoff, "validation", seed, validation_ids)
            verify_label_rows(rows, protocol, binding)
            digest = sha256()
            for row in rows:
                encoded = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
                digest.update((encoded + "\n").encode())
            require(digest.hexdigest() == validation_evidence[str(seed)]["labels_sha256"],
                    f"Validation label hash mismatch: solver seed {seed}")
            validation[str(seed)] = rows
    else:
        validation_evidence = {}
        for seed in seeds:
            directory = collection_root / "validation" / f"{args.cutoff}s" / f"seed{seed}"
            binding = expected_binding(portfolio, args.cutoff, "validation", seed, validation_ids)
            rows, evidence = load_label_collection(directory, protocol, binding)
            validation[str(seed)] = rows
            validation_evidence[str(seed)] = evidence

    return train_rows, validation, dict(portfolio=portfolio, train=train_evidence, validation=validation_evidence)


def sample_by_family(ids, manifest, per_family):
    groups = {}
    for instance_id in ids:
        groups.setdefault(manifest[instance_id]["group"], []).append(instance_id)
    chosen = set()
    for members in groups.values():
        members.sort(key=lambda i: (int(manifest[i]["node_count"]), i))
        count = min(per_family, len(members))
        for index in range(count):
            chosen.add(members[index * (len(members) - 1) // max(1, count - 1)])
    return [instance_id for instance_id in ids if instance_id in chosen]


def run_feature_worker(paths):
    rscript = shutil.which("Rscript")
    require(rscript is not None, "Rscript was not found. Use a complete feature cache or install R and salesperson 1.0.0.")
    with TemporaryDirectory(prefix="srs-rf-features-") as temp:
        directory = Path(temp)
        worker = directory / "worker.R"
        worker.write_text(R_WORKER, encoding="utf-8")
        input_path, output_path, runtime_path = (directory / name for name in ("input.tsv", "output.tsv", "runtime.txt"))
        with input_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(("instance_id", "path"))
            writer.writerows(paths.items())
        subprocess.run([rscript, "--vanilla", str(worker), str(input_path), str(output_path), str(runtime_path)], check=True)
        with output_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fields = reader.fieldnames or []
            names = fields[2:]
            require(fields[:2] == ["instance_id", "feature_seconds"] and len(names) == len(set(names)) == FEATURE_COUNT,
                    "Unexpected salesperson feature schema.")
            rows = {row["instance_id"]: {
                "features": [float(row[name]) if row[name] else None for name in names],
                "feature_seconds": float(row["feature_seconds"]),
            } for row in reader}
        require(list(rows) == list(paths), "Feature extraction returned different instance IDs or order.")
        return names, rows, runtime_path.read_text(encoding="utf-8").splitlines()


def geometry_features(ids, protocol, data_root, cache_path):
    manifest = protocol["_manifest"]
    extractor_hash = sha256(R_WORKER.encode()).hexdigest()
    paths = {i: confined(data_root, instance_relative_path(manifest[i], i)) for i in ids}
    for instance_id, path in paths.items():
        require(file_hash(path) == manifest[instance_id]["instance_sha256"],
                f"Frozen geometry file changed: {path}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.with_name(cache_path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache = read_json(cache_path) if cache_path.is_file() else {
            "schema_version": "srs_salesperson_features_v1", "extractor_sha256": extractor_hash, "rows": {},
        }
        require(cache["schema_version"] == "srs_salesperson_features_v1" and cache["extractor_sha256"] == extractor_hash,
                f"Feature cache uses a different extractor. Choose another --feature-cache path: {cache_path}")
        rows = cache["rows"]
        missing = {i: path for i, path in paths.items()
                   if i not in rows or rows[i]["instance_sha256"] != manifest[i]["instance_sha256"]}
        print(f"Features: {len(ids) - len(missing)} cached, {len(missing)} to extract.", flush=True)
        if missing:
            names, new, runtime = run_feature_worker(missing)
            require(
                not rows or (cache["feature_names"] == names and cache["r_runtime"] == runtime),
                "Cached feature schema or R environment differs. Use a fresh --feature-cache path.",
            )
            for i, record in new.items():
                record.update(instance_sha256=manifest[i]["instance_sha256"], geometry_sha256=manifest[i]["geometry_sha256"])
                rows[i] = record
            cache.update(feature_names=names, r_runtime=runtime)
            write_json(cache_path, cache)
        selected = {i: rows[i] for i in ids}
        require(
            len(cache["feature_names"]) == len(set(cache["feature_names"])) == FEATURE_COUNT
            and all(len(row["features"]) == FEATURE_COUNT
                    and row["geometry_sha256"] == manifest[i]["geometry_sha256"] for i, row in selected.items()),
            f"Invalid feature rows in {cache_path}",
        )
        cache_hash = file_hash(cache_path)
    return cache["feature_names"], selected, cache["r_runtime"], cache_hash


def score_validation(scores, labels_by_seed, references, ids):
    per_seed, outcomes = {}, []
    for seed, rows in labels_by_seed.items():
        labels = {row["instance_id"]: row for row in rows}
        predictions = [dict(labels[i], pred_scores=scores[i]) for i in ids]
        metrics = evaluate_predictions(predictions, references, expected_ids=ids)
        for row in metrics.pop("per_instance"):
            label = labels[row["instance_id"]]
            index = row["selected_index"]
            outcomes.append(dict(row, solver_seed=int(seed), raw_status=label["raw_statuses"][index],
                                 raw_runtime=label["raw_runtimes"][index]))
        per_seed[seed] = metrics
    gaps = [row["gap_pct"] for row in outcomes if not row["failure"]]
    regrets = [row["vbs_regret_pct"] for row in outcomes if not row["failure"]]
    failures = len(outcomes) - len(gaps)
    return {
        "failure_count": failures,
        "failure_rate": failures / len(outcomes),
        "conditional_mean_gap_pct": mean(gaps) if gaps else None,
        "mean_gap_pct": mean(gaps) if gaps and not failures else None,
        "mean_vbs_regret_pct": mean(regrets) if regrets else None,
        "n_instances": len(ids),
        "n_instance_seed_pairs": len(outcomes),
        "per_solver_seed": per_seed,
    }, outcomes


def fit_baseline(args, protocol, train_rows, validation, provenance, train_ids, validation_ids,
                 feature_names, feature_rows, r_runtime, cache_hash):
    import joblib
    import numpy as np
    import sklearn
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer

    train_by_id = {row["instance_id"]: row for row in train_rows}
    train_ids = [i for i in train_ids if train_by_id[i]["training_eligible"]]
    require(bool(train_ids), "No eligible training instances in this run.")
    train = np.asarray([feature_rows[i]["features"] for i in train_ids], dtype=np.float64)
    valid = np.asarray([feature_rows[i]["features"] for i in validation_ids], dtype=np.float64)
    train[~np.isfinite(train)] = np.nan
    valid[~np.isfinite(valid)] = np.nan
    keep = np.isfinite(train).any(axis=0)
    require(keep.any(), "All training feature columns are missing.")
    imputer = SimpleImputer(strategy="median")
    x_train = imputer.fit_transform(train[:, keep])
    x_valid = imputer.transform(valid[:, keep])
    targets = np.asarray([train_by_id[i]["label_costs"] for i in train_ids], dtype=np.float64)
    require(targets.shape == (len(train_ids), len(SOLVER_ORDER)) and np.isfinite(targets).all(),
            "Invalid GNN cost targets on eligible training rows.")

    smoke = args.mode == "smoke"
    grid = [(5, 5, "sqrt")] if smoke else list(product((5, 10, None), (5, 1), ("sqrt", 0.5)))
    references = protocol["_development_references"]
    print(f"Fitting {len(grid)} RF configuration(s) on {len(train_ids)} train / "
          f"{len(validation_ids)} validation instances with {len(validation)} validation solver seeds.", flush=True)

    ranking = []
    best = None
    for index, (depth, leaf, max_features) in enumerate(grid):
        params = dict(n_estimators=300, max_depth=depth, min_samples_leaf=leaf, max_features=max_features,
                      criterion="squared_error", bootstrap=True, random_state=0, n_jobs=args.jobs)
        start = perf_counter()
        models = [RandomForestRegressor(**params).fit(x_train, column) for column in targets.T]
        fit_seconds = perf_counter() - start
        for model in models:
            model.n_jobs = 1  # Use a fixed tree aggregation order when scoring and replaying predictions.
        predictions = np.column_stack([model.predict(x_valid) for model in models])
        scores = dict(zip(validation_ids, predictions.tolist()))
        metrics, outcomes = score_validation(scores, validation, references, validation_ids)
        entry = {"grid_index": index, "params": params, "fit_seconds": fit_seconds, **metrics}
        ranking.append(entry)
        if best is None or checkpoint_key(entry) < checkpoint_key(best[0]):
            best = entry, models, predictions, scores, outcomes
        print(f"RF {index + 1}/{len(grid)}: failures={entry['failure_count']}, "
              f"conditional gap (%)={entry['conditional_mean_gap_pct']}, fit={fit_seconds:.2f}s", flush=True)

    winner, models, expected_predictions, scores, outcomes = best
    ranking.sort(key=lambda row: (*checkpoint_key(row), row["grid_index"]))

    sbs_training = []
    fixed_validation = {}
    for index, solver in enumerate(SOLVER_ORDER):
        fixed = [0.0 if j == index else 1.0 for j in range(len(SOLVER_ORDER))]
        metrics = evaluate_predictions([dict(row, pred_scores=fixed) for row in train_rows], references,
                                       expected_ids=protocol["_splits"]["train"])
        metrics.pop("per_instance")
        sbs_training.append(dict(metrics, solver=solver))
        fixed_validation[solver], _ = score_validation(
            dict.fromkeys(validation_ids, fixed), validation, references, validation_ids,
        )
    sbs = min(sbs_training, key=checkpoint_key)["solver"]
    vbs_gaps = [100 * (row["vbs_cost"] - row["reference_cost"]) / row["reference_cost"]
                for row in outcomes if row["vbs_cost"] is not None]
    vbs_failures = len(outcomes) - len(vbs_gaps)
    vbs = {"failure_count": vbs_failures, "n_instance_seed_pairs": len(outcomes),
           "conditional_mean_gap_pct": mean(vbs_gaps) if vbs_gaps else None,
           "mean_gap_pct": mean(vbs_gaps) if vbs_gaps and not vbs_failures else None}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.results_root / f"rf_{args.mode}_{args.cutoff}s_seed0_{stamp}_{uuid4().hex[:8]}"
    output.mkdir(parents=True, exist_ok=False)
    model_path = output / "model.joblib"
    bundle = {"schema_version": "srs_policy_c_rf_model_v1", "cutoff_seconds": args.cutoff, "mode": args.mode,
              "solver_order": SOLVER_ORDER, "feature_names": feature_names, "keep_mask": keep,
              "imputer": imputer, "models": models, "portfolio": provenance["portfolio"]}
    joblib.dump(bundle, model_path, compress=3)
    reloaded = joblib.load(model_path)
    replay_input = reloaded["imputer"].transform(valid[:, reloaded["keep_mask"]])
    replay = np.column_stack([model.predict(replay_input) for model in reloaded["models"]])
    require(np.allclose(replay, expected_predictions, rtol=0, atol=1e-12)
            and np.array_equal(replay.argmin(axis=1), expected_predictions.argmin(axis=1)),
            "Reloaded model produced different validation predictions.")

    validation_predictions = []
    for i, row_scores in scores.items():
        selected_solver = SOLVER_ORDER[min(range(len(SOLVER_ORDER)), key=row_scores.__getitem__)]
        validation_predictions.append({"instance_id": i, "cutoff_seconds": args.cutoff, "solver_order": SOLVER_ORDER,
                                       "pred_scores": row_scores, "selected_solver": selected_solver})
    write_json(output / "validation_predictions.json", validation_predictions)
    write_json(output / "validation_outcomes.json", outcomes)
    write_json(output / "summary.json", {
        "mode": args.mode, "cutoff_seconds": args.cutoff, "train_seed": 0,
        "training_instances": len(train_ids), "validation_instances": len(validation_ids),
        "winner": winner, "grid_ranking": ranking,
        "training_selected_sbs": sbs, "sbs_training_scores": sbs_training,
        "sbs_validation": fixed_validation[sbs], "vbs_validation": vbs, "fixed_solver_validation": fixed_validation,
    })
    write_json(output / "run_config.json", {
        "schema_version": "srs_policy_c_rf_development_v1", "mode": args.mode, "cutoff_seconds": args.cutoff,
        "training_ids_sha256": json_hash(train_ids), "validation_ids_sha256": json_hash(validation_ids),
        "feature_cache_sha256": cache_hash, "feature_names": feature_names,
        "dropped_all_missing": [name for name, retained in zip(feature_names, keep) if not retained],
        "r_runtime": r_runtime, "python": platform.python_version(),
        "numpy": np.__version__, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
        "script_sha256": file_hash(__file__), "evaluator_sha256": file_hash(ROOT / "evaluation_protocol.py"),
        "data_provenance": provenance,
    })
    write_json(output / "completion.json", {
        "schema_version": "srs_policy_c_rf_completion_v1", "mode": args.mode,
        "artifact_sha256": {path.name: file_hash(path) for path in sorted(output.iterdir())},
    }, exclusive=True)
    print(f"RF complete. Results: {output.resolve()}", flush=True)
    print(f"Validation gap (%) RF={winner['conditional_mean_gap_pct']} | SBS ({sbs})="
          f"{fixed_validation[sbs]['conditional_mean_gap_pct']} | VBS={vbs['conditional_mean_gap_pct']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full", "features"), default="smoke",
                        help="Smoke tests a subset. Full runs the 12-setting grid. Features builds the development cache only.")
    parser.add_argument("--cutoff", type=int, choices=(10, 60), default=10)
    parser.add_argument("--data-root", type=Path, default=ROOT / "cleaned_data")
    parser.add_argument("--workspace", type=Path, default=ROOT / "step4_workspace_concorde_fixed_v3")
    parser.add_argument("--configured-run", default="main")
    parser.add_argument("--training-label-dir", type=Path, help="Use a copied training collection directory.")
    parser.add_argument("--validation-run-dir", type=Path,
                        help="Verify and reuse the raw validation labels saved with a completed GNN development run.")
    parser.add_argument("--feature-cache", type=Path, default=ROOT / "outputs/random_forest/features.json")
    parser.add_argument("--results-root", type=Path, default=ROOT / "outputs/random_forest")
    parser.add_argument("--jobs", type=int, default=1, help="Positive number of CPU workers per forest.")
    args = parser.parse_args()
    if args.jobs < 1 or Path(args.configured_run).name != args.configured_run or args.configured_run in (".", ".."):
        parser.error("Use a positive --jobs value and a single directory name for --configured-run.")

    protocol = load_frozen_protocol()
    train_ids, validation_ids = (protocol["_splits"][name] for name in ("train", "validation"))
    if args.mode == "smoke":
        train_ids = sample_by_family(train_ids, protocol["_manifest"], per_family=8)
        validation_ids = sample_by_family(validation_ids, protocol["_manifest"], per_family=4)
    if args.mode != "features":
        print(f"Verifying Policy C {args.cutoff}s training and validation labels.", flush=True)
        train_rows, validation, provenance = load_development_labels(args, protocol)
    feature_names, rows, runtime, cache_hash = geometry_features(
        train_ids + validation_ids, protocol, args.data_root.resolve(), args.feature_cache,
    )
    if args.mode == "features":
        print(f"Feature cache ready for {len(rows)} development instances: {args.feature_cache.resolve()}", flush=True)
        return
    fit_baseline(args, protocol, train_rows, validation, provenance, train_ids, validation_ids,
                 feature_names, rows, runtime, cache_hash)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"RF baseline failed: {exc}")
