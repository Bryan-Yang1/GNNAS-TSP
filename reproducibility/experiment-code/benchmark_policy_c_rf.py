"""Batch-one timing helpers for the frozen Policy C RF selector."""

from __future__ import annotations

from hashlib import sha256
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from configuration_tuning.common import file_hash
from evaluation_protocol import SOLVER_ORDER
from run_rf_baseline import FEATURE_COUNT, R_WORKER, require


HULL_COMPAT_ENV = 'SRS_STEP7_HULL_LIBRARY'


def persistent_feature_source(use_hull_compat=False):
    """Frame the frozen feature recipe as one path request per line."""
    setup = R_WORKER[R_WORKER.index('if (!requireNamespace('):R_WORKER.index('\ninstances <-')]
    parser = R_WORKER[R_WORKER.index('read_coordinates <- function('):R_WORKER.index('\nfeature_values <- matrix(')]
    start = '    coordinates <- read_coordinates(instances$path[[i]])'
    end = '\n    feature_seconds[[i]] <-'
    if R_WORKER.count(start) != 1 or R_WORKER.count(end) != 1:
        raise ValueError('Unexpected source in the frozen R feature worker.')
    recipe = R_WORKER[R_WORKER.index(start):R_WORKER.index(end)]
    recipe = recipe.replace('read_coordinates(instances$path[[i]])', 'read_coordinates(path)', 1)
    protocol = r'''
request_input <- file("stdin", open = "r", encoding = "UTF-8")
cat("READY\t", R.version.string, "\t", as.character(utils::packageVersion("salesperson")), "\n", sep = "")
flush(stdout())
feature_names <- NULL
repeat {
  request <- readLines(request_input, n = 1L, warn = FALSE)
  if (!length(request)) break
  path <- request[[1L]]
  if (identical(path, "SRS_RF_RUNTIME_V1")) {
    packages <- sort(loadedNamespaces())
    versions <- vapply(packages, function(package) as.character(utils::packageVersion(package)), character(1))
    cat(paste(c("RUNTIME", paste0(packages, "=", versions)), collapse = "\t"), "\n", sep = "")
    flush(stdout())
    next
  }
  tryCatch({
FEATURE_RECIPE
    observed_names <- names(values)
    if (!is.numeric(values) || length(values) != 167L || length(observed_names) != 167L ||
        any(!nzchar(observed_names)) || anyDuplicated(observed_names)) {
      stop("Expected 167 uniquely named numeric features.", call. = FALSE)
    }
    if (is.null(feature_names)) {
      feature_names <- observed_names
      cat(paste(c("NAMES", observed_names), collapse = "\t"), "\n", sep = "")
    }
    if (!identical(feature_names, observed_names)) stop("Feature schema changed.", call. = FALSE)
    values[!is.finite(values)] <- NA_real_
    cat("VALUES\t")
    utils::write.table(matrix(values, nrow = 1L), sep = "\t", quote = FALSE,
                       row.names = FALSE, col.names = FALSE, na = "")
  }, error = function(error) {
    cat("ERROR\t", gsub("[\t\r\n]", " ", conditionMessage(error)), "\n", sep = "")
  })
  flush(stdout())
}
close(request_input)
'''
    hull_setup = ''
    if use_hull_compat:
        hull_setup = r'''
local({
  native <- getNativeSymbolInfo("srs_chull_compat", PACKAGE=dyn.load(Sys.getenv("SRS_STEP7_HULL_LIBRARY")))
  ns <- asNamespace("salesperson")
  get_hull <- get("getPointsOnConvexHull", envir=ns, inherits=FALSE)
  stopifnot("chull" %in% all.names(body(get_hull)))
  private <- new.env(parent=environment(get_hull))
  private$chull <- function(x, y) {
    coordinates <- cbind(x, y)
    vertices <- .Call(native, coordinates)
    if (length(vertices) < 2L) return(vertices)
    points <- coordinates[vertices, , drop=FALSE]
    centered <- sweep(points, 2L, colMeans(points))
    vertices[order(atan2(centered[, 2L], -centered[, 1L]))]
  }
  environment(get_hull) <- private
  unlockBinding("getPointsOnConvexHull", ns)
  assign("getPointsOnConvexHull", get_hull, envir=ns)
  lockBinding("getPointsOnConvexHull", ns)
})
'''
    return '\n'.join((setup, parser, hull_setup, protocol.replace('FEATURE_RECIPE', recipe, 1)))


class RFBenchmark:
    """Time the five forests alone and the complete warm, uncached RF selector."""

    def __init__(self, model_path, selection, rscript=None):
        import joblib
        import numpy as np
        import sklearn

        self.np = np
        self._identity = selection['rf']
        self._model_sha256 = file_hash(model_path)
        require(self._model_sha256 == self._identity['model_sha256'], 'RF model hash mismatch.')
        require(sklearn.__version__ == self._identity['scikit_learn'],
                f'RF was trained under scikit-learn {self._identity["scikit_learn"]}. Found {sklearn.__version__}.')
        require(sha256(R_WORKER.encode()).hexdigest() == self._identity['feature_extractor_sha256'],
                'RF feature extractor hash mismatch.')
        start = perf_counter_ns()
        self.model = joblib.load(model_path)
        load_ns = perf_counter_ns() - start
        expected_portfolio = {key: selection[key] for key in
                              ('configuration_table_sha256', 'protocol_sha256', 'policy')}
        require(
            self.model['schema_version'] == 'srs_policy_c_rf_model_v1'
            and self.model['mode'] == 'full' and self.model['cutoff_seconds'] == selection['cutoff_seconds']
            and self.model['solver_order'] == SOLVER_ORDER
            and self.model['feature_names'] == self._identity['feature_names']
            and self.model['keep_mask'].shape == (FEATURE_COUNT,)
            and len(self.model['models']) == len(SOLVER_ORDER)
            and all(model.n_jobs == 1 for model in self.model['models'])
            and all(self.model['portfolio'][k] == value for k, value in expected_portfolio.items()),
            'RF bundle provenance, feature schema, or single-thread configuration differs.',
        )
        self._rscript = shutil.which(os.fspath(rscript) if rscript is not None else 'Rscript')
        require(self._rscript is not None, 'Provide Rscript with salesperson 1.0.0 from the benchmark host.')
        hull_setting = os.environ.get(HULL_COMPAT_ENV)
        self._hull_library = Path(hull_setting).resolve(strict=True) if hull_setting else None
        source = persistent_feature_source(use_hull_compat=self._hull_library is not None)
        self._source = source
        self._process = None
        self._tmp = None
        self._observed_names = None
        self.metadata = {
            'model_sha256': self._model_sha256,
            'scikit_learn': sklearn.__version__,
            'numpy': np.__version__,
            'joblib': joblib.__version__,
            'model_load_seconds': load_ns / 1e9,
            'feature_worker_variant': 'persistent UTF-8 path requests with exact frozen feature recipe',
            'feature_worker_sha256': sha256(source.encode()).hexdigest(),
            'frozen_feature_extractor_sha256': self._identity['feature_extractor_sha256'],
            'model_only_scope': 'five serial forest predictions on a pre-imputed batch of one',
            'end_to_end_scope': (
                'one fresh geometry read and feature extraction via persistent R, IPC, '
                'imputation, five serial forest predictions, argmin, and optional Policy C routing'
            ),
        }
        if self._hull_library is not None:
            self.metadata['hull_compatibility'] = {
                'arithmetic': 'Explicit fused multiply-add in the R 4.5.1 hull partition to reproduce the frozen Mac build.',
                'library': str(self._hull_library), 'library_sha256': file_hash(self._hull_library),
            }

    def __enter__(self):
        self._tmp = TemporaryDirectory(prefix='srs-timing-rf-')
        script = Path(self._tmp.name) / 'worker.R'
        script.write_text(self._source, encoding='utf-8')
        env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
               'VECLIB_MAXIMUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
        if self._hull_library is not None:
            env[HULL_COMPAT_ENV] = str(self._hull_library)
        start = perf_counter_ns()
        try:
            self._process = subprocess.Popen(
                [self._rscript, '--vanilla', str(script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                encoding='utf-8', bufsize=1, env=env)
            fields = self._read_worker_line()
            self.metadata['r_worker_startup_seconds'] = (perf_counter_ns() - start) / 1e9
            require(len(fields) == 3 and fields[0] == 'READY' and fields[2] == '1.0.0',
                    f'Expected the salesperson 1.0.0 worker, received {fields!r}.')
            self.metadata['r_version'] = fields[1]
            self.metadata['salesperson_version'] = fields[2]
            self.metadata['rscript'] = str(Path(self._rscript).resolve())
            self.metadata['rscript_sha256'] = file_hash(self._rscript)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        try:
            if self._process is not None:
                self._process.stdin.close()
                try:
                    self._process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait()
                finally:
                    self._process.stdout.close()
        finally:
            if self._tmp is not None:
                self._tmp.cleanup()

    def _read_worker_line(self):
        line = self._process.stdout.readline()
        require(bool(line), 'The R worker exited. See its preceding stderr.')
        fields = line.rstrip('\r\n').split('\t')
        require(fields[0] != 'ERROR', f'R feature extraction failed: {" ".join(fields[1:])}')
        return fields

    def _features(self, path):
        text = os.fspath(path)
        require(text and not any(c in text for c in '\r\n\0'), 'Invalid geometry path for the R worker.')
        self._process.stdin.write(text + '\n')
        self._process.stdin.flush()
        fields = self._read_worker_line()
        if fields[0] == 'NAMES':
            self._observed_names = fields[1:]
            require(self._observed_names == self._identity['feature_names'], 'Live RF feature schema differs.')
            fields = self._read_worker_line()
        require(self._observed_names is not None and len(fields) == FEATURE_COUNT + 1 and fields[0] == 'VALUES',
                f'Malformed R feature response for {text}.')
        return [float(v) if v else None for v in fields[1:]]

    def _impute(self, features):
        matrix = self.np.asarray([features], dtype=self.np.float64)
        matrix[~self.np.isfinite(matrix)] = self.np.nan
        return self.model['imputer'].transform(matrix[:, self.model['keep_mask']])

    def _capture_r_runtime(self):
        if 'r_loaded_package_versions' not in self.metadata:
            self._process.stdin.write('SRS_RF_RUNTIME_V1\n')
            self._process.stdin.flush()
            fields = self._read_worker_line()
            require(fields[0] == 'RUNTIME' and 'salesperson=1.0.0' in fields[1:],
                    'R feature worker returned invalid package provenance.')
            self.metadata['r_loaded_package_versions'] = fields[1:]

    def _predict(self, imputed):
        return [forest.predict(imputed)[0] for forest in self.model['models']]

    def _choose(self, scores):
        return SOLVER_ORDER[int(self.np.argmin(scores))]

    def _select(self, path, route_solver):
        scores = self._predict(self._impute(self._features(path)))
        solver = self._choose(scores)
        if route_solver is not None:
            route_solver(path, solver)
        return solver

    def check_live(self, instance_id, geometry_path, frozen_row, expected_scores=None):
        """Compare fresh features and decisions with the frozen RF prediction."""
        cached = frozen_row['features']
        cached_scores = self._predict(self._impute(cached))
        require(self.np.isfinite(cached_scores).all(), f'Nonfinite cached RF scores for {instance_id}.')
        frozen_choice = self._choose(cached_scores)
        if expected_scores is not None:
            require(self.np.allclose(cached_scores, expected_scores, rtol=1e-10, atol=1e-12)
                    and self._choose(expected_scores) == frozen_choice,
                    f'Cached RF prediction changed for {instance_id}.')
        fresh = self._features(geometry_path)
        self._capture_r_runtime()
        require(len(fresh) == len(cached) == FEATURE_COUNT, f'Unexpected RF feature count: {instance_id}.')
        differences = []
        for name, reference, live in zip(self._identity['feature_names'], cached, fresh):
            if (reference is None and live is None) or (reference is not None and live is not None
                    and math.isclose(reference, live, rel_tol=1e-8, abs_tol=1e-8)):
                continue
            differences.append({'feature': name, 'frozen': reference, 'live': live})
        imputed = self._impute(fresh)
        fresh_scores = self._predict(imputed)
        require(self.np.isfinite(fresh_scores).all(), f'Nonfinite live RF scores for {instance_id}.')
        fresh_choice = self._choose(fresh_scores)
        check = {'instance_id': instance_id, 'frozen_solver': frozen_choice, 'live_solver': fresh_choice,
                 'same_solver': fresh_choice == frozen_choice, 'feature_differences': differences,
                 'scores_within_tolerance': bool(self.np.allclose(cached_scores, fresh_scores, rtol=1e-10, atol=1e-12)),
                 'max_abs_score_difference': float(max(abs(a - b) for a, b in zip(cached_scores, fresh_scores)))}
        return imputed, check

    def measure(self, instance_id, geometry_path, frozen_row, warmups, repeats, expected_scores=None, route_solver=None):
        """Return paired warm timings in nanoseconds for one verified geometry."""
        require(warmups >= 0 and repeats > 0, 'Expected nonnegative warmups and positive repeats.')
        imputed, check = self.check_live(instance_id, geometry_path, frozen_row, expected_scores)
        chosen = check['frozen_solver']
        require(check['same_solver'],
                f"Live RF choice differs on {instance_id}: frozen {chosen}, live {check['live_solver']}. Run the RF audit.")
        model_times, total_times = [], []
        for index in range(warmups + repeats):
            start = perf_counter_ns()
            self._predict(imputed)
            model_ns = perf_counter_ns() - start
            start = perf_counter_ns()
            observed = self._select(geometry_path, route_solver)
            total_ns = perf_counter_ns() - start
            require(observed == chosen, f'Live RF choice is unstable for {instance_id}.')
            if index >= warmups:
                model_times.append(model_ns)
                total_times.append(total_ns)
        return {'model_only_ns': model_times, 'end_to_end_ns': total_times, 'runtime_check': check}
