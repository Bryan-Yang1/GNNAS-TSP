#!/usr/bin/env bash
# Provision the RF feature runtime, then time and replay the frozen selections.
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
r_prefix=${SRS_STEP7_R_PREFIX:-"$project/step7_r_env"}
rscript=${SRS_STEP7_RSCRIPT:-"$r_prefix/bin/Rscript"}
step4_python=${SRS_STEP7_SOLVER_PYTHON:-python}
output_dir="$project/public_eval_step7"
hull_dir="$project/step7_hull_compat"
hull_library="$hull_dir/rf_hull_compat.so"

check_r() {
  "$1" --vanilla -e 'stopifnot(requireNamespace("salesperson", quietly=TRUE), packageVersion("salesperson") == "1.0.0")'
}

if [[ -z "${SRS_STEP7_RSCRIPT:-}" && ! -x "$rscript" ]] &&
   system_rscript=$(command -v Rscript) && check_r "$system_rscript"; then
  rscript=$system_rscript
fi
if [[ -z "${SRS_STEP7_HULL_LIBRARY:-}" && -f "$hull_library" ]]; then
  export SRS_STEP7_HULL_LIBRARY="$hull_library"
fi

case "${1:-}" in
  setup-r)
    if [[ -x "$rscript" ]] && check_r "$rscript"; then
      printf 'R feature runtime ready at %s\n' "$rscript"
      exit 0
    fi
    if [[ -n "${SRS_STEP7_RSCRIPT:-}" ]]; then
      printf 'SRS_STEP7_RSCRIPT needs salesperson 1.0.0\n' >&2
      exit 1
    fi
    if [[ ! -x "$rscript" ]]; then
      conda create --yes --prefix "$r_prefix" --override-channels -c conda-forge \
        'r-base=4.5.1' r-bbmisc r-lhs r-checkmate r-rcpp r-tsp r-mvtnorm r-ggplot2 \
        r-lpsolve r-igraph r-stringr r-fpc r-splancs r-vegan r-proxy r-deldir r-fnn \
        make cxx-compiler
    fi
    conda run --no-capture-output --prefix "$r_prefix" Rscript --vanilla -e '
      options(repos = c(CRAN = "https://cloud.r-project.org"))
      if (!requireNamespace("cccd", quietly = TRUE)) install.packages("cccd")
      source <- "https://github.com/jakobbossek/salesperson/archive/e8f32fd641c21b3776c66a9c0296d2e56b22334f.tar.gz"
      install.packages(source, repos = NULL, type = "source")
      stopifnot(requireNamespace("salesperson", quietly = TRUE), packageVersion("salesperson") == "1.0.0")'
    check_r "$rscript"
    printf 'R feature runtime ready at %s\n' "$rscript"
    ;;
  build-hull)
    check_r "$rscript"
    (
      cd "$hull_dir"
      PKG_CFLAGS='-fno-fast-math -ffp-contract=off' \
        conda run --no-capture-output --prefix "$r_prefix" R CMD SHLIB rf_hull_compat.c
    )
    "$rscript" --vanilla -e 'getNativeSymbolInfo("srs_chull_compat", PACKAGE=dyn.load(commandArgs(TRUE)[[1L]]))' \
      "$hull_library" >/dev/null
    printf 'Hull compatibility library: %s\n' "$hull_library"
    ;;
  audit)
    check_r "$rscript"
    mkdir -p "$output_dir"
    audit_dir=$(mktemp -d "$output_dir/rf_runtime_audit.XXXXXX")
    audit_status=0
    for cutoff in 10 60; do
      python -u "$project/benchmark_policy_c_selectors.py" --cutoff "$cutoff" --rscript "$rscript" \
        --audit-rf --output "$audit_dir/public_eval_${cutoff}s_rf_audit.json" || audit_status=1
    done
    printf 'RF audit reports: %s\n' "$audit_dir"
    exit "$audit_status"
    ;;
  smoke|run)
    check_r "$rscript"
    mkdir -p "$output_dir"
    for cutoff in 10 60; do
      prefix="public_eval_${cutoff}s"
      measurements="$project/${prefix}_concorde_repaired_measurements"
      timing="$output_dir/${prefix}_selector_timing.json"
      if [[ "$1" == smoke ]]; then
        smoke_report="$output_dir/${prefix}_timing_smoke.json"
        if [[ ! -f "$smoke_report" ]]; then
          python -u "$project/benchmark_policy_c_selectors.py" --cutoff "$cutoff" \
            --rscript "$rscript" --smoke --repeats 2 --output "$smoke_report"
        fi
        continue
      fi
      if [[ ! -f "$timing" ]]; then
        python -u "$project/benchmark_policy_c_selectors.py" --cutoff "$cutoff" \
          --rscript "$rscript" --output "$timing"
      fi
      replay="$output_dir/${prefix}_total_budget_replay.json"
      if [[ ! -f "$replay" ]]; then
        "$step4_python" -u "$project/score_policy_c_total_budget.py" --cutoff "$cutoff" \
          --inputs "$project/${prefix}_inputs" --predictions "$project/${prefix}_predictions.json" \
          --plan "$measurements/plan.json" --outcomes "$measurements/${prefix}_outcomes.json" \
          --references "$project/public_reference_tours_v2.json" --timing "$timing" --output "$replay"
      fi
    done
    printf 'Step 7 %s complete. Results: %s\n' "$1" "$output_dir"
    ;;
  *)
    printf 'Usage: bash %s {setup-r|build-hull|audit|smoke|run}\n' "$0" >&2
    exit 2
    ;;
esac
