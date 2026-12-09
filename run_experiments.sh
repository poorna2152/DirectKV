#!/usr/bin/env bash
# Run the three report experiments end to end on the GH200 node, then analyze
# and plot them.
#
#   ./run_experiments.sh                      all three, quick profile (~45 min)
#   EXP_PROFILE=full ./run_experiments.sh     every budget and agent count (~3 h)
#   ./run_experiments.sh prefix               only experiment 2
#   ./run_experiments.sh nocache agentic      a subset, in that order
#   ./run_experiments.sh --plot-only STUDY    re-analyze and re-plot a study dir
#   EXP_STUDY_DIR=STUDY ./run_experiments.sh  resume; finished cases are skipped,
#                                             failed ones are retried
#
# Experiments (see experiments/README.md):
#   1 nocache  memory pressure with the prefix cache OFF
#              1a trace workload, no reuse: Triton, fixed DirectKV, adaptive capacity
#              1b agentic tool workload, --disable-radix-cache: Triton vs fixed DirectKV
#   2 prefix   prefix-cache benefit: reuse trace vs matched no-reuse trace,
#              cache off/on, for Triton, fixed DirectKV and adaptive
#   3 agentic  agentic tool workload with the prefix cache ON:
#              Triton vs adaptive capacity, tool_offload, tool_aware
#
# Settings (environment): TRACE_* for experiments 1a and 2, AGENTIC_* for 1b
# and 3; the defaults are at the top of experiments/trace_experiments.sh and
# experiments/agentic_pressure.sh. Plus every AGOS_* setting the wrapper takes.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
results_root="${AGOS_RESULTS_DIR:-$(dirname "$here")/agos_results}"

analyze_and_plot() {
  local study="$1" py=python3 dir
  if ! python3 -c 'import matplotlib, pandas' 2>/dev/null; then
    py="${AGOS_ENV_DIR:-$here/../agos_runtime/ae_python}/bin/python3"
    echo "Host python3 lacks matplotlib/pandas; using $py"
  fi
  for dir in "$study"/exp1_trace_nocache "$study"/exp2_prefix; do
    [[ -d $dir ]] || continue
    echo "Analyzing $dir"
    "$py" "$here/experiments/analyze_traces.py" "$dir" && "$py" "$here/experiments/plot_traces.py" "$dir" ||
      echo "  analysis failed for $dir"
  done
  for dir in "$study"/exp1_agentic_nocache "$study"/exp3_agentic_prefix_on; do
    [[ -d $dir ]] || continue
    echo "Analyzing $dir"
    "$py" "$here/experiments/analyze_agentic.py" "$dir" && "$py" "$here/experiments/plot_agentic.py" "$dir" ||
      echo "  analysis failed for $dir"
  done
  echo
  echo "Study: $study"
  find "$study" -maxdepth 2 -name plots -type d | sort | sed 's/^/  figures: /'
  find "$study" -maxdepth 3 -path '*/analysis/summary.md' | sort | sed 's/^/  tables:  /'
}

if [[ ${1:-} == --plot-only ]]; then
  analyze_and_plot "$(cd "${2:?study directory}" && pwd)"
  exit 0
fi
for name in "$@"; do
  case "$name" in nocache|prefix|agentic) ;; *) echo "Unknown experiment: $name (use nocache, prefix, agentic)" >&2; exit 2 ;; esac
done

# A resumed study lives on the host; translate it to the container path.
if [[ -n ${EXP_STUDY_DIR:-} ]]; then
  # Physical paths (pwd -P): /home/... and /storage/... may name the same folder.
  study_host="$(cd "$EXP_STUDY_DIR" && pwd -P)"
  root_host="$(cd "$results_root" && pwd -P)"
  [[ $study_host == "$root_host"/* ]] ||
    { echo "EXP_STUDY_DIR must be inside $results_root" >&2; exit 2; }
  export EXP_STUDY_DIR="/workspace/results/${study_host#"$root_host"/}"
fi

mkdir -p "$results_root"
log="$results_root/run_experiments.$(date +%Y%m%d-%H%M%S).log"
echo "Log: $log"
set +e
AGOS_SCRIPT=experiments/run_inside.sh "$here/run_agos_experiment.sh" "$@" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}
set -e
study="$(sed -n 's/^Study: //p' "$log" | head -n 1)"
if [[ -z $study || ! -d $study ]]; then
  echo "Could not find the study directory in $log" >&2
  exit "${status:-1}"
fi
analyze_and_plot "$study"
exit "$status"
