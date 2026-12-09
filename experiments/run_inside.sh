#!/usr/bin/env bash
# Run the selected experiments, in order, into one study directory.
# Runs inside the prepared container; start it with run_experiments.sh.
#   run_inside.sh nocache prefix agentic
set -euo pipefail

repo=/workspace/DirectKV
(( $# )) || set -- nocache prefix agentic
for name in "$@"; do
  case "$name" in nocache|prefix|agentic) ;; *) echo "Unknown experiment: $name" >&2; exit 2 ;; esac
done

if [[ -n ${EXP_STUDY_DIR:-} ]]; then
  study="$EXP_STUDY_DIR"   # resume: finished replays are skipped
  mkdir -p "$study"
else
  study="$(mktemp -d "${AGOS_OUTPUT_ROOT:-$PWD}/study.XXXXXX")"
fi
echo "Study: $study"
printf 'profile=%s\nexperiments=%s\ndirectkv=%s\nworkload_driver=%s\nimage=%s\n' "${EXP_PROFILE:-quick}" "$*" \
  "${AGOS_DIRECTKV_REV:-unavailable}" "${AGOS_DRIVER_REV:-unavailable}" \
  "${AGOS_IMAGE_PATH:-unspecified}" >"$study/study.txt"

agentic() {  # directory, prefix cache on/off, extra env
  local dir="$1" cache="$2"; shift 2
  # Finished cases are skipped inside, so a resumed study only reruns failures.
  env "$@" AGENTIC_PREFIX_CACHE="$cache" AGENTIC_RESULTS_DIR="$study/$dir" \
    bash "$repo/experiments/agentic_pressure.sh"
}

for name in "$@"; do
  echo
  echo "=== Experiment: $name ($(date +%H:%M:%S)) ==="
  case "$name" in
    nocache)
      # 1a: trace workload, no reuse: Triton / fixed DirectKV (radix off) vs adaptive capacity.
      bash "$repo/experiments/trace_experiments.sh" nocache "$study"
      # 1b: the agentic tool workload with --disable-radix-cache: Triton vs fixed DirectKV.
      # The activation gate checks the adaptive policies, which this run does not use.
      [[ ${EXP_SKIP_AGENTIC_NOCACHE:-0} == 1 ]] || agentic exp1_agentic_nocache off AGENTIC_ACTIVATION=0
      ;;
    prefix) bash "$repo/experiments/trace_experiments.sh" prefix "$study" ;;
    agentic) agentic exp3_agentic_prefix_on on ;;
  esac
done
echo
echo "Study finished: $study"
