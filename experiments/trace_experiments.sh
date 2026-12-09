#!/usr/bin/env bash
# Experiments 1 and 2, driven by the token-level trace generator (adaptive_bench).
# Runs inside the prepared container; start it with run_experiments.sh.
#
#   trace_experiments.sh nocache STUDY_DIR   Experiment 1: memory pressure, no prefix reuse
#   trace_experiments.sh prefix  STUDY_DIR   Experiment 2: prefix-cache benefit
#
# Both use the same seeded synthetic two-turn sessions: turn 2 appends a
# suffix to turn 1, after a tool-like wait. The matched no-reuse control
# (--no-reuse) changes only the first token of turn 2, so lengths, arrivals
# and waits are identical but no prefix can be matched.
#
# Experiment 1 removes prefix caching for every system: Triton and fixed
# DirectKV run with --disable-radix-cache, and all systems replay the
# no-reuse trace. Adaptive cannot start without the radix cache, so for it
# the no-reuse trace is what removes reuse. Adaptive runs the default
# capacity policy (the trace sends no tool events).
set -euo pipefail

mode="${1:?mode: nocache or prefix}"
study="${2:?study directory}"
model="${DIRECTKV_OPT_MODEL:?Set DIRECTKV_OPT_MODEL}"
profile="${EXP_PROFILE:-quick}"
if [[ "$profile" == quick ]]; then
  # About 25 minutes for both modes: two pressure points and one prefix budget.
  d_sessions=32 d_pressure_budgets="2560 12288" d_prefix_budgets="12288"
  d_control_backends="adaptive"
else
  d_sessions=64 d_pressure_budgets="2560 4096 8192 12288" d_prefix_budgets="4096 12288"
  d_control_backends="triton directkv adaptive"
fi
sessions="${TRACE_SESSIONS:-$d_sessions}"
# Experiment 1 needs queueing pressure; experiment 2 needs the server to keep
# up, or turn 1's KV is evicted before turn 2 arrives and nothing is reused.
rate="${TRACE_RATE:-1}"
prefix_rate="${TRACE_PREFIX_RATE:-0.5}"
prompt="${TRACE_PROMPT_TOKENS:-1024}"
suffix="${TRACE_SUFFIX_TOKENS:-64}"
output="${TRACE_OUTPUT_TOKENS:-64}"
wait_s="${TRACE_WAIT:-1.0}"
# Smallest context that fits the longest request (turn 2 plus its output,
# with SGLang's small reserve), rounded up to 64. A smaller context allows
# smaller GPU budgets: the replayer requires budget > context + 5.
min_context=$(( (prompt + suffix + output + 8 + 63) / 64 * 64 ))
context="${TRACE_CONTEXT:-$min_context}"
seed="${TRACE_SEED:-42}"
cpu_tokens="${TRACE_CPU_KV_TOKENS:-16384}"
trials="${TRACE_TRIALS:-1}"
max_running="${TRACE_MAX_RUNNING:-8}"
poll="${TRACE_POLL:-0.5}"
pressure_budgets="${TRACE_PRESSURE_BUDGETS:-$d_pressure_budgets}"
prefix_budgets="${TRACE_PREFIX_BUDGETS:-$d_prefix_budgets}"
# Backends that also replay the matched no-reuse control in experiment 2.
# Adaptive cannot turn the cache off, so the control is its baseline.
control_backends="${TRACE_CONTROL_BACKENDS:-$d_control_backends}"

for budget in $pressure_budgets $prefix_budgets; do
  if (( budget <= context + 5 || budget > cpu_tokens )); then
    echo "GPU budget $budget must be in $((context + 6))..$cpu_tokens (context $context)." >&2
    echo "Lower TRACE_CONTEXT (minimum $min_context for these lengths) or raise the budget." >&2
    exit 2
  fi
done
(( context >= min_context )) || { echo "TRACE_CONTEXT $context is below $min_context" >&2; exit 2; }

export PYTHONPATH="/workspace/DirectKV/experiments:/workspace/LLM_Memory_Management${PYTHONPATH:+:$PYTHONPATH}"
bench=(python3 -m adaptive_bench)
traces="$study/traces"
mkdir -p "$traces"

prepare() {  # name, arrival rate, extra args; prints the trace directory name
  local name="${1}_s${sessions}_r${2}_o${output}_c${context}"; local rate_arg="$2"; shift 2
  if [[ ! -f "$traces/$name/manifest.json" ]]; then
    rm -rf "$traces/$name"
    "${bench[@]}" prepare --out "$traces/$name" --model "$model" --workload synthetic \
      --count "$sessions" --seed "$seed" --context "$context" --prompt-tokens "$prompt" \
      --suffix-tokens "$suffix" --output-tokens "$output" --wait "$wait_s" --rate "$rate_arg" "$@" >&2
  fi
  echo "$name"
}

replay() {  # trace, out, extra args. A failed request does not stop the study.
  local trace="$1" out="$2"; shift 2
  if [[ -d "$out" ]]; then echo "Skipping existing $out"; return 0; fi
  echo "[$(date +%H:%M:%S)] replay $(basename "$trace") -> ${out#$study/}"
  "${bench[@]}" replay --trace "$traces/$trace" --out "$out" --suite all \
    --cpu-kv-tokens "$cpu_tokens" --trials "$trials" --max-running "$max_running" \
    --poll "$poll" "$@" || echo "  some requests did not complete; see $out"
  "${bench[@]}" summarize "$out" >/dev/null 2>&1 || true
}

write_settings() {  # experiment name, directory, extra key=value lines
  local name="$1" dir="$2"; shift 2
  {
    printf 'experiment=%s\nprofile=%s\nsessions=%s\nprompt_tokens=%s\nsuffix_tokens=%s\n' \
      "$name" "$profile" "$sessions" "$prompt" "$suffix"
    printf 'output_tokens=%s\nwait_s=%s\ncontext=%s\nseed=%s\ncpu_kv_tokens=%s\n' \
      "$output" "$wait_s" "$context" "$seed" "$cpu_tokens"
    printf 'trials=%s\nmax_running=%s\npoll=%s\n' "$trials" "$max_running" "$poll"
    printf 'cost_aware=%s\n' "${AGOS_COST_AWARE:-0}"
    printf 'directkv=%s\nimage=%s\n' "${AGOS_DIRECTKV_REV:-unavailable}" "${AGOS_IMAGE_PATH:-unspecified}"
    printf '%s\n' "$@"
  } >"$dir/run.txt"
}

case "$mode" in
  nocache)
    out="$study/exp1_trace_nocache"
    mkdir -p "$out"
    trace="$(prepare noreuse "$rate" --no-reuse)"
    # No prefix reuse here: adaptive evicts idle radix KV like plain SGLang
    # instead of copying it to CPU for reuse that never comes.
    export AGOS_RETAIN_IDLE_KV="${AGOS_RETAIN_IDLE_KV:-0}"
    write_settings pressure_nocache "$out" "rate=$rate" "budgets=$pressure_budgets" "prefix_cache=off" \
      "retain_idle_kv=$AGOS_RETAIN_IDLE_KV" "directkv_batched=${DIRECTKV_BATCHED:-1}" \
      "fair_share=${AGOS_FAIR_SHARE:-request}"
    # Triton (radix off) and adaptive capacity across GPU KV budgets.
    # TRACE_PRESSURE_BACKENDS="adaptive" reruns one system only (merge the
    # studies with plot_slides.py); TRACE_SKIP_DIRECTKV=1 skips the reference.
    replay "$trace" "$out/main" --fixed-cache off --backends ${TRACE_PRESSURE_BACKENDS:-triton adaptive} \
      --gpu-budgets $pressure_budgets
    # Fixed DirectKV keeps all KV in CPU memory, so the GPU budget does not
    # apply; run it once as a reference line.
    max_budget="$(tr ' ' '\n' <<<"$pressure_budgets" | sort -n | tail -n 1)"
    if [[ ${TRACE_SKIP_DIRECTKV:-0} != 1 ]]; then
      replay "$trace" "$out/directkv" --fixed-cache off --backends directkv --gpu-budgets "$max_budget"
    fi
    ;;
  prefix)
    out="$study/exp2_prefix"
    mkdir -p "$out"
    reuse="$(prepare reuse "$prefix_rate")"
    noreuse="$(prepare noreuse "$prefix_rate" --no-reuse)"
    write_settings prefix_benefit "$out" "rate=$prefix_rate" "budgets=$prefix_budgets" \
      "control_backends=$control_backends"
    # Reuse trace: fixed backends with the cache off and on; adaptive (cache on).
    replay "$reuse" "$out/reuse" --fixed-cache both --backends triton directkv adaptive \
      --gpu-budgets $prefix_budgets
    # Matched control: cache on but no prefix can match. Separates the cost of
    # running the cache from the benefit of reuse.
    # shellcheck disable=SC2086
    replay "$noreuse" "$out/noreuse" --fixed-cache on --backends $control_backends \
      --gpu-budgets $prefix_budgets
    ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
echo "Finished $mode: $out"
