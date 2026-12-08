#!/usr/bin/env bash
# Run isolated AgOS policy cases from the prepared GH200 Python environment.
set -euo pipefail

if [[ ${1:-} == --help ]]; then
  cat <<'USAGE'
Usage: DIRECTKV_OPT_MODEL=/path/to/opt-6.7b-hf bash benchmark_agos.sh [capacity|tool_offload|tool_aware ...]

No mode arguments runs all three. Set AGOS_INSTALL=1 and CUTLASS_INCLUDE_DIR
to install the branch before running. Optional settings:
  AGOS_AGENTS=8  AGOS_GPU_KV_TOKENS=1024  AGOS_PORT=30001
  AGOS_OUTPUT_TOKENS=20  AGOS_STARTUP_TIMEOUT=900
  AGOS_OUTPUT_ROOT=.  AGOS_DRIVER=../LLM_Memory_Management/opt_agent_bench_v2.py
  AGOS_REPEATS=1 (rotate mode order each repeat)
  AGOS_ACTIVATION=off|only|before (GH200 pytest smoke, off by default)
USAGE
  exit 0
fi

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
driver="${AGOS_DRIVER:-$repo/../LLM_Memory_Management/opt_agent_bench_v2.py}"
model="${DIRECTKV_OPT_MODEL:?Set DIRECTKV_OPT_MODEL to your local OPT-6.7B model directory}"
port="${AGOS_PORT:-30001}"
agents="${AGOS_AGENTS:-8}"
gpu_slots="${AGOS_GPU_KV_TOKENS:-1024}"
output_tokens="${AGOS_OUTPUT_TOKENS:-20}"
startup_timeout="${AGOS_STARTUP_TIMEOUT:-900}"
base="http://127.0.0.1:$port"

if (( $# == 0 )); then
  set -- capacity tool_offload tool_aware
fi
for mode in "$@"; do
  case "$mode" in
    capacity|tool_offload|tool_aware) ;;
    *) printf 'Unknown policy mode: %s\n' "$mode" >&2; exit 2 ;;
  esac
done

[[ -r "$model/config.json" ]] || { echo "Missing model config in $model" >&2; exit 1; }
[[ -r "$driver" ]] || { echo "Missing AgOS workload driver: $driver" >&2; exit 1; }
for dependency in python3 curl setsid; do
  command -v "$dependency" >/dev/null || { echo "Missing $dependency" >&2; exit 1; }
done

if [[ ${AGOS_INSTALL:-0} == 1 ]]; then
  : "${CUTLASS_INCLUDE_DIR:?Set CUTLASS_INCLUDE_DIR when using AGOS_INSTALL=1}"
  export CUTLASS_INCLUDE_DIR
  (cd "$repo" && bash install.sh)
fi

output_root="${AGOS_OUTPUT_ROOT:-$PWD}"
mkdir -p "$output_root"
results="$(mktemp -d "$output_root/agos-benchmark.XXXXXX")"
printf 'Results and server logs: %s\n' "$results"
repeats="${AGOS_REPEATS:-1}"
[[ "$repeats" =~ ^[1-9][0-9]*$ ]] || { echo "AGOS_REPEATS must be positive" >&2; exit 2; }
activation="${AGOS_ACTIVATION:-off}"
case "$activation" in
  off|only|before) ;;
  *) echo "AGOS_ACTIVATION must be off, only, or before" >&2; exit 2 ;;
esac
export AGOS_DIAGNOSTICS=1
run_id="$(basename "$results")"
{
  printf 'run_id=%s\nmodel=%s\nagents=%s\nseed=42\noutput_tokens=%s\n' \
    "$run_id" "$model" "$agents" "$output_tokens"
  printf 'directkv=%s\nworkload_driver=%s\nimage=%s\n' \
    "${AGOS_DIRECTKV_REV:-$(git -C "$repo" rev-parse HEAD 2>/dev/null || echo unavailable)}" \
    "${AGOS_DRIVER_REV:-$(git -C "$(dirname "$driver")" rev-parse HEAD 2>/dev/null || echo unavailable)}" \
    "${AGOS_IMAGE_PATH:-unspecified}"
  printf 'repeats=%s\ninitial_order=%s\nactivation=%s\n' "$repeats" "$*" "$activation"
} >"$results/run.txt"
if [[ "$activation" != off ]]; then
  export AGOS_RUN_ID="$run_id-activation"
  export AGOS_ACTIVATION_LOG_DIR="$results/activation"
  mkdir -p "$AGOS_ACTIVATION_LOG_DIR"
  DIRECTKV_RUN_GH200_TESTS=1 python3 -m pytest -q "$repo/tests/test_directkv_adaptive_gpu.py" \
    -k 'test_tool_policy_' --junitxml="$AGOS_ACTIVATION_LOG_DIR/results.xml" \
    2>&1 | tee "$AGOS_ACTIVATION_LOG_DIR/pytest.log"
  python3 - "$AGOS_ACTIVATION_LOG_DIR/results.xml" <<'PY'
import sys
from xml.etree import ElementTree

cases = ElementTree.parse(sys.argv[1]).findall(".//testcase")
if len(cases) != 3 or any(case.find("skipped") is not None for case in cases):
    sys.exit("Activation checks did not execute all three cases")
PY
  [[ "$activation" != only ]] || exit 0
fi
python3 "$driver" --make-plan --plan "$results/workload.csv" --agents "$agents" \
  --tool-steps 3 --durations 1 9 28 --seed 42

server_pid=
stop_server() {
  [[ -n "$server_pid" ]] || return 0
  kill -TERM -- "-$server_pid" 2>/dev/null || true
  for ((i=0; i<20; i++)); do
    kill -0 -- "-$server_pid" 2>/dev/null || break
    sleep 1
  done
  kill -KILL -- "-$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  server_pid=
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_case() {
  local mode="$1" repeat="$2" position="$3"
  if curl --noproxy '*' -s --max-time 2 -o /dev/null "$base/health"; then
    printf 'An HTTP server is already listening on port %s. Set AGOS_PORT to a free port.\n' "$port" >&2
    exit 1
  fi
  # Give repeated mode arguments their own output directory.
  case_dir="$(mktemp -d "$results/$mode.XXXXXX")"
  log="$case_dir/server.log"
  export AGOS_RUN_ID="$run_id-$repeat-$position-$mode"
  printf '%s\t%s\t%s\t%s\n' "$repeat" "$position" "$mode" "$case_dir" >>"$results/order.tsv"
  printf '\nStarting %s. Server log: %s\n' "$mode" "$log"
  local -a server=(python3 -m sglang.launch_server
    --model-path "$model" --host 127.0.0.1 --port "$port" \
    --attention-backend adaptive --agos-policy "$mode" \
    --dtype bfloat16 --page-size 1 --disable-cuda-graph --disable-overlap-schedule \
    --max-total-tokens 6144 --max-running-requests 8 \
    --adaptive-gpu-kv-tokens "$gpu_slots" --context-length 1024 \
    --chunked-prefill-size 256 --random-seed 42 --enable-metrics)
  printf '%q ' "${server[@]}" >"$case_dir/server_command.txt"
  printf '\n' >>"$case_dir/server_command.txt"
  setsid "${server[@]}" >"$log" 2>&1 &
  server_pid=$!
  deadline=$((SECONDS + startup_timeout))
  until curl --noproxy '*' -fs --max-time 2 -o /dev/null "$base/v1/models" &&
        grep -Fq 'The server is fired up and ready to roll!' "$log"; do
    if ! kill -0 "$server_pid" 2>/dev/null || ((SECONDS >= deadline)); then
      echo "Server did not become ready for $mode" >&2
      tail -n 60 "$log" >&2
      exit 1
    fi
    sleep 1
  done
  curl --noproxy '*' -fsS --max-time 30 "$base/get_server_info" >"$case_dir/after_warmup.json"
  printf '%s\n' "$AGOS_RUN_ID" >"$case_dir/run_id.txt"

  python3 "$driver" --plan "$results/workload.csv" --tool-events \
    --url "$base" --label "$mode" --out "$case_dir/requests.csv" \
    --prefix-repeats 15 --max-new-tokens "$output_tokens" \
    2>&1 | tee "$case_dir/client.log"
  curl --noproxy '*' -fsS --max-time 30 "$base/get_server_info" >"$case_dir/server_info.json"
  stop_server
  python3 "$repo/summarize_agos.py" "$results" "$case_dir" "$mode" "$agents" "$activation"
}

modes=("$@")
for ((repeat=0; repeat<repeats; repeat++)); do
  for ((position=0; position<${#modes[@]}; position++)); do
    index=$(( (repeat + position) % ${#modes[@]} ))
    run_case "${modes[$index]}" "$((repeat + 1))" "$((position + 1))"
  done
done
printf '\nFinished. Results: %s\n' "$results"
