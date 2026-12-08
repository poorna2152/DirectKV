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

for mode in "$@"; do
  if curl --noproxy '*' -s --max-time 2 -o /dev/null "$base/health"; then
    printf 'An HTTP server is already listening on port %s. Set AGOS_PORT to a free port.\n' "$port" >&2
    exit 1
  fi
  # Give repeated mode arguments their own output directory.
  case_dir="$(mktemp -d "$results/$mode.XXXXXX")"
  log="$case_dir/server.log"
  printf '\nStarting %s. Server log: %s\n' "$mode" "$log"
  setsid python3 -m sglang.launch_server \
    --model-path "$model" --host 127.0.0.1 --port "$port" \
    --attention-backend adaptive --agos-policy "$mode" \
    --dtype bfloat16 --page-size 1 --disable-cuda-graph --disable-overlap-schedule \
    --max-total-tokens 6144 --max-running-requests 8 \
    --adaptive-gpu-kv-tokens "$gpu_slots" --context-length 1024 \
    --chunked-prefill-size 256 --enable-metrics >"$log" 2>&1 &
  server_pid=$!
  deadline=$((SECONDS + startup_timeout))
  until curl --noproxy '*' -fsS --max-time 2 -o /dev/null "$base/v1/models" &&
        grep -Fq 'The server is fired up and ready to roll!' "$log"; do
    if ! kill -0 "$server_pid" 2>/dev/null || ((SECONDS >= deadline)); then
      echo "Server did not become ready for $mode" >&2
      tail -n 60 "$log" >&2
      exit 1
    fi
    sleep 1
  done

  python3 "$driver" --plan "$results/workload.csv" --tool-events \
    --url "$base" --label "$mode" --out "$case_dir/requests.csv" \
    --prefix-repeats 15 --max-new-tokens "$output_tokens" \
    2>&1 | tee "$case_dir/client.log"
  curl --noproxy '*' -fsS --max-time 30 "$base/get_server_info" >"$case_dir/server_info.json"
  python3 - "$case_dir/requests.csv" "$agents" <<'PY'
import csv
import sys

with open(sys.argv[1], newline="") as stream:
    rows = list(csv.DictReader(stream))
expected = 4 * int(sys.argv[2])
successful = sum(row["status"] == "ok" for row in rows)
if len(rows) != expected or successful != expected:
    sys.exit(f"Expected {expected} successful requests, got {successful} of {len(rows)}. See {sys.argv[1]}.")
PY
  stop_server
done
printf '\nFinished. Results: %s\n' "$results"
