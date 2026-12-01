#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
export SMOKE_DIR="${SMOKE_DIR:-$HOME/directkv-open-swe-smoke}"
export SMOKE_PORT="${SMOKE_PORT:-30080}"
python_bin="${SMOKE_PYTHON:-$SMOKE_DIR/venv/bin/python}"
requests="$SMOKE_DIR/open_swe_smoke.jsonl"
health_url="http://127.0.0.1:$SMOKE_PORT/health"
startup_timeout="${SMOKE_STARTUP_TIMEOUT:-900}"

if [[ "$(uname -m)" != aarch64 ]]; then
  echo "Run this benchmark on hopper1 (ARM64)." >&2
  exit 1
fi
if [[ ! -x "$python_bin" ]]; then
  echo "Missing $python_bin. Run setup_open_swe_dataset.sh first." >&2
  exit 1
fi
"$python_bin" -c 'import matplotlib' || {
  echo "Install plotting support with: $python_bin -m pip install matplotlib" >&2
  exit 1
}
if [[ ! -s "$requests" ]]; then
  "$python_bin" replay_open_swe.py prepare
fi

results="$(mktemp -d "$SMOKE_DIR/open-swe-benchmark.XXXXXX")"
printf 'Results and server logs: %s\n' "$results"
server_pid=

stop_server() {
  if [[ -z "$server_pid" ]]; then
    return
  fi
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
  local backend="$1" cache="$2" label="$1-$2"
  local log="$results/$label.server.log"
  if curl --noproxy '*' -sS --max-time 2 -o /dev/null "$health_url" 2>/dev/null; then
    echo "An HTTP server is already listening on $SMOKE_PORT. Stop it or change SMOKE_PORT." >&2
    exit 1
  fi

  printf '\nStarting %s. Server log: %s\n' "$label" "$log"
  SMOKE_BACKEND="$backend" SMOKE_CACHE="$cache" \
    setsid bash ./run_open_swe_server.sh >"$log" 2>&1 &
  server_pid=$!
  local deadline=$((SECONDS + startup_timeout))
  until curl --noproxy '*' -fsS --max-time 2 -o /dev/null "$health_url" 2>/dev/null; do
    if ! kill -0 "$server_pid" 2>/dev/null || ((SECONDS >= deadline)); then
      echo "Server did not become ready for $label. Last log lines:" >&2
      tail -n 60 "$log" >&2
      exit 1
    fi
    sleep 1
  done

  "$python_bin" replay_open_swe.py benchmark --label "$label" \
    --requests "$requests" --trials "${SMOKE_TRIALS:-10}" --warmups "${SMOKE_WARMUPS:-2}" \
    --output "$results/$label.csv"
  stop_server
}

run_case directkv off
run_case directkv on
"$python_bin" replay_open_swe.py plot \
  --csv "$results/directkv-off.csv" "$results/directkv-on.csv" \
  --output "$results/open_swe_prefix_cache.png"

run_case triton on
run_case adaptive on
"$python_bin" replay_open_swe.py plot \
  --csv "$results/triton-on.csv" "$results/directkv-on.csv" "$results/adaptive-on.csv" \
  --output "$results/open_swe_backends.png"
