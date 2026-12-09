#!/usr/bin/env bash
# Agentic tool workload across GPU KV budgets, plus an agent-count sweep.
# Runs inside the prepared container; start it with run_experiments.sh.
#
#   AGENTIC_PREFIX_CACHE=on  (experiment 3) Triton vs the adaptive AgOS policies
#                            capacity, tool_offload, tool_aware.
#   AGENTIC_PREFIX_CACHE=off (experiment 1) every system runs with
#                            --disable-radix-cache: Triton vs fixed DirectKV, the
#                            two backends the capacity policy chooses between.
#                            The adaptive backend refuses to start without the
#                            radix cache, and the tool policies act on cached KV
#                            between turns, so they are only in the "on" run.
#
#   directkv --attention-backend directkv --max-total-tokens AGENTIC_CPU_KV_TOKENS
#            (all KV in pinned CPU memory; the GPU budget does not apply, so it
#             runs once per agent count, at the largest budget, as a reference)
#
# Memory pressure is the GPU KV budget B, in tokens:
#   triton   --attention-backend triton   --max-total-tokens B
#            (all KV on the GPU; B is its whole KV pool)
#   adaptive --attention-backend adaptive --adaptive-gpu-kv-tokens B
#            --max-total-tokens AGENTIC_CPU_KV_TOKENS
#            (B GPU slots for Triton-resident KV; DirectKV reads the rest from
#             pinned CPU memory)
# Everything else (model, batch limits, chunking, workload, client) is equal.
set -euo pipefail

repo=/workspace/DirectKV
driver="${AGOS_DRIVER:-$repo/../LLM_Memory_Management/opt_agent_bench_v2.py}"
model="${DIRECTKV_OPT_MODEL:?Set DIRECTKV_OPT_MODEL}"
port="${AGENTIC_PORT:-30001}"
base="http://127.0.0.1:$port"
profile="${EXP_PROFILE:-quick}"
prefix_cache="${AGENTIC_PREFIX_CACHE:-on}"
if [[ "$profile" == quick ]]; then
  # One high-pressure and one ample budget at 32 agents, where Triton
  # actually queues (16 agents barely pressure it). About 3 min per case.
  d_agents=32 d_budgets="1024 12288" d_load="" d_on="triton capacity tool_aware" d_activation=0
else
  d_agents=16 d_budgets="768 1024 2048 4096 12288" d_load="8 32"
  d_on="triton capacity tool_offload tool_aware" d_activation=1
fi
agents="${AGENTIC_AGENTS:-$d_agents}"
budgets="${AGENTIC_BUDGETS:-$d_budgets}"
load_agents="${AGENTIC_LOAD_AGENTS-$d_load}"
load_budget="${AGENTIC_LOAD_BUDGET:-1024}"
if [[ "$prefix_cache" == off ]]; then
  systems="${AGENTIC_SYSTEMS:-triton directkv}"
else
  systems="${AGENTIC_SYSTEMS:-$d_on}"
fi
repeats="${AGENTIC_REPEATS:-1}"
time_scale="${AGENTIC_TIME_SCALE:-1}"
cpu_tokens="${AGENTIC_CPU_KV_TOKENS:-16384}"
output_tokens="${AGENTIC_OUTPUT_TOKENS:-20}"
interval="${AGENTIC_SAMPLE_INTERVAL:-0.5}"
startup_timeout="${AGENTIC_STARTUP_TIMEOUT:-900}"
activation="${AGENTIC_ACTIVATION:-$d_activation}"
output_root="${AGOS_OUTPUT_ROOT:-$PWD}"
# Pinned CPU KV cap for the DirectKV and adaptive servers. Its 8 GiB default is
# too small for 16384 logical slots (about 12.9 GB); match the trace replayer.
export DIRECTKV_CPU_KV_MAX_BYTES="${DIRECTKV_CPU_KV_MAX_BYTES:-$((24 * 1024 ** 3))}"

[[ "$prefix_cache" == on || "$prefix_cache" == off ]] ||
  { echo "AGENTIC_PREFIX_CACHE must be on or off" >&2; exit 2; }
for system in $systems; do
  case "$system" in
    triton|directkv) ;;
    capacity|tool_offload|tool_aware)
      [[ "$prefix_cache" == on ]] || {
        echo "$system needs the radix cache (adaptive backend); drop it or use AGENTIC_PREFIX_CACHE=on" >&2
        exit 2; } ;;
    *) echo "Unknown system: $system" >&2; exit 2 ;;
  esac
done
max_budget="$(tr ' ' '\n' <<<"$budgets $load_budget" | sort -n | tail -n 1)"
for budget in $budgets $load_budget; do
  (( budget > 0 && budget <= cpu_tokens )) ||
    { echo "Budget $budget must be in 1..AGENTIC_CPU_KV_TOKENS ($cpu_tokens)" >&2; exit 2; }
done
[[ "$repeats" =~ ^[1-9][0-9]*$ ]] || { echo "AGENTIC_REPEATS must be positive" >&2; exit 2; }

mkdir -p "$output_root"
results="${AGENTIC_RESULTS_DIR:-$(mktemp -d "$output_root/agentic.XXXXXX")}"
mkdir -p "$results"
echo "Results: $results"
{
  printf 'experiment=agentic_prefix_%s\nprefix_cache=%s\n' "$prefix_cache" "$prefix_cache"
  printf 'run_id=%s\nmodel=%s\nagents=%s\nbudgets=%s\n' "$(basename "$results")" "$model" "$agents" "$budgets"
  printf 'load_agents=%s\nload_budget=%s\nsystems=%s\nrepeats=%s\n' "$load_agents" "$load_budget" "$systems" "$repeats"
  printf 'cost_aware=%s\nretain_idle_kv=%s\ndirectkv_batched=%s\nfair_share=%s\n' "${AGOS_COST_AWARE:-0}" \
    "${AGOS_RETAIN_IDLE_KV:-1}" "${DIRECTKV_BATCHED:-1}" "${AGOS_FAIR_SHARE:-request}"
  printf 'time_scale=%s\ncpu_kv_tokens=%s\noutput_tokens=%s\nsample_interval=%s\n' \
    "$time_scale" "$cpu_tokens" "$output_tokens" "$interval"
  printf 'directkv=%s\nworkload_driver=%s\nimage=%s\n' "${AGOS_DIRECTKV_REV:-unavailable}" \
    "${AGOS_DRIVER_REV:-unavailable}" "${AGOS_IMAGE_PATH:-unspecified}"
} >"$results/run.txt"

# Gate: the policies must demonstrably activate on this build before any
# comparison is recorded. Reuses the AgOS activation tests.
if [[ "$activation" == 1 ]]; then
  echo "Running the AgOS activation tests..."
  AGOS_ACTIVATION=only AGOS_OUTPUT_ROOT="$results/activation" bash "$repo/benchmark_agos.sh" \
    >"$results/activation.log" 2>&1 ||
    { tail -n 30 "$results/activation.log" >&2; echo "Activation tests failed" >&2; exit 1; }
  tail -n 1 "$results/activation.log"
fi

server_pid=
sampler_pid=
stop_server() {
  if [[ -n "$sampler_pid" ]]; then
    kill -TERM "$sampler_pid" 2>/dev/null || true
    wait "$sampler_pid" 2>/dev/null || true
    sampler_pid=
  fi
  [[ -n "$server_pid" ]] || return 0
  kill -TERM -- "-$server_pid" 2>/dev/null || true
  for ((i=0; i<20; i++)); do kill -0 -- "-$server_pid" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  # The scheduler child holds the GPU memory; wait until the whole group is gone.
  for ((i=0; i<150; i++)); do kill -0 -- "-$server_pid" 2>/dev/null || break; sleep 0.2; done
  server_pid=
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

plan_path() { printf '%s/workload_a%s.csv' "$results" "$1"; }
for n in "$agents" $load_agents; do
  [[ -f "$(plan_path "$n")" ]] || python3 "$driver" --make-plan --plan "$(plan_path "$n")" \
    --agents "$n" --tool-steps 3 --durations 1 9 28 --seed 42 >/dev/null
done

write_case() {
  python3 - "$@" <<'PY'
import json, sys
path, *pairs = sys.argv[1:]
record = {}
for pair in pairs:
    key, value = pair.split("=", 1)
    record[key] = int(value) if value.lstrip("-").isdigit() else value
json.dump(record, open(path, "w"), indent=2)
PY
}

run_case() {
  local system="$1" budget="$2" n="$3" repeat="$4" position="$5" plan case_dir log status=ok
  plan="$(plan_path "$n")"
  case_dir="$results/a${n}_b${budget}_${system}_r${repeat}"
  if [[ -f "$case_dir/case.json" ]] && grep -q '"status": "ok"' "$case_dir/case.json"; then
    echo "Skipping finished case $(basename "$case_dir")"
    return 0
  fi
  rm -rf "$case_dir"
  mkdir -p "$case_dir"
  log="$case_dir/server.log"
  export AGOS_RUN_ID="$(basename "$results")-$(basename "$case_dir")"
  if curl --noproxy '*' -s --max-time 2 -o /dev/null "$base/health"; then
    echo "Port $port is busy. Set AGENTIC_PORT to a free port." >&2; exit 1
  fi
  local -a server=(python3 -m sglang.launch_server --model-path "$model"
    --host 127.0.0.1 --port "$port" --dtype bfloat16 --page-size 1
    --disable-cuda-graph --disable-overlap-schedule --max-running-requests 8
    --context-length 1024 --chunked-prefill-size 256 --random-seed 42 --enable-metrics)
  if [[ "$system" == triton ]]; then
    server+=(--attention-backend triton --max-total-tokens "$budget")
  elif [[ "$system" == directkv ]]; then
    server+=(--attention-backend directkv --max-total-tokens "$cpu_tokens")
  else
    server+=(--attention-backend adaptive --agos-policy "$system"
      --max-total-tokens "$cpu_tokens" --adaptive-gpu-kv-tokens "$budget")
  fi
  [[ "$prefix_cache" == off ]] && server+=(--disable-radix-cache)
  printf '%q ' "${server[@]}" >"$case_dir/server_command.txt"; echo >>"$case_dir/server_command.txt"
  printf '\n[%s] agents=%s budget=%s system=%s repeat=%s\n' "$(date +%H:%M:%S)" "$n" "$budget" "$system" "$repeat"
  setsid "${server[@]}" >"$log" 2>&1 &
  server_pid=$!
  local deadline=$((SECONDS + startup_timeout))
  until curl --noproxy '*' -fs --max-time 2 -o /dev/null "$base/v1/models" &&
        grep -Fq 'The server is fired up and ready to roll!' "$log"; do
    if ! kill -0 "$server_pid" 2>/dev/null || ((SECONDS >= deadline)); then
      status=server_failed
      break
    fi
    sleep 1
  done
  if [[ "$status" == ok ]]; then
    curl --noproxy '*' -fsS --max-time 30 "$base/get_server_info" >"$case_dir/after_warmup.json" || true
    python3 "$repo/experiments/sample_memory.py" --url "$base" --out "$case_dir/memory.jsonl" \
      --interval "$interval" &
    sampler_pid=$!
    date +%s.%N >"$case_dir/replay_start.txt"
    python3 "$driver" --plan "$plan" --tool-events --url "$base" --label "$system" \
      --out "$case_dir/requests.csv" --prefix-repeats 15 --max-new-tokens "$output_tokens" \
      --time-scale "$time_scale" >"$case_dir/client.log" 2>&1 || status=client_failed
    date +%s.%N >"$case_dir/replay_end.txt"
    curl --noproxy '*' -fsS --max-time 30 "$base/get_server_info" >"$case_dir/server_info.json" || true
    if [[ "$status" == ok ]] && ! python3 - "$case_dir/requests.csv" "$n" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
sys.exit(0 if len(rows) == 4 * int(sys.argv[2]) and all(r["status"] == "ok" for r in rows) else 1)
PY
    then status=incomplete; fi
    tail -n 4 "$case_dir/client.log" | sed 's/^/  /'
  else
    echo "  server did not start; see $log"
  fi
  stop_server
  write_case "$case_dir/case.json" system="$system" budget="$budget" agents="$n" repeat="$repeat" \
    position="$position" status="$status" prefix_cache="$prefix_cache" cpu_kv_tokens="$cpu_tokens" time_scale="$time_scale" \
    output_tokens="$output_tokens"
  echo "  status=$status"
}

read -r -a system_list <<<"$systems"
run_sweep() {
  local n="$1" budget="$2" repeat="$3" offset="$4"
  local system
  for ((p=0; p<${#system_list[@]}; p++)); do
    # Rotate the starting system so no system always runs first.
    system="${system_list[$(( (p + offset) % ${#system_list[@]} ))]}"
    # Fixed DirectKV ignores the GPU budget: one run per agent count.
    if [[ "$system" == directkv && "$budget" != "$max_budget" && "$n" == "$agents" ]]; then continue; fi
    run_case "$system" "$budget" "$n" "$repeat" "$((p + 1))"
  done
}

offset=0
for ((repeat=1; repeat<=repeats; repeat++)); do
  for budget in $budgets; do run_sweep "$agents" "$budget" "$repeat" "$offset"; offset=$((offset + 1)); done
  for n in $load_agents; do run_sweep "$n" "$load_budget" "$repeat" "$offset"; offset=$((offset + 1)); done
done
printf '\nFinished. Results: %s\n' "$results"
