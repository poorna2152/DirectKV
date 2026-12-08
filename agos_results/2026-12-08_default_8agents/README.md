# AgOS policy run — 2026-12-08, default settings

Run with `run_agos_experiment.sh` (all three modes) on hopper1 (GH200), OPT-6.7B,
SGLang 0.4.9.post6 container. Branch `sanjula/tool_aware` (DirectKV `def3ac9`,
LLM_Memory_Management `db4acae`). Defaults: 8 agents × 4 requests, seed 42,
`AGOS_GPU_KV_TOKENS=1024`, 20 output tokens, `--max-total-tokens 6144`.
Modes ran in the order capacity → tool_offload → tool_aware, each on a fresh server.

## Results (32/32 requests succeeded in every mode)

| Mode | Wall (s) | Req/s | Agent completion p50 (s) | TTFT p50 / p95 / max (s) | Request p50 / p95 (s) |
|---|---|---|---|---|---|
| capacity | 145.8 | 0.219 | 109.6 | 0.25 / 57.31 / 75.7 | 2.15 / 84.13 |
| tool_offload | 62.9 | 0.509 | 39.7 | 0.18 / 1.20 / 1.4 | 1.01 / 2.83 |
| tool_aware | 63.0 | 0.508 | 39.5 | 0.16 / 1.23 / 1.4 | 1.04 / 2.89 |

Prefix-cache hits were identical across modes (12,759 cached tokens).

## What this run does and does not show

- **No policy action fired.** Each `server_policy.log` contains only the
  `AgOS config` record: no `offload_complete` (proactive reclamation) and no
  `select` with `"reason": "tool_heuristic"` (tool-aware preference). The
  workload never crossed `agos_hbm_pressure=0.8`, so tool_offload and tool_aware
  are effectively the same run, and their equal numbers say nothing about the
  tool-aware heuristic.
- **The capacity gap comes from 5 requests.** Agents' second request (turn 1),
  arriving after a 9 s or 28 s simulated tool wait, waited 57–76 s for the first
  token. All other requests match the other modes. The cause is not yet
  established. capacity also ran first, on cold compile caches, which may
  contribute.

## Next runs to decide on

1. Push the GPU KV budget low enough for the policies to act, e.g.
   `AGOS_GPU_KV_TOKENS=512 ./run_agos_experiment.sh`, and confirm
   `offload_complete` / `tool_heuristic` records appear.
2. Rerun with the order changed (`./run_agos_experiment.sh tool_aware capacity`)
   to rule out cold caches as the reason capacity is slow.

## Files

- `workload.csv`: the seeded workload shared by all modes.
- `<mode>/requests.csv`: one row per request (TTFT, latency, tool wait, cached tokens).
- `<mode>/client_summary.txt`: the driver's summary.
- `<mode>/server_policy.log`: AgOS records plus the admission, prefill and decode
  lines from the server log (startup noise removed).
- `server_config.json`: server arguments for the capacity run. The other modes
  differ only in `agos_policy` and `random_seed`.

The full raw output is in
`/storage/users/poornag/llm_project/final/agos_results/agos-benchmark.Jglt6V/`.
