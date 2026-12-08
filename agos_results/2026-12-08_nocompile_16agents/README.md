# AgOS policy run: 2026-12-08, 16 agents

Run `agos-benchmark.0SIbwc`:
`AGOS_ACTIVATION=before AGOS_AGENTS=16 ./run_agos_experiment.sh` on hopper1
(GH200), OPT-6.7B, SGLang 0.4.9.post6 container. DirectKV `b7208c7` (includes
the test fixture fix that waits for each server's processes to exit),
LLM_Memory_Management `db4acae`. 16 agents × 4 requests, seed 42,
`AGOS_GPU_KV_TOKENS=1024`, 20 output tokens, one repeat, order
capacity → tool_offload → tool_aware.

## Status

- Activation gate: 3/3 tests passed. It took 310 s instead of the usual
  ~125 s because another user's CUDA job on this shared GPU was holding about
  40 GB at the time; one activation server started with 51 GB free.
- Claim blockers: none in any mode.
- Every benchmark server started with the full 94.4 GB free, and the DirectKV
  extension loaded in under 1 s in every mode. The other job may still have
  competed for GPU compute during the replays.

## Results (64/64 requests succeeded in every mode)

| | capacity | tool_offload | tool_aware |
|---|---|---|---|
| Req/s | 0.694 | 0.693 | 0.695 |
| Wall (s) | 92.2 | 92.4 | 92.1 |
| Request p50 / p95 (s) | 1.36 / 6.88 | 1.54 / 7.19 | 1.22 / 7.12 |
| TTFT p50 / p95 (s) | 0.29 / 4.07 | 0.26 / 4.27 | 0.24 / 4.21 |
| TTFT, first requests: p50 / max (s) | 2.58 / 4.70 | 2.79 / 4.92 | 2.74 / 4.85 |
| **TTFT after a tool call: p50 / p90 (s)** | 0.25 / 0.51 | 0.21 / 0.38 | 0.17 / 0.39 |
| CPU→GPU / GPU→CPU KV | 3.05 / 3.52 GB | 4.00 / 3.07 GB | 2.00 / 1.80 GB |
| Selected DirectKV / Triton | 34 / 30 | 33 / 31 | 47 / 17 |
| Reclaimed GPU slots | – | 3,471 | 1,982 |
| Heuristic DirectKV admissions | – | – | 22 of 35 attempts |

## Findings

- Throughput still cannot separate the modes. Wall time (~92 s) is set by the
  agent with the most tool waiting (84 s). Agents spend about 9 s each on
  requests and a median of 38 s waiting on tools.
- p95 latency comes from the start of the run, when all 16 agents send their
  first request together. Those requests wait 2.6–4.9 s for a first token in
  every mode. The policies cannot help there, because no tool has run yet.
- On requests that come back after a tool call, which are the only ones the
  policies act on, both policies help. Median TTFT falls from 0.25 s
  (capacity) to 0.21 s (tool_offload) and 0.17 s (tool_aware), and p90 falls
  from 0.51 s to about 0.38 s.
- tool_aware moves about 40% less KV data than capacity in each direction and
  is the only mode that beats capacity on median request latency.
  tool_offload moves more data than capacity and has the slowest median
  requests.
- One repeat only. tool_aware has had the best median latency in every run
  so far, at both 8 and 16 agents.

## Files

- `run.txt`, `order.tsv`: settings, revisions and the order the modes ran in.
- `summary.jsonl`, `requests_per_s_variability.json`: summaries across modes.
- `workload.csv`, `work_reference.json`: the shared workload and the expected token work.
- `activation/`: pytest log and JUnit XML for the activation gate.
- `<mode>/`: `summary.json`, `requests.csv`, `policy.jsonl`, `client.log`, `server_command.txt`.

Full server logs remain in
`/storage/users/poornag/llm_project/final/agos_results/agos-benchmark.0SIbwc/`.
