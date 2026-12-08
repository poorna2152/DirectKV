# AgOS policy run: 2026-12-08, 8 agents, no compile stall

Run `agos-benchmark.1nT8ff`: `AGOS_ACTIVATION=before ./run_agos_experiment.sh`
on hopper1 (GH200), OPT-6.7B, SGLang 0.4.9.post6 container. DirectKV `c0cf11f`
(includes the `get_internal_state` fix and the extension prebuild),
LLM_Memory_Management `db4acae`. 8 agents × 4 requests, seed 42,
`AGOS_GPU_KV_TOKENS=1024`, 20 output tokens, one repeat, order
capacity → tool_offload → tool_aware.

## Status

- Activation gate: 3/3 tests passed.
- Claim blockers: none in any mode.
- The DirectKV extension loaded in under 1 s in every mode, so no timed replay
  includes the JIT compile that distorted the capacity numbers in the earlier
  8-agent runs.

## Results (32/32 requests succeeded in every mode)

| Mode | Req/s | TTFT p50 / p95 (s) | Request p50 / p95 (s) | Agent completion p50 (s) | CPU→GPU |
|---|---|---|---|---|---|
| capacity | 0.507 | 0.19 / 1.10 | 1.02 / 2.82 | 39.6 | 2.46 GB |
| tool_offload | 0.506 | 0.19 / 1.10 | 1.11 / 2.94 | 39.6 | 3.31 GB |
| tool_aware | 0.511 | 0.14 / 1.10 | 0.75 / 2.89 | 39.2 | 1.39 GB |

## Findings

- With the compile stall removed, capacity matches the tool modes. The earlier
  ~2.3× advantage over capacity was an artifact.
- Throughput cannot separate the modes with this workload. Agents spend
  3–57 s waiting on tools and only 4–6.5 s on requests, so wall time (~63 s)
  is about the longest agent's tool waits plus its compute.
- tool_aware has the lowest median latency (request p50 0.75 s vs about
  1.05 s; TTFT p50 0.14 vs 0.19 s). It made 16 heuristic DirectKV admissions
  and moved the least KV data from CPU to GPU. p95 is the same in all modes.
- tool_offload reclaims GPU slots (1,506) but makes the same backend choices
  as capacity (14 DirectKV / 18 Triton) and moves more data from CPU to GPU.
- One repeat only.

## Files

- `run.txt`, `order.tsv`: settings, revisions and the order the modes ran in.
- `summary.jsonl`, `requests_per_s_variability.json`: summaries across modes.
- `workload.csv`, `work_reference.json`: the shared workload and the expected token work.
- `activation/`: pytest log and JUnit XML for the activation gate.
- `<mode>/`: `summary.json`, `requests.csv`, `policy.jsonl`, `client.log`, `server_command.txt`.

Full server logs remain in
`/storage/users/poornag/llm_project/final/agos_results/agos-benchmark.1nT8ff/`.
