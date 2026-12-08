# AgOS policy run: 2026-12-08, after the policy activation fix

Run `agos-benchmark.Q4qrwY`: `./run_agos_experiment.sh` with defaults on hopper1
(GH200), OPT-6.7B, SGLang 0.4.9.post6 container. DirectKV `c0f2dc8`,
LLM_Memory_Management `db4acae`. 8 agents × 4 requests, seed 42,
`AGOS_GPU_KV_TOKENS=1024`, 20 output tokens, one repeat, order
capacity → tool_offload → tool_aware, `AGOS_ACTIVATION=off`.

## Status: not valid for a policy-benefit claim

`summarize_agos.py` marked every mode `INVALID for a policy-benefit claim` for
one reason only: **activation smoke not run in this comparison**. That check
requires `AGOS_ACTIVATION=before`, which runs the GH200 pytest activation
checks before the replays. All other checks passed in every mode: complete
requests, identical prompt/output work, applied tool-start records, and
observed reclamation and heuristic admissions.

## Results (32/32 requests succeeded in every mode)

| Mode | Wall (s) | Req/s | Output tok/s | TTFT p50 / p95 / max (s) | Request p50 / p95 (s) | Agent completion p50 (s) |
|---|---|---|---|---|---|---|
| capacity | 148.0 | 0.216 | 4.33 | 0.31 / 84.49 / 102.86 | 1.91 / 107.06 | 136.8 |
| tool_offload | 63.6 | 0.503 | 10.07 | 0.19 / 1.26 / 1.60 | 1.11 / 3.26 | 40.4 |
| tool_aware | 63.3 | 0.505 | 10.10 | 0.14 / 1.24 / 1.57 | 0.84 / 3.21 | 39.7 |

All modes did the same work: 640 output tokens and 12,759 cached prompt tokens.

## Policy activity (counters after warmup)

| Counter | capacity | tool_offload | tool_aware |
|---|---|---|---|
| Tool events applied / ignored | 0 / 56 | 56 / 0 | 56 / 0 |
| Reclaimed GPU slots | – | 1061 | 850 |
| Proactive D2H bytes | – | 297 MB | 327 MB |
| Offloads success / partial / no-op | – | 2 / 9 / 22 | 1 / 7 / 23 |
| Heuristic DirectKV admissions | – | – | 16 (of 21 attempts) |
| Decode host batch time (s) | 117.2 | 12.7 | 12.1 |

Unlike the previous run (`../2026-12-08_default_8agents`), both policies now
act: tool_offload and tool_aware reclaim GPU KV during tool waits, and
tool_aware makes heuristic DirectKV admissions.

## Reading the numbers

- Both tool policies beat capacity by about 2.3× in throughput, and capacity's
  tail is far worse (TTFT p95 84 s). Capacity spends 117 s in decode host
  batches, compared with about 12 s for the other modes.
- tool_aware and tool_offload are within noise of each other on throughput.
  tool_aware has a lower median TTFT and request latency, but with one
  repeat this difference is not established.
- capacity always ran first, on cold caches. Use rotated repeats before
  attributing the gap to the policy.

## To make this a valid comparison

```bash
AGOS_ACTIVATION=before AGOS_REPEATS=3 ./run_agos_experiment.sh
```

This runs the activation smoke first and rotates the mode order so that each
mode runs once in each position.

## Files

- `run.txt`: revisions and run settings. `order.tsv`: the order the modes ran in.
- `summary.jsonl`, `requests_per_s_variability.json`: summaries across modes.
- `workload.csv`, `work_reference.json`: the shared workload and the expected token work.
- `<mode>/summary.json`: per-mode metrics, counters and claim blockers.
- `<mode>/requests.csv`: one row per request. `<mode>/client.log`: the driver summary.
- `<mode>/policy.jsonl`: structured AgOS policy records.
- `<mode>/server_command.txt`: the exact server command.

Full server logs and server snapshots remain in
`/storage/users/poornag/llm_project/final/agos_results/agos-benchmark.Q4qrwY/`.
