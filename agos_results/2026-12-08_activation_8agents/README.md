# AgOS policy run: 2026-12-08, activation gate passed

Run `agos-benchmark.fIngX8`: `AGOS_ACTIVATION=before ./run_agos_experiment.sh`
on hopper1 (GH200), OPT-6.7B, SGLang 0.4.9.post6 container. DirectKV `c0f2dc8`
**plus the uncommitted `get_internal_state` fix in `directkv/patch_sglang.py`**
(`run.txt` records only the commit). LLM_Memory_Management `db4acae`.
8 agents × 4 requests, seed 42, `AGOS_GPU_KV_TOKENS=1024`, 20 output tokens,
one repeat, order capacity → tool_offload → tool_aware.

## Status

- Activation gate: 3/3 tests passed in 126 s (`activation/`).
- Claim blockers: none in any mode. This is the first run that
  `summarize_agos.py` accepts for a policy-benefit claim.
- **However, the capacity numbers are dominated by a measurement artifact (see
  below). Do not use this run to compare against capacity.**

## Results (32/32 requests succeeded in every mode)

| Mode | Wall (s) | Req/s | TTFT p50 / p95 / max (s) | Request p50 / p95 (s) | Agent completion p50 (s) |
|---|---|---|---|---|---|
| capacity | 134.8 | 0.237 | 0.27 / 71.14 / 89.5 | 1.88 / 93.8 | 123.6 |
| tool_offload | 64.1 | 0.499 | 0.21 / 1.28 / 1.63 | 1.28 / 3.31 | 40.4 |
| tool_aware | 63.2 | 0.507 | 0.12 / 1.27 / 1.62 | 0.76 / 3.29 | 39.6 |

All modes did the same work: 640 output tokens, 17,696 prompt tokens and 12,759
cached tokens.

## The capacity slowdown is a JIT compile, not the policy

At 14:20:51, capacity's first DirectKV decode step triggered
`[DirectKV] JIT-compiling directkv_extension.cu`. The compile took 94.3 s
(`batch_end` with `elapsed_s` 94.27) and blocked the scheduler loop. Requests
sent between about 7 s and 100 s into the replay were not even enqueued until
14:22:25. That one stall accounts for:
- all of capacity's slow requests (TTFT 70–90 s, request times up to 97 s)
- about 94 of capacity's 104 s of decode host time (the tool modes have 12–13 s)

The same happened in every earlier run: whichever mode ran first compiled for
82–108 s, and the later modes only relinked (about 0.2 s). The wrapper reran
`install.sh` before each run, which recopied the kernel source and invalidated
the build cache. capacity always ran first.

Fix (uncommitted): `run_agos_experiment.sh` now builds the extension right
after the install, with SGLang's `set_cuda_arch()` flags so the servers reuse
the cached build. The previous runs `2026-12-08_default_8agents` and
`2026-12-08_policy_fix_8agents` have the same artifact in their capacity numbers.

## tool_aware vs tool_offload (both unaffected by the compile)

- Throughput: 0.507 vs 0.499 req/s (+1.5%). Tail latency (p95) is the same.
- Median latency is lower with tool_aware: TTFT p50 0.12 vs 0.21 s, request
  p50 0.76 vs 1.28 s. The previous run showed the same direction
  (0.14 vs 0.19 s and 0.84 vs 1.11 s).
- Policy activity:

| Counter | tool_offload | tool_aware |
|---|---|---|
| Reclaimed GPU slots | 1506 | 730 |
| Proactive D2H bytes | 370 MB | 343 MB |
| Offloads success / partial / no-op | 3 / 13 / 20 | 1 / 7 / 23 |
| Heuristic DirectKV admissions | – | 16 (of 21 attempts) |
| Selected DirectKV / Triton | 14 / 18 | 25 / 7 |
| CPU→GPU bytes | 3.31 GB | 1.11 GB |

tool_aware sends more requests to DirectKV and moves about 3× less KV data
from CPU back to GPU. That is consistent with its lower median latency, but
one repeat cannot establish the difference.

## Next run

```bash
AGOS_ACTIVATION=before AGOS_REPEATS=3 ./run_agos_experiment.sh
```

Commit the `patch_sglang.py` and `run_agos_experiment.sh` fixes first, so that
`run.txt` names the code that ran. Then check that no mode's `server.log`
contains `JIT-compiling`.

## Files

- `run.txt`, `order.tsv`: settings, revisions and the order the modes ran in.
- `summary.jsonl`, `requests_per_s_variability.json`: summaries across modes.
- `workload.csv`, `work_reference.json`: the shared workload and the expected token work.
- `activation/`: pytest log and JUnit XML for the activation gate.
- `<mode>/`: `summary.json`, `requests.csv`, `policy.jsonl`, `client.log`, `server_command.txt`.

Full server logs remain in
`/storage/users/poornag/llm_project/final/agos_results/agos-benchmark.fIngX8/`.
