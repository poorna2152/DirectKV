# Run the AgOS policy benchmark

Run these steps from the `DirectKV-adaptive` checkout on a GH200 node. Activate
the prepared Python environment with SGLang `0.4.9.post6`, and have a local
OPT-6.7B model directory and the sibling `LLM_Memory_Management` checkout
available.

## GH200 activation check

From the host checkout, substitute the Singularity image and model paths.
The runner installs the branch into a writable copy of the image environment
and reuses that copy on later runs. The activation check needs pytest in that
environment. Use the current companion driver checkout for the comparison.

```bash
export DIRECTKV_SIF=/path/to/directkv-arm.sif
export DIRECTKV_OPT_MODEL=/path/to/opt-6.7b-hf
# Optional for a non-sibling checkout
# export AGOS_BENCH_ROOT=/path/to/LLM_Memory_Management
AGOS_ACTIVATION=only bash run_agos_experiment.sh
```

This runs three serving checks with exact token IDs and four forced output
tokens. Two cases start with a Triton prefix and a 30-second oracle tool
notification, require real reclamation and CPU validity, and compare returning
logits with a cold Triton reference at the existing tolerances. Both require
reuse of the matched prefix. The tool-offload case checks that Triton remains
preferred when it fits. The tool-aware case requires a measured heuristic
admission in a separate return scenario after competing Triton work refills
the pool. The third case verifies that a one-second tool leaves a GPU-resident
prefix alone under pressure. The smoke uses 256 GPU slots, a 0.50 pressure
threshold, and a 0.25 CPU-valid fraction for the positive cases to create the
desired state within OPT's context and budget. Production defaults stay
at 0.80 pressure, 2 seconds, 0.80 CPU-valid fraction, and 32 output tokens.

HTTP 202 means enqueueing. The tests require scheduler counters for applied
events and actual decisions and fail if the expected offload or heuristic
does not occur. The runner rejects skipped activation tests. See
`activation/pytest.log`, `activation/results.xml`, and the preserved server
logs. A missing pytest package will fail at the activation step. Inside an
already prepared environment, the same test and the dependency-free
regressions can be run directly.

```bash
python3 tests/test_directkv_tool_policy.py -v
DIRECTKV_RUN_GH200_TESTS=1 python3 -m pytest -q \
  tests/test_directkv_adaptive_gpu.py -k 'test_tool_policy_'
```

## Three-mode comparison

```bash
AGOS_ACTIVATION=before AGOS_REPEATS=3 bash run_agos_experiment.sh
```

The activation gate runs first. The three repeats rotate the starting mode,
so each mode occupies each position once. Positional arguments choose the
initial order. For an order-sensitive capacity rerun, use:

```bash
AGOS_ACTIVATION=before AGOS_REPEATS=2 bash run_agos_experiment.sh tool_aware capacity
```

The runner creates one seeded workload and replays it against a fresh server
for each of `capacity`, `tool_offload`, and `tool_aware`. It checks that all
requests completed and stops each server before starting the next one. The
default workload still has eight agents with four requests each. Every server
uses the same built-in startup warmup. The warmup can leave radix entries and
is outside client timing. Its counters are saved before the replay and
subtracted from the final counters. The container caches persist between
servers, so retain run order even after a successful activation test.

To run only the tool-aware mode, pass its name:

```bash
AGOS_ACTIVATION=before bash run_agos_experiment.sh tool_aware
```

Use `AGOS_PORT` if port 30001 is occupied, or `AGOS_DRIVER` if the workload
driver is outside the sibling checkout. Run `bash benchmark_agos.sh --help`
for the list of benchmark settings and `bash run_agos_experiment.sh --help`
for host paths. `AGOS_DRIVER` applies to direct use of `benchmark_agos.sh`;
the Singularity wrapper uses `AGOS_BENCH_ROOT`.

If policy activations are sparse with the default workload, inspect the
actual tool-decision and feasibility records before changing budgets. A
smaller GPU slot pool can force a capacity fallback to DirectKV, which will
not exercise the both-backends-fit preference. The runner marks a run
invalid for a policy-benefit claim when required logs or activation are
absent, observed prompt/output work differs, or the smoke gate was omitted.

## Results

The script prints a unique results directory. It contains the shared workload
CSV, `run.txt` with revisions and run settings, `order.tsv`, per-run
`summary.jsonl`, and `requests_per_s_variability.json`. Each mode directory
contains the exact server command, request CSV, full client and server logs,
structured `policy.jsonl`, startup and final server snapshots, and
`summary.json`. The summaries report per-run client metrics, queue-age
samples, batch host time, migration and routing counters, and claim blockers.
Work equivalence checks prompt and completion token counts per request.
The activation test separately compares actual logits and output IDs.

In the server log, `offload_complete` with a positive `reclaimed`
count shows proactive reclamation. A `select` record with
`"reason": "tool_heuristic"` followed by an `admit` record for the same
request shows the tool-aware backend preference was used. Those records
depend on the workload crossing the policy thresholds.

For the historical capacity stall, correlate client request IDs with
`enqueue`, `defer`, and `admission`. Compare enqueue-to-admission age with
client TTFT and the earlier tool wait. `idle` distinguishes an empty waiting
queue from one with no admissible batch. Sampled `batch_begin`, slow
`batch_end`, and `migration` records bracket some work without inserting
device waits. The batch times are host-observed and include result
processing. Missing progress records alone cannot identify a blocked CUDA
call. Use the full logs and compare whether the gap follows the mode or its
position in the order. The first-run results at `579e1e5` remain an archived
baseline with unexercised tool policy.
