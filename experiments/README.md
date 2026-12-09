# Report experiments

These experiments compare plain Triton (all KV on the GPU), fixed DirectKV (all KV in pinned CPU memory) and the adaptive backend with the AgOS policies, on OPT-6.7B and the GH200.

Run everything with one command from the repository root:

```bash
./run_experiments.sh                       # experiments 1, 2 and 3 (quick profile, ~45 min), then analysis and plots
EXP_PROFILE=full ./run_experiments.sh      # every budget and agent count (~3 h)
./run_experiments.sh prefix                # only experiment 2
./run_experiments.sh --plot-only ../agos_results/study.XXXXXX
EXP_STUDY_DIR=../agos_results/study.XXXXXX ./run_experiments.sh   # resume; finished cases are skipped, failed ones retried
```

### Profiles

| | quick (default) | full |
|---|---|---|
| 1a trace, cache off | 32 sessions at 1/s; budgets 2560, 12288 | 64 sessions; budgets 2560–12288 |
| 1b agentic, cache off | 32 agents; budgets 1024, 12288 | 16 agents, 5 budgets, load sweep 8/32 |
| 2 prefix benefit | 32 sessions at 0.5/s; budget 12288; no-reuse control for adaptive only | 64 sessions; budgets 4096, 12288; control for every backend |
| 3 agentic, cache on | 32 agents; budgets 1024, 12288; triton, capacity, tool_aware | 16 agents, 5 budgets, load sweep, plus tool_offload and the activation gate |
| Server runs | 20 | 63 |

The quick profile keeps only the comparisons the report needs: one high-pressure point and one ample point. Experiment 3 uses 32 agents because 16 agents barely pressure Triton. Experiment 2 arrives at 0.5 sessions/s, so turn 2 arrives before turn 1's KV is evicted; at 2/s every system queued and the cache rarely hit. Any `TRACE_*` or `AGENTIC_*` setting overrides the profile.

The script runs the inner script `experiments/run_inside.sh` through `run_agos_experiment.sh`, which prepares the container, the runtime and the DirectKV build. It then analyzes and plots each part on the host. Everything goes into one study directory:

```
study.XXXXXX/
  traces/{reuse,noreuse}/        token-ID traces (generated once, shared by 1a and 2)
  exp1_trace_nocache/            experiment 1a
  exp1_agentic_nocache/          experiment 1b
  exp2_prefix/                   experiment 2
  exp3_agentic_prefix_on/        experiment 3
  */analysis/summary.md          tables
  */plots/*.pdf|png, README.md   figures with captions
```

Before a long run, check `nvidia-smi` for GPU memory taken by other users' jobs. Runs fail with "Not enough memory" when another job holds about 40 GB.

## Workloads

- **Trace workload (experiments 1a and 2).** This uses the request generator in `adaptive_bench/`, copied from `LLM_Memory_Management/adaptive_bench`, where it is untracked. Each seeded session has two turns. Turn 1 is a random-token prompt with a distinct first token. Turn 2 is turn 1 plus a suffix, sent after a tool-like wait. The **matched no-reuse control** (`--no-reuse`) changes only the first token of turn 2. Lengths, arrivals and waits stay identical, but no prefix can match. Defaults (full profile): 64 sessions, Poisson arrivals at 1/s for experiment 1 and 0.5/s for experiment 2, a 1024-token prompt, a 64-token suffix, 64 output tokens, a 1 s wait and a 2048-token context. Change them with `TRACE_*` (see the top of `trace_experiments.sh`).
- **Agentic workload (experiments 1b and 3).** This is `opt_agent_bench_v2.py`: N agents, each making 4 LLM calls with 3 tool waits in between (1, 9 and 28 s), sending tool events to the AgOS policies. Defaults: 16 agents, budgets of 768 to 12288 tokens and a load sweep of 8 and 32 agents at 1024 tokens. Change them with `AGENTIC_*` (see the top of `agentic_pressure.sh`).

The GPU KV budget B sets memory pressure. Triton gets `--max-total-tokens B`. Adaptive gets `--adaptive-gpu-kv-tokens B` with 16384 logical (CPU) slots. Fixed DirectKV ignores B and is plotted as a dashed reference line.

## Experiment 1: memory pressure with the prefix cache off

The question: does the capacity policy match Triton when memory is plentiful and beat it when memory is tight, without help from prefix reuse?

| Part | Systems | How the prefix cache is removed |
|---|---|---|
| 1a trace | Triton, fixed DirectKV, adaptive capacity | Triton and DirectKV run with `--disable-radix-cache`. All three replay the no-reuse trace. |
| 1b agentic | Triton, fixed DirectKV | Both run with `--disable-radix-cache`. |

**Limitation: adaptive needs the radix cache.** The adaptive backend refuses to start with `--disable-radix-cache`, because its tier manager tracks KV through the radix tree. The tool policies (`tool_offload` and `tool_aware`) act on cached KV that is kept between an agent's turns. With no cache there is nothing to keep between turns, so those policies have nothing to work on.

So in 1a, adaptive still has the cache, but replaying the no-reuse trace means no prefix can match, so it gets no benefit from it. In 1b, the two fixed backends are exactly the two paths that `capacity` chooses between. The agentic comparison of the policies themselves is experiment 3.

Figures in `exp1_trace_nocache/plots`:
- latency vs budget, with turn-2 TTFT, TTFT p95, TPOT and p95 latency
- throughput and queue length
- GPU vs CPU KV memory, with the budget ceiling marked
- adaptive's backend mix by budget
- a memory timeline at the tightest budget

`exp1_agentic_nocache/plots` has the agentic figure set.

## Experiment 2: prefix-cache benefit

The question: how much does the prefix cache (now supported by DirectKV through `DirectKVPrefixBackend`) save, and does that hold when the cached KV lives in CPU memory?

| Trace | Triton | Fixed DirectKV | Adaptive |
|---|---|---|---|
| reuse | cache off and on | cache off and on | cache on |
| no-reuse control | cache on | cache on | cache on |

The default budgets are 4096 and 12288 (`TRACE_PREFIX_BUDGETS`). There are three conditions:
- `cache off`: no prefix cache.
- `cache on, no reuse`: the cache runs but nothing can match, which measures its overhead.
- `cache on, reuse`: the full benefit.

Figures:
- turn-2 TTFT, prefill tokens computed, throughput and p95 latency per condition, for each budget
- turn-2 TTFT speed-up from reuse, against cache off and against the no-reuse control
- retained KV memory by tier
- turn-2 TTFT CDFs

`analysis/cases.csv` also records the cached-token share, which confirms that turn 2 really hit the cache.

## Experiment 3: agentic workload with the prefix cache on

The question: under high memory pressure, do `capacity` and `tool_aware` beat Triton, and does `capacity` match Triton at normal pressure?

The systems are Triton, `capacity`, `tool_offload` and `tool_aware`, all with the radix cache on (the SGLang default). Before measuring, the runner runs the AgOS activation tests (turn off with `AGENTIC_ACTIVATION=0`).

Figures:
- latency vs budget, throughput vs budget, and GPU and CPU memory use
- memory timelines at high and normal pressure, showing agents in tool calls
- data moved between CPU and GPU
- backend mix, including heuristic admissions
- the load sweep
- TTFT CDF after a tool call

## Files

| File | Role |
|---|---|
| `../run_experiments.sh` | host entry point: run, analyze, plot |
| `run_inside.sh` | in-container orchestrator for the chosen experiments |
| `trace_experiments.sh` | experiments 1a and 2: prepares the traces, calls `python3 -m adaptive_bench replay` |
| `agentic_pressure.sh` | experiments 1b and 3: agentic sweep (`AGENTIC_PREFIX_CACHE=on/off`) |
| `sample_memory.py` | polls `/get_server_info` for KV-pool and DirectKV tier state during agentic runs |
| `analyze_traces.py`, `plot_traces.py` | tables and figures for 1a and 2 |
| `analyze_agentic.py`, `plot_agentic.py` | tables and figures for 1b and 3 |
| `plotstyle.py` | shared colors, markers and figure helpers |
| `adaptive_bench/` | trace generator and replayer (copied; local changes: `replay --fixed-cache off/on/both`, `kv_pool` in samples) |

Memory figures need the `kv_pool` block that `directkv/patch_sglang.py` adds to `/get_server_info`. `install.sh` applies it on each run.
