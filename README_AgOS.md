# Run the AgOS policy benchmark

Run these steps from the `DirectKV-adaptive` checkout on a GH200 node. Activate
the prepared Python environment with SGLang `0.4.9.post6`, and have a local
OPT-6.7B model directory and the sibling `LLM_Memory_Management` checkout
available.

## First run

Install the branch into the active environment and run the benchmark in one
command. Substitute your local paths.

```bash
AGOS_INSTALL=1 CUTLASS_INCLUDE_DIR=/path/to/cutlass/include \
  DIRECTKV_OPT_MODEL=/path/to/opt-6.7b-hf bash benchmark_agos.sh
```

## Subsequent runs

```bash
DIRECTKV_OPT_MODEL=/path/to/opt-6.7b-hf bash benchmark_agos.sh
```

The runner creates one seeded workload and replays it against a fresh server
for each of `capacity`, `tool_offload`, and `tool_aware`. It checks that all
requests completed and stops each server before starting the next one. The
default workload has eight agents with four requests each.

To run only the tool-aware mode, pass its name:

```bash
DIRECTKV_OPT_MODEL=/path/to/opt-6.7b-hf bash benchmark_agos.sh tool_aware
```

Use `AGOS_PORT` if port 30001 is occupied, or `AGOS_DRIVER` if the workload
driver is outside the sibling checkout. Run `bash benchmark_agos.sh --help`
for the full list of settings.

## Results

The script prints the results directory. It contains the shared workload CSV
and each mode's request CSV, client log, server log, and server metrics
snapshot. In the server log, `offload_complete` with a positive `reclaimed`
count shows proactive reclamation. A `select` record with
`"reason": "tool_heuristic"` followed by an `admit` record for the same
request shows the tool-aware backend preference was used. Those records
depend on the workload crossing the policy thresholds.
