# DirectKV

DirectKV is a CPU-offload attention backend for [SGLang](https://github.com/sgl-project/sglang). It stores the KV cache in CPU-pinned memory instead of GPU HBM, enabling LLM serving with context lengths that far exceed GPU memory limits.

The core kernel (`directKV_kernel.cuh`) fuses K/V projection, Neox RoPE rotation, and multi-head attention into a single SM90a warp-group MMA kernel. KV tokens are loaded directly from CPU-pinned buffers via TMA, bypassing the GPU memory hierarchy.

## Paper

**No Buffer, No Bottleneck: Efficient Zero-Copy KV Cache Offloading for Long-Context LLMs**  
Shutian Luo, Haiying Sheng  
*20th USENIX Symposium on Operating Systems Design and Implementation (OSDI '26)*

```bibtex
@inproceedings{directkv-osdi26,
  title     = {No Buffer, No Bottleneck: Efficient Zero-Copy KV Cache Offloading for Long-Context LLMs},
  author    = {Shutian Luo and Haiying Sheng},
  booktitle = {Proceedings of the 20th USENIX Symposium on Operating Systems Design and Implementation (OSDI '26)},
  year      = {2026},
  publisher = {USENIX Association},
}
```

## Artifact

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20385630.svg)](https://doi.org/10.5281/zenodo.20385630)

The archived artifact is available on Zenodo: <https://doi.org/10.5281/zenodo.20385630>

## License

This artifact is released under the [MIT License](LICENSE).

---

## Hardware

The paper's performance target is the **NVIDIA GH200 Grace-Hopper Superchip**, which connects CPU and GPU via NVLink-C2C (~900 GB/s). This bandwidth is what makes CPU-offloaded KV cache practical at long context lengths.

| | GH200 (NVLink-C2C) | H100 / H200 (PCIe) |
|---|---|---|
| Kernel correctness (unit tests) | ✓ | ✓ |
| SGLang integration / E2E functionality | ✓ | ✓ |
| Paper performance numbers | ✓ Full | PCIe bandwidth is ~18× lower |

> **You do not need a GH200 to evaluate correctness.** Any Hopper GPU (SM90) can run all unit tests and verify the SGLang integration.

---

## Artifact Evaluation (OSDI '26)

This section is the complete, self-contained guide for reproducing **Figure 10**
(online serving latency vs. request rate) and **Figure 11** (long-context decode
latency vs. sequence length).

> **Estimated runtime**: ~25 min (`--quick` mode) / ~2.5 hours (full run)

### Environment: prebuilt container (recommended) or build from scratch

This guide needs the DirectKV environment (SGLang + DirectKV, Pie, Neo, FlexGen, CUTLASS,
the CUDA toolchain). You can obtain it in two ways; **everything afterward — Steps 5–9 —
is identical either way.** Steps 1–4 below set the environment up by hand; the container
ships it pre-built.

**Option A — Prebuilt container (recommended).** Pull the image matching your hardware
architecture and open a shell inside it; Steps 1–4 are already done, so skip straight to
Step 5. The code in the image is exactly this repository — DirectKV and all baselines are
installed from `install.sh` and the `baseline/` tree, with no hidden or divergent code.

| Hardware | Arch | Image |
|----------|------|-------|
| **GH200** Grace-Hopper (NVLink-C2C) — *paper performance target* | `aarch64` | `shutianluo93/directkv:osdi26-ae-arm` |
| **H100 / H200** or other Hopper x86 hosts (PCIe) | `x86_64` | `shutianluo93/directkv:osdi26-ae-x86` |

```bash
IMG=shutianluo93/directkv:osdi26-ae-x86      # or :osdi26-ae-arm on a GH200
docker pull $IMG
docker run --rm -it --gpus all $IMG /bin/bash
export WORKSPACE=$(pwd)
# inside the container:  cd /workspace/DirectKV   →  then continue at Step 5 / Step 6
```

**Option B — Build from scratch.** Follow **Steps 0–4** below to create the `ae_python`
venv and install everything yourself, then continue with Step 5.

### What is reproduced

| Figure | Description | Systems | Script |
|--------|-------------|---------|--------|
| Fig 10(a) | TPOT vs. request rate — LLaMA-3-8B | DirectKV, Pie, Neo | `tests/ae_reviewer.sh` |
| Fig 10(b) | TPOT vs. request rate — OPT-6.7B | DirectKV, Pie, Neo, FlexGen | `tests/ae_reviewer.sh` |
| Fig 10(c) | TPOT vs. request rate — OPT-30B | DirectKV, FlexGen, Neo | `tests/ae_reviewer.sh` |
| Fig 11(a) | Decode latency vs. sequence length | DirectKV, Pie, FlexGen | `tests/ae_reviewer.sh` |
| Fig 11(b) | GPU memory saving % vs. seq length | DirectKV vs. baseline | `tests/ae_reviewer.sh` |

`tests/ae_reviewer.sh` runs all benchmarks end-to-end, writes raw CSV data to `results/<timestamp>/`, and generates `plots/figure10.pdf` and `plots/figure11.pdf` automatically. Step 9 below describes the output layout and the mapping from CSV rows to figure panels.

---

### Step 0 — Clone and set workspace

```bash
git clone https://github.com/shutianluo/DirectKV.git
cd DirectKV
export WORKSPACE=$(pwd)
```

---

### Step 1 — Create the `ae_python` virtual environment

All steps must run inside a dedicated venv so packages stay isolated in `$WORKSPACE/ae_python`.

```bash
python3 -m venv $WORKSPACE/ae_python
source $WORKSPACE/ae_python/bin/activate
which python3   # → $WORKSPACE/ae_python/bin/python3
```

Keep this venv active for every subsequent step.

---

### Step 2 — Install Python dependencies

```bash
# DirectKV / Pie backend
python3 -m pip install 'sglang[all]==0.4.9.post6'

# Neo / SwiftLLM (skip on x86; use --skip-neo in later steps)
pip install -e $WORKSPACE/baseline/neo/

# FlexGen
pip install -e $WORKSPACE/baseline/flexgen/

# Benchmark and plot utilities
pip install matplotlib pandas numpy fastapi uvicorn requests huggingface_hub
```

```bash
sudo apt-get install -y numactl
```


---

### Step 3 — CUTLASS headers

DirectKV's CUDA kernel is JIT-compiled on first use and requires SM90-capable CUTLASS headers.

```bash
git clone --branch v3.9.2 --depth 1 \
    https://github.com/NVIDIA/cutlass.git $WORKSPACE/cutlass
export CUTLASS_INCLUDE_DIR=$WORKSPACE/cutlass/include
```

---

### Step 4 — Install DirectKV into SGLang

```bash
bash $WORKSPACE/install.sh
```

`install.sh` does the following automatically:

| Action | Source → Destination |
|--------|----------------------|
| Copy DirectKV backends | `directkv_backend.py`, `directkv_smpv2_backend.py`, and `directkv_prefix_backend.py` → `sglang/srt/layers/attention/` |
| Apply pinned radix integration | `directkv/patch_sglang.py` adds the CPU pool initialization and scheduler statistics hooks to SGLang 0.4.9.post6 |
| Copy JIT kernel wrappers | `directkv/kernel/*.cu` + `__init__.py` → `sglang/srt/layers/attention/directkv_kernel/` |
| Copy per-request KV pool | `directkv/directkv_request_pool.py` → `sglang/srt/layers/attention/` |
| Copy global KV pool | `directkv/directkv_pool.py` → `sglang/srt/mem_cache/` |
| Copy Pie offload module | `baseline/pie/kv_cache_offload.py` → `sglang/srt/layers/` |
| Copy OPT model | `directkv/opt_model.py` → `sglang/srt/models/opt.py` |
| Patch `server_args.py` | Adds `directkv` / `directkv-smpv2` to `--attention-backend` choices |
| Install `sgl_kernel` stub | Replaces broken `__init__.py` (PyTorch 2.7 / sgl-kernel 0.3.x ABI mismatch) |
| Patch `torchao_utils.py` | Adds early-return guard (prevents crash when `torchao_config=None`) |
| Create `neo_csrc.pth` | Adds `baseline/neo/csrc/` to `sys.path` so Neo's C extension is importable |

Verify:

```bash
python3 -c "from sglang.srt.mem_cache.directkv_pool import DirectKVTokenToKVPool; print('OK')"
```

---

### Step 5 — Model weights

#### Option A — Use weights on the provided evaluation server

```bash
ln -sf /lambda/nfs/DirectKV/DirectKV_AE-main/weights $WORKSPACE/weights
```

Verify all five weight directories are present:

```bash
ls $WORKSPACE/weights/Llama/Llama-3-8B/
ls $WORKSPACE/weights/opt/opt-6.7b-hf/
ls $WORKSPACE/weights/opt/opt-6.7b-np/
ls $WORKSPACE/weights/opt/opt-30b-hf/
ls $WORKSPACE/weights/opt/opt-30b-np/
```

#### Option B — Download from Hugging Face

> **Disk space**: ~15 GB (LLaMA-3-8B) + 14 GB (OPT-6.7B HF) + 14 GB (OPT-6.7B NP)
> + 60 GB (OPT-30B HF) + 60 GB (OPT-30B NP) ≈ **163 GB total**

```bash
mkdir -p $WORKSPACE/weights/Llama $WORKSPACE/weights/opt
```

**LLaMA-3-8B** (requires HF account + Meta license):

```bash
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('meta-llama/Meta-Llama-3-8B',
                  local_dir='$WORKSPACE/weights/Llama/Llama-3-8B')
"
```

**OPT-6.7B — HF format** (for SGLang / DirectKV / Pie):

```bash
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('facebook/opt-6.7b',
                  local_dir='$WORKSPACE/weights/opt/opt-6.7b-hf')
"
```

**OPT-6.7B — numpy format** (for FlexGen):

```bash
python3 -c "
from flexllmgen.opt_config import download_opt_weights
download_opt_weights('opt-6.7b', '$WORKSPACE/weights/opt/')
"
```

**OPT-30B — HF format** (for DirectKV + Neo OPT-30B panels):

```bash
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('facebook/opt-30b',
                  local_dir='$WORKSPACE/weights/opt/opt-30b-hf')
"
```

**OPT-30B — numpy format** (for FlexGen):

```bash
python3 -c "
from flexllmgen.opt_config import download_opt_weights
download_opt_weights('opt-30b', '$WORKSPACE/weights/opt/')
"
```

> OPT-30B is optional. Pass `--skip-opt30b` to skip Fig 10(c) and the OPT-30B panel of Fig 11.

---

### Step 6 — Correctness tests (~3 min, no server required)

Verifies that the DirectKV CUDA kernel and Pie offload module produce numerically correct outputs.

```bash
bash $WORKSPACE/tests/build_and_test.sh
```

Expected output (14 Python + 12 CUDA tests, all passing):

```
=== DirectKV Correctness Tests ===

[1/2] Python correctness test (test_directkv_correctness.py)...
..............
Ran 14 tests in ~7s
OK

[2/2] CUDA kernel test (test_directkv_cpu_kv.cu)...
SM-Parallel v2 CPU KV — Correctness Tests

── Prefill (all new KV) ──
pf-tiny          O_err=0.00006(OK)  K_err=0.00046(OK)  V_err=0.00043(OK)  → PASS
...
12 / 12 passed

=== All tests PASSED ===
```

`build_and_test.sh` automatically detects the GPU. On PCIe hardware it prints:

```
NOTE: Kernel is functionally correct on this GPU.
      CPU-KV bandwidth is PCIe-limited (~50 GB/s) vs NVLink-C2C (~900 GB/s).
      Correctness tests pass; end-to-end decode latency will differ from paper.
```

---

### Step 7 — Smoke test (~15 min, all four systems)

Verifies that all four servers start, accept requests, and return valid text before the full benchmark.

```bash
bash $WORKSPACE/tests/smoke_tests.sh
```

Optional flags:
- `--skip-neo` — skip Neo (required on x86; aarch64 pacpu `.so` only)
- `--skip-flexgen` — skip FlexGen (if OPT weights not yet available)

Expected final output:

```
  ┌──────────────────────────────┬──────────────┐
  │ System                       │ Status       │
  ├──────────────────────────────┼──────────────┤
  │ DirectKV                     │ ✓ PASS       │
  │ Pie                          │ ✓ PASS       │
  │ Neo                          │ ✓ PASS       │
  │ FlexGen                      │ ✓ PASS       │
  └──────────────────────────────┴──────────────┘
  PASSED: 4 / 4
  ✓  All systems passed. Safe to run the full benchmark.
```

Do not proceed to Step 8 (benchmark) until all expected systems pass.

---

### Step 8 — Run the benchmark

#### Quick mode (~25 min, sanity check)

```bash
bash $WORKSPACE/tests/ae_reviewer.sh --quick
```

#### Full run (~2.5 h, reproduces paper figures)

```bash
bash $WORKSPACE/tests/ae_reviewer.sh
```

Available flags:

| Flag | Effect |
|------|--------|
| `--quick` | Reduced request rates and sequence lengths |
| `--skip-neo` | Skip all Neo sections |
| `--skip-flexgen` | Skip all FlexGen sections |
| `--skip-opt30b` | Skip OPT-30B panels (Figs 10c, 11 OPT-30B) |
| `--fig10-only` | Skip Figure 11 (long-context) |

---

### Step 9 — Inspect results

Results are written to `results/<timestamp>/`:

```
results/2026-05-25_12-00/
  fig10_serving.csv     # TPOT / TTFT vs. request rate (all systems, all models)
  fig11_longctx.csv     # Decode latency + memory saving vs. sequence length
  plots/
    figure10.pdf        # 3-panel Figure 10 (LLaMA-3-8B, OPT-6.7B, OPT-30B)
    figure11.pdf        # 2-panel Figure 11 (latency + memory saving)
  logs/                 # Per-server and per-benchmark logs
```

#### Figure mapping

| Figure panel | CSV `system` label | Key claim |
|---|---|---|
| Fig 10(a) LLaMA-3-8B | `DirectKV`, `Pie`, `Neo` | DirectKV TPOT lowest under high load |
| Fig 10(b) OPT-6.7B | `DirectKV_OPT6B`, `Pie_OPT6B`, `Neo_OPT6B`, `FlexGen` | DirectKV sustains higher request rates |
| Fig 10(c) OPT-30B | `DirectKV_OPT30B`, `FlexGen_OPT30B`, `Neo_OPT30B` | DirectKV scales to 30B without OOM |
| Fig 11(a) latency | `DirectKV`, `Pie`, `DirectKV_OPT6B`, `FlexGen` | DirectKV TPOT grows sub-linearly |
| Fig 11(b) memory | all `DirectKV*` rows | ≥90% GPU memory freed for long contexts |

---

### Troubleshooting

**Neo startup takes ~2 minutes** — this is normal. Neo profiles the CPU kernel on first launch. Wait for `[wait] Neo ready`.

**Stale server from a previous run**

```bash
pkill -9 -f "sglang.launch_server"
pkill -9 -f "swiftllm.server.api_server"
pkill -9 -f "serve_flexgen"
```

**DirectKV CUDA graph capture errors at startup** — run with `--keep-cuda-graph-off` to isolate:

```bash
bash tests/smoke_tests.sh --keep-cuda-graph-off
```

The full benchmark already disables CUDA graphs, so this does not affect AE results.

---


## Repository Structure

```
DirectKV/
  csrc/                              # CUDA kernel headers
    directKV_kernel.cuh              # Main fused attention kernel (SM90a)
    proj_fused_kernel_traits_sm90.h  # CUTLASS MMA/TMA kernel traits
    softmax.h                        # Online softmax (from FlashAttention-3)
    utils.h                          # Shared device utilities

  directkv/                          # Python package — installed via install.sh
    directkv_backend.py              # SGLang AttentionBackend (Python path)
    directkv_smpv2_backend.py        # SM90 warp-group MMA backend
    directkv_pool.py                 # DirectKVTokenToKVPool (CPU-pinned KV pool)
    directkv_request_pool.py         # Per-request contiguous KV buffer
    directkv_startup_hook.py         # Auto-registration hook (loaded via .pth)
    directkv_startup.pth             # Triggers startup hook at Python init
    opt_model.py                     # OPT model registration for SGLang
    sgl_kernel_stub.py               # PyTorch-2.7-compatible sgl_kernel replacement
    kernel/
      __init__.py                    # JIT loader for CUDA extensions
      directkv_extension.cu          # PyBind11 wrapper — DirectKV kernel
      qcentric_extension.cu          # PyBind11 wrapper — Q-centric kernel
      smpv2_extension.cu             # PyBind11 wrapper — SM90 smpv2 kernel

  kernel/                            # SM90 kernel headers (used by JIT compiler)

  tests/
    build_and_test.sh                # Step 6 — kernel correctness tests
    smoke_tests.sh                   # Step 7 — smoke test for all four systems
    ae_reviewer.sh                   # Step 8 — full AE benchmark (~2.5 h)
    test_directkv_correctness.py     # Python correctness test (14 cases)
    test_directkv_cpu_kv.cu          # Standalone CUDA kernel test (12 cases)
    test_pie_offload.py              # Pie offload correctness test

  benchmarks/                        # Benchmark client scripts
  evaluation/                        # Plot-generation scripts

  baseline/
    neo/                             # Neo / SwiftLLM + aarch64 pre-built pacpu .so
    flexgen/                         # FlexGen (serve_flexgen.py + flexllmgen package)
    pie/
      kv_cache_offload.py            # Pie KV-offload module (PieKVPool, SwapEngine)
      README.md                      # Pie design notes and launch flags

  install.sh                         # Step 4 — installation script
  requirements.txt                   # Python dependency list
  README.md                          # This file (includes full AE guide)
  LICENSE
```

---

## Attribution

DirectKV builds on [FlashAttention-3](https://github.com/Dao-AILab/flash-attention) (Shah et al., 2024) and extends it from GPU-resident execution to a heterogeneous CPU–GPU setting on the GH200. FlashAttention-3 assumes the entire KV cache resides in GPU HBM; DirectKV removes that assumption by streaming KV tokens from CPU-pinned memory into the SM90a attention kernel via TMA, without staging through a GPU buffer.

The following components are taken or derived from FlashAttention-3:

- `csrc/softmax.h` and `csrc/utils.h` — taken directly from FlashAttention-3.
- `csrc/proj_fused_kernel_traits_sm90.h` — derived from FlashAttention-3's SM90 kernel traits, extended for fused K/V projection and TMA-based CPU→GPU movement.
- `directkv/kernel/qcentric_extension.cu` — wraps the Q-centric attention kernel from FlashAttention-3's research branch.

The DirectKV fused kernel (`csrc/directKV_kernel.cuh`) is original work.

## DirectKV radix prefix reuse

The initial serving configuration targets unquantized OPT-6.7B in BF16 on
GH200 with SGLang **0.4.9.post6**. Use the `directkv` backend, page size 1,
single-device execution, and the eager scheduler. Set the token and running
request caps explicitly. Chunked prefill is supported. Radix reuse with
`directkv-smpv2`, CUDA graphs, overlap scheduling, mixed chunks, hierarchical
cache, speculative decoding, LoRA, and distributed execution is rejected.
The older backend paths remain available with `--disable-radix-cache`.

```bash
export CUTLASS_INCLUDE_DIR=/path/to/cutlass-3.9.2/include
bash install.sh
python -m sglang.launch_server --model-path facebook/opt-6.7b \
  --attention-backend directkv --dtype bfloat16 --page-size 1 \
  --disable-cuda-graph --disable-overlap-schedule \
  --max-running-requests 4 --max-total-tokens 768 \
  --context-length 640 --chunked-prefill-size 256
```

Adding `--disable-radix-cache` to this command uses the same eager DirectKV
attention path with cross-request reuse disabled. SGLang still keeps a
request's completed prefill chunks available for the next chunk.

### Ownership and publication

In SGLang 0.4.9.post6, `Req.init_next_round_input` matches the radix tree and
leaves at least the last prompt token for the logits forward pass.
`PrefillAdder` locks the selected node and `ScheduleBatch.prepare_for_extend`
places its slots into `ReqToTokenPool`, followed by slots allocated for the
uncached suffix. The model receives only that suffix with its original
positions. DirectKV reads this final mapping and gathers missing prefix KV
into a contiguous pinned execution row for each layer. The retained CPU
token pool is indexed directly by SGLang's allocator slots.

OPT projects Q, K and V after applying absolute position embeddings. The
eager backend copies the projected K and V, including projection biases,
into the row and exports those same values to the new token slots. For
aligned tiles it runs DirectKV's CUDA attention on preprojected row KV. It
uses exact-length SDPA for unaligned prefixes or extensions. Aligned decode
uses a padded query tile with causal masking. Blocking transfers and
stream completion keep the host row valid while attention reads it.

The non-overlapped scheduler advertises the new slots through
`cache_unfinished_req` or `cache_finished_req` after the forward pass has
completed all layers. Radix locks, splitting, duplicate-slot
canonicalization, and eviction use SGLang's original implementation. DirectKV
reloads the mapped prefix if canonicalization changes the slots underlying an
active row.

An execution row is leased to a particular allocation of a request-pool
index. A request's stable SGLang identity can outlive that lease, as happens
between chunks or after retraction. Temporary absence from a forward batch
keeps the lease. Completion, in-flight abort cleanup, and retraction release
it through SGLang's request-pool `free`. Resumption hydrates a new lease from
the scheduler's slot mapping. Queued cancellation has no execution lease.
Cache flush clears leases and allocator references once the scheduler is
idle, including between-chunk work in the idle check.

### CPU KV budget and metrics

`DIRECTKV_CPU_KV_MAX_BYTES` defaults to 8 GiB for the eager OPT backend. The
installer selects this pool before SGLang allocates a GPU KV slab. The worker
checks the combined budget before allocating pinned KV:

- Retained KV includes the slot-zero sentinel and all layers at the effective
  `--max-total-tokens` cap. SGLang shares this capacity between active and
  radix-owned token slots and evicts eligible prefixes as it needs capacity.
- Execution KV includes K and V for every layer and admitted request, each
  row sized to the configured context rounded up to 64.
- Copy workspace includes a conservative allowance for one layer component
  transfer and batched plus saved CPU slot mappings. Prefix copies gather
  directly into the execution rows.

Eviction and reset release logical slots for reuse within the fixed slabs.
The budget bounds KV tensor payloads and their copy workspace. Worker RSS
also includes the model loader, runtime, and allocator overhead.

`/get_server_info` exposes `internal_states[0].directkv` with prefill work,
prefix-copy bytes and seconds, CUDA/SDPA counts, row use, radix occupancy,
allocator free slots, the CPU KV budget, worker RSS, and GPU memory. The
prefill prefix counter includes earlier chunks of the same request. Use
`meta_info.cached_tokens` for per-request reuse and
`prefill_computed_tokens` deltas for actual model prefill work. GPU device
usage includes other processes on the device, while the PyTorch counters
cover allocations tracked by PyTorch.

### Verification and benchmark commands

In an environment with CPU PyTorch installed:

```bash
pip install --no-deps sglang==0.4.9.post6
pip install pytest numpy triton msgspec pyzmq pydantic
python tests/run_cpu_correctness.py -q
```

The CPU runner loads the pinned SGLang request pool, token allocator and
radix implementation with CPU tensors. The standalone CUDA regression can
be compiled and run with:

```bash
nvcc -std=c++17 --expt-relaxed-constexpr -arch=sm_90a \
  -I csrc -I "$CUTLASS_INCLUDE_DIR" tests/test_directkv_cpu_kv.cu \
  -o /tmp/directkv-kernel-correctness -lcuda
/tmp/directkv-kernel-correctness
```

On GH200, with the GPU dependencies installed and `install.sh` applied:

```bash
export DIRECTKV_RUN_GH200_TESTS=1
export DIRECTKV_OPT_MODEL=/path/to/opt-6.7b-hf
python -m pytest -q tests/test_directkv_prefix_gpu.py -k 'not benchmark'
DIRECTKV_BENCHMARK_JSON=/tmp/directkv-prefix-benchmark.json \
  python -m pytest -qs tests/test_directkv_prefix_gpu.py -k benchmark
```

The serving suite compares normalized logits on fixed vocabulary probes
against the cache-disabled run and checks both reuse and newly computed
tokens. The standalone CUDA suite compares raw attention outputs against a
CPU reference. The benchmark records five cold/warm pairs with the same
server, prompt, and output length. Timing measurements are informational.

## Adaptive Triton and DirectKV

With the pinned installation, select `--attention-backend triton`,
`--attention-backend directkv`, or `--attention-backend adaptive`.
The adaptive path targets the same single-device, eager OPT BF16 setup
as prefix-enabled DirectKV. It requires radix caching enabled, CUDA graphs
and overlap scheduling disabled, and explicit logical and GPU slot limits.

```bash
export CUTLASS_INCLUDE_DIR=/path/to/cutlass-3.9.2/include
bash install.sh
python -m sglang.launch_server --model-path /path/to/opt-6.7b-hf \
  --attention-backend adaptive --dtype bfloat16 --page-size 1 \
  --disable-cuda-graph --disable-overlap-schedule \
  --max-running-requests 4 --max-total-tokens 768 \
  --adaptive-gpu-kv-tokens 256 --context-length 640 --chunked-prefill-size 256
```

`--max-total-tokens` caps logical slots backed by the CPU slab.
`--adaptive-gpu-kv-tokens` caps physical Triton slots and must fit within the
worker's startup HBM profile. To test either path, pass
`--adaptive-force triton` or `--adaptive-force directkv`. For a request-local
override on a native `/generate` request, set
`sampling_params.custom_params.directkv_backend` to `triton` or `directkv`.
The request-local setting takes precedence over the server default and both
use the same capacity checks. The selected backend stays with the request
through decode, chunk continuations, and retraction.

The scheduler attempts one homogeneous cohort per forward and alternates
between Triton and DirectKV when both have work. It matches the existing
SGLang radix tree before admission. A Triton request consumes its missing
GPU prefix slots, uncached prompt slots, and a reservation for its maximum
remaining decode growth. The scheduler subtracts existing growth
reservations from free plus reclaimable GPU slots. An existing GPU copy of
a matched token counts toward the request's reservation. When Triton
cannot fit, DirectKV is eligible if the logical KV and row budgets fit and
there is enough HBM for a conservative SDPA workspace estimate. Otherwise
the request stays queued. A request whose forced path never fits will remain
queued until it is cancelled or capacity is available.

`--adaptive-sdpa-max-bytes` defaults to 2 GiB.
`--adaptive-hbm-headroom-bytes` defaults to 256 MiB and is subtracted from
currently free HBM before checking workspace. The estimate covers staged KV,
a causal mask and BF16/FP32 attention temporaries. It does not reserve HBM
against allocations by other processes. DirectKV uses exact-length SDPA on
unaligned tiles and reports the bytes staged there separately from tier
migration. Admission conservatively charges the fallback workspace even
when some steps are aligned.

Radix entries keep their logical slots when GPU residency changes. Triton
reads a separate physical mapping, and an idle GPU slot is released only
after all layers have valid CPU KV. A GPU reader pins its current mappings
through its reservation. Cross-tier restores publish after completed copies,
and the logical allocator drops both residency records on eviction or
reset. `internal_states[0].directkv` in `/get_server_info` reports selections,
growth pressure through slot counts and admission logs, prefill work per
backend, Triton/DirectKV/SDPA calls, cross-tier copies, and SDPA staging bytes.

On GH200 after installation, run the adaptive and fixed-prefix checks with:

```bash
export DIRECTKV_RUN_GH200_TESTS=1
export DIRECTKV_OPT_MODEL=/path/to/opt-6.7b-hf
python -m pytest -q tests/test_directkv_adaptive_gpu.py
python -m pytest -q tests/test_directkv_prefix_gpu.py -k 'not benchmark'
```

The companion `LLM_Memory_Management` checkout contains the three-mode
agent sweep on branch `feature/adaptive-kv-benchmark`. From that checkout:

```bash
MODEL_PATH=/path/to/opt-6.7b-hf BACKENDS='triton directkv adaptive' \
  OUTDIR="$PWD/results/adaptive-comparison" GPU_KV_TOKENS=4096 \
  MAX_TOTAL_TOKENS=8192 CONTEXT_LENGTH=1536 MEM_FRACTION_STATIC=0.70 \
  bash sweep_both.sh 2 4 8 16 32
```

The sweep runs the servers in isolation from each other, keeps radix
enabled, flushes between pressure levels, and replays identical prompts
and output token counts. Fixed Triton and adaptive use the same GPU KV
slot cap. Fixed DirectKV and adaptive use the same CPU token cap. All
three use the same HBM profiling fraction. The request CSV records agent
completion time, TTFT, time per output token, and reused prefix tokens.
The per-level `backend_stats_*.json` records backend selections, kernel
calls, KV copy bytes, and SDPA staging bytes.

## Open-SWE prefix-cache benchmark on GH200

Run these commands from this checkout in a host terminal on `hopper1`.
The server launcher uses the existing ARM64 DirectKV Singularity image
and local OPT-6.7B weights. It patches a writable copy of SGLang inside
the container. The benchmark runner starts and stops each server itself.
Stop any server already on port `30080` or choose another port.

If you haven't downloaded the Open-SWE sample, run
`bash ./setup_open_swe_dataset.sh` once. It pins the dataset revision and
downloads one Parquet shard from the `v2.0` `claudecode` split.

```bash
source "${SMOKE_DIR:-$HOME/directkv-open-swe-smoke}/venv/bin/activate"
python -m pip install 'transformers==4.54.0' matplotlib
bash ./benchmark_open_swe.sh
```

For a quick pass on a different port:

```bash
SMOKE_PORT=30081 SMOKE_TRIALS=2 SMOKE_WARMUPS=1 bash ./benchmark_open_swe.sh
```

The runner prepares `open_swe_smoke.jsonl` if needed and uses the same
saved request pair for all configurations. A1 contains the recorded
system and user history. A2 appends the recorded assistant tool call
and result as prompt text. Each trial adds a shared leading token to
isolate the pair from earlier trials. The runner defaults to two warmup
trials and ten measured trials per configuration.

The runner benchmarks fixed DirectKV with caching off and on first,
then fixed Triton and adaptive with caching on. Set
`ADAPTIVE_GPU_KV_TOKENS` to override the adaptive GPU slot cap of 1024.
The results directory printed at startup contains per-run server logs
and CSVs, plus two plots of A2 end-to-end latency and cached prompt tokens:

- `open_swe_prefix_cache.png` compares DirectKV cache off and on.
- `open_swe_backends.png` compares fixed Triton, fixed DirectKV, and
  adaptive with caching enabled.

## AgOS oracle tool-aware KV policy

Select `--attention-backend adaptive` and one of `--agos-policy capacity`
(default), `tool_offload`, or `tool_aware`. All three run the same radix-enabled
runtime. Capacity mode acknowledges tool events for workload comparability
and leaves the existing admission decision intact. Tool-offload mode adds
proactive migration. Tool-aware mode also adds a DirectKV preference when
both backends fit, the request is returning from a known tool call, the
matched prefix is nonempty and sufficiently CPU-valid, the output estimate
is short, and HBM KV-slot pressure is high. Forced and already assigned
backends retain their existing precedence and feasibility checks.

| Option | Default |
| --- | ---: |
| `--agos-hbm-pressure` | 0.80 |
| `--agos-min-idle-s` | 2.0 |
| `--agos-cpu-fraction` | 0.80 |
| `--agos-short-output-tokens` | 32 |
| `--agos-session-ttl-s` | 600 |

Pressure is the fraction of the configured physical KV slots occupied or
reserved for Triton growth, capped at one. Already mapped slots count once.
It does not measure total HBM use. The scheduler checks waiting candidates at
tool start or publication and polls remaining candidates at most every 100 ms.
It tries the longest remaining waits first and reclaims just enough slots to
drop below the pressure threshold when possible. Migration uses the existing
synchronous copy path. The control endpoint acknowledges enqueueing before
migration, so the simulated tool can run concurrently with the scheduler.
Transfers may still delay the scheduler's other work.

### Event protocol

Send inference to native `POST /generate` with a unique `rid` and
`sampling_params.custom_params.agos` containing `agent_id` and a zero-based
`round`. Optionally include `expected_output_tokens` or
`use_generation_upper_bound: true`. The upper bound uses the request's
generation allowance. The synthetic driver uses that bound unless an explicit
workload estimate is supplied.

Send `POST /agos/tool_event` with a body such as:

```json
{
  "event": "tool_start",
  "agent_id": "run-a-agent-0",
  "round": 0,
  "completed_request_id": "run-a-agent-0-round-0",
  "tool_call_id": "run-a-agent-0-round-0-tool",
  "tool_type": "simulated_wait",
  "expected_tool_duration_s": 9.0,
  "expected_next_output_tokens": 20
}
```

`tool_end` uses the same identity fields; `session_end` requires `agent_id`
and `round` only. A newer inference round implicitly ends the preceding tool.
Use unique agent IDs per run and one outstanding tool per agent. A second
tool ID for the same round is ignored. Duplicate starts do not extend the
deadline. An early start waits for completed radix publication. A rematch
of the committed token key resolves current slots at migration time without
retaining an eviction lock or stale physical indices. Old rounds are ignored
and session records expire. An idle cache flush clears policy state and policy
counters; use fresh servers to reset all native counters and compare modes.

### Reproduce the three modes on GH200

From this checkout in the prepared SGLang environment, install the branch:

```bash
CUTLASS_INCLUDE_DIR=/path/to/cutlass/include bash install.sh
export DIRECTKV_OPT_MODEL=/path/to/opt-6.7b-hf
```

Start one server at a time. Repeat with `MODE=tool_offload` and
`MODE=tool_aware`. Use the same settings in all three runs.

```bash
MODE=capacity
GPU_KV_TOKENS=1024
python -m sglang.launch_server   --model-path "$DIRECTKV_OPT_MODEL" --host 127.0.0.1 --port 30001   --attention-backend adaptive --agos-policy "$MODE" --dtype bfloat16   --page-size 1 --disable-cuda-graph --disable-overlap-schedule   --max-total-tokens 6144 --max-running-requests 8   --adaptive-gpu-kv-tokens "$GPU_KV_TOKENS"   --context-length 1024 --chunked-prefill-size 256 --enable-metrics   2>&1 | tee "agos-${MODE}-${GPU_KV_TOKENS}.log"
```

From a second terminal in the same checkout, create the plans once, then
replay each against each mode. Copy the policy mode used by the server into
the client-side `MODE` below. Restart the server between plans for cold caches
and independent counters.

```bash
DRIVER=../LLM_Memory_Management/opt_agent_bench_v2.py
python "$DRIVER" --make-plan --plan /tmp/agos-pressure.csv --agents 8   --tool-steps 3 --durations 1 9 28 --seed 42
python "$DRIVER" --make-plan --plan /tmp/agos-low.csv --agents 1   --tool-steps 3 --durations 1 9 28 --seed 42

MODE=capacity
PLAN=pressure
python "$DRIVER" --plan "/tmp/agos-${PLAN}.csv" --tool-events   --url http://127.0.0.1:30001 --label "$MODE" --out "agos-${MODE}-${PLAN}.csv"   --prefix-repeats 15 --max-new-tokens 20
curl -fsS http://127.0.0.1:30001/get_server_info > "agos-${MODE}-${PLAN}.json"
```

Use `PLAN=low` and a larger physical slot budget, for example
`GPU_KV_TOKENS=2048`, for the low-pressure comparison. Repeat the full matrix
with `--max-new-tokens 48` or a fixed-duration plan for sensitivity. Verify
actual pressure and admissions from logs rather than assuming the launch
parameters produce the intended pressure. Compare client completion time,
TTFT, latency, throughput and cached tokens with `selected_*`,
`agos_reclaimed_slots`, tier-copy bytes, row-copy time/bytes and SDPA staging
from the server. Structured `AgOS` log entries distinguish selection from
admission and demotion decisions from completed copies. Tiered
`--adaptive-force triton` permits CPU-backed KV and is not a GPU-only baseline.

### Checks

```bash
python tests/test_directkv_tool_policy.py -v
python tests/run_cpu_correctness.py -q
DIRECTKV_RUN_GH200_TESTS=1 python -m pytest -q   tests/test_directkv_adaptive_gpu.py tests/test_directkv_prefix_gpu.py -k 'not benchmark'
```

The dependency-free tests mock tensor transfers and CUDA memory queries.
The GH200 test exercises the HTTP event, proactive tier migration, a mixed
prefix returning on DirectKV, and comparison with cold Triton logits.
