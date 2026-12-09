#!/usr/bin/env bash
# One-command AgOS policy experiment on this GH200 node.
#
#   bash run_agos_experiment.sh                  # all three modes
#   bash run_agos_experiment.sh tool_aware       # selected modes only
#
# Runs benchmark_agos.sh inside the prepared SGLang 0.4.9.post6 Singularity
# image. The image is read-only and fakeroot is unavailable, so the first run
# copies its Python environment (~9 GB) to AGOS_ENV_DIR and binds that copy
# over /opt/ae_python; install.sh then patches the copy, never the image.
# Every run reinstalls the branch so edits under directkv/ take effect.
# Any AGOS_*, EXP_*, TRACE_* or AGENTIC_* setting is passed through. AGOS_SCRIPT picks the
# inner script (default benchmark_agos.sh; see run_experiments.sh).
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
parent="$(dirname "$repo")"
legacy=/storage/users/poornag/llm_project/LLM_Memory_Management/DirectKV

image="${DIRECTKV_SIF:-$legacy/container/directkv-arm.sif}"
model="${DIRECTKV_OPT_MODEL:-$legacy/weights/opt/opt-6.7b-hf}"
bench_root="${AGOS_BENCH_ROOT:-$parent/LLM_Memory_Management}"
env_dir="${AGOS_ENV_DIR:-$parent/agos_runtime/ae_python}"
runtime="${AGOS_RUNTIME_DIR:-$parent/agos_runtime}"
results="${AGOS_RESULTS_DIR:-$parent/agos_results}"
singularity="${SINGULARITY:-$(command -v singularity || echo /usr/local/bin/singularity)}"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  cat <<USAGE

Paths (override with the variable shown):
  DIRECTKV_SIF        $image
  DIRECTKV_OPT_MODEL  $model
  AGOS_BENCH_ROOT     $bench_root   (holds opt_agent_bench_v2.py)
  AGOS_ENV_DIR        $env_dir
  AGOS_RUNTIME_DIR    $runtime   (caches, tmp)
  AGOS_RESULTS_DIR    $results
  AGOS_SKIP_INSTALL=1 skips reinstalling the branch into the environment copy.
USAGE
  exit 0
fi

if [[ -n ${AGOS_REPEAT:-} && -z ${AGOS_REPEATS:-} ]]; then
  echo "AGOS_REPEAT is not a setting; did you mean AGOS_REPEATS?" >&2; exit 2
fi
[[ -x "$singularity" ]] || { echo "singularity not found" >&2; exit 1; }
[[ -r "$image" ]] || { echo "Missing container image: $image" >&2; exit 1; }
[[ -r "$model/config.json" ]] || { echo "Missing OPT-6.7B model in $model" >&2; exit 1; }
[[ -r "$bench_root/opt_agent_bench_v2.py" ]] ||
  { echo "Missing $bench_root/opt_agent_bench_v2.py" >&2; exit 1; }

mkdir -p "$runtime"/{cache,tmp} "$results"

# One-time copy of the image's Python environment into writable storage.
if [[ ! -f "$env_dir/.agos_copy_complete" ]]; then
  echo "First run: copying the container Python environment to $env_dir (~9 GB)..."
  rm -rf "$env_dir.partial"
  mkdir -p "$env_dir.partial"
  "$singularity" exec --cleanenv --bind "$env_dir.partial:/copy_target" "$image" \
    cp -a /opt/ae_python/. /copy_target/
  touch "$env_dir.partial/.agos_copy_complete"
  rm -rf "$env_dir"
  mv "$env_dir.partial" "$env_dir"
fi

# The activation smoke (AGOS_ACTIVATION=only|before) needs pytest, which the
# image does not ship. Install it into the environment copy once.
if [[ ! -d "$env_dir/lib/python3.10/site-packages/pytest" ]]; then
  echo "Installing pytest into the environment copy..."
  "$singularity" exec --cleanenv --bind "$env_dir:/opt/ae_python" \
    --bind "$runtime:/workspace/runtime" --env TMPDIR=/workspace/runtime/tmp \
    --env PYTHONNOUSERSITE=1 "$image" /opt/ae_python/bin/python3 -m pip install -q \
    --disable-pip-version-check --cache-dir /workspace/runtime/cache/pip pytest
fi

inner='set -euo pipefail
cd /workspace/DirectKV
if [[ ${AGOS_SKIP_INSTALL:-0} != 1 ]]; then
  echo "Installing the branch into the environment copy..."
  bash install.sh >/workspace/runtime/install.log 2>&1 ||
    { tail -n 40 /workspace/runtime/install.log >&2; exit 1; }
  echo "Install OK (log: $AGOS_HOST_RUNTIME/install.log)"
fi
# install.sh recopies the kernel source, which invalidates the JIT build cache.
# Build it here so no timed replay pays the ~90 s compile in its first DirectKV step.
echo "Building the DirectKV CUDA extension (about 90 s when the source changed)..."
python3 -c "import torch.utils.cpp_extension; from sglang.srt.utils import set_cuda_arch; set_cuda_arch(); from sglang.srt.layers.attention.directkv_kernel import _load_extension; _load_extension()" \
  >/workspace/runtime/extension_build.log 2>&1 ||
  { tail -n 40 /workspace/runtime/extension_build.log >&2; exit 1; }
echo "Extension ready"
exec bash "${AGOS_SCRIPT:-benchmark_agos.sh}" "$@"'

# Forward the benchmark settings that were set on the host: every AGOS_*,
# EXP_*, TRACE_*, AGENTIC_* and DIRECTKV_BATCHED variable, except wrapper-owned paths.
passthrough=()
while IFS= read -r name; do
  case "$name" in AGOS_ENV_DIR|AGOS_RUNTIME_DIR|AGOS_RESULTS_DIR|AGOS_BENCH_ROOT|AGOS_DRIVER|\
    AGOS_OUTPUT_ROOT|AGOS_HOST_RUNTIME|AGOS_DIRECTKV_REV|AGOS_DRIVER_REV|AGOS_IMAGE_PATH) continue ;; esac
  passthrough+=(--env "$name=${!name}")
done < <(compgen -e | grep -E '^((AGOS|EXP|TRACE|AGENTIC)_|DIRECTKV_BATCHED$)' || true)

echo "Results will be written under $results"
"$singularity" exec --cleanenv --nv --pid --ipc \
  --bind "$repo:/workspace/DirectKV" \
  --bind "$bench_root:/workspace/LLM_Memory_Management" \
  --bind "$model:/workspace/model:ro" \
  --bind "$env_dir:/opt/ae_python" \
  --bind "$runtime:/workspace/runtime" \
  --bind "$results:/workspace/results" \
  --pwd /workspace/DirectKV \
  --env PATH=/opt/ae_python/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin \
  --env VIRTUAL_ENV=/opt/ae_python \
  --env PYTHONNOUSERSITE=1 \
  --env CUTLASS_INCLUDE_DIR=/opt/cutlass/include \
  --env DIRECTKV_KERNEL_SRC=/workspace/DirectKV/csrc \
  --env DIRECTKV_SMPV2_KERNEL_SRC=/workspace/DirectKV/kernel \
  --env DIRECTKV_OPT_MODEL=/workspace/model \
  --env AGOS_OUTPUT_ROOT=/workspace/results \
  --env AGOS_HOST_RUNTIME="$runtime" \
  --env AGOS_DIRECTKV_REV="$(git -C "$repo" rev-parse HEAD 2>/dev/null || echo unavailable)" \
  --env AGOS_DRIVER_REV="$(git -C "$bench_root" rev-parse HEAD 2>/dev/null || echo unavailable)" \
  --env AGOS_IMAGE_PATH="$image" \
  --env HF_HOME=/workspace/runtime/cache/huggingface \
  --env XDG_CACHE_HOME=/workspace/runtime/cache \
  --env TORCH_EXTENSIONS_DIR=/workspace/runtime/cache/torch_extensions \
  --env TRITON_CACHE_DIR=/workspace/runtime/cache/triton \
  --env TMPDIR=/workspace/runtime/tmp \
  --env NO_PROXY=localhost,127.0.0.1 --env no_proxy=localhost,127.0.0.1 \
  "${passthrough[@]}" \
  "$image" bash -c "$inner" agos "$@" 2>&1 |
  sed -u "s|/workspace/results|$results|g"
