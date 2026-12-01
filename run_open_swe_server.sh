#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
base="${DIRECTKV_BASE:-$HOME/llm_project/LLM_Memory_Management/DirectKV}"
smoke_dir="${SMOKE_DIR:-$HOME/directkv-open-swe-smoke}"
image="${DIRECTKV_SIF:-$base/container/directkv-arm.sif}"
model_dir="${MODEL_PATH:-$base/weights/opt/opt-6.7b-hf}"
port="${SMOKE_PORT:-30080}"
backend="${SMOKE_BACKEND:-directkv}"
cache="${SMOKE_CACHE:-on}"
gpu_kv_tokens="${ADAPTIVE_GPU_KV_TOKENS:-1024}"

case "$backend:$cache" in
  triton:on|triton:off|directkv:on|directkv:off|adaptive:on) ;;
  *) echo "Use triton or directkv with cache on/off, or adaptive with cache on." >&2; exit 2 ;;
esac

test -r "$image" || { echo "Missing container image: $image" >&2; exit 1; }
test -r "$model_dir/config.json" || { echo "Missing model config: $model_dir/config.json" >&2; exit 1; }
mkdir -p "$smoke_dir"

exec /usr/local/bin/singularity exec --cleanenv --nv --writable-tmpfs \
  --bind "$repo_dir:/smoke-repo" \
  --bind "$model_dir:/opt-model:ro" \
  --bind "$smoke_dir:/open-swe" \
  --pwd /smoke-repo \
  --env PATH=/opt/ae_python/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin \
  --env CUDA_HOME=/usr/local/cuda \
  --env CUTLASS_INCLUDE_DIR=/opt/cutlass/include \
  --env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  "$image" bash -s -- "$port" "$backend" "$cache" "$gpu_kv_tokens" <<'CONTAINER'
set -euo pipefail

image_site=/opt/ae_python/lib/python3.10/site-packages
patch_site="$(mktemp -d /open-swe/directkv-server-site.XXXXXX)"
trap 'rm -rf -- "$patch_site"' EXIT
cp -RL "$image_site/sglang" \
  "$image_site/sglang-0.4.9.post6.dist-info" \
  "$image_site/sgl_kernel" "$patch_site/"
chmod -R u+rwX "$patch_site"
export PYTHONPATH="$patch_site${PYTHONPATH:+:$PYTHONPATH}"
export DIRECTKV_KERNEL_SRC=/smoke-repo/csrc
export DIRECTKV_SMPV2_KERNEL_SRC=/smoke-repo/kernel
export DIRECTKV_CPU_KV_MAX_BYTES=8589934592
export SGLANG_ENABLE_COLOCATED_BATCH_GEN=1
export TORCH_EXTENSIONS_DIR=/open-swe/torch_extensions
mkdir -p "$TORCH_EXTENSIONS_DIR"

python - "$patch_site" <<'PY'
from importlib.metadata import distribution
from pathlib import Path
import sys

location = Path(distribution("sglang").locate_file("")).resolve()
if location != Path(sys.argv[1]).resolve():
    raise SystemExit(f"Expected the writable SGLang copy, found {location}")
PY
bash /smoke-repo/install.sh

backend_args=(--attention-backend "$2")
if [[ "$3" == off ]]; then
  backend_args+=(--disable-radix-cache)
fi
if [[ "$2" == adaptive ]]; then
  backend_args+=(--adaptive-gpu-kv-tokens "$4")
fi

python -m sglang.launch_server \
  --model-path /opt-model \
  --host 127.0.0.1 --port "$1" \
  "${backend_args[@]}" --dtype bfloat16 \
  --tp-size 1 --pp-size 1 --dp-size 1 --page-size 1 \
  --context-length 2048 --max-total-tokens 3072 --max-running-requests 1 \
  --chunked-prefill-size -1 --max-prefill-tokens 2048 \
  --mem-fraction-static 0.50 --schedule-policy fcfs \
  --disable-cuda-graph --disable-overlap-schedule --skip-server-warmup
CONTAINER
