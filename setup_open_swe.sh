#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(git rev-parse --show-toplevel)"
branch="$(git -C "$repo_dir" branch --show-current)"
smoke_dir="${SMOKE_DIR:-$HOME/directkv-open-swe-smoke}"
model_path="${MODEL_PATH:-$HOME/llm_project/LLM_Memory_Management/DirectKV/weights/opt/opt-6.7b-hf}"

case "$branch" in
  feature/directkv-radix-prefix) ;;
  *)
    # Also accept a checkout containing the adaptive commit.
    if ! git -C "$repo_dir" merge-base --is-ancestor cede3f0 HEAD 2>/dev/null; then
      echo "Current branch: ${branch:-detached HEAD}. Switch to feature/directkv-radix-prefix and retry." >&2
      exit 1
    fi
    ;;
esac

if [[ -z "${CUDA_HOME:-}" ]]; then
  cuda_root="$HOME/.local-hopper1"
  if [[ ! -d "$cuda_root" ]]; then
    echo "Missing $cuda_root. Set CUDA_HOME to the toolkit directory containing bin/nvcc." >&2
    exit 1
  fi
  mapfile -t toolkits < <(
    find -L "$cuda_root" -maxdepth 9 -path '*/bin/nvcc' -executable -print |
      while IFS= read -r nvcc; do
        toolkit="$(dirname "$(dirname "$nvcc")")"
        if [[ -f "$toolkit/include/cuda.h" ]]; then
          realpath "$toolkit"
        fi
      done | sort -u
  )
  if (( ${#toolkits[@]} != 1 )); then
    printf 'Expected one CUDA toolkit under %s. Candidates:\n' "$cuda_root" >&2
    printf '  %s\n' "${toolkits[@]}" >&2
    echo "Set CUDA_HOME to the desired toolkit directory and retry." >&2
    exit 1
  fi
  CUDA_HOME="${toolkits[0]}"
fi

export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
"$CUDA_HOME/bin/nvcc" --version

mkdir -p "$smoke_dir"
smoke_dir="$(cd "$smoke_dir" && pwd -P)"
if [[ ! -x "$smoke_dir/venv/bin/python" ]]; then
  python3 -m venv "$smoke_dir/venv"
fi
source "$smoke_dir/venv/bin/activate"

printf 'Installing SGLang and smoke-test dependencies into %s\n' "$VIRTUAL_ENV"
# Use the serving runtime. The all extra also pulls in the decord video reader.
python -m pip install 'sglang[srt]==0.4.9.post6' pybind11 numpy ninja
python -m pip install pyarrow huggingface_hub requests

cutlass_dir="$smoke_dir/cutlass"
if [[ ! -d "$cutlass_dir/.git" ]]; then
  git clone --depth 1 --branch v3.9.2 https://github.com/NVIDIA/cutlass.git "$cutlass_dir"
fi
if [[ "$(git -C "$cutlass_dir" rev-parse HEAD)" != \
      "$(git -C "$cutlass_dir" rev-parse 'v3.9.2^{commit}')" ]]; then
  echo "Expected CUTLASS v3.9.2 in $cutlass_dir." >&2
  exit 1
fi
export CUTLASS_INCLUDE_DIR="$cutlass_dir/include"

bash "$repo_dir/install.sh"
git -C "$repo_dir" rev-parse HEAD > "$smoke_dir/directkv-commit.txt"
{
  printf 'export SMOKE_DIR=%q\n' "$smoke_dir"
  printf 'export CUDA_HOME=%q\n' "$CUDA_HOME"
  printf 'export CUTLASS_INCLUDE_DIR=%q\n' "$CUTLASS_INCLUDE_DIR"
  printf 'if [[ -z "${MODEL_PATH:-}" ]]; then MODEL_PATH=%q; fi\n' "$model_path"
  printf '%s\n' 'export MODEL_PATH' 'export PATH="$CUDA_HOME/bin:$PATH"'
  printf '%s\n' 'source "$SMOKE_DIR/venv/bin/activate"'
} > "$smoke_dir/env.sh"
printf 'Environment saved to %s/env.sh\n' "$smoke_dir"
