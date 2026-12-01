#!/usr/bin/env bash
set -euo pipefail

smoke_dir="${SMOKE_DIR:-$HOME/directkv-open-swe-smoke}"
mkdir -p "$smoke_dir"
cd "$smoke_dir"

if [[ ! -x venv/bin/python ]]; then
  python3 -m venv venv
fi
venv/bin/python -m pip install huggingface_hub pyarrow

venv/bin/python - "${1:-}" <<'PY'
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

repo = "nvidia/Open-SWE-Traces"
prefix = "data/claudecode/qwen38_flash_next/"
api = HfApi()
pin = Path("dataset-revision.txt")
revision = pin.read_text().strip() if pin.exists() else api.dataset_info(repo).sha
shards = sorted(
    path for path in api.list_repo_files(repo, repo_type="dataset", revision=revision)
    if path.startswith(prefix) and path.endswith(".parquet")
)
if not shards:
    raise SystemExit(f"No v2.0 claudecode Parquet shards at {revision}.")

pin.write_text(revision + "\n")
Path("claudecode-shards.txt").write_text("\n".join(shards) + "\n")
shard = sys.argv[1] or shards[0]
if shard not in shards:
    raise SystemExit("Choose a full repository-relative path from claudecode-shards.txt.")

print(f"Downloading {shard} at {revision}", flush=True)
local = Path(hf_hub_download(
    repo, shard, repo_type="dataset", revision=revision, local_dir="sample"
)).resolve()
Path("parquet-path.txt").write_text(str(local) + "\n")
print(f"Local Parquet: {local}")
PY
