import argparse
import gzip
import json
import sys
from itertools import islice
from urllib.request import urlopen

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from pyarrow.parquet import ParquetFile

SHAREGPT = "anon8231489123/ShareGPT_Vicuna_unfiltered"
SWEC = "SALT-NLP/SWE-chat"
OPEN_SWE = "nvidia/Open-SWE-Traces"
TRACE_URL = (
    "https://github.com/uw-syfi/TraceLab/releases/download/"
    "v2026-06-08-syfi-trace/syfi_coding_trace.jsonl.gz"
)
ALPACA_URL = (
    "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/"
    "main/alpaca_data.json"
)


def preview(value, depth=0):
    """Keep long transcripts and nested fields readable."""
    if isinstance(value, str):
        # Some Parquet fields store messages as JSON strings.
        if depth < 3 and value.startswith(("[", "{")):
            try:
                parsed = json.loads(value)
            except ValueError:
                pass
            else:
                return preview(parsed, depth + 1)
        return value if len(value) <= 240 else value[:240] + "…"
    if depth >= 4 and isinstance(value, (dict, list)):
        return f"<{type(value).__name__}: {len(value)} entries>"
    if isinstance(value, dict):
        return {k: preview(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        items = [preview(v, depth + 1) for v in value[:8]]
        if len(value) > 8:
            items.append(f"<{len(value) - 8} more entries>")
        return items
    return value


def records(name, count, open_swe_version, open_swe_split):
    if name == "sharegpt":
        path = hf_hub_download(
            repo_id=SHAREGPT,
            repo_type="dataset",
            filename="ShareGPT_V3_unfiltered_cleaned_split.json",
        )
        with open(path, encoding="utf-8") as f:
            yield from islice(json.load(f), count)
    elif name == "alpaca":
        with urlopen(ALPACA_URL, timeout=60) as f:
            yield from islice(json.load(f), count)
    elif name == "tracelab":
        with urlopen(TRACE_URL, timeout=60) as f:
            with gzip.GzipFile(fileobj=f) as stream:
                for line in islice((line for line in stream if line.strip()), count):
                    yield json.loads(line)
    elif name == "swe-chat":
        path = hf_hub_download(
            repo_id=SWEC,
            repo_type="dataset",
            filename="conversations.parquet",
        )
        batches = ParquetFile(path).iter_batches(batch_size=min(count, 64))
        yield from islice(
            (row for batch in batches for row in batch.to_pylist()), count
        )
    else:
        dataset = load_dataset(
            OPEN_SWE, open_swe_version, split=open_swe_split, streaming=True
        )
        yield from islice(dataset, count)


def main():
    names = ("sharegpt", "alpaca", "tracelab", "swe-chat", "open-swe")
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=(*names, "all"))
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--open-swe-version", default="v2.0")
    parser.add_argument("--open-swe-split", default="claudecode")
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")

    failed = False
    selected = names if args.dataset == "all" else (args.dataset,)
    for name in selected:
        print(f"\n=== {name} ===", flush=True)
        try:
            for i, row in enumerate(
                records(name, args.rows, args.open_swe_version, args.open_swe_split),
                start=1,
            ):
                print(f"\nRecord {i} fields: {', '.join(row)}")
                print(json.dumps(preview(row), indent=2, default=str))
        except Exception as exc:
            failed = True
            print(f"{name}: {type(exc).__name__}: {exc}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())