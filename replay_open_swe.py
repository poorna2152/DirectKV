#!/usr/bin/env python3
"""Prepare and replay one exact-prefix pair from the local Open-SWE shard."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
from statistics import median
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


def prepare(shard, model, destination, context, output_tokens):
    import pyarrow.parquet as pq
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(model, local_files_only=True)
    if not 0 < output_tokens < context <= config.max_position_embeddings:
        raise SystemExit(f"Set 0 < output tokens < context <= {config.max_position_embeddings}.")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    shortest = None
    for batch in pq.ParquetFile(shard).iter_batches(
        batch_size=32, columns=["trajectory_id", "messages"]
    ):
        for row in batch.to_pylist():
            messages = row["messages"] or []
            end = 0
            while end < len(messages) and messages[end]["role"] in {"system", "user"}:
                end += 1
            history = messages[:end]
            if end + 1 >= len(messages) or {m["role"] for m in history} != {"system", "user"}:
                continue
            action, result = messages[end:end + 2]
            if (action["role"] != "assistant" or not action.get("tool_calls")
                    or result["role"] != "tool" or not result.get("content")):
                continue

            prompt = "".join(f"[{m['role']}]\n{m['content'] or ''}\n" for m in history)
            calls = json.dumps(action["tool_calls"], ensure_ascii=False)
            extension = (
                f"[assistant]\n{action['content'] or ''}\nTool calls: {calls}\n"
                f"[tool]\n{result['content']}\n"
            )
            a1 = tokenizer.encode(prompt, add_special_tokens=False, verbose=False)
            a2 = a1 + tokenizer.encode(extension, add_special_tokens=False, verbose=False)
            total = len(a2) + output_tokens
            shortest = total if shortest is None else min(shortest, total)
            if total + 1 > context:
                continue

            with destination.open("w") as handle:
                for label, ids in (("A1", a1), ("A2", a2)):
                    print(json.dumps({
                        "label": label,
                        "trajectory_id": row["trajectory_id"],
                        "prompt_tokens": len(ids),
                        "shared_prefix_tokens": len(a1),
                        "context_length": context,
                        "request": {
                            "input_ids": ids,
                            "stream": False,
                            "sampling_params": {
                                "temperature": 0,
                                "max_new_tokens": output_tokens,
                                "ignore_eos": True,
                            },
                        },
                    }), file=handle)
            print(f"Saved {destination} (A1: {len(a1)}, A2: {len(a2)} tokens)")
            return
    raise SystemExit(
        f"No usable pair in {shard}. Shortest A2 plus output: {shortest}; "
        f"context: {context} (one extra token reserved for benchmark isolation). "
        "Select another shard from claudecode-shards.txt."
    )


def replay(source, port, *, trials=1, warmups=0, label=None, output=None):
    a1, a2 = [json.loads(line) for line in source.read_text().splitlines()]
    prefix = a1["request"]["input_ids"]
    second = a2["request"]["input_ids"]
    if not prefix or len(second) <= len(prefix) or second[:len(prefix)] != prefix:
        raise SystemExit("Saved A1 token IDs must be an exact, strict prefix of A2.")

    opener = build_opener(ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"

    def send(row):
        request = Request(
            base + "/generate",
            data=json.dumps(row["request"]).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = time.perf_counter()
        try:
            with opener.open(request, timeout=180) as response:
                meta = json.load(response)["meta_info"]
        except HTTPError as error:
            raise SystemExit(f"{row['label']} HTTP {error.code}: {error.read().decode()}") from error
        except (URLError, TimeoutError, socket.timeout) as error:
            raise SystemExit(f"{row['label']} failed on port {port}: {error}") from error
        if meta.get("prompt_tokens") != row["prompt_tokens"]:
            raise SystemExit(f"{row['label']} prompt length mismatch: {meta}")
        return meta, (time.perf_counter() - start) * 1000

    if label is None:
        for row in (a1, a2):
            meta, _ = send(row)
            print(json.dumps({"label": row["label"], "trajectory_id": row["trajectory_id"],
                              "shared_prefix_tokens": len(prefix), "meta_info": meta}), flush=True)
            if row is a1:
                time.sleep(1)
        return

    workload = hashlib.sha256(
        f"leading-token-v1:{warmups}:".encode() + source.read_bytes()
    ).hexdigest()
    context = a2.get("context_length", 2048)
    if len(second) + a2["request"]["sampling_params"]["max_new_tokens"] + 1 > context:
        raise SystemExit("Run prepare again to reserve one context token for each benchmark trial.")
    samples = []
    for trial in range(-warmups, trials):
        # A distinct leading OPT token keeps the radix match cold across trials.
        # Use the same token schedule for every server configuration.
        trial_token = 256 + trial + warmups
        for row in (a1, a2):
            body = row["request"]
            tagged = {**row, "prompt_tokens": row["prompt_tokens"] + 1,
                      "request": {**body, "input_ids": [trial_token, *body["input_ids"]]}}
            meta, elapsed = send(tagged)
            hit = meta.get("cached_tokens")
            expected_hit = len(prefix) + 1 if row is a2 and label.endswith("-on") else 0
            if hit != expected_hit:
                raise SystemExit(f"{label} {row['label']}: expected {expected_hit} cached tokens, got {hit}. "
                                 "Check the cache setting and use a dedicated server.")
            if meta.get("completion_tokens") != row["request"]["sampling_params"]["max_new_tokens"]:
                raise SystemExit(f"{row['label']} output length mismatch: {meta}")
            if trial >= 0:
                samples.append({
                    "configuration": label, "trial": trial + 1, "request": row["label"],
                    "workload_sha256": workload, "latency_ms": round(elapsed, 3),
                    "prompt_tokens": meta["prompt_tokens"], "cached_tokens": hit,
                    "completion_tokens": meta["completion_tokens"],
                })
            if row is a1:
                time.sleep(1)
        if trial >= 0:
            print(f"{label} trial {trial + 1}/{trials}: A2 {elapsed:.1f} ms, {hit} cached tokens", flush=True)

    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    print(f"Saved {output}")


def plot(paths, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = {}
    workloads = set()
    for path in paths:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                workloads.add(row["workload_sha256"])
                if row["request"] == "A2":
                    groups.setdefault(row["configuration"], []).append(row)
    if len(workloads) != 1 or not groups:
        raise SystemExit("Plot requires A2 samples from the same saved request file.")

    fig, (latency, reuse) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    labels = list(groups)
    timings = [[float(row["latency_ms"]) for row in groups[label]] for label in labels]
    latency.boxplot(timings)
    latency.set_xticks(range(1, len(labels) + 1), labels, rotation=25, ha="right")
    latency.set_ylabel("A2 client latency (ms)")
    reuse.bar(labels, [median(int(r["cached_tokens"]) for r in groups[label]) for label in labels])
    reuse.tick_params(axis="x", labelrotation=25)
    reuse.set_ylabel("A2 cached prompt tokens (median)")
    fig.savefig(destination, dpi=150)
    print(f"Saved {destination}")


def main():
    smoke = Path(os.environ.get("SMOKE_DIR", Path.home() / "directkv-open-swe-smoke"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "send", "benchmark", "plot"])
    parser.add_argument("--requests", type=Path, default=smoke / "open_swe_smoke.jsonl")
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--model", default=os.environ.get(
        "MODEL_PATH", Path.home() / "llm_project/LLM_Memory_Management/DirectKV/weights/opt/opt-6.7b-hf"
    ))
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--output-tokens", type=int, default=4)
    parser.add_argument("--port", type=int, default=os.environ.get("SMOKE_PORT", "30080"))
    parser.add_argument("--label", choices=["directkv-off", "directkv-on",
                                           "triton-off", "triton-on", "adaptive-on"])
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--csv", type=Path, nargs="+")
    args = parser.parse_args()
    if args.mode == "prepare":
        shard = args.parquet or Path((smoke / "parquet-path.txt").read_text().strip())
        prepare(shard, args.model, args.requests, args.context, args.output_tokens)
    elif args.mode == "send":
        replay(args.requests, args.port)
    elif args.mode == "benchmark":
        if not args.label or args.trials < 1 or args.warmups < 0 or args.trials + args.warmups > 50000:
            parser.error("benchmark requires --label, --trials >= 1, --warmups >= 0, "
                         "and at most 50,000 total trials")
        replay(args.requests, args.port, trials=args.trials, warmups=args.warmups,
               label=args.label, output=args.output or smoke / f"{args.label}.csv")
    else:
        if not args.csv:
            parser.error("plot requires --csv PATH [PATH ...]")
        plot(args.csv, args.output or smoke / "open_swe_benchmark.png")


if __name__ == "__main__":
    main()
