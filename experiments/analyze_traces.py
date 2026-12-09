#!/usr/bin/env python3
"""Tidy CSVs for experiments 1 and 2 (adaptive_bench replays).

Usage: python3 analyze_traces.py <experiment_dir>
  e.g. <study>/exp1_pressure_nocache or <study>/exp2_prefix

Scans every replay root (a directory with trace-manifest.json) below the
experiment directory and writes <experiment_dir>/analysis/:
  cases.csv      one row per trial: backend, cache, trace, GPU budget, latency,
                 throughput, prefix reuse, data movement, average KV memory
  timelines.csv  GPU- and CPU-resident KV tokens over time per trial
  summary.md     main table, averaged over trials
"""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

DEFAULT_TOKEN_BYTES = 524_288  # OPT-6.7B bf16: 32 layers x 2 (K, V) x 4096 x 2 bytes
COUNTERS = ("prefill_computed_tokens", "cpu_to_gpu_bytes", "gpu_to_cpu_bytes",
            "selected_triton", "selected_directkv", "deferred_admission")


def pct(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return math.nan
    rank = (len(values) - 1) * q
    lo = int(rank)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (rank - lo) * (values[hi] - values[lo])


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else math.nan


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def directkv(info):
    states = (info or {}).get("internal_states") or [{}]
    return (states[0].get("directkv") or {}) if isinstance(states[0], dict) else {}


def condition(backend, cache, no_reuse):
    if not cache:
        return "cache off"
    return "cache on, no reuse" if no_reuse else "cache on, reuse"


def kv_split(sample, backend):
    """(GPU KV tokens, CPU KV tokens, GPU capacity tokens, queued requests) for one sample."""
    pool = sample.get("kv_pool") or {}
    dkv = sample.get("directkv") or {}
    waiting = pool.get("waiting_reqs", sample.get("num_queue_reqs"))
    if backend == "adaptive" and "gpu_resident_slots" in dkv:
        return dkv["gpu_resident_slots"], dkv.get("cpu_valid_slots", 0), dkv.get("gpu_capacity_slots"), waiting
    if pool:
        used = pool["max_total_num_tokens"] - pool["available_tokens"]
        if backend == "directkv":  # all retained KV lives in pinned CPU memory
            return 0, used, 0, waiting
        return used, 0, pool["max_total_num_tokens"], waiting
    used = sample.get("num_used_tokens")  # unpatched server: Prometheus gauge only
    if used is None:
        return None
    return (0, used, 0, waiting) if backend == "directkv" else (used, 0, None, waiting)


def token_bytes(stats):
    info = directkv((stats or {}).get("before"))
    if info.get("adaptive_gpu_kv_bytes") and info.get("gpu_capacity_slots"):
        return info["adaptive_gpu_kv_bytes"] / (info["gpu_capacity_slots"] + 1)
    return DEFAULT_TOKEN_BYTES


def analyze_trial(trial, manifest, experiment):
    launch = json.loads((trial / "launch.json").read_text())
    backend, cache = launch["backend"], bool(launch["cache"])
    no_reuse = bool(manifest.get("no_reuse"))
    requests = lines(trial / "requests.jsonl")
    ok = [r for r in requests if r.get("status") == "ok"]
    row = {
        "experiment": experiment, "trial_dir": str(trial), "backend": backend, "cache": int(cache),
        "trace": "noreuse" if no_reuse else "reuse", "condition": condition(backend, cache, no_reuse),
        "budget": launch["gpu_budget_tokens"], "trial": launch["trial"],
        "completed": len(ok), "expected": len(requests),
        "status": "ok" if requests and len(ok) == len(requests) else "incomplete",
    }
    if not ok:
        return row, []
    t1 = [r for r in ok if r["turn"] == 1]
    t2 = [r for r in ok if r["turn"] == 2]
    start = min(r["started_s"] for r in ok)
    wall = max(r["finished_s"] for r in ok) - start
    sessions = {}
    for r in ok:
        sessions.setdefault(r["session_id"], []).append(r)
    completion = [max(x["finished_s"] for x in rs) - min(x["started_s"] for x in rs)
                  for rs in sessions.values() if len(rs) == 2]
    inputs = sum(r["input_tokens"] for r in ok)
    cached = sum(r.get("cached_tokens") or 0 for r in ok)
    output = sum(r["observed_output_tokens"] for r in ok)
    row.update({
        "wall_s": wall,
        "output_tokens_per_s": output / wall if wall else math.nan,
        "ttft_p50_s": pct([r["ttft_s"] for r in ok], 0.5),
        "ttft_p95_s": pct([r["ttft_s"] for r in ok], 0.95),
        "ttft_t1_p50_s": pct([r["ttft_s"] for r in t1], 0.5),
        "ttft_t2_p50_s": pct([r["ttft_s"] for r in t2], 0.5),
        "ttft_t2_p95_s": pct([r["ttft_s"] for r in t2], 0.95),
        "latency_p50_s": pct([r["latency_s"] for r in ok], 0.5),
        "latency_p95_s": pct([r["latency_s"] for r in ok], 0.95),
        "latency_t2_p50_s": pct([r["latency_s"] for r in t2], 0.5),
        "tpot_mean_ms": 1000 * mean([r.get("tpot_s") for r in ok]),
        "tpot_p95_ms": 1000 * pct([r.get("tpot_s") for r in ok], 0.95),
        "session_completion_p50_s": pct(completion, 0.5),
        "input_tokens": inputs,
        "cached_tokens": cached,
        "cached_t2_share": (sum(r.get("cached_tokens") or 0 for r in t2) /
                            sum(r["input_tokens"] for r in t2)) if t2 else math.nan,
        "computed_prefill_tokens": inputs - cached,
    })
    stats = json.loads((trial / "server-info.json").read_text()) if (trial / "server-info.json").exists() else {}
    before, after = directkv(stats.get("before")), directkv(stats.get("after"))
    for key in COUNTERS:
        row[key] = after[key] - before.get(key, 0) if key in after else math.nan
    row["h2d_gb"] = (row["cpu_to_gpu_bytes"] or 0) / 1e9 if not math.isnan(row["cpu_to_gpu_bytes"]) else 0.0
    row["d2h_gb"] = (row["gpu_to_cpu_bytes"] or 0) / 1e9 if not math.isnan(row["gpu_to_cpu_bytes"]) else 0.0
    admissions = {}
    for record in lines(trial / "admissions.jsonl"):
        admissions[record["rid"]] = record["selection"]  # last decision per request
    if admissions:
        row["admitted_triton"] = sum(v == "triton" for v in admissions.values())
        row["admitted_directkv"] = sum(v == "directkv" for v in admissions.values())

    gb = token_bytes(stats) / 1e9
    timeline = []
    for sample in lines(trial / "samples.jsonl"):
        t = sample.get("time_s")
        split = kv_split(sample, backend) if "error" not in sample else None
        if t is None or split is None or t < start or t > start + wall:
            continue
        gpu, cpu, capacity, waiting = split
        timeline.append({"trial_dir": str(trial), "t": t - start, "gpu_kv_tokens": gpu,
                         "cpu_kv_tokens": cpu, "gpu_capacity_tokens": capacity, "waiting_reqs": waiting})
    if timeline:
        row["gpu_kv_tokens_mean"] = mean([s["gpu_kv_tokens"] for s in timeline])
        row["cpu_kv_tokens_mean"] = mean([s["cpu_kv_tokens"] for s in timeline])
        row["gpu_kv_tokens_peak"] = max(s["gpu_kv_tokens"] for s in timeline)
        row["waiting_reqs_mean"] = mean([s["waiting_reqs"] for s in timeline])
        row["gpu_kv_gb_mean"] = row["gpu_kv_tokens_mean"] * gb
        row["cpu_kv_gb_mean"] = row["cpu_kv_tokens_mean"] * gb
    row["gpu_budget_gb"] = launch["gpu_budget_tokens"] * gb if backend != "directkv" else 0.0
    row["token_gb"] = gb
    return row, timeline


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summary(rows):
    columns = [("ttft_t2_p50_s", "Turn-2 TTFT p50 (s)", 3), ("ttft_p95_s", "TTFT p95 (s)", 3),
               ("tpot_mean_ms", "TPOT (ms)", 1), ("latency_p95_s", "Latency p95 (s)", 2),
               ("output_tokens_per_s", "Output tok/s", 1), ("cached_t2_share", "Turn-2 cached share", 2),
               ("computed_prefill_tokens", "Prefill tok computed", 0), ("gpu_kv_gb_mean", "GPU KV (GB)", 2),
               ("cpu_kv_gb_mean", "CPU KV (GB)", 2), ("h2d_gb", "CPU→GPU (GB)", 2)]
    groups = {}
    for row in rows:
        if row.get("completed"):
            groups.setdefault((row["budget"], row["backend"], row["condition"]), []).append(row)
    out = ["| GPU KV budget | Backend | Condition | Trials | " + " | ".join(c[1] for c in columns) + " |",
           "|" + "---|" * (4 + len(columns))]
    order = {"triton": 0, "adaptive": 1, "directkv": 2}
    for (budget, backend, cond), runs in sorted(groups.items(), key=lambda kv: (kv[0][0], order.get(kv[0][1], 9), kv[0][2])):
        cells = []
        for key, _, digits in columns:
            value = mean([r.get(key) for r in runs if isinstance(r.get(key), (int, float)) and not math.isnan(r[key])])
            cells.append("–" if math.isnan(value) else f"{value:.{digits}f}")
        out.append(f"| {budget} | {backend} | {cond} | {len(runs)} | " + " | ".join(cells) + " |")
    bad = [r for r in rows if r["status"] != "ok"]
    if bad:
        out += ["", "Trials with failed requests:", ""]
        out += [f"- {r['trial_dir']}: {r['completed']}/{r['expected']} requests ok" for r in bad]
    return "\n".join(out) + "\n"


def main():
    root = Path(sys.argv[1]).resolve()
    experiment = next((line.split("=", 1)[1] for line in (root / "run.txt").read_text().splitlines()
                       if line.startswith("experiment=")), root.name) if (root / "run.txt").exists() else root.name
    rows, timelines = [], []
    for manifest_path in sorted(root.rglob("trace-manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        for trial in sorted(p for p in manifest_path.parent.iterdir() if (p / "launch.json").exists()):
            row, timeline = analyze_trial(trial, manifest, experiment)
            rows.append(row)
            timelines += timeline
    if not rows:
        sys.exit(f"No replay trials found under {root}")
    out = root / "analysis"
    out.mkdir(exist_ok=True)
    write_csv(out / "cases.csv", rows)
    write_csv(out / "timelines.csv", timelines or [{"trial_dir": "", "t": "", "gpu_kv_tokens": "",
                                                    "cpu_kv_tokens": "", "gpu_capacity_tokens": "",
                                                    "waiting_reqs": ""}])
    (out / "summary.md").write_text(summary(rows))
    print(f"Analyzed {len(rows)} trials into {out}")


if __name__ == "__main__":
    main()
