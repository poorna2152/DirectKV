#!/usr/bin/env python3
"""Turn a pressure-study results directory into tidy CSVs for plotting.

Writes, into <results>/analysis/:
  cases.csv          one row per case (system, budget, agents, repeat) with
                     latency, throughput, memory and data-movement metrics
  timelines.csv      KV occupancy over time per case, from memory.jsonl
  tool_activity.csv  number of agents inside a tool call over time per case
  summary.md         the main table, averaged over repeats

Metrics follow the DirectKV paper where they map: per-token latency (TPOT),
average GPU/CPU KV memory, CPU-GPU transfer volume. Agentic metrics are added:
TTFT of requests that return after a tool call (the only requests the tool
policies act on) and per-agent completion time.

Usage: python3 analyze_agentic.py <results_dir>
"""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

DEFAULT_TOKEN_BYTES = 524_288  # OPT-6.7B bf16: 32 layers x 2 (K, V) x 4096 x 2 bytes
SYSTEMS = ("triton", "capacity", "tool_offload", "tool_aware", "directkv")


def pct(values, q):
    if not values:
        return math.nan
    values = sorted(values)
    rank = (len(values) - 1) * q
    lo = int(rank)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (rank - lo) * (values[hi] - values[lo])


def mean(values):
    return statistics.fmean(values) if values else math.nan


def load_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def directkv_counters(case):
    """Counters accumulated during the replay (final minus after warm-up)."""
    before = load_json(case / "after_warmup.json")
    after = load_json(case / "server_info.json")
    if not before or not after:
        return {}
    before = before["internal_states"][0].get("directkv") or {}
    after = after["internal_states"][0].get("directkv") or {}
    return {key: after[key] - before.get(key, 0) for key in after
            if isinstance(after[key], (int, float)) and not isinstance(after[key], bool)}


def token_bytes(case):
    info = load_json(case / "after_warmup.json")
    if info:
        state = info["internal_states"][0]
        directkv = state.get("directkv") or {}
        if directkv.get("adaptive_gpu_kv_bytes") and directkv.get("gpu_capacity_slots"):
            return directkv["adaptive_gpu_kv_bytes"] / (directkv["gpu_capacity_slots"] + 1)
        usage = state.get("memory_usage") or {}
        tokens = (state.get("kv_pool") or {}).get("max_total_num_tokens")
        if usage.get("kvcache") and tokens:
            return usage["kvcache"] * 2**30 / tokens
    return DEFAULT_TOKEN_BYTES


def memory_samples(case, start, system):
    """Per-sample GPU KV tokens (resident, incl. radix cache), active tokens, CPU KV tokens."""
    rows = []
    path = case / "memory.jsonl"
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        record = json.loads(line)
        pool = record.get("kv_pool")
        if not pool:
            continue
        directkv = record.get("directkv")
        if system == "directkv":  # fixed DirectKV: every retained token is in pinned CPU memory
            capacity = 0
            gpu = active = 0
            cpu = pool["max_total_num_tokens"] - pool["available_tokens"]
        elif directkv and "gpu_resident_slots" in directkv:  # adaptive: GPU slots from the tier manager, CPU from pinned memory
            gpu = directkv["gpu_resident_slots"]
            capacity = directkv["gpu_capacity_slots"]
            active = capacity - directkv["gpu_free_slots"] - directkv["gpu_reclaimable_slots"]
            cpu = directkv["cpu_valid_slots"]
        else:  # triton: the whole KV pool is on the GPU
            capacity = pool["max_total_num_tokens"]
            gpu = capacity - pool["available_tokens"]
            active = gpu - pool["evictable_tokens"]
            cpu = 0
        rows.append({"t": record["t"] - start, "gpu_kv_tokens": gpu, "gpu_active_tokens": active,
                     "cpu_kv_tokens": cpu, "gpu_capacity_tokens": capacity,
                     "running_reqs": pool["running_reqs"], "waiting_reqs": pool["waiting_reqs"]})
    return rows


def tool_activity(requests):
    """Agents inside a tool call over time: between one turn's end and the next turn's start."""
    events = []
    by_agent = {}
    for row in requests:
        by_agent.setdefault(row["agent_id"], []).append(row)
    for turns in by_agent.values():
        turns.sort(key=lambda r: int(r["turn"]))
        for done, nxt in zip(turns, turns[1:]):
            events += [(float(done["finished_s"]), 1), (float(nxt["started_s"]), -1)]
    events.sort()
    level, out = 0, [(0.0, 0)]
    for t, step in events:
        level += step
        out.append((t, level))
    return out


def analyze_case(case):
    meta = load_json(case / "case.json") or {}
    row = {key: meta.get(key) for key in ("system", "budget", "agents", "repeat", "position", "status")}
    row["case"] = case.name
    path = case / "requests.csv"
    requests = list(csv.DictReader(path.open())) if path.exists() else []
    ok = [r for r in requests if r["status"] == "ok"]
    row["completed"] = len(ok)
    row["expected"] = 4 * int(meta.get("agents") or 0)
    if not ok:
        return row, [], []

    def floats(key, rows=ok):
        return [float(r[key]) for r in rows if r[key] not in ("", None)]

    wall = max(floats("finished_s"))
    first = [r for r in ok if r["turn"] == "0"]
    returning = [r for r in ok if r["turn"] != "0"]
    tpot = [(float(r["request_s"]) - float(r["ttft_s"])) / (int(r["completion_tokens"]) - 1)
            for r in ok if r["completion_tokens"] and int(r["completion_tokens"]) > 1]
    agents = {}
    for r in ok:
        agents.setdefault(r["agent_id"], []).append(r)
    completion = [max(float(r["finished_s"]) for r in turns) - min(float(r["started_s"]) for r in turns)
                  for turns in agents.values() if len(turns) == 4]
    prompt = sum(int(r["prompt_tokens"] or 0) for r in ok)
    cached = sum(int(r["cached_tokens"] or 0) for r in ok)
    output = sum(int(r["completion_tokens"] or 0) for r in ok)
    row.update({
        "wall_s": wall,
        "output_tokens_per_s": output / wall,
        "requests_per_s": len(ok) / wall,
        "request_p50_s": pct(floats("request_s"), 0.5),
        "request_p95_s": pct(floats("request_s"), 0.95),
        "ttft_p50_s": pct(floats("ttft_s"), 0.5),
        "ttft_p95_s": pct(floats("ttft_s"), 0.95),
        "ttft_first_p50_s": pct(floats("ttft_s", first), 0.5),
        "ttft_return_p50_s": pct(floats("ttft_s", returning), 0.5),
        "ttft_return_p90_s": pct(floats("ttft_s", returning), 0.9),
        "ttft_return_mean_s": mean(floats("ttft_s", returning)),
        "tpot_mean_ms": 1000 * mean(tpot),
        "tpot_p95_ms": 1000 * pct(tpot, 0.95),
        "agent_completion_p50_s": pct(completion, 0.5),
        "agent_completion_max_s": max(completion) if completion else math.nan,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "prefix_hit_rate": cached / prompt if prompt else math.nan,
        "recomputed_prefill_tokens": prompt - cached,
    })

    counters = directkv_counters(case)
    row.update({
        "h2d_gb": counters.get("cpu_to_gpu_bytes", 0) / 1e9,
        "d2h_gb": counters.get("gpu_to_cpu_bytes", 0) / 1e9,
        "selected_triton": counters.get("selected_triton", math.nan),
        "selected_directkv": counters.get("selected_directkv", math.nan),
        "heuristic_directkv": counters.get("agos_heuristic_directkv_admissions", 0),
        "reclaimed_slots": counters.get("agos_reclaimed_slots", 0),
    })

    start = float((case / "replay_start.txt").read_text())
    samples = [s for s in memory_samples(case, start, row["system"]) if 0 <= s["t"] <= wall]
    gb = token_bytes(case) / 1e9
    if samples:
        row.update({
            "gpu_kv_tokens_mean": mean([s["gpu_kv_tokens"] for s in samples]),
            "gpu_kv_tokens_peak": max(s["gpu_kv_tokens"] for s in samples),
            "gpu_active_tokens_mean": mean([s["gpu_active_tokens"] for s in samples]),
            "cpu_kv_tokens_mean": mean([s["cpu_kv_tokens"] for s in samples]),
            "gpu_capacity_tokens": samples[-1]["gpu_capacity_tokens"],
            "waiting_reqs_mean": mean([s["waiting_reqs"] for s in samples]),
        })
        row["gpu_kv_gb_mean"] = row["gpu_kv_tokens_mean"] * gb
        row["cpu_kv_gb_mean"] = row["cpu_kv_tokens_mean"] * gb
        row["gpu_capacity_gb"] = row["gpu_capacity_tokens"] * gb
    timeline = [{"case": case.name, **s} for s in samples]
    tools = [{"case": case.name, "t": t, "agents_in_tool": n} for t, n in tool_activity(ok)]
    return row, timeline, tools


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summary(rows):
    groups = {}
    for row in rows:
        if row.get("completed"):
            groups.setdefault((row["agents"], row["budget"], row["system"]), []).append(row)
    columns = [("ttft_return_p50_s", "Return TTFT p50 (s)", 3), ("tpot_mean_ms", "TPOT (ms)", 1),
               ("request_p95_s", "Request p95 (s)", 2), ("agent_completion_p50_s", "Agent p50 (s)", 1),
               ("output_tokens_per_s", "Output tok/s", 2), ("gpu_kv_gb_mean", "GPU KV (GB)", 2),
               ("cpu_kv_gb_mean", "CPU KV (GB)", 2), ("h2d_gb", "CPU→GPU (GB)", 2),
               ("recomputed_prefill_tokens", "Recomputed prefill tok", 0)]
    lines = ["| Agents | GPU KV budget | System | Runs | " + " | ".join(c[1] for c in columns) + " |",
             "|" + "---|" * (4 + len(columns))]
    order = {name: i for i, name in enumerate(SYSTEMS)}
    for (agents, budget, system), runs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], order.get(kv[0][2], 9))):
        cells = []
        for key, _, digits in columns:
            value = mean([r[key] for r in runs if isinstance(r.get(key), (int, float)) and not math.isnan(r[key])])
            cells.append("–" if math.isnan(value) else f"{value:.{digits}f}")
        lines.append(f"| {agents} | {budget} | {system} | {len(runs)} | " + " | ".join(cells) + " |")
    failed = [r for r in rows if r.get("status") != "ok"]
    if failed:
        lines += ["", "Cases that did not complete:", ""]
        lines += [f"- {r['case']}: {r.get('status')} ({r.get('completed', 0)}/{r.get('expected')} requests)" for r in failed]
    return "\n".join(lines) + "\n"


def main():
    root = Path(sys.argv[1])
    out = root / "analysis"
    out.mkdir(exist_ok=True)
    rows, timelines, tools = [], [], []
    for case in sorted(p for p in root.iterdir() if (p / "case.json").exists()):
        row, timeline, tool = analyze_case(case)
        rows.append(row)
        timelines += timeline
        tools += tool
    write_csv(out / "cases.csv", rows)
    write_csv(out / "timelines.csv", timelines)
    write_csv(out / "tool_activity.csv", tools)
    (out / "summary.md").write_text(summary(rows))
    print(f"Analyzed {len(rows)} cases into {out}")


if __name__ == "__main__":
    main()
