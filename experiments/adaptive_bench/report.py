"""Aggregate saved records and verify numerical and admission smoke checks."""

from collections import Counter, defaultdict
import csv
import json
import math
import re
from statistics import mean

from summarize_sweep import percentile

from .replay import PROBE_IDS, directkv_stats
from .trace import write_json

COUNTERS = (
    "prefill_computed_tokens", "triton_prefill_computed_tokens", "cuda_extend", "cuda_decode",
    "sdpa_extend", "sdpa_decode", "triton_extend", "triton_decode", "selected_triton",
    "selected_directkv", "readmitted_triton", "readmitted_directkv", "deferred_admission",
    "cpu_to_gpu_bytes", "gpu_to_cpu_bytes", "sdpa_staged_kv_bytes", "prefix_copy_bytes",
)


def read_json(path):
    return json.loads(path.read_text())


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def deltas(stats):
    before = directkv_stats(stats.get("before", {}))
    after = directkv_stats(stats.get("after", {}))
    return {key: after.get(key, 0) - before.get(key, 0)
            if before and after and (key in before or key in after) else None
            for key in COUNTERS}


def pressure_admissions(admissions):
    return [
        row for row in admissions
        if row["selection"] == "directkv"
        and row["gpu_restore"] + row["uncached"] + row["decode_reserve"]
        > row["gpu_free"] + row["gpu_reclaimable"] - row["gpu_reserved"]
    ]


def overlap(requests):
    events = [(row["started_s"], 1) for row in requests if "started_s" in row]
    events += [(row["finished_s"], -1) for row in requests if "finished_s" in row]
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(active, peak)
    return peak


def aggregate(launch, requests, samples, stats, admissions, log):
    success = [row for row in requests if row["status"] == "ok"]
    statuses = Counter(row["status"] for row in requests)
    wall = max((row.get("finished_s", 0) for row in requests), default=0)
    scheduled_sessions = defaultdict(list)
    for row in requests:
        scheduled_sessions[row["session_id"]].append(row)
    completions = [
        turns[-1]["finished_s"] - turns[0]["started_s"]
        for group in scheduled_sessions.values()
        if all(r["status"] == "ok" for r in group)
        for turns in [sorted(group, key=lambda r: r["turn"])]
    ]

    def values(field):
        return [r[field] for r in success if r.get(field) is not None]

    def average(seq):
        return mean(seq) if seq else None

    def peak(field, source=samples):
        return max((r[field] for r in source if r.get(field) is not None), default=None)

    counters = deltas(stats)
    prefix = values("cached_tokens")
    tokens = sum(r["observed_output_tokens"] for r in success)
    end = directkv_stats(stats.get("after", {}))
    snapshots = [row.get("directkv", {}) for row in samples] + [end]
    capacity = re.search(r"max_total_num_tokens=(\d+)", log)
    logical_slots = int(capacity[1]) if capacity else None
    backend = launch["backend"]
    actual = logical_slots if backend in ("triton", "hicache") else end.get("gpu_capacity_slots")
    if backend == "directkv" and end:
        actual = 0
    measured_log = log.rpartition("GET /flush_cache HTTP/1.1")[2]
    logged_prefill = re.findall(r"Prefill batch\..*?#new-token: (\d+)", measured_log)
    restore = re.findall(r"loading back (\d+) tokens for node", measured_log)
    pressure = pressure_admissions(admissions)
    peaks_reserved = [r["gpu_reserved"] for r in admissions]
    peaks_reserved.extend(r["gpu_reserved_slots"] for r in snapshots if "gpu_reserved_slots" in r)
    return {
        "backend": backend, "agents": len(scheduled_sessions), "cache": launch["cache"],
        "workload": launch["workload"], "trial": launch["trial"],
        "trace_sha256": launch["trace_sha256"], "gpu_budget_tokens": launch["gpu_budget_tokens"],
        "effective_gpu_kv_slots": actual, "effective_logical_slots": logical_slots,
        "cpu_kv_limit_bytes": launch["cpu_kv_limit_bytes"],
        "adaptive_sdpa_limit_bytes": launch["adaptive_sdpa_limit_bytes"],
        **{key: value for key, value in end.items() if key.endswith("_bytes")
           and key in ("total_cpu_kv_bytes", "retained_bytes", "execution_row_bytes",
                       "copy_buffer_bytes", "adaptive_gpu_kv_bytes")},
        "success": len(success), "total": len(requests), "failed": len(requests) - len(success),
        "statuses": dict(statuses), "wall_s": wall if wall else None,
        "sent_requests_per_s": sum("started_s" in r for r in requests) / wall if wall else None,
        "requests_per_s": len(success) / wall if wall else None,
        "output_tokens_per_s": tokens / wall if wall else None,
        "mean_ttft_s": average(values("ttft_s")),
        "p95_ttft_s": percentile(values("ttft_s"), 95) if values("ttft_s") else None,
        "mean_tpot_s": average(values("tpot_s")),
        "mean_request_s": average(values("latency_s")),
        "p95_request_s": percentile(values("latency_s"), 95) if values("latency_s") else None,
        "mean_agent_completion_s": average(completions),
        "prefix_tokens_reused": sum(prefix) if prefix and len(prefix) == len(success) else None,
        "logged_new_prefill_tokens": sum(map(int, logged_prefill)) if logged_prefill else None,
        "estimated_new_prompt_tokens": sum(r["input_tokens"] for r in success) - sum(prefix)
        if prefix and len(prefix) == len(success) else None,
        "peak_inflight": overlap(requests),
        "peak_running": peak("num_running_reqs"), "peak_queued": peak("num_queue_reqs"),
        "peak_token_usage": peak("token_usage"), "peak_used_tokens": peak("num_used_tokens"),
        "peak_gpu_resident_slots": peak("gpu_resident_slots", snapshots),
        "peak_gpu_reserved_slots": max(peaks_reserved, default=None),
        "peak_admission_sdpa_workspace_bytes": peak("sdpa_bytes", admissions),
        "hicache_restore_tokens_logged": sum(map(int, restore)) if restore else None,
        "pressure_directkv_requests": len({row["rid"] for row in pressure})
        if backend == "adaptive" and "error" not in stats else None,
        **counters,
    }


def trials(root):
    dirs = sorted(p.parent for p in root.glob("*/launch.json"))
    if not dirs:
        raise ValueError(f"No trial directories in {root}")
    for directory in dirs:
        yield (
            read_json(directory / "launch.json"), read_lines(directory / "requests.jsonl"),
            read_lines(directory / "samples.jsonl"), read_json(directory / "server-info.json"),
            read_lines(directory / "admissions.jsonl"),
            (directory / "server.log").read_text(errors="replace") if (directory / "server.log").exists() else "",
        )


def summarize(root):
    summaries = [aggregate(*trial) for trial in trials(root)]
    write_json(root / "summary.json", summaries)
    fields = list(dict.fromkeys(key for row in summaries for key in row))
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow({key: row.get(key) if row.get(key) is not None else "unavailable"
                             for key in fields})
    print(root / "summary.csv")


def compare_logits(a, b):
    a, b = (r.get("final_chunk", {}).get("meta_info", {}) for r in (a, b))
    if any("output_token_ids_logprobs" not in meta for meta in (a, b)):
        raise ValueError("Logit verification requires replay with --probes")
    if [x[1] for x in a["output_token_logprobs"]] != [x[1] for x in b["output_token_logprobs"]]:
        raise ValueError("Greedy output IDs differ")
    av, bv = a["output_token_ids_logprobs"], b["output_token_ids_logprobs"]
    if len(av) != len(bv) or len(av) != a["completion_tokens"]:
        raise ValueError("Incomplete logit probes")
    errors = []
    for observed, reference in zip(av, bv):
        obs, ref = ({x[1]: x[0] for x in step} for step in (observed, reference))
        if obs.keys() != ref.keys() or obs.keys() != set(PROBE_IDS):
            raise ValueError("Unexpected logit probe vocabulary")
        errors.extend(abs(obs[token] - ref[token]) for token in PROBE_IDS)
    largest, rms = max(errors), math.sqrt(mean(x * x for x in errors))
    if not (largest <= 0.20 and rms <= 0.08):
        raise ValueError(f"Logit tolerance exceeded (max={largest:.4f}, RMS={rms:.4f})")
    return {"max": largest, "rms": rms}


def verify(args):
    runs = list(trials(args.root))
    checks = {}
    if args.pressure:
        adaptive = sorted((run for run in runs if run[0]["backend"] == "adaptive"),
                          key=lambda trial: trial[0]["gpu_budget_tokens"])
        if len(adaptive) < 2 or adaptive[0][0]["gpu_budget_tokens"] == adaptive[-1][0]["gpu_budget_tokens"]:
            raise ValueError("Pressure verification needs two adaptive GPU budgets")
        low, high = adaptive[0], adaptive[-1]
        if low[0]["trace_sha256"] != high[0]["trace_sha256"]:
            raise ValueError("Pressure trials have different traces")
        checks["pressure"] = []
        for trial in (low, high):
            result = aggregate(*trial)
            if (result["failed"] or result["peak_inflight"] < 2 or
                result["effective_gpu_kv_slots"] != result["gpu_budget_tokens"]):
                raise ValueError(f"Invalid pressure trial: {result}")
        if not any(row["logical_reserved"] > 0 for row in pressure_admissions(low[4])) or pressure_admissions(high[4]):
            raise ValueError("Expected GPU-slot pressure in the constrained trial only")
        checks["pressure"] = [aggregate(*run) for run in (low, high)]
    else:
        candidates = {(r[0]["backend"], r[0]["cache"]): r for r in runs}
        cold = candidates.get(("directkv", False))
        warm = candidates.get(("directkv", True))
        if not cold or not warm:
            raise ValueError("Prefix verification requires cache-off and cache-on DirectKV trials")
        if cold[0]["trace_sha256"] != warm[0]["trace_sha256"]:
            raise ValueError("Prefix trials have different traces")
        for run in (cold, warm):
            if len(run[1]) != 2 or any(r["status"] != "ok" for r in run[1]):
                raise ValueError("Prefix verification needs one successful two-turn session")
        first, second = warm[1]
        hit = second["cached_tokens"]
        cold_work = deltas(cold[3])["prefill_computed_tokens"]
        warm_work = deltas(warm[3])["prefill_computed_tokens"]
        if cold_work is None or warm_work is None:
            raise ValueError("DirectKV prefill counters are unavailable")
        if (first["cached_tokens"] != 0 or cold[1][1]["cached_tokens"] != 0 or
                hit != second["expected_shared_prefix"] or hit <= 0 or cold_work - warm_work != hit):
            raise ValueError("Cache reuse and prefill counters did not match the saved prefix")
        checks["prefix"] = dict(reused=hit, cold_prefill=cold_work, warm_prefill=warm_work,
                                logits=compare_logits(second, cold[1][1]))
        if args.kernels:
            paths = deltas(warm[3])
            if not ((paths["cuda_decode"] or 0) > 0 and (paths["sdpa_decode"] or 0) > 0):
                raise ValueError(f"Expected both CUDA and SDPA decode calls: {paths}")
            checks["kernels"] = {key: paths[key] for key in (
                "cuda_extend", "cuda_decode", "sdpa_extend", "sdpa_decode")}
        if args.cross_tier:
            adaptive, = trials(args.cross_tier)
            if (adaptive[0]["trace_sha256"] != cold[0]["trace_sha256"] or
                    not adaptive[0]["cross_tier"] or len(adaptive[1]) != 2 or
                    any(r["status"] != "ok" for r in adaptive[1])):
                raise ValueError("Invalid cross-tier trial")
            before, after = adaptive[1]
            counts = deltas(adaptive[3])
            if (before["cached_tokens"] != 0 or after["cached_tokens"] != hit or
                    counts["selected_triton"] != 1 or counts["selected_directkv"] != 1 or
                    (counts["gpu_to_cpu_bytes"] or 0) <= 0 or
                    counts["prefill_computed_tokens"] != after["input_tokens"] - hit):
                raise ValueError("Cross-tier reuse, migration or prefill count mismatch")
            checks["cross_tier"] = dict(reused=hit, gpu_to_cpu_bytes=counts["gpu_to_cpu_bytes"],
                                        logits=compare_logits(after, cold[1][1]))
    write_json(args.root / "verification.json", checks)
    print(json.dumps(checks, indent=2))
