"""Summarize one completed replay without conflating acceptance and activation."""

import csv
import json
from pathlib import Path
import statistics
import sys


def percentiles(values):
    if not values:
        return None
    values = sorted(values)
    rank = (len(values) - 1) * 0.95
    lo = int(rank)
    hi = min(lo + 1, len(values) - 1)
    return {"p50": statistics.median(values), "p95": values[lo] +
            (rank - lo) * (values[hi] - values[lo]), "max": values[-1]}


def summarize(root, case, mode, agents, activation):
    with (case / "requests.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    good = [row for row in rows if row["status"] == "ok"]
    work = sorted([int(row["agent_id"]), int(row["turn"]),
                   row["prompt_tokens"], row["completion_tokens"]] for row in good)
    wall = max((float(row["finished_s"]) for row in rows), default=0)
    output = sum(int(row["completion_tokens"] or 0) for row in good)
    reference = root / "work_reference.json"
    complete = len(rows) == len(good) == 4 * agents
    known_work = complete and all(row[2] and row[3] for row in work)
    if not reference.exists() and known_work:
        reference.write_text(json.dumps(work) + "\n")
    same_work = known_work and work == json.loads(reference.read_text())
    before = json.loads((case / "after_warmup.json").read_text())["internal_states"][0]["directkv"]
    after = json.loads((case / "server_info.json").read_text())["internal_states"][0]["directkv"]
    counters = {key: after[key] - before.get(key, 0) for key in after
                if key.startswith(("agos_", "selected_", "readmitted_", "sdpa_", "triton_",
                                   "prefix_copy_", "prefill_"))
                or key in ("gpu_to_cpu_bytes", "cpu_to_gpu_bytes", "deferred_admission")}
    run_id = (case / "run_id.txt").read_text().strip()
    records = []
    for line in (case / "server.log").read_text().splitlines():
        if "AgOS {" not in line:
            continue
        try:
            record = json.loads(line.split("AgOS ", 1)[1])
        except ValueError:
            continue
        if record.get("run_id") == run_id:
            records.append(record)
    with (case / "policy.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    applied_starts = [r for r in records if r["stage"] == "tool_event_received"
                      and r["event"] == "tool_start" and r["outcome"] == "applied"]
    reclaimed = counters.get("agos_reclaimed_slots", 0)
    heuristic = counters.get("agos_heuristic_directkv_admissions", 0)
    problems = []
    if not complete:
        problems.append("incomplete requests")
    if not same_work:
        problems.append("prompt/completion token work missing or different")
    if activation != "before":
        problems.append("activation smoke not run in this comparison")
    if mode != "capacity":
        if len(applied_starts) != 3 * agents:
            problems.append("missing applied scheduler tool-start records")
        if not reclaimed or not any(r["stage"] == "offload_complete" and r["reclaimed"] > 0
                                    for r in records):
            problems.append("no observed proactive reclamation")
    if mode == "tool_aware" and (not heuristic or not any(
        r["stage"] == "select" and r["reason"] == "tool_heuristic" for r in records
    )):
        problems.append("no observed heuristic admission")

    by_agent = {}
    for row in good:
        by_agent.setdefault(row["agent_id"], []).append(row)
    summary = {
        "run_id": run_id, "mode": mode, "directory": case.name,
        "successful": len(good), "failed": len(rows) - len(good), "missing": max(0, 4 * agents - len(rows)),
        "wall_s": wall, "completed_requests_per_s": len(good) / wall if wall else 0,
        "output_tokens": output, "output_tokens_per_s": output / wall if wall else 0,
        "prompt_tokens": sum(int(row["prompt_tokens"] or 0) for row in good),
        "cached_tokens": sum(int(row["cached_tokens"] or 0) for row in good),
        "ttft_s": percentiles([float(row["ttft_s"]) for row in good if row["ttft_s"]]),
        "request_s": percentiles([float(row["request_s"]) for row in good if row["request_s"]]),
        "agent_completion_s": percentiles([max(float(row["finished_s"]) for row in turns) -
                                           min(float(row["started_s"]) for row in turns)
                                           for turns in by_agent.values() if len(turns) == 4]),
        "queue_age_at_admission_s": percentiles([r["queue_age_s"] for r in records
                                                 if r["stage"] == "admission" and
                                                 r["queue_age_s"] is not None]),
        "applied_tool_starts_logged": len(applied_starts),
        "counters_after_warmup": counters, "policy_claim_blockers": problems,
    }
    (case / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (root / "summary.jsonl").open("a") as stream:
        stream.write(json.dumps(summary) + "\n")
    by_mode = {}
    for line in (root / "summary.jsonl").read_text().splitlines():
        result = json.loads(line)
        by_mode.setdefault(result["mode"], []).append(result)
    variability = {}
    for name, results in by_mode.items():
        values = [result["completed_requests_per_s"] for result in results]
        variability[name] = {
            "runs": len(values), "runs_with_policy_claim_blockers": sum(
                bool(result["policy_claim_blockers"]) for result in results),
            "observed_median": statistics.median(values),
            "observed_min": min(values), "observed_max": max(values),
        }
    (root / "requests_per_s_variability.json").write_text(json.dumps(variability, indent=2) + "\n")
    if problems:
        print(f"{run_id}: INVALID for a policy-benefit claim ({', '.join(problems)})")
    if not complete:
        raise SystemExit(f"{run_id}: incomplete benchmark, see {case / 'summary.json'}")


if __name__ == "__main__":
    root, case, mode, agents, activation = sys.argv[1:]
    summarize(Path(root), Path(case), mode, int(agents), activation)
