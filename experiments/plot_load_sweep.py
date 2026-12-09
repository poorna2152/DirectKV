"""Latency against arrival rate, across several trace studies.

Each nocache trace study replays one arrival rate (TRACE_RATE). Give this
script the studies of a load sweep; it reads each study's
exp1_trace_nocache/analysis/cases.csv and run.txt and plots every metric
against the rate, one line per system and GPU budget.

    python3 experiments/plot_load_sweep.py OUT_DIR STUDY [STUDY ...]
"""
import sys
from pathlib import Path

import pandas as pd

import plotstyle as ps
from plotstyle import plt

METRICS = [
    ("ttft_t2_p50_s", "Turn-2 time to first token, median (s)"),
    ("ttft_p95_s", "Time to first token, p95 (s)"),
    ("latency_p50_s", "Request latency, median (s)"),
    ("latency_p95_s", "Request latency, p95 (s)"),
    ("output_tokens_per_s", "Output throughput (tokens/s)"),
    ("tpot_mean_ms", "Time per output token, mean (ms)"),
]


def settings(study):
    path = study / "exp1_trace_nocache" / "run.txt"
    pairs = (line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)
    return dict(pairs)


def load(studies):
    frames = []
    for study in studies:
        cases = study / "exp1_trace_nocache" / "analysis" / "cases.csv"
        if not cases.exists():
            print(f"skip {study}: no analysis (run analyze_traces.py first)")
            continue
        df = pd.read_csv(cases)
        info = settings(study)
        df["rate"] = float(info.get("rate", "nan"))
        df["output_len"] = info.get("output_tokens", "?")
        df["cost_aware"] = info.get("cost_aware", "0")
        df["study"] = study.name
        frames.append(df[df["status"] == "ok"])
    if not frames:
        sys.exit("No analyzed studies")
    df = pd.concat(frames, ignore_index=True)
    if df["output_len"].nunique() > 1 or df["cost_aware"].nunique() > 1:
        print("warning: studies differ in output length or cost_aware; lines mix settings")
    return df


def main():
    out = Path(sys.argv[1])
    studies = [Path(p) for p in sys.argv[2:]]
    df = load(studies)
    budgets = sorted(df[df["backend"] != "directkv"]["budget"].unique())
    tight = budgets[0]
    writer = ps.FigureWriter(out)
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), constrained_layout=True)
    for ax, (metric, title) in zip(axes.flat, METRICS):
        for backend in ("triton", "adaptive"):
            for budget in budgets:
                part = df[(df["backend"] == backend) & (df["budget"] == budget)].groupby("rate")[metric].mean()
                if part.empty:
                    continue
                ample = budget != tight  # ample memory: dashed reference line
                ax.plot(list(part.index), list(part.values), color=ps.COLOR[backend],
                        marker=ps.MARKER[backend], linestyle="--" if ample else "-",
                        alpha=0.6 if ample else 1.0, markeredgecolor="white",
                        label=f"{ps.LABEL[backend]}, {budget} tok GPU KV")
        part = df[df["backend"] == "directkv"].groupby("rate")[metric].mean()
        if not part.empty:
            ax.plot(list(part.index), list(part.values), color=ps.COLOR["directkv"],
                    marker=ps.MARKER["directkv"], markeredgecolor="white",
                    label=f"{ps.LABEL['directkv']}, no GPU KV")
        ax.set_title(title)
        ax.set_xlabel("Arrival rate (sessions/s)")
        ax.set_xticks(sorted(df["rate"].unique()))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    writer.save(fig, "load_sweep", f"metrics against arrival rate; solid = tightest budget ({tight} tokens), "
                                   "dashed = larger budgets")
    table = df.pivot_table(index=["rate"], columns=["backend", "budget"],
                           values=["ttft_t2_p50_s", "latency_p50_s", "latency_p95_s"], aggfunc="mean")
    table.round(3).to_csv(out / "load_sweep.csv")
    writer.index("Load sweep", "Studies: " + ", ".join(sorted(df["study"].unique())))


if __name__ == "__main__":
    main()
