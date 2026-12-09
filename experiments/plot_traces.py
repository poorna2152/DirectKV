#!/usr/bin/env python3
"""Figures for experiments 1 and 2 (reads <experiment_dir>/analysis/*.csv).

Usage: python3 plot_traces.py <study>/exp1_pressure_nocache
       python3 plot_traces.py <study>/exp2_prefix
The experiment is read from run.txt; figures go to <experiment_dir>/plots/.
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

import plotstyle as ps
from plotstyle import (COLOR, CONDITION, CPU_TIER, GPU_TIER, GRID, LABEL, MARKER, TEXT_2,
                       budget_axis, plt)

BACKENDS = ["triton", "adaptive", "directkv"]
CONDITIONS = ["cache off", "cache on, no reuse", "cache on, reuse"]


def agg(df, keys, metric):
    g = df.groupby(keys)[metric]
    return g.agg(["mean", "min", "max", "count"]).reset_index()


def backend_lines(ax, df, metric, budgets):
    """Triton and adaptive across budgets; fixed DirectKV as a dashed reference line."""
    for backend in BACKENDS:
        part = agg(df[df["backend"] == backend], ["budget"], metric).sort_values("budget")
        part = part.dropna(subset=["mean"])
        if part.empty:
            continue
        if backend == "directkv":
            value = part["mean"].iloc[-1]
            ax.axhline(value, color=COLOR[backend], linestyle="--", linewidth=1.2, label=LABEL[backend])
            continue
        ps.line(ax, part["budget"].tolist(), part["mean"].tolist(), backend,
                part["min"].tolist(), part["max"].tolist(), label_end=False)
    failed = df[df["status"] != "ok"]
    for _, row in failed.drop_duplicates(["budget", "backend"]).iterrows():
        if row["budget"] in budgets:
            ax.annotate("✕", (row["budget"], 1.0), xycoords=("data", "axes fraction"), ha="center",
                        va="top", fontsize=8, color=COLOR.get(row["backend"], TEXT_2))


# ---------------------------------------------------------------- experiment 1
def exp1(df, timelines, writer, settings):
    budgets = sorted(df[df["backend"] != "directkv"]["budget"].unique().tolist())
    if not budgets:
        print("No Triton or adaptive trials to plot against GPU budget; see analysis/summary.md")
        return
    token_gb = df["token_gb"].dropna().iloc[0] if "token_gb" in df and df["token_gb"].notna().any() else 524288 / 1e9
    panels = [("ttft_t2_p50_s", "Turn-2 TTFT p50 (s)"), ("ttft_p95_s", "TTFT p95 (s)"),
              ("tpot_mean_ms", "Mean TPOT (ms)"), ("latency_p95_s", "Request latency p95 (s)")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for ax, (metric, label) in zip(axes, panels):
        backend_lines(ax, df, metric, budgets)
        budget_axis(ax, budgets, token_gb)
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper right", ncol=len(labels), bbox_to_anchor=(1, 1.02))
    fig.suptitle("Latency vs GPU KV budget, prefix cache off (left = high pressure)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    writer.save(fig, "fig1_latency_vs_budget",
                "Latency as the GPU KV budget shrinks, with no prefix reuse. Triton holds all KV in the "
                "budget, so it queues requests under pressure; adaptive (capacity) sends requests that do "
                "not fit to DirectKV. Dashed: fixed DirectKV (budget-independent).")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3))
    for ax, (metric, label) in zip(axes, [("output_tokens_per_s", "Output tokens/s"),
                                         ("waiting_reqs_mean", "Mean queued requests")]):
        if metric in df:
            backend_lines(ax, df, metric, budgets)
        budget_axis(ax, budgets, token_gb)
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    writer.save(fig, "fig2_throughput_and_queue",
                "Throughput and average admission queue length vs GPU KV budget.")

    memory_bars(df, writer, budgets, "fig3_memory_usage",
                "Average KV memory held during the replay, split into GPU (dark) and pinned CPU (light), "
                "with each budget's GPU ceiling marked. Adaptive keeps GPU use within the budget and "
                "spills the rest to CPU memory.")

    sub = df[(df["backend"] == "adaptive")]
    if {"admitted_triton", "admitted_directkv"} <= set(sub.columns) and not sub.empty:
        part = sub.groupby("budget")[["admitted_triton", "admitted_directkv"]].mean().sort_index()
        total = part.sum(axis=1).replace(0, math.nan)
        xs = range(len(part))
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
        tri, dkv = part["admitted_triton"] / total, part["admitted_directkv"] / total
        ax.bar(xs, tri, 0.6, color=GPU_TIER, label="Triton (GPU KV)")
        ax.bar(xs, dkv, 0.6, bottom=tri + 0.006, color=CPU_TIER, label="DirectKV (CPU KV)")
        ax.set_xticks(list(xs))
        ax.set_xticklabels([str(b) for b in part.index])
        ax.set_xlabel("GPU KV budget (tokens)")
        ax.set_ylabel("Share of admitted requests")
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False, loc="upper left", fontsize=7)
        fig.tight_layout()
        writer.save(fig, "fig4_backend_mix",
                    "Which path the adaptive capacity policy chose for each request, by GPU KV budget.")

    timeline_figure(df, timelines, writer, min(budgets), "fig5_memory_timeline",
                    f"GPU and CPU KV tokens over time at the tightest budget ({min(budgets)} tokens).")


def memory_bars(df, writer, budgets, name, caption, group="backend", order=BACKENDS):
    if "gpu_kv_gb_mean" not in df:
        return
    rows = [(b, g) for b in budgets for g in order if not df[(df["budget"] == b) & (df[group] == g)].empty]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(max(5, 0.55 * len(rows) + 1.5), 3.2))
    xs, labels, last_budget, x = [], [], None, 0.0
    for b, g in rows:
        if last_budget is not None and b != last_budget:
            x += 0.6
        part = df[(df["budget"] == b) & (df[group] == g)]
        gpu, cpu = part["gpu_kv_gb_mean"].mean(), part["cpu_kv_gb_mean"].mean()
        ax.bar(x, gpu, 0.8, color=GPU_TIER, label="GPU KV" if not xs else None)
        ax.bar(x, cpu, 0.8, bottom=gpu + 0.01, color=CPU_TIER, label="CPU KV (pinned)" if not xs else None)
        if group == "backend" and g != "directkv":
            ceiling = part["gpu_budget_gb"].mean()
            ax.plot([x - 0.4, x + 0.4], [ceiling, ceiling], color=TEXT_2, linewidth=1, linestyle=":",
                    label="GPU budget" if b == rows[0][0] and g == rows[0][1] else None)
        xs.append(x)
        labels.append(f"{g if group == 'backend' else g.replace(', ', chr(10))}\n{b}")
        last_budget, x = b, x + 1
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylabel("Mean KV memory (GB)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    writer.save(fig, name, caption)


def timeline_figure(df, timelines, writer, budget, name, caption):
    if timelines.empty:
        return
    picks = []
    for backend in BACKENDS:
        part = df[(df["backend"] == backend) & (df["status"] == "ok")]
        part = part[part["budget"] == budget] if backend != "directkv" else part
        if not part.empty:
            picks.append((backend, part.iloc[0]["trial_dir"]))
    if not picks:
        return
    fig, axes = plt.subplots(1, len(picks), figsize=(3.4 * len(picks), 2.8), sharey=True, squeeze=False)
    for ax, (backend, trial) in zip(axes[0], picks):
        t = timelines[timelines["trial_dir"] == trial].sort_values("t")
        ax.fill_between(t["t"], 0, t["gpu_kv_tokens"], color=GPU_TIER, step="post", label="GPU KV", linewidth=0)
        ax.fill_between(t["t"], t["gpu_kv_tokens"], t["gpu_kv_tokens"] + t["cpu_kv_tokens"],
                        color=CPU_TIER, step="post", label="CPU KV", linewidth=0)
        if backend != "directkv":
            ax.axhline(budget, color=TEXT_2, linestyle=":", linewidth=1, label="GPU budget")
        ax.set_title(LABEL[backend], loc="left")
        ax.set_xlabel("Time (s)")
    axes[0][0].set_ylabel("KV tokens")
    axes[0][0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    writer.save(fig, name, caption)


# ---------------------------------------------------------------- experiment 2
def grouped_bars(ax, df, metric, budget, scale=1.0):
    """x = backend, one bar per prefix condition (ordinal blue ramp)."""
    width = 0.26
    present = [b for b in BACKENDS if not df[(df["backend"] == b) & (df["budget"] == budget)].empty]
    for i, cond in enumerate(CONDITIONS):
        for j, backend in enumerate(present):
            part = df[(df["backend"] == backend) & (df["budget"] == budget) & (df["condition"] == cond)]
            values = part[metric].dropna() * scale
            if values.empty:
                continue
            x = j + (i - 1) * (width + 0.02)
            ax.bar(x, values.mean(), width, color=CONDITION[cond], label=cond if j == 0 or
                   cond not in ax.get_legend_handles_labels()[1] else None)
            if len(values) > 1:
                ax.errorbar(x, values.mean(), yerr=[[values.mean() - values.min()], [values.max() - values.mean()]],
                            color=TEXT_2, capsize=2, linewidth=0.8)
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([LABEL[b].replace(" (", "\n(") for b in present], fontsize=7.5)
    ax.grid(True, axis="y", color=GRID)


def condition_memory(df, writer, budgets):
    """One panel per budget; bars grouped by backend, one per condition."""
    if "gpu_kv_gb_mean" not in df:
        return
    short = {"cache off": "off", "cache on, no reuse": "no reuse", "cache on, reuse": "reuse"}
    fig, axes = plt.subplots(1, len(budgets), figsize=(4.4 * len(budgets), 3.2), sharey=True, squeeze=False)
    for ax, budget in zip(axes[0], budgets):
        x, ticks, labels, first = 0.0, [], [], True
        for backend in BACKENDS:
            start = x
            for cond in CONDITIONS:
                part = df[(df["backend"] == backend) & (df["budget"] == budget) & (df["condition"] == cond)]
                if part.empty:
                    continue
                gpu, cpu = part["gpu_kv_gb_mean"].mean(), part["cpu_kv_gb_mean"].mean()
                ax.bar(x, gpu, 0.8, color=GPU_TIER, label="GPU KV" if first else None)
                ax.bar(x, cpu, 0.8, bottom=gpu + 0.01, color=CPU_TIER, label="CPU KV (pinned)" if first else None)
                first = False
                ticks.append(x)
                labels.append(short[cond])
                x += 1
            if x > start:
                ax.text((start + x - 1) / 2, -0.2, LABEL[backend].split(" (")[0], transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=8, color=TEXT_2)
                x += 0.7
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontsize=7, rotation=0)
        ax.set_title(f"GPU KV budget {budget} tokens", loc="left")
    axes[0][0].set_ylabel("Mean KV memory (GB)")
    axes[0][0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    writer.save(fig, "fig3_memory_by_condition",
                "Average KV memory per backend and prefix-cache condition (off / on with the no-reuse trace / "
                "on with the reuse trace). The cache keeps finished turns' KV for reuse; DirectKV and adaptive "
                "keep that retained KV in pinned CPU memory instead of the GPU.")


def exp2(df, timelines, writer, settings, root):
    budgets = sorted(df["budget"].unique().tolist())
    panels = [("ttft_t2_p50_s", "Turn-2 TTFT p50 (s)", 1), ("computed_prefill_tokens", "Prefill tokens computed (k)", 1e-3),
              ("output_tokens_per_s", "Output tokens/s", 1), ("latency_p95_s", "Request latency p95 (s)", 1)]
    for budget in budgets:
        fig, axes = plt.subplots(1, 4, figsize=(13, 3))
        for ax, (metric, label, scale) in zip(axes, panels):
            grouped_bars(ax, df, metric, budget, scale)
            ax.set_ylabel(label)
        handles, labels = axes[0].get_legend_handles_labels()
        seen = dict(zip(labels, handles))
        keep = [c for c in CONDITIONS if c in seen]
        fig.legend([seen[c] for c in keep], keep, frameon=False, loc="upper right", ncol=3,
                   bbox_to_anchor=(1, 1.02))
        fig.suptitle(f"Prefix-cache benefit at GPU KV budget {budget} tokens", x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        writer.save(fig, f"fig1_prefix_benefit_b{budget}",
                    f"Effect of the prefix cache at a {budget}-token GPU budget. 'cache off' disables the "
                    "radix cache; 'cache on, no reuse' replays the matched control trace (same lengths and "
                    "timing, turn 2 shares no prefix), isolating the cache's overhead; 'cache on, reuse' "
                    "replays the trace where turn 2 extends turn 1. Adaptive cannot run with the cache off.")

    # Speed-up of reuse over cache-off (fixed backends) and over no-reuse (all backends).
    rows = []
    for (backend, budget), part in df.groupby(["backend", "budget"]):
        m = part.groupby("condition")["ttft_t2_p50_s"].mean()
        for base in ("cache off", "cache on, no reuse"):
            if "cache on, reuse" in m and base in m and m["cache on, reuse"] > 0:
                rows.append({"backend": backend, "budget": budget, "base": base,
                             "speedup": m[base] / m["cache on, reuse"]})
    if rows:
        sp = pd.DataFrame(rows)
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
        for ax, base in zip(axes, ("cache off", "cache on, no reuse")):
            part = sp[sp["base"] == base]
            for backend in BACKENDS:
                b = part[part["backend"] == backend].sort_values("budget")
                if not b.empty:
                    ps.line(ax, b["budget"].tolist(), b["speedup"].tolist(), backend, label_end=False)
            ax.axhline(1, color=TEXT_2, linewidth=0.8)
            ax.set_xscale("log", base=2)
            ax.set_xticks(budgets)
            ax.set_xticklabels([str(b) for b in budgets])
            ax.minorticks_off()
            ax.set_xlabel("GPU KV budget (tokens)")
            ax.set_title(f"vs {base}", loc="left")
        axes[0].set_ylabel("Turn-2 TTFT speed-up (×)")
        axes[1].legend(frameon=False, fontsize=7, loc="upper right")
        fig.tight_layout()
        writer.save(fig, "fig2_turn2_speedup",
                    "Turn-2 median TTFT speed-up from prefix reuse: against running with the cache off "
                    "(fixed backends) and against the matched no-reuse trace (all backends).")

    condition_memory(df, writer, budgets)

    # TTFT distribution of turn 2, per backend, at the largest budget.
    budget = max(budgets)
    present = [b for b in BACKENDS if not df[(df["backend"] == b) & (df["budget"] == budget)].empty]
    if present:
        fig, axes = plt.subplots(1, len(present), figsize=(3.3 * len(present), 2.8), sharey=True, squeeze=False)
        for ax, backend in zip(axes[0], present):
            for cond in CONDITIONS:
                values = []
                for trial in df[(df["backend"] == backend) & (df["budget"] == budget) & (df["condition"] == cond)]["trial_dir"]:
                    path = Path(trial) / "requests.jsonl"
                    if path.exists():
                        values += [r["ttft_s"] for r in map(json.loads, path.read_text().splitlines())
                                   if r.get("status") == "ok" and r["turn"] == 2 and r.get("ttft_s")]
                if values:
                    values.sort()
                    ys = [(i + 1) / len(values) for i in range(len(values))]
                    ax.step(values, ys, where="post", color=CONDITION[cond], label=cond)
            ax.set_xscale("log")
            ax.set_xlabel("Turn-2 TTFT (s, log)")
            ax.set_title(LABEL[backend], loc="left")
            ax.grid(True, axis="x", color=GRID)
        axes[0][0].set_ylabel("Fraction of turn-2 requests")
        axes[0][0].legend(frameon=False, fontsize=7, loc="lower right")
        fig.tight_layout()
        writer.save(fig, "fig4_turn2_ttft_cdf",
                    f"Distribution of turn-2 TTFT at a {budget}-token GPU budget, per backend and condition.")


def main():
    root = Path(sys.argv[1]).resolve()
    settings = {}
    if (root / "run.txt").exists():
        settings = dict(l.split("=", 1) for l in (root / "run.txt").read_text().splitlines() if "=" in l)
    df = pd.read_csv(root / "analysis" / "cases.csv")
    timelines = pd.read_csv(root / "analysis" / "timelines.csv")
    writer = ps.FigureWriter(root / "plots")
    experiment = settings.get("experiment", root.name)
    if experiment == "prefix_benefit":
        exp2(df, timelines, writer, settings, root)
        title = "Experiment 2: prefix-cache benefit"
    else:
        exp1(df, timelines, writer, settings)
        title = "Experiment 1: memory pressure with the prefix cache off (trace workload)"
    intro = (f"{settings.get('sessions', '?')} two-turn sessions, {settings.get('prompt_tokens', '?')}-token "
             f"prompt, {settings.get('suffix_tokens', '?')}-token turn-2 suffix, "
             f"{settings.get('output_tokens', '?')} output tokens, {settings.get('wait_s', '?')} s tool wait, "
             f"Poisson arrivals at {settings.get('rate', '?')}/s. Numbers: analysis/summary.md.")
    writer.index(title, intro)


if __name__ == "__main__":
    main()
