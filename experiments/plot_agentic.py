#!/usr/bin/env python3
"""Figures for the agentic workload: experiment 1b (prefix cache off) and 3 (on).

Reads <results>/analysis/*.csv written by analyze_agentic.py.
Usage: python3 plot_agentic.py <results_dir> [--high BUDGET] [--normal BUDGET]

Writes PDF + PNG files to <results>/plots/ and an index (plots/README.md).
Each system keeps one color and one marker in every figure; every panel has a
single y-axis; series are named in a legend and, where there are few, at the
line ends as well, so identity never depends on color alone.
"""
import argparse
import csv
import math
from pathlib import Path

import pandas as pd

import plotstyle as ps
from plotstyle import (COLOR, CPU_TIER, GPU_TIER, GRID, LABEL, MARKER, TEXT, TEXT_2,
                       budget_axis, plt)

SYSTEMS = ["triton", "capacity", "tool_offload", "tool_aware", "directkv"]
writer = None


def save(fig, out, name, caption):
    writer.save(fig, name, caption)


def aggregate(df, keys, metric):
    """Mean with min/max across repeats, completed cases only."""
    ok = df[(df["status"] == "ok") & df[metric].notna()]
    g = ok.groupby(keys)[metric]
    return pd.DataFrame({"mean": g.mean(), "lo": g.min(), "hi": g.max(), "n": g.count()}).reset_index()


def system_lines(ax, df, x, metric, systems=SYSTEMS, label_ends=True, fmt_failed=True):
    agg = aggregate(df, [x, "system"], metric)
    for system in systems:
        part = agg[agg["system"] == system].sort_values(x)
        if part.empty:
            continue
        if system == "directkv" and x == "budget":
            # Fixed DirectKV ignores the GPU budget: draw its single run as a reference line.
            value = part["mean"].iloc[-1]
            ax.axhline(value, color=COLOR[system], linestyle="--", linewidth=1.2, label=LABEL[system], zorder=2)
            ax.annotate("DirectKV", (1.0, value), xycoords=("axes fraction", "data"), xytext=(2, 0),
                        textcoords="offset points", va="center", fontsize=7, color=TEXT_2)
            continue
        yerr = [part["mean"] - part["lo"], part["hi"] - part["mean"]]
        ax.errorbar(part[x], part["mean"], yerr=yerr if (part["n"] > 1).any() else None,
                    color=COLOR[system], marker=MARKER[system], label=LABEL[system],
                    capsize=2, elinewidth=0.8, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        if label_ends:
            last = part.iloc[-1]
            ax.annotate(LABEL[system].split(" ")[0], (last[x], last["mean"]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=7, color=TEXT_2)
    if fmt_failed:
        failed = df[(df["status"] != "ok") & df["system"].isin(systems)]
        for _, row in failed.drop_duplicates([x, "system"]).iterrows():
            ax.annotate("✕ failed", (row[x], 1.0), xycoords=("data", "axes fraction"),
                        ha="center", va="top", fontsize=7, color=COLOR[row["system"]])


def fig_vs_budget(df, out, agents, budgets, token_gb, metrics, name, caption, title):
    sub = df[(df["agents"] == agents) & df["budget"].isin(budgets)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.3 * len(metrics), 2.9))
    for ax, (metric, ylabel) in zip(axes, metrics):
        system_lines(ax, sub, "budget", metric)
        budget_axis(ax, budgets, token_gb)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out, name, caption)


def fig_memory_usage(df, out, agents, high, normal):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=False)
    for ax, budget, tag in ((axes[0], high, "High pressure"), (axes[1], normal, "Normal pressure")):
        sub = df[(df["agents"] == agents) & (df["budget"] == budget) & (df["status"] == "ok")]
        gpu = sub.groupby("system")["gpu_kv_gb_mean"].mean()
        cpu = sub.groupby("system")["cpu_kv_gb_mean"].mean()
        present = [s for s in SYSTEMS if s in gpu.index]
        xs = range(len(present))
        w = 0.36
        ax.bar([x - w / 2 - 0.01 for x in xs], [gpu[s] for s in present], w, color=GPU_TIER, label="GPU KV")
        ax.bar([x + w / 2 + 0.01 for x in xs], [cpu.get(s, 0) for s in present], w, color=CPU_TIER, label="CPU KV")
        ceiling = sub["gpu_capacity_gb"].dropna()
        if not ceiling.empty:
            ax.axhline(ceiling.iloc[0], color=TEXT_2, linestyle="--", linewidth=1)
            ax.annotate("GPU KV budget", (len(present) - 0.5, ceiling.iloc[0]), xytext=(0, 3),
                        textcoords="offset points", ha="right", fontsize=7, color=TEXT_2)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([LABEL[s].replace(" (", "\n(") for s in present], fontsize=7.5)
        ax.set_title(f"{tag}: budget {budget} tokens", loc="left")
        ax.set_ylabel("Average KV memory (GB)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, out, "fig3_memory_usage",
         f"Average KV-cache memory on GPU and CPU during the replay ({agents} agents), "
         f"at high pressure (budget {high}) and normal pressure (budget {normal}).")


def fig_timeline(df, timelines, tools, out, agents, budget, name, tag):
    cases = df[(df["agents"] == agents) & (df["budget"] == budget) & (df["status"] == "ok")]
    cases = cases.sort_values("repeat").drop_duplicates("system")
    present = [s for s in SYSTEMS if s in set(cases["system"])]
    if not present:
        return
    fig, axes = plt.subplots(2, len(present), figsize=(2.6 * len(present), 4.2), sharex="col",
                             gridspec_kw={"height_ratios": [2.2, 1]}, squeeze=False)
    kv_top = max(1, timelines[timelines["case"].isin(cases["case"])][["gpu_kv_tokens", "cpu_kv_tokens", "gpu_capacity_tokens"]].max().max())
    tool_top = max(1, tools[tools["case"].isin(cases["case"])]["agents_in_tool"].max())
    for col, system in enumerate(present):
        case = cases[cases["system"] == system]["case"].iloc[0]
        t = timelines[timelines["case"] == case]
        ax = axes[0][col]
        ax.fill_between(t["t"], t["gpu_kv_tokens"], step="post", color=COLOR[system], alpha=0.35, linewidth=0)
        ax.step(t["t"], t["gpu_kv_tokens"], where="post", color=COLOR[system], label="GPU KV (resident)")
        if t["cpu_kv_tokens"].max() > 0:
            ax.step(t["t"], t["cpu_kv_tokens"], where="post", color=TEXT_2, linestyle="--", linewidth=1.2,
                    label="CPU KV (valid)")
        ax.axhline(t["gpu_capacity_tokens"].iloc[0], color=TEXT, linestyle=":", linewidth=1, label="GPU KV budget")
        ax.set_title(LABEL[system], loc="left")
        ax.set_ylim(0, kv_top * 1.08)
        if col == 0:
            ax.set_ylabel("KV tokens")
            ax.legend(frameon=False, fontsize=7, loc="upper left")
        tl = tools[tools["case"] == case]
        bx = axes[1][col]
        bx.step(tl["t"], tl["agents_in_tool"], where="post", color=TEXT_2, linewidth=1.2)
        bx.fill_between(tl["t"], tl["agents_in_tool"], step="post", color=TEXT_2, alpha=0.15, linewidth=0)
        bx.set_ylim(0, tool_top * 1.15)
        bx.set_xlabel("Time since replay start (s)")
        if col == 0:
            bx.set_ylabel("Agents in a tool")
    fig.suptitle(f"KV occupancy over time, {tag} (budget {budget} tokens, {agents} agents)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out, name,
         f"GPU-resident and CPU-valid KV tokens over time at {tag} (budget {budget}, {agents} agents), "
         "with the number of agents waiting on a tool below. For Triton, GPU KV includes the radix cache.")


def fig_data_movement(df, out, agents, budgets, token_gb):
    sub = df[(df["agents"] == agents) & df["budget"].isin(budgets)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    adaptive = [s for s in SYSTEMS if s not in ("triton", "directkv")]
    system_lines(axes[0], sub, "budget", "h2d_gb", adaptive)
    axes[0].set_ylabel("CPU → GPU (GB)")
    system_lines(axes[1], sub, "budget", "d2h_gb", adaptive)
    axes[1].set_ylabel("GPU → CPU (GB)")
    sub = sub.assign(recomputed_k=sub["recomputed_prefill_tokens"] / 1000)
    system_lines(axes[2], sub, "budget", "recomputed_k")
    axes[2].set_ylabel("Prefill tokens computed (thousands)")
    for ax in axes:
        budget_axis(ax, budgets, token_gb)
        ax.set_ylim(bottom=0)
    axes[2].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, out, "fig5_data_movement",
         "KV data moved between CPU and GPU (adaptive systems) and prefill tokens that had to be "
         "computed because they were not served from the prefix cache (all systems).")


def fig_backend_mix(df, out, agents, budgets):
    sub = df[(df["agents"] == agents) & df["budget"].isin(budgets) & (df["status"] == "ok")]
    adaptive = [s for s in SYSTEMS if s not in ("triton", "directkv") and s in set(sub["system"])]
    if not adaptive:
        return
    fig, axes = plt.subplots(1, len(adaptive), figsize=(3.0 * len(adaptive), 2.8), sharey=True, squeeze=False)
    for ax, system in zip(axes[0], adaptive):
        part = sub[sub["system"] == system].groupby("budget")[["selected_triton", "selected_directkv", "heuristic_directkv"]].mean()
        part = part.reindex([b for b in budgets if b in part.index])
        total = part["selected_triton"] + part["selected_directkv"]
        triton = part["selected_triton"] / total
        heur = part["heuristic_directkv"].clip(upper=part["selected_directkv"]) / total
        dkv = part["selected_directkv"] / total - heur
        xs = range(len(part))
        ax.bar(xs, triton, 0.7, color=GPU_TIER, label="Triton (GPU KV)")
        ax.bar(xs, dkv, 0.7, bottom=triton + 0.005, color=CPU_TIER, label="DirectKV (capacity)")
        ax.bar(xs, heur, 0.7, bottom=triton + dkv + 0.01, color=CPU_TIER, hatch="////",
               edgecolor="white", linewidth=0, label="DirectKV (tool heuristic)")
        ax.set_xticks(list(xs))
        ax.set_xticklabels([str(b) for b in part.index], fontsize=7.5)
        ax.set_xlabel("GPU KV budget (tokens)")
        ax.set_title(LABEL[system], loc="left")
        ax.set_ylim(0, 1.05)
    axes[0][0].set_ylabel("Share of admissions")
    handles, labels = axes[0][-1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, out, "fig6_backend_mix",
         "Which attention backend each adaptive policy chose per request, by GPU KV budget: "
         "Triton when the KV fits on the GPU, DirectKV from CPU memory otherwise, and DirectKV "
         "chosen by the tool-aware heuristic even though Triton would fit.")


def fig_load(df, out, budget, agents_list):
    sub = df[(df["budget"] == budget) & df["agents"].isin(agents_list)]
    if sub["agents"].nunique() < 2:
        return
    metrics = [("ttft_return_p50_s", "Return-turn TTFT p50 (s)"), ("tpot_mean_ms", "Per-token latency (ms)"),
               ("agent_completion_p50_s", "Agent completion p50 (s)")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    for ax, (metric, ylabel) in zip(axes, metrics):
        system_lines(ax, sub, "agents", metric)
        ax.set_xticks(sorted(sub["agents"].unique()))
        ax.set_xlabel("Concurrent agents")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle(f"Scaling the number of agents at budget {budget} tokens", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out, "fig7_load_sweep",
         f"Latency and agent completion time as concurrency grows, at a fixed GPU KV budget of {budget} tokens.")


def fig_cdf(df, root, out, agents, high, normal):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, budget, tag in ((axes[0], high, "High pressure"), (axes[1], normal, "Normal pressure")):
        cases = df[(df["agents"] == agents) & (df["budget"] == budget) & (df["status"] == "ok")]
        for system in SYSTEMS:
            values = []
            for case in cases[cases["system"] == system]["case"]:
                with (root / case / "requests.csv").open() as stream:
                    values += [float(r["ttft_s"]) for r in csv.DictReader(stream)
                               if r["status"] == "ok" and r["turn"] != "0"]
            if not values:
                continue
            values.sort()
            ys = [(i + 1) / len(values) for i in range(len(values))]
            ax.step(values, ys, where="post", color=COLOR[system], label=LABEL[system])
            ax.plot(values[len(values) // 2], ys[len(values) // 2], MARKER[system], color=COLOR[system],
                    markeredgecolor="white", markeredgewidth=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("TTFT after a tool call (s, log)")
        ax.set_title(f"{tag}: budget {budget} tokens", loc="left")
        ax.grid(True, axis="x", color=GRID)
    axes[0].set_ylabel("Fraction of requests")
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, out, "fig8_return_ttft_cdf",
         "Distribution of time to first token for requests that return after a tool call "
         "(marker = median), at high and normal pressure.")


def read_run(root):
    settings = {}
    path = root / "run.txt"
    if path.exists():
        for line in path.read_text().splitlines():
            key, _, value = line.partition("=")
            settings[key] = value
    return settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results")
    parser.add_argument("--high", type=int, help="budget shown as high pressure (default: load budget or smallest)")
    parser.add_argument("--normal", type=int, help="budget shown as normal pressure (default: largest)")
    args = parser.parse_args()
    root = Path(args.results)
    global writer
    out = root / "plots"
    writer = ps.FigureWriter(out)
    df = pd.read_csv(root / "analysis" / "cases.csv")
    timelines = pd.read_csv(root / "analysis" / "timelines.csv")
    tools = pd.read_csv(root / "analysis" / "tool_activity.csv")
    settings = read_run(root)
    agents = int(settings.get("agents") or df["agents"].mode().iloc[0])
    budgets = sorted(df[df["agents"] == agents]["budget"].unique().tolist())
    load_budget = int(settings.get("load_budget") or budgets[0])
    high = args.high or (load_budget if load_budget in budgets else budgets[0])
    normal = args.normal or budgets[-1]
    token_gb = (df["gpu_capacity_gb"] / df["gpu_capacity_tokens"]).dropna()
    token_gb = token_gb.iloc[0] if not token_gb.empty else 524_288 / 1e9

    fig_vs_budget(df, out, agents, budgets, token_gb,
                  [("ttft_return_p50_s", "Return-turn TTFT p50 (s)"), ("tpot_mean_ms", "Per-token latency (ms)"),
                   ("request_p95_s", "Request latency p95 (s)")],
                  "fig1_latency_vs_budget",
                  f"Latency as GPU memory pressure rises ({agents} agents). Smaller budgets mean higher pressure.",
                  f"Latency vs GPU KV budget ({agents} agents)")
    fig_vs_budget(df, out, agents, budgets, token_gb,
                  [("output_tokens_per_s", "Output tokens / s"), ("agent_completion_p50_s", "Agent completion p50 (s)"),
                   ("waiting_reqs_mean", "Mean queued requests")],
                  "fig2_throughput_vs_budget",
                  f"Throughput, agent completion time and queueing as GPU memory pressure rises ({agents} agents).",
                  f"Throughput and queueing vs GPU KV budget ({agents} agents)")
    fig_memory_usage(df, out, agents, high, normal)
    fig_timeline(df, timelines, tools, out, agents, high, "fig4a_memory_timeline_high", "high pressure")
    fig_timeline(df, timelines, tools, out, agents, normal, "fig4b_memory_timeline_normal", "normal pressure")
    fig_data_movement(df, out, agents, budgets, token_gb)
    fig_backend_mix(df, out, agents, budgets)
    fig_load(df, out, load_budget, sorted(df[df["budget"] == load_budget]["agents"].unique().tolist()))
    fig_cdf(df, root, out, agents, high, normal)

    cache = next((l.split("=", 1)[1] for l in (root / "run.txt").read_text().splitlines()
                  if l.startswith("prefix_cache=")), "on") if (root / "run.txt").exists() else "on"
    writer.index(f"Agentic workload, prefix cache {cache} "
                 f"(experiment {'3' if cache == 'on' else '1'})",
                 f"Main sweep: {agents} agents, budgets {budgets}; high pressure = {high}, "
                 f"normal = {normal}. Systems present: {', '.join(sorted(set(df['system'])))}.")


if __name__ == "__main__":
    main()
