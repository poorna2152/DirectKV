"""Slide-ready figures for the two headline results.

    python3 experiments/plot_slides.py OUT_DIR --trace STUDY [STUDY ...] --agentic STUDY

--trace: nocache trace studies (exp1_trace_nocache). When several are given,
         a later study's (backend, budget) results replace an earlier one's,
         so a rerun of one system can be merged with the original run.
--agentic: the agent-workload study (exp3_agentic_prefix_on).

Budgets are evenly spaced on the x-axis and labelled with tokens and GB;
latency axes are logarithmic because values span 0.05 s to tens of seconds.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
import pandas as pd  # noqa: E402

# OPT-6.7B: 32 layers x 32 KV heads x 128 dims x 2 (K, V) x 2 bytes per token.
BYTES_PER_TOKEN = 32 * 32 * 128 * 2 * 2

STYLE = {
    "triton": dict(label="Triton (all KV on GPU)", color="#257de0", marker="o"),
    "adaptive": dict(label="Adaptive", color="#f47230", marker="s"),
    "capacity": dict(label="Adaptive, capacity policy", color="#f47230", marker="s"),
    "tool_aware": dict(label="Adaptive, tool-aware policy", color="#00a37a", marker="D"),
    "directkv": dict(label="DirectKV (all KV on CPU)", color="#ee7fac", marker="v"),
}

plt.rcParams.update({
    "font.family": ["Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "text.color": "#222222", "axes.labelcolor": "#333333", "axes.titlecolor": "#1a1a1a",
    "xtick.color": "#444444", "ytick.color": "#444444",
    "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 11.5,
    "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9a9a9a", "axes.grid": False,
    "grid.color": "#e3e3e3", "grid.linewidth": 0.9, "axes.axisbelow": True,
    "lines.linewidth": 2.4, "lines.markersize": 8,
    "savefig.dpi": 220, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


# Tokens one request occupies in KV memory: the trace's turn-2 request
# (1024 prompt + 64 suffix + 16 output) and a typical agent request
# (about 550 prompt + 20 output tokens).
REQUEST_TOKENS = {"trace": 1024 + 64 + 16, "agent": 573}


def budget_label(tokens, request_tokens=None):
    return f"{tokens * BYTES_PER_TOKEN / 1e9:.1f}"


def setup_budget_axis(ax, budgets, workload=None):
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([budget_label(b) for b in budgets])
    ax.set_xlim(-0.35, len(budgets) - 0.65)
    ax.set_xlabel("GPU memory available for the KV cache (GB)")
    ax.tick_params(axis="x", length=0, pad=6)


def seconds(value, _):
    return f"{value:g}"


def log_seconds(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(seconds))
    ax.yaxis.set_minor_formatter(NullFormatter())


def plot_lines(ax, df, metric, systems, budgets):
    for system in systems:
        part = df[df["system"] == system].set_index("budget")[metric]
        xs = [i for i, b in enumerate(budgets) if b in part.index]
        ys = [part[b] for b in budgets if b in part.index]
        style = STYLE[system]
        ax.plot(xs, ys, color=style["color"], marker=style["marker"], label=style["label"],
                markeredgecolor="white", markeredgewidth=1.2, zorder=3)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {out / name}.png")


def load_trace(studies):
    merged = {}
    for study in studies:
        df = pd.read_csv(Path(study) / "exp1_trace_nocache" / "analysis" / "cases.csv")
        for _, row in df[df["status"] == "ok"].iterrows():
            merged[(row["backend"], int(row["budget"]))] = row
    df = pd.DataFrame(merged.values()).rename(columns={"backend": "system"})
    df["budget"] = df["budget"].astype(int)
    return df


def trace_figures(df, out):
    main = df[df["system"] != "directkv"]
    budgets = sorted(main["budget"].unique())
    reference = df[df["system"] == "directkv"]
    panels = [
        ("ttft_t2_p50_s", "Time to first token, returning session (turn 2), median", "trace_ttft"),
        ("ttft_p95_s", "Time to first token, p95", "trace_ttft_p95"),
        ("latency_p50_s", "Request latency, median", "trace_latency"),
        ("latency_p95_s", "Request latency, p95", "trace_latency_p95"),
    ]
    for metric, title, name in panels:
        fig, ax = plt.subplots(figsize=(7.6, 4.3))
        plot_lines(ax, main, metric, ["triton", "adaptive"], budgets)
        if not reference.empty:
            value = reference[metric].iloc[0]
            style = STYLE["directkv"]
            ax.axhline(value, color=style["color"], linestyle="--", linewidth=1.8,
                       label="DirectKV (all KV on CPU, no GPU KV)")
        log_seconds(ax)
        ax.set_ylabel("seconds (log scale)")
        ax.set_title(title, loc="left", fontweight="bold")
        setup_budget_axis(ax, budgets, "trace")
        ax.legend(frameon=False, loc="upper right")
        save(fig, out, name)
    backend_mix(df, budgets, out)
    pressure_bars(df, ["triton", "adaptive"], 1536, [
        ("ttft_t2_p50_s", "TTFT\n(median)"),
        ("ttft_p95_s", "TTFT\n(p95)"),
        ("latency_p50_s", "Latency\n(median)"),
    ], "Under memory pressure", out, "trace_pressure_bars", compare=("adaptive", "triton"))


def backend_mix(df, budgets, out):
    """Where adaptive ran its requests at each budget (from the server counters)."""
    import json
    rows = []
    for _, row in df[df["system"] == "adaptive"].iterrows():
        info = json.loads((Path(row["trial_dir"]) / "server-info.json").read_text())
        state = lambda key: (info[key].get("internal_states") or [{}])[0].get("directkv") or {}
        after, before = state("after"), state("before")
        rows.append((int(row["budget"]), *(after.get(f"selected_{b}", 0) - before.get(f"selected_{b}", 0)
                                           for b in ("triton", "directkv"))))
    if not rows:
        return
    mix = pd.DataFrame(rows, columns=["budget", "triton", "directkv"]).set_index("budget").reindex(budgets)
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    xs = range(len(budgets))
    ax.bar(xs, mix["triton"], width=0.6, color=STYLE["triton"]["color"], edgecolor="white",
           label="served from GPU memory (Triton path)")
    ax.bar(xs, mix["directkv"], width=0.6, bottom=mix["triton"], color=STYLE["directkv"]["color"],
           edgecolor="white", label="served from CPU memory (DirectKV path)")
    for x, (t, d) in zip(xs, mix[["triton", "directkv"]].values):
        if d > 3:
            ax.text(x, t + d / 2, f"{int(d)}", ha="center", va="center", fontsize=11)
        ax.text(x, t / 2, f"{int(t)}", ha="center", va="center", color="white", fontsize=11)
    ax.set_ylabel("requests (of 64)")
    ax.set_ylim(0, 80)
    ax.set_title("Adaptive: where each request ran", loc="left", fontweight="bold")
    setup_budget_axis(ax, budgets, "trace")
    ax.legend(frameon=False, loc="upper left", ncol=1)
    save(fig, out, "trace_backend_mix")


def agentic_figures(study, out):
    df = pd.read_csv(Path(study) / "exp3_agentic_prefix_on" / "analysis" / "cases.csv")
    df = df[df["status"] == "ok"].groupby(["system", "budget"], as_index=False).mean(numeric_only=True)
    budgets = sorted(df["budget"].unique())
    systems = [s for s in ("triton", "capacity", "tool_aware") if s in set(df["system"])]
    panels = [
        ("ttft_return_p50_s", "Time to first token after a tool call, median", "agent_return_ttft", True),
        ("ttft_return_p90_s", "Time to first token after a tool call, p90", "agent_return_ttft_p90", True),
        ("request_p50_s", "Request latency, median", "agent_request_latency", True),
        ("agent_completion_p50_s", "Agent task completion time, median", "agent_completion", False),
    ]
    for metric, title, name, log in panels:
        fig, ax = plt.subplots(figsize=(7.6, 4.3))
        plot_lines(ax, df, metric, systems, budgets)
        if log:
            log_seconds(ax)
            ax.set_ylabel("seconds (log scale)")
        else:
            ax.set_ylim(bottom=0)
            ax.set_ylabel("seconds")
        ax.set_title(title, loc="left", fontweight="bold")
        setup_budget_axis(ax, budgets, "agent")
        ax.legend(frameon=False, loc="upper right")
        save(fig, out, name)
    memory_figures(df, systems, budgets, out)
    fast_returns(study, systems, out)
    agent_memory_timeline(study, out)
    pressure_bars(df, systems, 1536, [
        ("ttft_p50_s", "TTFT, all\n(median)"),
        ("ttft_return_p50_s", "TTFT after tool\n(median)"),
        ("ttft_return_p90_s", "TTFT after tool\n(p90)"),
    ], "Agents under memory pressure", out, "agent_pressure_bars",
        compare=("tool_aware", "capacity"))
    cols = ["system", "budget", "ttft_return_p50_s", "ttft_return_p90_s", "request_p50_s",
            "request_p95_s", "agent_completion_p50_s", "output_tokens_per_s"]
    df[cols].sort_values(["budget", "system"]).round(3).to_csv(out / "agent_table.csv", index=False)


def memory_figures(df, systems, budgets, out, budget=1536):
    """Where each system keeps KV at one budget, and the prefill work it redoes."""
    at = df[df["budget"] == budget].set_index("system")
    if not at.empty:
        fig, ax = plt.subplots(figsize=(7.6, 4.3))
        names = [s for s in systems if s in at.index]
        xs = range(len(names))
        gpu = [at.loc[s, "gpu_kv_gb_mean"] for s in names]
        cpu = [at.loc[s, "cpu_kv_gb_mean"] for s in names]
        ax.bar(xs, gpu, width=0.55, color="#1757ac", label="KV in GPU memory", edgecolor="white")
        ax.bar(xs, cpu, width=0.55, bottom=gpu, color="#84b9f3", label="KV in CPU memory",
               edgecolor="white")
        for x, g, c in zip(xs, gpu, cpu):
            ax.text(x, g / 2, f"{g:.1f}", ha="center", va="center", color="white", fontsize=11)
            if c > 0.3:
                ax.text(x, g + c / 2, f"{c:.1f}", ha="center", va="center", color="#191919", fontsize=11)
            ax.text(x, g + c + 0.15, f"{g + c:.1f} GB", ha="center", va="bottom", fontsize=11.5,
                    fontweight="bold")
        limit = at["gpu_capacity_gb"].iloc[0]
        ax.axhline(limit, color="#666666", linestyle=":", linewidth=1.6)
        ax.text(0.5, limit + 0.1, f"GPU memory limit {limit:.1f} GB", va="bottom", ha="center",
                fontsize=10.5, color="#444444")
        ax.set_xticks(list(xs))
        ax.set_xticklabels([STYLE[s]["label"].replace("Adaptive, ", "Adaptive,\n") for s in names])
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel("KV cache held, mean (GB)")
        ax.set_ylim(0, max(g + c for g, c in zip(gpu, cpu)) * 1.18)
        ax.set_title(f"Where the KV cache lives ({budget * BYTES_PER_TOKEN / 1e9:.1f} GB of GPU memory)",
                     loc="left", fontweight="bold")
        ax.legend(frameon=False, loc="upper left")
        save(fig, out, "agent_memory")

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    df = df.assign(recomputed_pct=100 * df["recomputed_prefill_tokens"] / df["prompt_tokens"])
    plot_lines(ax, df, "recomputed_pct", systems, budgets)
    for system in systems:
        part = df[df["system"] == system].set_index("budget")["recomputed_pct"]
        ax.text(len(budgets) - 0.85, part[budgets[-1]], f"{part[budgets[-1]]:.0f}%", va="center",
                ha="left", fontsize=11, color=STYLE[system]["color"], fontweight="bold")
        ax.text(-0.15, part[budgets[0]], f"{part[budgets[0]]:.0f}%", va="center", ha="right",
                fontsize=11, color=STYLE[system]["color"], fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.6, len(budgets) - 0.4)
    ax.set_ylabel("% of prompt recomputed\n(lower is better)")
    ax.set_title("Agent prompts that must be recomputed", loc="left", fontweight="bold")
    setup_budget_axis(ax, budgets, "agent")
    ax.set_xlim(-0.6, len(budgets) - 0.4)
    ax.legend(frameon=False, loc="lower center", ncol=2, fontsize=11)
    save(fig, out, "agent_recomputed_prefill")


def top_guess(at, metrics):
    return max(at[m].max() for m, _ in metrics)


def pressure_bars(df, systems, budget, metrics, title, out, name, compare=None):
    """Grouped bars: each metric for each system, at one memory budget."""
    at = df[df["budget"] == budget].set_index("system")
    names = [s for s in systems if s in at.index]
    if not names:
        return
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    width = 0.8 / len(names)
    top = top_guess(at, metrics)
    positions = {}
    for i, system in enumerate(names):
        style = STYLE[system]
        xs = [m + (i - (len(names) - 1) / 2) * width for m in range(len(metrics))]
        ys = [at.loc[system, metric] for metric, _ in metrics]
        ax.bar(xs, ys, width=width - 0.03, color=style["color"], label=style["label"])
        for x, y in zip(xs, ys):
            ax.text(x, y + top * 0.01, f"{y:.2f}s", ha="center", va="bottom",
                    fontsize=10.5, color="#333333")
        positions[system] = xs
    if compare:
        better, base = compare
        base_name = {"triton": "Triton", "capacity": "capacity"}[base]
        for m, (metric, _) in enumerate(metrics):
            gain = at.loc[base, metric] / at.loc[better, metric]
            if gain < 1.05:
                continue
            x = (positions[better][m] + positions[base][m]) / 2
            y = max(at.loc[better, metric], at.loc[base, metric]) + top * 0.09
            ax.text(x, y, f"{gain:.1f}× faster\nthan {base_name}", ha="center", va="bottom",
                    fontsize=10.5, fontweight="bold", color=STYLE[better]["color"], linespacing=1.1)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([label for _, label in metrics])
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_ylim(0, top * 1.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylabel("seconds  (lower is better)")
    gb = budget * BYTES_PER_TOKEN / 1e9
    ax.set_title(f"{title}: {gb:.1f} GB of GPU memory for KV", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    save(fig, out, name)


def trace_memory(df, studies, out, budget=1536):
    """Memory used and queue length over time for Triton and adaptive at one budget."""
    timelines = pd.concat(pd.read_csv(Path(st) / "exp1_trace_nocache" / "analysis" / "timelines.csv")
                          for st in studies)
    at = df[df["budget"] == budget].set_index("system")
    names = [s for s in ("triton", "adaptive") if s in at.index]
    short = {"triton": "Triton", "adaptive": "Adaptive"}
    gb = BYTES_PER_TOKEN / 1e9
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 7.0), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 0.85]})
    series = {}
    for ax, system in zip(axes, names):
        t = timelines[timelines["trial_dir"] == at.loc[system, "trial_dir"]].sort_values("t")
        x = t["t"] - t["t"].min()
        series[system] = (x, t["waiting_reqs"])
        ax.stackplot(x, t["gpu_kv_tokens"] * gb, t["cpu_kv_tokens"] * gb,
                     colors=["#1d3f72", "#f6a96b"], linewidth=0, alpha=0.95)
        ax.axhline(budget * gb, color="#333333", linestyle="--", linewidth=1.4)
        ax.text(0.99, budget * gb, "GPU limit (fits 1 user)", ha="right", va="bottom", fontsize=10.5,
                color="#333333", transform=ax.get_yaxis_transform())
        ax.text(3.2, 0.25, "GPU", color="white", fontsize=11, fontweight="bold", va="center")
        users = (at.loc[system, "gpu_kv_gb_mean"] + at.loc[system, "cpu_kv_gb_mean"]) / (
            REQUEST_TOKENS["trace"] * gb)
        ax.set_title(f"{short[system]}: serves ≈{users:.0f} user{'s' if round(users) != 1 else ''} "
                     f"at a time", loc="left", fontweight="bold")
        ax.set_ylabel("Memory used\n(GB)")
        ax.set_ylim(0, 6)
    axes[1].text(6.6, 3.0, "CPU", color="#7a3a0c", fontsize=11, fontweight="bold", va="center")
    q = axes[2]
    for system in names:
        x, waiting = series[system]
        style = STYLE[system]
        q.fill_between(x, waiting, color=style["color"], alpha=0.08, linewidth=0)
        q.plot(x, waiting, color=style["color"], linewidth=2.2,
               label=f"{short[system].split(' (')[0]}: avg {at.loc[system, 'waiting_reqs_mean']:.1f} waiting")
    q.set_title("Users waiting in the queue", loc="left", fontweight="bold")
    q.set_ylabel("users")
    q.set_ylim(0, max(series[s][1].max() for s in names) * 1.45)
    q.legend(frameon=False, loc="upper left", ncol=2, fontsize=11)
    q.set_xlabel("time (s)")
    fig.suptitle("32 chat users arriving 2 per second;  GPU memory fits only 1 user",
                 x=0.01, ha="left", fontsize=13.5)
    fig.tight_layout()
    save(fig, out, "trace_memory_timeline")


def fast_returns(study, systems, out, budget=1536, limits=(0.2, 0.5)):
    """Share of after-tool requests whose first token arrives within each limit."""
    root = Path(study) / "exp3_agentic_prefix_on"
    shares = {}
    for system in systems:
        files = sorted(root.glob(f"a*_b{budget}_{system}_r*/requests.csv"))
        if not files:
            continue
        r = pd.concat(pd.read_csv(f) for f in files)
        r = r[(r["turn"] > 0) & (r["status"] == "ok")]
        shares[system] = [100 * (r["ttft_s"] <= limit).mean() for limit in limits]
    if not shares:
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    names = list(shares)
    width = 0.8 / len(names)
    for i, system in enumerate(names):
        xs = [m + (i - (len(names) - 1) / 2) * width for m in range(len(limits))]
        ax.bar(xs, shares[system], width=width - 0.03, color=STYLE[system]["color"],
               label=STYLE[system]["label"])
        for x, y in zip(xs, shares[system]):
            ax.text(x, y + 1.5, f"{y:.0f}%", ha="center", va="bottom", fontsize=11.5,
                    fontweight="bold" if system == "tool_aware" else "normal", color="#333333")
    ax.set_xticks(range(len(limits)))
    ax.set_xticklabels([f"first token within {limit:g} s" for limit in limits])
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_ylim(0, 125)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylabel("% of agents answered\n(higher is better)")
    gb = budget * BYTES_PER_TOKEN / 1e9
    ax.set_title(f"Agents returning from a tool call: {gb:.1f} GB of GPU memory for KV",
                 loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=11)
    save(fig, out, "agent_fast_returns")


def agent_memory_timeline(study, out, budget=1536, systems=("triton", "tool_aware")):
    """GPU and CPU KV held over time: how many agents' context each system keeps."""
    root = Path(study) / "exp3_agentic_prefix_on"
    timelines = pd.read_csv(root / "analysis" / "timelines.csv")
    titles = {"triton": "Triton", "tool_aware": "Adaptive, tool-aware"}
    gb = BYTES_PER_TOKEN / 1e9
    fig, axes = plt.subplots(len(systems), 1, figsize=(8.6, 5.0), sharex=True, sharey=True)
    for ax, system in zip(axes, systems):
        case = f"a32_b{budget}_{system}_r1"
        t = timelines[timelines["case"] == case].sort_values("t")
        prompt = pd.read_csv(root / case / "requests.csv")["prompt_tokens"].mean()
        x = t["t"] - t["t"].min()
        ax.stackplot(x, t["gpu_kv_tokens"] * gb, t["cpu_kv_tokens"] * gb,
                     colors=["#1d3f72", "#f6a96b"], linewidth=0, alpha=0.95)
        ax.axhline(budget * gb, color="#333333", linestyle="--", linewidth=1.4)
        ax.text(0.99, budget * gb, "GPU limit", ha="right", va="bottom", fontsize=10.5,
                color="#333333", transform=ax.get_yaxis_transform())
        kept = (t["gpu_kv_tokens"] + t["cpu_kv_tokens"]).mean() / prompt
        ax.set_title(f"{titles[system]}: remembers ≈{kept:.0f} of 32 agents", loc="left",
                     fontweight="bold")
        ax.set_ylabel("Memory used\n(GB)")
        ax.text(8, 0.3, "GPU", color="white", fontsize=11, fontweight="bold", va="center")
    axes[-1].text(40, 5.0, "CPU", color="#7a3a0c", fontsize=11, fontweight="bold", va="center")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("32 agents calling tools;  GPU memory fits ≈3 agents", x=0.01, ha="left",
                 fontsize=13.5)
    fig.tight_layout()
    save(fig, out, "agent_memory_timeline")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--trace", nargs="*", default=[])
    parser.add_argument("--agentic")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.trace:
        df = load_trace(args.trace)
        trace_figures(df, args.out)
        trace_memory(df, args.trace, args.out)
        cols = ["system", "budget", "ttft_t2_p50_s", "ttft_p95_s", "latency_p50_s",
                "latency_p95_s", "tpot_mean_ms", "output_tokens_per_s"]
        df[cols].sort_values(["budget", "system"]).round(3).to_csv(args.out / "trace_table.csv", index=False)
    if args.agentic:
        agentic_figures(args.agentic, args.out)


if __name__ == "__main__":
    main()
