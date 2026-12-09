"""Shared figure style for all experiments.

Each system keeps one color and one marker in every figure. Colors are the
reference categorical palette's slots in fixed order (never cycled); markers
and direct labels carry identity as well, so no figure relies on color alone.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# System order = palette slot order.
SYSTEMS = ["triton", "capacity", "tool_offload", "tool_aware", "directkv"]
LABEL = {"triton": "Triton (GPU KV)", "capacity": "capacity", "adaptive": "adaptive (capacity)",
         "tool_offload": "tool_offload", "tool_aware": "tool_aware", "directkv": "DirectKV (CPU KV)"}
COLOR = {"triton": "#257de0", "capacity": "#f47230", "tool_offload": "#00b894",
         "tool_aware": "#f2a600", "directkv": "#ee7fac"}
MARKER = {"triton": "o", "capacity": "s", "tool_offload": "^", "tool_aware": "D", "directkv": "v"}
# The trace experiments' adaptive backend runs the default capacity policy.
COLOR["adaptive"], MARKER["adaptive"] = COLOR["capacity"], MARKER["capacity"]

# Memory tiers: one hue, two ordinal steps (GPU dark, CPU light).
GPU_TIER, CPU_TIER = "#1757ac", "#84b9f3"
# Prefix-cache conditions, ordered by how much reuse is possible (one-hue ordinal ramp).
CONDITION = {"cache off": "#84b9f3", "cache on, no reuse": "#257de0", "cache on, reuse": "#0f4a96"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": "#b3b3b3", "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "lines.linewidth": 1.6, "lines.markersize": 5.5, "savefig.bbox": "tight", "savefig.dpi": 200,
    "pdf.fonttype": 42,
})


class FigureWriter:
    """Saves PDF + PNG and keeps an index for plots/README.md."""

    def __init__(self, out):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.written = []

    def save(self, fig, name, caption):
        for ext in ("pdf", "png"):
            fig.savefig(self.out / f"{name}.{ext}")
        plt.close(fig)
        self.written.append((name, caption))

    def index(self, title, intro):
        lines = [f"# {title}", "", intro, ""]
        lines += [f"- `{name}.pdf` / `.png`: {caption}" for name, caption in self.written]
        (self.out / "README.md").write_text("\n".join(lines) + "\n")
        print(f"Wrote {len(self.written)} figures to {self.out}")


def budget_axis(ax, budgets, token_gb):
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets)
    ax.set_xticklabels([f"{b}\n{b * token_gb:.2f} GB" for b in budgets], fontsize=7)
    ax.minorticks_off()
    ax.set_xlabel("GPU KV budget (tokens / GB)")


def line(ax, xs, ys, system, lo=None, hi=None, label_end=True):
    yerr = None
    if lo is not None and hi is not None and any(h - l > 0 for l, h in zip(lo, hi)):
        yerr = [[y - l for y, l in zip(ys, lo)], [h - y for y, h in zip(ys, hi)]]
    ax.errorbar(xs, ys, yerr=yerr, color=COLOR[system], marker=MARKER[system], label=LABEL[system],
                capsize=2, elinewidth=0.8, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
    if label_end and len(xs):
        ax.annotate(LABEL[system].split(" ")[0], (xs[-1], ys[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=7, color=TEXT_2)
