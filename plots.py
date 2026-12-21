"""Charts: how large an error each checker notices, on the clay clips and on the photoreal clips.

Reads the answers of the two Kaggle/Colab runs, sets the limits on the ten tuning clips exactly as score.py does,
and draws 95 % bootstrap intervals over the thirty test clips.

Usage (from video-claim-verification/):
    python plots.py
Writes results/figures/timing_position.png and results/figures/count_roles_false_alarms.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import score

ROOT = Path(__file__).resolve().parent
RUNS = {
    "clay": ROOT / "results/kaggle_run2/files",
    "photoreal": ROOT / "results/colab_photoreal/files",
}
CHECKERS = {  # name: (file, shared doubt function, score.py checker name)
    "tracker": ("tracker.json", lambda x: x, "tracker"),
    "language model": ("vlm.json", lambda x: 1 - x, "vlm, one limit per type"),
}
COLOUR = {"tracker": "#257de0", "language model": "#f47230"}  # blue, orange: validated pair in the default palette
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
OUT = ROOT / "results/figures"


def load(run):
    facts = []
    for path in sorted((RUNS[run] / "scenes").glob("*/facts.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        facts += [dict(f, scene=data["scene"]) for f in data["facts"]]
    answers = {name: json.loads((RUNS[run] / "results/checks" / file).read_text(encoding="utf-8"))
               for name, (file, _, _) in CHECKERS.items()}
    return facts, answers


def interval(facts, rejected, scenes, draws=2000):
    """(share, low, high) of these statements rejected; clips are drawn again with replacement."""
    counts = np.array([[sum(rejected[f["id"]] for f in facts if f["scene"] == s),
                        sum(f["scene"] == s for f in facts)] for s in scenes], float)
    picks = np.random.default_rng(0).integers(0, len(scenes), (draws, len(scenes)))
    sums = counts[picks].sum(1)
    shares = sums[sums[:, 1] > 0, 0] / sums[sums[:, 1] > 0, 1]
    low, high = np.percentile(shares, [2.5, 97.5])
    return counts[:, 0].sum() / counts[:, 1].sum(), low, high


def numbers():
    """{run: {checker: {row name: (share, low, high)}}}"""
    table = {}
    for run in RUNS:
        facts, answers = load(run)
        tuning = set(score.TUNING)
        test = [f for f in facts if f["scene"] not in tuning]
        scenes = sorted({f["scene"] for f in test})
        table[run] = {}
        for name, (_, doubt, kind) in CHECKERS.items():
            doubts = {f["id"]: doubt(answers[name][f["id"]]) for f in facts}
            rejected, _ = score.rejections(facts, doubts, kind, tuning)
            rows = {"false alarms": interval([f for f in test if f["holds"]], rejected, scenes)}
            false = [f for f in test if not f["holds"]]
            for size in (0.25, 0.5, 1.0, 2.0):
                rows[f"timing {size}"] = interval([f for f in false if f["type"] == "timing" and f["error"] == size],
                                                  rejected, scenes)
            for low, high in score.DISTANCES:
                rows[f"position {low}"] = interval([f for f in false if f["type"] == "position"
                                                    and low <= f["error"] < high], rejected, scenes)
            for size in (1, 2):
                rows[f"count {size}"] = interval([f for f in false if f["type"] == "count" and f["error"] == size],
                                                 rejected, scenes)
            rows["roles"] = interval([f for f in false if f["type"] == "roles"], rejected, scenes)
            table[run][name] = rows
    return table


def style(ax, ylabel=None):
    ax.set_ylim(-3, 103)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)], color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, colors=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)


def lines(ax, table, rows, labels):
    x = np.arange(len(rows))
    ax.axhline(80, color=MUTED, linewidth=1, linestyle=":")
    ax.text(-0.27, 81.5, "80 %", color=MUTED, fontsize=9, ha="left")
    for run, dash, marker in (("clay", (0, (4, 3)), "s"), ("photoreal", "-", "o")):
        for name in CHECKERS:
            values = np.array([table[run][name][row] for row in rows]) * 100
            ax.fill_between(x, values[:, 1], values[:, 2], color=COLOUR[name], alpha=0.10 if run == "photoreal" else 0.0,
                            linewidth=0)
            ax.plot(x, values[:, 0], color=COLOUR[name], linestyle=dash, linewidth=2, marker=marker, markersize=7,
                    markerfacecolor=COLOUR[name] if run == "photoreal" else "white", markeredgewidth=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=INK)
    ax.set_xlim(-0.3, len(rows) - 0.7)


def legend(fig):
    from matplotlib.lines import Line2D
    items = [Line2D([], [], color=COLOUR[n], linewidth=2, label=n) for n in COLOUR]
    items += [Line2D([], [], color=INK, linewidth=2, marker="o", markersize=7, label="photoreal clips"),
              Line2D([], [], color=INK, linewidth=2, linestyle=(0, (4, 3)), marker="s", markersize=7,
                     markerfacecolor="white", markeredgewidth=2, label="clay clips")]
    fig.legend(handles=items, loc="lower center", ncol=4, frameon=False, labelcolor=INK, bbox_to_anchor=(0.5, -0.01))


def figure_one(table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=160)
    lines(axes[0], table, [f"timing {s}" for s in (0.25, 0.5, 1.0, 2.0)], ["0.25 s", "0.5 s", "1 s", "2 s"])
    style(axes[0], "statements noticed as wrong")
    axes[0].set_title("Moment something starts or stops is wrong by", loc="left", color=INK, fontsize=11)
    lines(axes[1], table, [f"position {low}" for low, _ in score.DISTANCES],
          ["4-10 %", "10-20 %", "20-40 %", "40-100 %"])
    style(axes[1])
    axes[1].set_title("Place is wrong by (share of picture width)", loc="left", color=INK, fontsize=11)
    fig.suptitle("How large an error must be before the checker notices it (30 test clips, band = 95 % interval)",
                 x=0.01, ha="left", color=INK, fontsize=12.5)
    legend(fig)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(OUT / "timing_position.png", facecolor="white")
    plt.close(fig)


def figure_two(table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=160, gridspec_kw={"width_ratios": [3, 2]})
    rows = ["count 1", "count 2", "roles"]
    labels = ["count off by 1", "count off by 2", "two roles swapped"]
    series = [(run, name) for run in ("clay", "photoreal") for name in CHECKERS]
    width = 0.18
    for ax, rowset, ticks in ((axes[0], rows, labels), (axes[1], ["false alarms"], ["true statements rejected"])):
        x = np.arange(len(rowset))
        for k, (run, name) in enumerate(series):
            offset = (k - 1.5) * width * (1 if len(rowset) > 1 else 1.6)
            values = np.array([table[run][name][row] for row in rowset]) * 100
            ax.bar(x + offset, values[:, 0], width * (1 if len(rowset) > 1 else 1.6) * 0.9, color=COLOUR[name],
                   alpha=1.0 if run == "photoreal" else 0.45, linewidth=0)
            ax.errorbar(x + offset, values[:, 0], yerr=[values[:, 0] - values[:, 1], values[:, 2] - values[:, 0]],
                        fmt="none", ecolor=INK, elinewidth=1, capsize=3)
            for xi, v, high in zip(x + offset, values[:, 0], values[:, 2]):
                ax.text(xi, high + 2, f"{v:.0f}", ha="center", fontsize=8, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(ticks, color=INK)
        style(ax)
    axes[0].set_ylim(-3, 112)
    axes[0].set_ylabel("statements noticed as wrong (higher is better)", color=MUTED)
    axes[1].set_ylim(-3, 40)
    axes[1].set_yticks(range(0, 41, 10))
    axes[1].set_yticklabels([f"{v}%" for v in range(0, 41, 10)], color=MUTED)
    axes[0].set_title("Count and roles", loc="left", color=INK, fontsize=11)
    axes[1].set_title("False alarms (lower is better)", loc="left", color=INK, fontsize=11)
    fig.suptitle("Counting, roles and false alarms (30 test clips, whisker = 95 % interval)", x=0.01, ha="left",
                 color=INK, fontsize=12.5)
    from matplotlib.patches import Patch
    items = [Patch(color=COLOUR[n], label=n) for n in COLOUR]
    items += [Patch(color=INK, alpha=1.0, label="photoreal clips (solid)"),
              Patch(color=INK, alpha=0.45, label="clay clips (pale)")]
    fig.legend(handles=items, loc="lower center", ncol=4, frameon=False, labelcolor=INK, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(OUT / "count_roles_false_alarms.png", facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = numbers()
    (OUT / "numbers.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    figure_one(table)
    figure_two(table)
    print("wrote", *sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
