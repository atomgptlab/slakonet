"""
fig_sweep.py -- ansatz and optimizer sweep figure for Si (data/sweep_Si.csv,
written by `python run_vqd.py sweep`).

Run:  python fig_sweep.py
Out:  figures/fig_sweep.pdf
"""

import csv
import os

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figures")
os.makedirs(FIGS, exist_ok=True)
OPTS = ["COBYLA", "SPSA", "L_BFGS_B"]
CIRC = [f"circuit{i}" for i in range(1, 7)]
COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948"]
MARKERS = "osD^vP"
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})


def load():
    with open(f"{HERE}/data/sweep_Si.csv") as f:
        return {
            (r["circuit"], int(r["reps"]), r["optimizer"]): float(r["MAE_meV"])
            for r in csv.DictReader(f)
        }


def main():
    d = load()
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.7), sharey="row")
    for ax, o in zip(axes[0], OPTS):
        for c, col, mk in zip(CIRC, COLORS, MARKERS):
            y = [d[c, r, o] for r in range(1, 11)]
            ax.semilogy(
                range(1, 11), y, color=col, marker=mk, ms=3.5, lw=1.2, label=c
            )
        ax.axhline(40, color="0.3", ls="--", lw=0.9, label="40 meV")
        ax.set_title(o, fontsize=8)
        ax.set_xlabel("Repetitions")
        ax.set_xticks(range(1, 11))
        ax.grid(axis="y", color="0.9", lw=0.5)
    for ax, o in zip(axes[1], OPTS):
        for i, (c, col, mk) in enumerate(zip(CIRC, COLORS, MARKERS), 1):
            v = d[c, 5, o]
            ax.plot(i, v, mk, color=col, ms=5.5)
            ax.vlines(i, 1e-4, v, color=col, lw=1.0)
            ax.annotate(
                f"{v:.2g}" if v < 100 else f"{v:.0f}",
                (i, v),
                (0, -11 if 8 < v < 45 else 5),
                textcoords="offset points",
                ha="center",
                fontsize=7,
            )
        ax.axhline(40, color="0.3", ls="--", lw=0.9, zorder=0)
        ax.set_yscale("log")
        ax.set_ylim(min(d[c, 5, p] for c in CIRC for p in OPTS) / 3, 1.2e4)
        ax.set_xlabel("Circuit (reps = 5)")
        ax.set_xticks(range(1, 7))
        ax.set_xlim(0.4, 6.6)
    for row, tag in zip(axes, "ab"):
        row[0].set_ylabel("MAE (meV)")
        row[0].text(
            -0.27, 1.04, f"({tag})", transform=row[0].transAxes, fontsize=9
        )
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        h,
        lab,
        ncol=7,
        frameon=False,
        loc="upper center",
        columnspacing=1.2,
        handletextpad=0.4,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(f"{FIGS}/fig_sweep.pdf")


if __name__ == "__main__":
    main()
