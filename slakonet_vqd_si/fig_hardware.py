"""
fig_hardware.py -- hardware energies minus exact eigenvalues for the four Al
bands at Gamma, X and L (data/hardware_*.json, written by fetch_hardware.py).

Run:  python fig_hardware.py
Out:  figures/fig_hardware_bands.pdf, and the errors quoted in the text
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KPTS = [r"$\Gamma$", "X", "L"]
RUNS = [
    ("raw", "No mitigation", "#2a78d6", "o"),
    ("level1", "Resilience level 1", "#1baf7a", "s"),
    ("zne", "Resilience level 2 (ZNE)", "#eda100", "D"),
]
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})


def load(label):
    with open(f"{HERE}/data/hardware_{label}.json") as f:
        d = json.load(f)
    get = {
        k: np.array([p[k] for p in d["pubs"]])
        for k in ("evs", "stds", "exact", "noiseless")
    }
    err = 1e3 * (get["evs"] - get["exact"])
    fit = 1e3 * np.abs(get["noiseless"] - get["exact"]).max()
    return err, 1e3 * get["stds"], fit, d["usage_seconds"]


def main():
    fig, axes = plt.subplots(1, 3, figsize=(3.4, 2.7), sharey=True)
    for i, (label, name, col, mk) in enumerate(RUNS):
        err, std, fit, usage = load(label)
        print(f"{name}: MAE {np.abs(err).mean():.1f} meV, QPU {usage} s")
        print(f"  largest fit error without noise {fit:.4f} meV")
        for ax, k, e, s in zip(axes, KPTS, err, std):
            pairs = ", ".join(f"{a:.1f}+-{b:.1f}" for a, b in zip(e, s))
            print(f"  {k}: {pairs}")
            ax.errorbar(
                np.arange(1, 5) + 0.24 * (i - 1),
                e,
                yerr=s,
                fmt=mk,
                color=col,
                ms=3.5,
                lw=1.0,
                capsize=1.5,
                label=name,
            )
    for ax, k in zip(axes, KPTS):
        ax.axhline(0, color="0.6", lw=0.6, zorder=0)
        for y in (-40, 40):
            ax.axhline(y, color="0.3", ls="--", lw=0.8, zorder=0)
        ax.set_title(k, fontsize=8)
        ax.set_xticks(range(1, 5))
        ax.set_xlim(0.5, 4.5)
    axes[1].set_xlabel("Band")
    axes[0].set_ylabel("Hardware $-$ exact (meV)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        lab,
        ncol=2,
        frameon=False,
        loc="upper center",
        fontsize=7,
        columnspacing=1.0,
        handletextpad=0.3,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.89), w_pad=0.4)
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(f"{HERE}/figures/fig_hardware_bands.pdf")


if __name__ == "__main__":
    main()
