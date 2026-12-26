"""
fig_hardware.py -- hardware energies minus exact eigenvalues for the four Al
bands at Gamma, X and L (data/hardware_*.json, written by fetch_hardware.py)
and for all Nb and ZrN bands at Gamma (data/hardware_gamma_*.json, written by
fetch_gamma.py).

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


def gamma(name):
    """Errors and standard errors (meV) at noise factor 1 and after ZNE."""
    with open(f"{HERE}/data/hardware_gamma_{name}.json") as f:
        d = json.load(f)
    ref = np.array(d["noiseless"])
    out = []
    for v, s in (
        (d["evs_noise_factors"], d["stds_noise_factors"]),
        (d["evs"], d["stds"]),
    ):
        v, s = (np.array(q).reshape(len(ref), -1)[:, 0] for q in (v, s))
        out.append((1e3 * (v - ref), 1e3 * s))
    return out, d["usage_seconds"]


def bars(ax, x, err, std, col, mk, label):
    ax.errorbar(
        x,
        err,
        yerr=std,
        fmt=mk,
        color=col,
        ms=3.2,
        lw=1.0,
        capsize=1.5,
        label=label,
    )


def style(ax, title, n):
    ax.axhline(0, color="0.6", lw=0.6, zorder=0)
    for y in (-40, 40):
        ax.axhline(y, color="0.3", ls="--", lw=0.8, zorder=0)
    ax.set_title(title, fontsize=8)
    ax.set_xticks(range(1, n + 1, 1 if n < 10 else 2))
    ax.set_xlim(0.4, n + 0.6)
    ax.set_xlabel("Band")


def main():
    fig = plt.figure(figsize=(3.4, 4.7))
    top = fig.add_gridspec(
        1, 3, left=0.19, right=0.98, top=0.84, bottom=0.53, wspace=0.1
    )
    low = fig.add_gridspec(
        1,
        2,
        left=0.19,
        right=0.98,
        top=0.39,
        bottom=0.09,
        wspace=0.07,
        width_ratios=(9, 13),
    )
    axes = [fig.add_subplot(top[0])]
    axes += [fig.add_subplot(top[i], sharey=axes[0]) for i in (1, 2)]
    for i, (label, name, col, mk) in enumerate(RUNS):
        err, std, fit, usage = load(label)
        print(f"{name}: MAE {np.abs(err).mean():.1f} meV, QPU {usage} s")
        print(f"  largest fit error without noise {fit:.4f} meV")
        for ax, k, e, s in zip(axes, KPTS, err, std):
            pairs = ", ".join(f"{a:.1f}+-{b:.1f}" for a, b in zip(e, s))
            print(f"  {k}: {pairs}")
            x = np.arange(1, 5) + 0.24 * (i - 1)
            bars(ax, x, e, s, col, mk, name)
    for ax, k in zip(axes, KPTS):
        style(ax, f"Al, {k}", 4)

    axes_g = [fig.add_subplot(low[0])]
    axes_g += [fig.add_subplot(low[1], sharey=axes_g[0])]
    for ax, m in zip(axes_g, ("Nb", "ZrN")):
        runs, usage = gamma(m)
        print(f"{m} at Gamma, QPU {usage} s")
        for j, (lab, col, mk) in enumerate(
            (("Noise factor 1", "#8a5cc2", "^"), (RUNS[2][1], "#eda100", "D"))
        ):
            err, std = runs[j]
            x = np.arange(1, len(err) + 1) + 0.3 * (j - 0.5)
            bars(ax, x, err, std, col, mk, lab)
            print(
                f"  {lab}: MAE {np.abs(err).mean():.1f} meV, within two"
                f" standard errors {(np.abs(err) < 2 * std).sum()}/{len(err)}"
            )
            pairs = [f"{a:.1f}+-{b:.1f}" for a, b in zip(err, std)]
            print("   ", ", ".join(pairs))
        style(ax, rf"{m}, $\Gamma$", len(err))
    for ax in axes[1:] + axes_g[1:]:
        ax.tick_params(labelleft=False)
    for ax, t in ((axes[0], "(a)"), (axes_g[0], "(b)"), (axes_g[1], "(c)")):
        ax.set_title(t, fontsize=8, loc="left", fontweight="bold")
    for ax in (axes[0], axes_g[0]):
        ax.set_ylabel("Hardware $-$ exact (meV)")
    h, lab = axes[0].get_legend_handles_labels()
    h2, lab2 = axes_g[0].get_legend_handles_labels()
    fig.legend(
        h[:2] + h2[:1] + h[2:],
        lab[:2] + lab2[:1] + lab[2:],
        ncol=2,
        frameon=False,
        loc="upper center",
        fontsize=7,
        columnspacing=1.0,
        handletextpad=0.3,
    )
    os.makedirs(f"{HERE}/figures", exist_ok=True)
    path = f"{HERE}/figures/fig_hardware_bands.pdf"
    fig.savefig(path)


if __name__ == "__main__":
    main()
