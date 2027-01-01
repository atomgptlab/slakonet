"""
fig_hardware.py: hardware energies minus the noiseless energies of the same
states, for the four Al bands at Gamma, X and L and for all Nb and ZrN bands
at Gamma (data/devices/results_ibm_boston.json, written by fetch_devices.py).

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


def load(material, label, device="ibm_boston"):
    """Errors and standard errors (meV), one row per k-point."""
    with open(f"{HERE}/data/devices/results_{device}.json") as f:
        d = json.load(f)[f"{material}_{label}"]
    ref, evs, stds = (np.array(d[k]) for k in ("noiseless", "evs", "stds"))
    return 1e3 * (evs - ref), 1e3 * stds, d["usage_seconds"]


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
    axes_g = [fig.add_subplot(low[0])]
    axes_g += [fig.add_subplot(low[1], sharey=axes_g[0])]
    panels = (("Al", axes), ("Nb", axes_g[:1]), ("ZrN", axes_g[1:]))
    for material, axs in panels:
        for i, (label, name, col, mk) in enumerate(RUNS):
            err, std, usage = load(material, label)
            ok = np.isfinite(std)
            print(
                f"{material}, {name}: MAE {np.abs(err).mean():.1f} meV,"
                f" within two standard errors"
                f" {(np.abs(err) < 2 * std)[ok].sum()}/{ok.sum()},"
                f" QPU {usage} s"
            )
            for ax, k, e, s in zip(axs, KPTS, err, std):
                pairs = ", ".join(f"{a:.1f}+-{b:.1f}" for a, b in zip(e, s))
                print(f"  {k}: {pairs}")
                x = np.arange(1, len(e) + 1) + 0.24 * (i - 1)
                # No bar where the extrapolation returned no finite error.
                bars(ax, x, e, np.where(np.isfinite(s), s, 0), col, mk, name)
        for ax, k in zip(axs, KPTS):
            style(ax, f"{material}, {k}", err.shape[1])
    for ax in axes[1:] + axes_g[1:]:
        ax.tick_params(labelleft=False)
    for ax, t in ((axes[0], "(a)"), (axes_g[0], "(b)"), (axes_g[1], "(c)")):
        ax.set_title(t, fontsize=8, loc="left", fontweight="bold")
    for ax in (axes[0], axes_g[0]):
        ax.set_ylabel("Hardware $-$ exact (meV)")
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
    os.makedirs(f"{HERE}/figures", exist_ok=True)
    path = f"{HERE}/figures/fig_hardware_bands.pdf"
    fig.savefig(path)


if __name__ == "__main__":
    main()
