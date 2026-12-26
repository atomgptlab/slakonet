"""
fig_vqd_bands.py -- VQD band-structure figure from data/ham_*.npz and
data/vqd_lbfgs_*.npz (see make_hamiltonians.py and run_vqd.py).

Run:  python fig_vqd_bands.py
Out:  figures/fig_bandstructure_prb.pdf
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figures")
os.makedirs(FIGS, exist_ok=True)
BLUE, GRAY, RED = "#2a78d6", "#555555", "#c0392b"
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})


def draw(ax, name, ms):
    h = np.load(f"{HERE}/data/ham_{name}.npz")
    d = np.load(f"{HERE}/data/vqd_lbfgs_{name}.npz")
    x, ticks = h["x"], json.loads(str(h["ticks"]))
    breaks = np.where(np.diff(x) == 0)[0] + 1  # path jumps, e.g. H|P
    for seg in np.split(np.arange(len(x)), breaks):
        ax.plot(x[seg], d["exact"][seg], color=GRAY, lw=0.9)
    ax.plot(x, d["vqd"], "o", color=BLUE, ms=ms, mew=0)
    ax.axhline(0, color=RED, ls="--", lw=0.8)
    for t, _ in ticks:
        ax.axvline(t, color="0.85", lw=0.5, zorder=0)
    ax.set_xlim(x[0], x[-1])
    # merge labels of ticks that would overlap
    pos, lab = [], []
    for t, names in ticks:
        text = "|".join(names)
        if pos and t - pos[-1] < 0.045 * x[-1]:
            lab[-1] += "," + text
        else:
            pos.append(t)
            lab.append(text)
    ax.set_xticks(pos, lab)
    ax.tick_params(length=2, width=0.6)
    return str(h["jid"]), d["exact"].shape[1]


def handles(ax):
    return [
        ax.plot([], [], color=GRAY, lw=1.2, label="Exact")[0],
        ax.plot([], [], "o", color=BLUE, ms=4, label="VQD")[0],
        ax.plot([], [], color=RED, ls="--", lw=0.9, label=r"$E_F$")[0],
    ]


def main():
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6))
    names = ["Al", "Si_spd", "V", "Nb", "Ta", "ZrN"]
    for ax, m, tag in zip(axes.flat, names, "abcdef"):
        jid, n = draw(ax, m, 1.8)
        q = int(np.ceil(np.log2(n)))
        ax.set_title(
            f"({tag}) {m[:2] if m[:2] == 'Si' else m} ({jid}), {q} qubits",
            fontsize=8,
        )
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$E - E_F$ (eV)")
    fig.legend(
        handles=handles(axes[0, 0]), ncol=3, frameon=False, loc="upper center"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{FIGS}/fig_bandstructure_prb.pdf")


if __name__ == "__main__":
    main()
