"""
fig_schematics.py -- workflow diagram and 2-qubit ansatz circuit.

Run:  python fig_schematics.py      (needs qiskit and pylatexenc)
Out:  figures/fig_pipeline.pdf, figures/fig_ansatz.pdf
"""

import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIGS, exist_ok=True)
plt.rcParams.update({"font.size": 8, "mathtext.fontset": "cm"})


def box(ax, x, y, w, h, title, body, fc="#e4eef9"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=.08",
            fc=fc,
            ec="#2f5d8a",
            lw=0.9,
        )
    )
    ax.text(
        x + w / 2,
        y + h - 0.13,
        title,
        ha="center",
        va="top",
        fontsize=8,
        fontweight="bold",
        linespacing=1.1,
    )
    ax.text(
        x + w / 2,
        y + 0.12,
        body,
        ha="center",
        va="bottom",
        fontsize=8,
        linespacing=1.35,
    )


def arrow(ax, a, b):
    ax.annotate(
        "",
        b,
        a,
        arrowprops=dict(
            arrowstyle="-|>", color="#333333", lw=1.0, shrinkA=0, shrinkB=0
        ),
    )


def pipeline():
    fig, ax = plt.subplots(figsize=(7.0, 2.75))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.93)
    ax.axis("off")
    top = [
        ("Atomic structure", "JARVIS-DFT ID"),
        (
            "SlaKoNet",
            "$H(\\mathbf{k})$ and $S(\\mathbf{k})$\nat each $k$-point",
        ),
        ("Hermitize", "$(H+H^\\dagger)/2$\nHartree $\\rightarrow$ eV"),
        ("Löwdin", "$H'=S^{-1/2}HS^{-1/2}$\n(classical)"),
        (
            "Pauli mapping",
            "$H'=\\Sigma_P\\, c_P P$\n$\\lceil\\log_2 N\\rceil$ qubits",
        ),
    ]
    w, h, gap = 1.72, 1.12, 0.32
    y = 2.7
    for i, (t, b) in enumerate(top):
        x = 0.06 + i * (w + gap)
        box(ax, x, y, w, h, t, b)
        if i:
            arrow(ax, (x - gap, y + h / 2), (x, y + h / 2))
    ax.add_patch(
        FancyBboxPatch(
            (2.6, 0.08),
            7.3,
            1.9,
            boxstyle="round,pad=0,rounding_size=.1",
            fc="none",
            ec="#555555",
            lw=1.0,
            ls="--",
        )
    )
    ax.text(
        6.25,
        1.92,
        "VQD loop: repeat until all bands are found",
        ha="center",
        va="top",
        fontsize=8,
        color="#333333",
    )
    loop = [
        (7.95, "Ansatz", "EfficientSU2\nreps = 5"),
        (
            5.35,
            "COBYLA",
            "$\\min_\\theta\\,\\langle\\psi(\\theta)|H_j|"
            "\\psi(\\theta)\\rangle$",
        ),
        (2.78, "Deflation", "$H_j+\\beta_j|\\psi_j\\rangle\\langle\\psi_j|$"),
    ]
    lw, lh, ly = 1.78, 0.95, 0.5
    for x, t, b in loop:
        box(ax, x, ly, lw, lh, t, b, fc="#fdf1dc")
    arrow(ax, (9.08, y), (9.08, 1.98))
    arrow(ax, (7.95, ly + lh / 2), (5.35 + lw, ly + lh / 2))
    arrow(ax, (5.35, ly + lh / 2), (2.78 + lw, ly + lh / 2))
    ax.plot(
        [2.78 + lw / 2] * 2 + [7.95 + lw / 2],
        [ly, 0.25, 0.25],
        color="#333333",
        lw=1.0,
    )
    arrow(ax, (7.95 + lw / 2, 0.25), (7.95 + lw / 2, ly))
    box(
        ax,
        0.06,
        ly,
        1.95,
        lh,
        "Band structure",
        "checked against\nexact diagonalization",
    )
    arrow(ax, (2.6, ly + lh / 2), (2.01, ly + lh / 2))
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(f"{FIGS}/fig_pipeline.pdf")


def ansatz():
    from qiskit.circuit.library import EfficientSU2

    qc = EfficientSU2(2, reps=5)
    while any(i.operation.name not in ("ry", "rz", "cx") for i in qc.data):
        qc = qc.decompose()
    fig = qc.draw("mpl", fold=-1, style="iqp")
    fig.savefig(f"{FIGS}/fig_ansatz.pdf", bbox_inches="tight")
    print("parameters:", qc.num_parameters)


if __name__ == "__main__":
    pipeline()
    ansatz()
