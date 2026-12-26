"""
fig8_dmft_metals.py -- reproduces the main-text DMFT-metals table.

SlakoNet + DMFT(IPT) for the superconductor panel (Al, V, Ta, Nb, ZrN).
Panel (a): correlated spectral function of V for several U.
Panel (b): quasiparticle weight Z(U) across the panel (3d -> 4d -> 5d trend).

Run:  python fig8_dmft_metals.py
Out:  fig_dmft.pdf, dmft_metals.json
"""

import json
import numpy as np
import matplotlib.pyplot as plt

from common import (
    ipt_dmft,
    slako_eig_grid,
    dos_from_eigs,
    atoms_from_poscar,
    POSCARS,
)

MATS = [
    ("V", "3d"),
    ("Nb", "4d"),
    ("Ta", "5d"),
    ("ZrN", "nitride"),
    ("Al", "sp"),
]
N = 32  # k-grid per axis; N(E_F) of Al needs a dense grid
W = np.linspace(-10, 10, 1201)
U_LIST = [0.0, 2.0, 4.0, 6.0]


def main():
    R = {}
    i0 = int(np.argmin(np.abs(W)))
    for name, orb in MATS:
        atoms = atoms_from_poscar(POSCARS[name])
        eig = slako_eig_grid(atoms, N)
        rho = dos_from_eigs(eig, W, broaden=0.20)
        NEf = float(rho[i0])
        norm = float(np.trapezoid(rho, W)) or 1.0
        spectra, Z = {"0.0": rho.tolist()}, {"0.0": 1.0}
        for U in U_LIST:
            if U < 1e-6:
                continue
            A, _, z = ipt_dmft(rho / norm, W, U)
            spectra[f"{U:.1f}"] = (A * norm).tolist()
            Z[f"{U:.1f}"] = z
        R[name] = {
            "orb": orb,
            "NEf": NEf,
            "w": W.tolist(),
            "spectra": spectra,
            "Z": Z,
        }
        print(
            f"{name:4s} ({orb}) N(E_F)={NEf:.3f} "
            f"Z(2,4,6)={Z['2.0']:.3f},{Z['4.0']:.3f},{Z['6.0']:.3f}"
        )

    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6))
    d = R["V"]
    w = np.array(d["w"])
    m = (w > -8) & (w < 8)
    colors = {"0.0": "k", "2.0": "#1f77b4", "4.0": "#ff7f0e", "6.0": "#d62728"}
    for U, A in d["spectra"].items():
        ax[0].plot(
            w[m],
            np.array(A)[m],
            color=colors.get(U, "gray"),
            lw=1.6,
            label=f"U = {U} eV",
        )
    ax[0].axvline(0, color="gray", ls=":", lw=0.8)
    ax[0].set_xlabel(r"$\omega - E_F$ (eV)")
    ax[0].set_ylabel(r"$A(\omega)$ (states/eV)")
    ax[0].set_title("(a) V: correlated spectral function")
    ax[0].legend(fontsize=8)

    mark = {"V": "o", "Nb": "s", "Ta": "^", "ZrN": "D", "Al": "x"}
    for name in ["V", "Nb", "Ta", "ZrN", "Al"]:
        Z = R[name]["Z"]
        Us = sorted(float(u) for u in Z)
        ax[1].plot(
            Us,
            [Z[f"{u:.1f}"] for u in Us],
            marker=mark[name],
            lw=1.5,
            label=f"{name} ({R[name]['orb']})",
        )
    ax[1].set_xlabel("Hubbard $U$ (eV)")
    ax[1].set_ylabel("quasiparticle weight $Z$")
    ax[1].set_ylim(0, 1.02)
    ax[1].set_title("(b) correlation strength across the panel")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("fig_dmft.pdf", bbox_inches="tight")
    json.dump(R, open("dmft_metals.json", "w"))
    print("saved fig_dmft.pdf, dmft_metals.json")


if __name__ == "__main__":
    main()
