"""
fig9_cuprate_La2CuO4.py -- reproduces the main-text cuprate DMFT figure.

SlakoNet + DMFT(IPT) for the cuprate La2CuO4 (JVASP-7907).
Panel (a): Z(U) for the full multi-band DOS (diluted) vs the low-energy
           manifold within +/-1.5 eV of E_F (~ single-band downfolding).
Panel (b): low-energy spectral function vs U (quasiparticle suppression).

Run:  python fig9_cuprate_La2CuO4.py
Out:  fig_dmft_cuprate.pdf, dmft_cuprate.json
"""

import json
import numpy as np
import matplotlib.pyplot as plt

from common import ipt_dmft, slako_eig_grid, atoms_from_poscar, POSCARS

W = np.linspace(-10, 10, 1601)
U_LIST = [0.0, 1.0, 2.0, 3.2, 4.0, 5.0]  # cuprate cRPA U ~ 3.2 eV
WINDOW = 1.5  # +/- eV around E_F


def dos(eig, w, br=0.20):
    g = np.zeros_like(w)
    for e in eig.ravel():
        g += np.exp(-0.5 * ((w - e) / br) ** 2)
    return g / (eig.shape[0] * br * np.sqrt(2 * np.pi))


def main():
    atoms = atoms_from_poscar(POSCARS["La2CuO4"])
    eig = slako_eig_grid(atoms, 12)
    print("La2CuO4 bands:", eig.shape)

    rho_full = dos(eig, W)
    win = eig[np.abs(eig) < WINDOW]
    print(
        f"states within +/-{WINDOW} eV of E_F: "
        f"{win.size}/{eig.size} ({100 * win.size / eig.size:.1f}%)"
    )
    rho_win = dos(win.reshape(-1, 1), W)
    nf = float(np.trapezoid(rho_full, W))
    nw = float(np.trapezoid(rho_win, W))

    Zf, Zw, spec_w = {}, {}, {}
    for U in U_LIST:
        if U < 1e-6:
            Zf[U] = Zw[U] = 1.0
            spec_w[U] = rho_win.copy()
            continue
        _, _, zf = ipt_dmft(rho_full / nf, W, U)
        A, _, zw = ipt_dmft(rho_win / nw, W, U)
        Zf[U], Zw[U], spec_w[U] = zf, zw, A * nw
        print(f"U={U}: Z_full={zf:.3f}  Z_window={zw:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.6))
    uu = np.array(U_LIST)
    ax[0].plot(
        uu,
        [Zf[u] for u in U_LIST],
        "o-",
        color="gray",
        label="full DOS (U diluted)",
    )
    ax[0].plot(
        uu,
        [Zw[u] for u in U_LIST],
        "s-",
        color="tab:red",
        label="low-energy manifold",
    )
    ax[0].axvline(3.2, ls=":", color="k", lw=0.8)
    ax[0].text(3.25, 0.15, "cRPA $U$", fontsize=8)
    ax[0].set_xlabel("Hubbard $U$ (eV)")
    ax[0].set_ylabel("quasiparticle weight $Z$")
    ax[0].set_ylim(0, 1.02)
    ax[0].set_title(r"(a) La$_2$CuO$_4$: correlation strength")
    ax[0].legend(fontsize=8)

    cols = {0.0: "k", 2.0: "tab:blue", 3.2: "tab:orange", 4.0: "tab:red"}
    for U in [0.0, 2.0, 3.2, 4.0]:
        m = (W > -6) & (W < 6)
        ax[1].plot(
            W[m], spec_w[U][m], color=cols[U], lw=1.4, label=f"$U$ = {U} eV"
        )
    ax[1].axvline(0, ls=":", color="gray", lw=0.8)
    ax[1].set_xlabel(r"$\omega - E_F$ (eV)")
    ax[1].set_ylabel(r"$A(\omega)$ (states/eV)")
    ax[1].set_title("(b) low-energy spectral function")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("fig_dmft_cuprate.pdf", bbox_inches="tight")
    json.dump(
        {
            "Zfull": {str(u): Zf[u] for u in U_LIST},
            "Zwin": {str(u): Zw[u] for u in U_LIST},
        },
        open("dmft_cuprate.json", "w"),
    )
    print("saved fig_dmft_cuprate.pdf, dmft_cuprate.json")


if __name__ == "__main__":
    main()
