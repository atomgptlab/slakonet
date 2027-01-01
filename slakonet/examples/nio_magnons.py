"""Magnon dispersion of AFM-II NiO: SlaKoNet -> TB2J -> spin-wave theory.

    pip install TB2J
    python nio_magnons.py                 # I_d = 0.12 Ha, 9x9x9 mesh

The reference curve uses J1, J2 fitted to inelastic neutron scattering by
Hutchings and Samuelsen, Phys. Rev. B 6, 3447 (1972), with S = 1.

The Ni-3d Stoner parameter is an input. The default is the value used in
nio_spin_bands.py, chosen there to obtain a moment near experiment; J2 and
the magnon energies change substantially with it, so scan --stoner before
reading the agreement with experiment as a prediction.
"""

import argparse

import numpy as np
from ase import Atoms

from slakonet.magnon import (
    Exchange,
    exchange_tb2j,
    magnon_energies,
    q_path,
    spin_scf,
)

A_NIO = 4.17
# energy per bond, K s_i . s_j, K > 0 antiferromagnetic (meV)
INS = {"J1": -1.37, "J2": 19.01}


def nio_afm2(a=A_NIO):
    """Rhombohedral four-atom cell; Ni moments alternate along [111]."""
    cell = a * np.array([[1, 0.5, 0.5], [0.5, 1, 0.5], [0.5, 0.5, 1]])
    frac = [[0] * 3, [0.5] * 3, [0.25] * 3, [0.75] * 3]
    return Atoms("Ni2O2", scaled_positions=frac, cell=cell, pbc=True)


def reference_exchange(computed, a=A_NIO):
    """Replace the computed J's by the neutron J1, J2."""
    bonds = []
    for i, j, R, d, _ in computed.bonds:
        for d0, K in ((a / 2**0.5, INS["J1"]), (a, INS["J2"])):
            if abs(d - d0) < 1e-2:
                bonds.append((i, j, R, d, -K / 2))
    return Exchange(
        computed.cell,
        computed.positions,
        2.0 * np.sign(computed.moments),
        bonds,
        computed.sites,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=None, help="SlaKoNet parameter set")
    ap.add_argument("--stoner", type=float, default=0.12, help="I_d(Ni), Ha")
    ap.add_argument("--kmesh", type=int, default=9, help="odd")
    ap.add_argument("--rcut", type=float, default=9.0, help="Angstrom")
    ap.add_argument("--out", default="nio_magnons.png")
    a = ap.parse_args()

    from slakonet.optim import default_model

    model = default_model(model_name=a.model, elements=["Ni", "O"]).float()
    s = spin_scf(
        nio_afm2(),
        model,
        [2, -2, 0, 0],
        stoner_I={28: {2: a.stoner}},
        kmesh=(a.kmesh,) * 3,
    )
    if not s.converged:
        raise SystemExit("spin SCF did not converge")
    print(f"Ni moment {abs(s.moments[0]):.3f} mu_B, gap {s.gap:.2f} eV")
    if abs(s.moments[0]) < 0.05:
        raise SystemExit("non-magnetic solution: no exchange to compute")

    ex = exchange_tb2j(s, ["Ni"], rcut=a.rcut)
    print("\n d (A)  spins          bonds  K = -2J (meV, > 0 AFM)")
    for d, par, z, J, _ in ex.shells():
        kind = "parallel" if par else "antiparallel"
        print(f"{d:6.2f}  {kind:13s} {z:5.0f}  {-2 * J:8.3f}")

    g = 2 * np.pi / A_NIO
    pts = {
        "Γ": (0, 0, 0),
        "X": (0, 1, 0),
        "W": (0.5, 1, 0),
        "K": (0.75, 0.75, 0),
        "L": (0.5, 0.5, 0.5),
    }
    names = ["Γ", "X", "W", "K", "Γ", "L"]
    q, x, ticks, labels = q_path(
        [g * np.array(pts[n], float) for n in names], names
    )
    # one J per distance, as in the neutron fit; see Exchange.shell_averaged
    w = magnon_energies(ex.shell_averaged(), q)
    w_raw = magnon_energies(ex, q, strict=False)
    w_ref = magnon_energies(reference_exchange(ex), q)
    print(f"\nmagnon maximum: {w.max():.1f} meV (neutron J: {w_ref.max():.1f})")
    print(f"without averaging J over each shell: {w_raw.max():.1f} meV")
    try:
        magnon_energies(ex, q)
    except ValueError as err:
        print(f"note, without averaging {err}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x, w_ref[:, -1], "--", color="0.6", lw=2.5)
    ax.plot(x, w, color="#0072B2", lw=2.5)
    ax.plot([], [], "--", color="0.6", lw=2.5, label="LSWT, INS $J_1$, $J_2$")
    ax.plot([], [], color="#0072B2", lw=2.5, label="SlaKoNet → TB2J")
    for tick in ticks:
        ax.axvline(tick, color="k", lw=0.7)
    ax.set_xticks(ticks, labels)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0)
    ax.set_ylabel("Magnon energy (meV)")
    ax.set_title(f"NiO, AFM-II ($I_d$ = {a.stoner:g} Ha)")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2,
               frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(a.out, dpi=200)
    np.savetxt(
        a.out.rsplit(".", 1)[0] + ".dat",
        np.column_stack([x, w, w_ref[:, -1]]),
        header="path(1/A)  slakonet_modes(meV)...  ins_lswt(meV)",
    )
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
