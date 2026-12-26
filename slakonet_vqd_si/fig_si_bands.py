"""
fig_si_bands.py -- silicon band structure: s,p truncation vs full s,p,d basis.

Builds H(k) and S(k) for Si (JVASP-1002) with SlaKoNet and solves the
generalized eigenproblem H c = E S c by exact diagonalization, once with the
s,p orbitals only (8x8, the Hamiltonian used in the 3-qubit VQD benchmarks)
and once with the full s,p,d basis (18x18). No VQD is run here.

k-points are passed to SlaKoNet in fractional coordinates. The conduction
valleys along Gamma-X and at L are also compared at the experimental lattice
constant, because they are nearly degenerate.

Run:  python fig_si_bands.py        (~1 min on CPU)
Out:  figures/fig_si_bands.pdf, si_bands.json
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh

MODEL = None  # default parameters of SlaKoNet 2026.7.26
H2E = 27.211  # Hartree to eV, as in slakonet.main
A_EXP = 5.431  # experimental lattice constant of Si, Angstrom
NOCC = 4  # occupied bands (8 valence electrons)
SP = [0, 1, 2, 3, 9, 10, 11, 12]  # s,p orbitals of the two Si atoms
HERE = os.path.dirname(os.path.abspath(__file__))

SI_POSCAR = """Si2 JVASP-1002
1.0
3.3641499856336465 -2.5027128e-09 1.94229273881412
1.121382991333525 3.1717517190189715 1.9422927388141193
-2.5909987e-09 -1.8321133e-09 3.884586486670313
Si
2
cartesian
3.92483875 2.77528125 6.7980237500000005
0.56069125 0.39646875 0.9711462500000001
"""


class SiOnly:
    """Expose only the Si-Si parameters, which is all Si needs."""

    def __init__(self, model):
        self.skfs = {"Si-Si": model.get_updated_skfs()["Si-Si"]}

    def get_updated_skfs(self):
        return self.skfs


def hamiltonian_overlap(atoms, kfrac):
    """H(k) in Hartree and S(k) in the full s,p,d basis."""
    from slakonet.atoms import Geometry
    from slakonet.main import SimpleDftb
    from slakonet.optim import default_model, kpts_to_klines

    k = [list(map(float, p)) for p in kfrac]
    if len(k) % 2:  # kpts_to_klines pairs points
        k.append(k[-1])
    calc = SimpleDftb(
        Geometry.from_ase_atoms([atoms.ase_converter()]),
        SiOnly(default_model(model_name=MODEL)),
        klines=kpts_to_klines(k, default_points=2),
        device="cpu",
        compute_forces=False,
        repulsive=False,
    )
    calc.calculate()
    out = []
    for m in (calc.hamiltonian, calc.overlap):
        m = np.squeeze(m.detach().cpu().numpy())
        if m.shape[0] != len(k):  # move the k axis to the front
            m = np.moveaxis(m, m.shape.index(len(k)), 0)
        assert m.shape == (len(k), 18, 18), m.shape
        m = m[: len(kfrac)]
        out.append((m + m.conj().swapaxes(1, 2)) / 2)
    return out


def bands(H, S, orbitals=None):
    """Band energies in eV, relative to the valence-band maximum."""
    if orbitals is not None:
        ix = np.ix_(range(len(H)), orbitals, orbitals)
        H, S = H[ix], S[ix]
    E = H2E * np.array([eigh(h, s, eigvals_only=True) for h, s in zip(H, S)])
    return E - E[:, NOCC - 1].max()


def path_axis(kpath, atoms):
    """Distance along the path and its high-symmetry ticks."""
    recip = atoms.lattice.reciprocal_lattice().matrix
    k, labels = np.array(kpath.kpts), kpath.labels
    x = [0.0]
    for i in range(1, len(k)):
        jump = labels[i] and labels[i - 1] and labels[i] != labels[i - 1]
        x.append(
            x[-1] + np.linalg.norm((k[i] - k[i - 1]) @ recip) * (not jump)
        )
    ticks = []
    for xi, lab in zip(x, labels):
        lab = lab.replace("\\Gamma", r"$\Gamma$")
        if not lab:
            continue
        if ticks and abs(ticks[-1][0] - xi) < 1e-6:
            if lab not in ticks[-1][1]:
                ticks[-1][1].append(lab)
        else:
            ticks.append((xi, [lab]))
    return np.array(x), ticks


def valleys(atoms, a=None):
    """Lowest conduction energy along Gamma-X and at L, full basis (eV)."""
    from jarvis.core.atoms import Atoms

    lat = np.array(atoms.lattice_mat)
    a0 = np.sqrt(2) * np.linalg.norm(lat[0])
    a = a or a0
    atoms = Atoms(
        lattice_mat=lat * a / a0,
        coords=atoms.frac_coords,
        elements=atoms.elements,
        cartesian=False,
    )
    t = np.linspace(0, 1, 101)
    k = [[0.5 * s, 0, 0.5 * s] for s in t] + [[0.5, 0.5, 0.5]]
    c = bands(*hamiltonian_overlap(atoms, k))[:, NOCC]
    i = c[:-1].argmin()
    return {
        "a_A": round(float(a), 3),
        "gamma_x_min_eV": round(float(c[i]), 3),
        "gamma_x_min_fraction": round(float(t[i]), 2),
        "L_eV": round(float(c[-1]), 3),
    }


def main():
    from jarvis.core.kpoints import Kpoints3D
    from jarvis.io.vasp.inputs import Poscar

    atoms = Poscar.from_string(SI_POSCAR).atoms
    kpath = Kpoints3D().kpath(atoms, line_density=40)
    x, ticks = path_axis(kpath, atoms)
    H, S = hamiltonian_overlap(atoms, kpath.kpts)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    summary = {}
    cases = [
        ("(a) $s,p$ only, 8$\\times$8", SP),
        ("(b) $s,p,d$, 18$\\times$18", None),
    ]
    for ax, (title, orb) in zip(axes, cases):
        E = bands(H, S, orb)
        iv, ic = E[:, NOCC - 1].argmax(), E[:, NOCC].argmin()
        summary["sp" if orb else "spd"] = {
            "gap_eV": round(float(E[ic, NOCC]), 3),
            "direct_gap_at_vbm_eV": round(float(E[iv, NOCC]), 3),
            "vbm_k": np.round(kpath.kpts[iv], 3).tolist(),
            "cbm_k": np.round(kpath.kpts[ic], 3).tolist(),
            "valence_width_eV": round(float(-E[:, 0].min()), 2),
        }
        for xt, _ in ticks:
            ax.axvline(xt, color="#cccccc", lw=0.6, zorder=0)
        ax.axhline(0, color="#999999", lw=0.7, ls="--", zorder=0)
        for b in range(E.shape[1]):
            occ = b < NOCC
            ax.plot(
                x,
                E[:, b],
                color="#257de0" if occ else "#f47230",
                lw=1.5,
                label={0: "valence", NOCC: "conduction"}.get(b),
            )
        for i, b, c in ((iv, NOCC - 1, "#257de0"), (ic, NOCC, "#f47230")):
            ax.plot(
                x[i],
                E[i, b],
                "o",
                ms=7,
                color=c,
                mec="k",
                mew=0.8,
                zorder=5,
                clip_on=False,
            )
        ax.set_xticks([t[0] for t in ticks])
        ax.set_xticklabels(["|".join(t[1]) for t in ticks])
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(-12.5, 8)
        ax.set_title(title)
    axes[0].set_ylabel("$E - E_{\\mathrm{VBM}}$ (eV)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figures", "fig_si_bands.pdf"))
    summary["valleys"] = [valleys(atoms), valleys(atoms, A_EXP)]
    print(json.dumps(summary, indent=2))
    with open(os.path.join(HERE, "si_bands.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
