"""
make_hamiltonians.py -- H(k) and S(k) for the six VQD benchmark materials.

Evaluates SlaKoNet along the standard high-symmetry path (line density 10),
keeps s,p on main-group atoms and s,p,d on transition metals (Si_spd: s,p,d on
Si), converts Hartree to eV, Hermitizes, and applies the Loewdin transform
H' = S^-1/2 H S^-1/2.
Energies are stored relative to the Fermi level of the same truncated model,
computed on a uniform 16^3 k-grid.

Run:  python make_hamiltonians.py [material ...]
Out:  data/ham_<material>.npz
"""

import json
import os
import sys

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

from common import MODEL, POSCARS, _load_model, _Subset, atoms_from_poscar
from fig_si_bands import SI_POSCAR, path_axis

H2E = 27.211  # Hartree to eV, as in slakonet.main
KT = 0.025  # eV, Fermi smearing used by SlaKoNet
HERE = os.path.dirname(os.path.abspath(__file__))
JID = {
    "Al": "JVASP-816",
    "Si": "JVASP-1002",
    "Si_spd": "JVASP-1002",
    "Ta": "JVASP-1014",
    "V": "JVASP-1041",
    "Nb": "JVASP-934",
    "ZrN": "JVASP-19679",
}
NVAL = {"Al": 3, "Si": 4, "V": 5, "Nb": 5, "Ta": 5, "Zr": 4, "N": 5}
MAIN_GROUP = {"Al", "Si", "N"}


def h_and_s(atoms, kfrac, full=False):
    """H(k) (eV) and S(k), truncated to the VQD basis and Hermitized."""
    from slakonet.atoms import Geometry
    from slakonet.main import SimpleDftb
    from slakonet.optim import kpts_to_klines

    k = [list(map(float, p)) for p in kfrac]
    if len(k) % 2:  # kpts_to_klines pairs points
        k.append(k[-1])
    calc = SimpleDftb(
        Geometry.from_ase_atoms([atoms.ase_converter()]),
        _Subset(_load_model(MODEL), atoms.elements),
        klines=kpts_to_klines(k, default_points=2),
        device="cpu",
        compute_forces=False,
        repulsive=False,
    )
    calc.calculate()
    keep = []
    for i, el in enumerate(atoms.elements):
        n = 4 if el in MAIN_GROUP and not full else 9
        keep += [9 * i + j for j in range(n)]
    norb = 9 * atoms.num_atoms
    out = []
    for m in (calc.hamiltonian, calc.overlap):
        m = np.squeeze(m.detach().cpu().numpy()).astype(complex)
        if m.shape[0] != len(k):  # move the k axis to the front
            m = np.moveaxis(m, m.shape.index(len(k)), 0)
        assert m.shape == (len(k), norb, norb), m.shape
        m = m[: len(kfrac)][:, keep][:, :, keep]
        out.append((m + m.conj().swapaxes(1, 2)) / 2)
    return out[0] * H2E, out[1]


def lowdin(H, S):
    """H' = S^-1/2 H S^-1/2 at every k-point."""
    w, v = np.linalg.eigh(S)
    x = np.einsum("kij,kj,klj->kil", v, w**-0.5, v.conj())
    Hp = x @ H @ x
    return (Hp + Hp.conj().swapaxes(1, 2)) / 2


def fermi_level(atoms, nk=16, full=False):
    f = np.arange(nk) / nk
    grid = np.stack(np.meshgrid(f, f, f, indexing="ij"), -1).reshape(-1, 3)
    e = np.linalg.eigvalsh(lowdin(*h_and_s(atoms, grid, full)))
    nel = sum(NVAL[el] for el in atoms.elements)

    def excess(mu):
        x = np.clip((e - mu) / KT, -60, 60)
        return 2 * (1 / (1 + np.exp(x))).sum() / len(e) - nel

    return brentq(excess, e.min(), e.max())


def main(names):
    from jarvis.core.kpoints import Kpoints3D

    for name in names:
        full = name.endswith("_spd")
        poscar = SI_POSCAR if name[:2] == "Si" else POSCARS[name]
        atoms = atoms_from_poscar(poscar)
        kp = Kpoints3D().kpath(atoms=atoms, line_density=10)
        k = np.array(kp.kpts)
        H, S = h_and_s(atoms, k, full)
        Hp = lowdin(H, S)
        ref = [eigh(h, s, eigvals_only=True) for h, s in zip(H, S)]
        err = np.abs(np.linalg.eigvalsh(Hp) - ref).max()
        ef = fermi_level(atoms, full=full)
        Hp -= ef * np.eye(Hp.shape[1])
        x, ticks = path_axis(kp, atoms)
        np.savez_compressed(
            f"{HERE}/data/ham_{name}.npz",
            H=Hp,
            k=k,
            x=x,
            ticks=json.dumps(ticks),
            jid=JID[name],
            efermi=ef,
        )
        print(
            f"{name}: nk={len(k)} N={Hp.shape[1]} E_F={ef:.4f} eV "
            f"|H' vs generalized|max={err:.1e} eV"
        )


if __name__ == "__main__":
    main(sys.argv[1:] or list(JID))
