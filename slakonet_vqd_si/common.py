"""
common.py -- shared routines for the SlaKoNet-VQD supplementary scripts.

Provides:
  * ipt_dmft        : real-axis IPT-DMFT impurity solver (returns A, Sigma, Z)
  * slako_eig_grid  : SlakoNet eigenvalues on an N x N x N fractional k-grid
  * dos_from_eigs   : Gaussian-broadened density of states
  * POSCARS         : JARVIS ground-state structures used in the paper

Dependencies: numpy, scipy, torch, slakonet, jarvis-tools.
The IPT solver follows the TB+DMFT implementation in the AtomGPT/JARVIS stack.
"""

from functools import lru_cache

import numpy as np


# ---------------------------------------------------------------------------
# Real-axis IPT-DMFT impurity solver (half filling / particle-hole symmetric).
# Validated on the Bethe-lattice Mott transition (Z -> 0 as U crosses U_c).
# ---------------------------------------------------------------------------
def _hilbert_dos(rho, w, zeta):
    """G(zeta) = integral rho(e) / (zeta - e) de over the grid w."""
    dw = w[1] - w[0]
    return (rho[None, :] * dw / (zeta[:, None] - w[None, :])).sum(axis=1)


def _kk(ImX):
    """Real part from imaginary part via Kramers-Kronig (Hilbert transform)."""
    from scipy.signal import hilbert

    return -np.imag(hilbert(ImX))


def ipt_dmft(rho, w, U, T=0.02, delta=0.06, n_iter=50, mix=0.6):
    """Real-axis IPT-DMFT. `rho` is the non-interacting DOS on grid `w`.
    Returns the interacting spectral function A(omega), the self-energy
    Sigma(omega), and the quasiparticle weight Z = 1/(1 - dReSigma/dw|_0)."""
    dw = w[1] - w[0]
    f = 1.0 / (1.0 + np.exp(w / max(T, 1e-3)))  # Fermi function
    Sig = np.zeros_like(w, dtype=complex)
    Gloc = _hilbert_dos(rho, w, w + 1j * delta)
    for _ in range(int(n_iter)):
        Gloc = _hilbert_dos(rho, w, w + 1j * delta - Sig)
        G0 = 1.0 / (1.0 / Gloc + Sig)  # Weiss field
        A0 = np.clip(-np.imag(G0) / np.pi, 0, None)
        p, h = A0 * f, A0 * (1 - f)  # filled / empty
        Ppp = np.convolve(p, p, "same") * dw
        Phh = np.convolve(h, h, "same") * dw
        ImSig = (
            -np.pi
            * U
            * U
            * (
                np.convolve(Ppp, h[::-1], "same") * dw
                + np.convolve(Phh, p[::-1], "same") * dw
            )
        )
        Sig = mix * (_kk(ImSig) + 1j * ImSig) + (1 - mix) * Sig
    A = np.clip(-np.imag(Gloc) / np.pi, 0, None)
    i0 = int(np.argmin(np.abs(w)))
    dRe = (Sig.real[i0 + 1] - Sig.real[i0 - 1]) / (2 * dw)
    Z = float(np.clip(1.0 / (1.0 - dRe), 0, 1)) if (1 - dRe) > 0 else 0.0
    return A, Sig, Z


# ---------------------------------------------------------------------------
# SlakoNet H(k) eigenvalues on a fractional k-grid (E_F = 0).
# ---------------------------------------------------------------------------
MODEL = None  # default parameters of SlaKoNet 2026.7.26


class _Subset:
    """Expose only the element pairs that are needed (faster to set up)."""

    def __init__(self, model, elements):
        self.skfs = {
            k: v
            for k, v in model.get_updated_skfs().items()
            if set(k.split("-")) <= set(elements)
        }

    def get_updated_skfs(self):
        return self.skfs


@lru_cache(maxsize=1)
def _load_model(model_name):
    from slakonet.optim import default_model

    return default_model(model_name=model_name)


def slako_eig_grid(atoms, N, model_name=MODEL, batch=4096):
    """SlakoNet eigenvalues on an N x N x N Gamma-centered k-grid, in the full
    s,p,d basis and including the overlap matrix.

    SlakoNet expects k-points in FRACTIONAL (reciprocal-lattice) coordinates;
    do not multiply them by the reciprocal-lattice matrix.
    Returns an array of shape (N**3, n_bands) in eV, referenced to E_F = 0."""
    import torch
    from slakonet.optim import kpts_to_klines
    from slakonet.atoms import Geometry
    from slakonet.main import SimpleDftb
    from slakonet.fermi import fermi_search

    try:  # standard BZ
        prim = atoms.get_primitive_atoms
        if prim is not None and prim.num_atoms >= 1:
            atoms = prim
    except Exception:
        pass

    f = np.arange(N) / N
    F1, F2, F3 = np.meshgrid(f, f, f, indexing="ij")
    kpts = np.column_stack([F1.ravel(), F2.ravel(), F3.ravel()])

    # Batches of k-points limit the memory; E_F is then found once for all.
    raw = []
    for i in range(0, len(kpts), batch):
        part = kpts[i : i + batch].tolist()
        n_part = len(part)
        if n_part % 2 == 1:  # kpts_to_klines pairs points
            part.append(part[-1])
        calc = SimpleDftb(
            Geometry.from_ase_atoms([atoms.ase_converter()]),
            _Subset(_load_model(model_name), atoms.elements),
            klines=kpts_to_klines(part, default_points=2),
            device="cuda" if torch.cuda.is_available() else "cpu",
            compute_forces=False,
            repulsive=False,
        )
        with torch.no_grad():
            res = calc.calculate()
            eig = res["eigenvalues"] + res["fermi_energy"]
        raw.append(eig[:, :n_part])
    raw = torch.cat(raw, dim=1)
    e_f = fermi_search(raw, calc.nelectron, kT=calc.kT)
    return (raw - e_f).cpu().numpy().squeeze(0)  # (N**3, n_bands)


def dos_from_eigs(eig, w, broaden=0.20):
    """Gaussian-broadened density of states on energy grid w, in
    states/eV per cell per spin."""
    g = np.zeros_like(w)
    norm = 1.0 / (broaden * np.sqrt(2 * np.pi))
    for e in eig.ravel():
        g += norm * np.exp(-0.5 * ((w - e) / broaden) ** 2)
    return g / eig.shape[0]


def atoms_from_poscar(poscar):
    from jarvis.io.vasp.inputs import Poscar

    return Poscar.from_string(poscar).atoms


# ---------------------------------------------------------------------------
# JARVIS ground-state POSCAR strings used in the paper.
# ---------------------------------------------------------------------------
POSCARS = {
    # --- superconductor panel ----------------------------------------------
    "Al": """System
1.0
2.4907700981617955 -1.4394159e-09 1.4380466239515413
0.8302566980301707 2.348320626706396 1.438046623951541
-4.0712845e-09 -2.878833e-09 2.8760942620064256
Al
1
direct
0.0 0.0 0.0 Al
""",  # JVASP-816, fcc
    "V": """System
1.0
2.440154357540353 -5.255611657e-07 -0.8627256797799738
-1.2200781432484988 2.1132354435583904 -0.8627257113023042
-2.673181602e-07 -5.007026676e-07 2.5881752875824886
V
1
direct
0.0 0.0 0.0 V
""",  # JVASP-1041, bcc
    "Ta": """System
1.0
2.703977313667005 -1.5827678e-08 -0.9559999878788132
-1.3519886719534453 2.3417132786475428 -0.9559999919054561
-5.09645835e-08 -9.28683284e-08 2.8680008188731025
Ta
1
direct
0.0 0.0 0.0 Ta
""",  # JVASP-1014, bcc
    "Nb": """System
1.0
2.710013104329798 -1.69315083e-08 -0.9581338848489495
-1.3550060590860127 2.3469401801394354 -0.9581338617955832
-3.83208346e-08 -3.97466397e-08 2.874402544712113
Nb
1
direct
0.0 0.0 0.0 Nb
""",  # JVASP-934, bcc
    "ZrN": """System
1.0
2.8184987007075537 1.8156586e-09 1.62726074082761
0.9394992363662539 2.657306216396032 1.6272607408276103
1.8797082e-09 1.3291546e-09 3.25452247514372
Zr N
1 1
direct
0.5 0.5 0.5 Zr
0.0 0.0 0.0 N
""",  # JVASP-19679, rock-salt
    # --- strongly correlated cuprate --------------------------------------
    "La2CuO4": """System
1.0
3.6603287196248417 7.616996e-10 -1.017636698699723
-0.2829216484220962 3.6493781250458217 -1.0176366990345078
0.011667307021099 0.0126067154076887 7.133686584147045
La Cu O
2 1 4
direct
0.6385661206489597 0.6385661206489961 0.2771322412978737 La
0.3614338793510404 0.36143387935100363 0.7228677587021264 La
0.0 0.0 0.0 Cu
0.8151501005115432 0.8151501005114886 0.6303012010231595 O
0.18484989948845676 0.18484989948851155 0.36969879897684066 O
0.0 0.5 0.0 O
0.5 0.0 0.0 O
""",  # JVASP-7907, I4/mmm
}
