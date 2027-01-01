"""Exchange constants and magnons: SlaKoNet -> TB2J -> spin-wave theory.

Three steps, each usable on its own:

1. ``spin_scf``      collinear Stoner mean field on the Lowdin-orthogonalised
                     SlaKoNet Hamiltonian, giving H_up and H_dn;
2. ``exchange_tb2j`` distance-resolved J_ij from the magnetic force theorem
                     (Liechtenstein et al. 1987), evaluated by TB2J;
3. ``magnon_energies`` linear spin-wave theory on those J_ij.

Conventions follow TB2J: E = -sum_{i != j} J_ij e_i . e_j with unit vectors,
every pair counted twice, and J > 0 ferromagnetic. An energy *per bond*
quoted as E = sum_<ij> K s_i . s_j (K > 0 antiferromagnetic) is K = -2 J.

What the model leaves out matters for reading the numbers. The exchange
field is an on-site Stoner shift whose strength ``stoner_I`` is an input, not
a prediction, and J_ij depends on it strongly. The charge density is not
updated, and there is no spin-orbit coupling, hence no anisotropy gap.

The Stoner shift acts on Lowdin orbitals, whereas
``slakonet.magnetism.compute_spin_polarized_bands`` applies it to the
non-orthogonal ones with Mulliken moments. The force theorem needs the
spin splitting to be strictly on-site, which is only true in the
orthogonal basis; moments from the two routines therefore differ slightly.

TB2J is an optional dependency: ``pip install TB2J``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import itertools

import numpy as np

from slakonet.hr_export import lowdin
from slakonet.magnetism import DEFAULT_STONER_I
from slakonet.negf import HARTREE_TO_EV, _make_calc, hs_at_kpoints


def _occupation(e, mu, kT):
    return 0.5 * (1.0 - np.tanh(np.clip((e - mu) / (2 * kT), -300, 300)))


def _fermi_level(evals, n_elec, kT):
    """mu such that sum(f)/n_k = n_elec; evals is [spin, k, band]."""
    nk = evals.shape[1]
    lo, hi = evals.min() - 1.0, evals.max() + 1.0
    for _ in range(100):
        mu = 0.5 * (lo + hi)
        if _occupation(evals, mu, kT).sum() / nk < n_elec:
            lo = mu
        else:
            hi = mu
    return 0.5 * (lo + hi)


@dataclass
class SpinTB:
    """Converged collinear mean field. Energies in eV, moments in mu_B."""

    atoms: object
    kmesh: tuple
    kpts: np.ndarray
    Hk: np.ndarray  # [k, orb, orb], spin-independent part
    shift: np.ndarray  # [orb]; H_up = Hk + shift, H_dn = Hk - shift
    orb_atom: np.ndarray
    orb_l: np.ndarray
    moments: np.ndarray
    fermi: float
    gap: float
    kT: float
    converged: bool
    stoner_I: dict = field(default_factory=dict)

    def h_spin(self, spin):
        sign = 1.0 if spin == 0 else -1.0
        return self.Hk + sign * np.diag(self.shift)[None]


def spin_scf(
    atoms,
    model,
    moments,
    stoner_I=None,
    kmesh=(7, 7, 7),
    cutoff=10.0,
    kT=0.025,
    mixing=0.4,
    tol=1e-5,
    max_iter=300,
    device="cpu",
):
    """Self-consistent collinear Stoner mean field.

    moments : initial moment of every atom (mu_B); its sign pattern selects
        the magnetic order.
    stoner_I : {Z: {l: I}} in Hartree, merged over ``DEFAULT_STONER_I``.
    kmesh : Gamma-centred and odd, so that it is closed under k -> -k and
        coincides with the mesh used for the exchange constants.
    """
    kmesh = tuple(int(n) for n in kmesh)
    if any(n % 2 == 0 for n in kmesh):
        raise ValueError(f"kmesh must be odd in every direction, got {kmesh}")
    moments = np.asarray(moments, dtype=float)
    if moments.shape != (len(atoms),):
        raise ValueError("need one initial moment per atom")

    table = {z: dict(v) for z, v in DEFAULT_STONER_I.items()}
    for z, v in (stoner_I or {}).items():
        table.setdefault(z, {}).update(v)

    calc = _make_calc(atoms, model, cutoff=cutoff, device=device)
    kpts = np.array(
        list(itertools.product(*[np.arange(n) / n for n in kmesh]))
    )
    H, S = hs_at_kpoints(calc, kpts)
    H = np.moveaxis(H.cpu().numpy().astype(complex), -1, 0)
    S = np.moveaxis(S.cpu().numpy().astype(complex), -1, 0)
    H = 0.5 * (H + H.conj().transpose(0, 2, 1))
    S = 0.5 * (S + S.conj().transpose(0, 2, 1))
    Hk = np.stack([lowdin(h, s) for h, s in zip(H, S)])
    Hk = 0.5 * (Hk + Hk.conj().transpose(0, 2, 1))

    Z = atoms.get_atomic_numbers()
    orb_atom, orb_l = [], []
    for ia, z in enumerate(Z):
        for el in calc.shell_dict[int(z)]:
            orb_atom += [ia] * (2 * el + 1)
            orb_l += [el] * (2 * el + 1)
    orb_atom, orb_l = np.array(orb_atom), np.array(orb_l)
    if len(orb_atom) != Hk.shape[-1]:
        raise RuntimeError("orbital bookkeeping does not match H(k)")
    strength = HARTREE_TO_EV * np.array(
        [
            table.get(int(Z[a]), {}).get(int(el), 0.0)
            for a, el in zip(orb_atom, orb_l)
        ]
    )
    n_elec = float(calc.nelectron.flatten()[0])

    def solve(m):
        shift = -0.5 * strength * m[orb_atom]
        ev, pop = [], []
        for sign in (1.0, -1.0):
            e, c = np.linalg.eigh(Hk + sign * np.diag(shift)[None])
            ev.append(e)
            pop.append(np.abs(c) ** 2)
        ev = np.stack(ev)
        mu = _fermi_level(ev, n_elec, kT)
        occ = _occupation(ev, mu, kT)
        n = [np.einsum("kob,kb->o", p, f) for p, f in zip(pop, occ)]
        dn = (n[0] - n[1]) / len(kpts)
        m_new = np.bincount(orb_atom, weights=dn, minlength=len(Z))
        return shift, ev, mu, m_new

    m, converged = moments.copy(), False
    for _ in range(max_iter):
        m_new = solve(m)[-1]
        if np.abs(m_new - m).max() < tol:
            converged = True
            break
        m = (1 - mixing) * m + mixing * m_new
    shift, ev, mu, m_out = solve(m)
    below, above = ev[ev <= mu], ev[ev > mu]
    gap = float(above.min() - below.max()) if len(above) else np.inf
    return SpinTB(
        atoms=atoms,
        kmesh=kmesh,
        kpts=kpts,
        Hk=Hk,
        shift=shift,
        orb_atom=orb_atom,
        orb_l=orb_l,
        moments=m_out,
        fermi=float(mu),
        gap=gap,
        kT=kT,
        converged=converged,
        stoner_I=table,
    )


@dataclass
class Exchange:
    """J_ij in the TB2J convention (see module docstring), in meV.

    ``bonds`` holds (i, j, R, distance, J) with i, j indexing ``sites``, and
    lists both (i, j, R) and (j, i, -R).
    """

    cell: np.ndarray
    positions: np.ndarray  # cartesian, magnetic sites only
    moments: np.ndarray  # signed, mu_B
    bonds: list
    sites: list

    def shells(self, decimals=2):
        """Rows (distance, parallel?, bonds per site, mean J, spread)."""
        groups = {}
        for i, j, _, d, J in self.bonds:
            par = self.moments[i] * self.moments[j] > 0
            groups.setdefault((round(d, decimals), par), []).append(J)
        n = len(self.sites)
        return [
            (d, par, len(v) / n, float(np.mean(v)), float(np.ptp(v)))
            for (d, par), v in sorted(groups.items())
        ]

    def shell_averaged(self, decimals=2):
        """Copy with one J per distance, over parallel and antiparallel bonds.

        Force-theorem J's inherit the symmetry of the magnetic state, which
        is lower than that of the lattice, so bonds equivalent in the crystal
        come out slightly different. In fcc AFM-II that is enough to
        destabilise the accidental zero modes that J_1 alone cannot lift.
        Averaging is what a fit with one J per shell assumes. It is wrong if
        crystallographically distinct bonds share a distance: compare with
        ``shells()`` first.
        """
        groups = {}
        for b in self.bonds:
            groups.setdefault(round(b[3], decimals), []).append(b[4])
        mean = {d: float(np.mean(v)) for d, v in groups.items()}
        bonds = [(*b[:4], mean[round(b[3], decimals)]) for b in self.bonds]
        return replace(self, bonds=bonds)


def exchange_tb2j(
    spin_tb, elements, rcut=9.0, nz=60, output_path="TB2J_results"
):
    """Exchange constants from TB2J, on the same k-mesh as the SCF."""
    try:
        from HamiltonIO.wannier.wannier_hamiltonian import WannierHam
        from TB2J.exchangeCL2 import ExchangeCL2
    except ImportError as err:
        raise ImportError(
            "exchange_tb2j needs TB2J: pip install TB2J"
        ) from err

    s, atoms = spin_tb, spin_tb.atoms
    Rs = np.array(
        list(itertools.product(*[range(-(n // 2), n // 2 + 1) for n in s.kmesh]))
    )
    phase = np.exp(-2j * np.pi * (s.kpts @ Rs.T)) / len(s.kpts)
    xred = atoms.get_scaled_positions()[s.orb_atom]
    models = []
    for spin in (0, 1):
        HR = np.einsum("kn,kab->nab", phase, s.h_spin(spin))
        tb = WannierHam(
            HR.shape[-1],
            data={tuple(int(x) for x in R): h for R, h in zip(Rs, HR)},
            positions=xred,
        )
        tb.set_atoms(atoms)
        models.append(tb)

    symbols = atoms.get_chemical_symbols()
    count, label = {}, []
    for sym in symbols:
        count[sym] = count.get(sym, 0) + 1
        label.append(f"{sym}{count[sym]}")
    basis = [f"{label[a]}|orb{o}|" for o, a in enumerate(s.orb_atom)]

    calc = ExchangeCL2(
        tbmodels=tuple(models),
        atoms=atoms,
        basis=basis,
        efermi=s.fermi,
        magnetic_elements=list(elements),
        kmesh=list(s.kmesh),
        kpts=s.kpts,
        kweights=np.full(len(s.kpts), 1.0 / len(s.kpts)),
        smearing=s.kT,
        nz=nz,
        Rcut=rcut,
        # TB2J drops bands more than 5.1 eV above E_F by default; the basis
        # is small, so keep them all
        eigen_emax=np.inf,
        output_path=output_path,
        description="SlaKoNet Hamiltonian, Lowdin basis, Stoner mean field",
    )
    calc.calculate_all()
    if output_path is not None:
        calc.write_output(path=output_path)

    sites = list(calc.ind_mag_atoms)
    bonds = []
    for (R, i, j), J in calc.exchange_Jdict.items():
        d = calc.distance_dict[(R, i, j)][1]
        bonds.append((i, j, tuple(R), float(d), 1e3 * float(np.real(J))))
    return Exchange(
        cell=np.asarray(atoms.get_cell()[:]),
        positions=atoms.get_positions()[sites],
        moments=calc.spinat[sites, 2].copy(),
        bonds=bonds,
        sites=sites,
    )


def magnon_energies(exchange, qpts, moments=None, tol=1e-3, strict=True):
    """Linear spin-wave energies in meV, [n_q, n_sites].

    qpts : cartesian wavevectors in 1/Angstrom (2 pi included).
    moments : signed moments to use instead of the computed ones, e.g. the
        nominal 2S of a local-moment insulator.

    Linearised precession about the collinear state gives
        M_ab(q) = (4/|m_a|) [delta_ab sum_c J_ac(0) s_c - s_a J_ab(q)],
    s being the spin signs; its eigenvalues come in +/- pairs for an
    antiferromagnet, of which the magnitude is returned. Raises ValueError
    if the assumed order is not a minimum of the exchange energy, unless
    ``strict`` is False, in which case unstable modes come out as zero.
    """
    m = np.asarray(exchange.moments if moments is None else moments, float)
    sgn, n = np.sign(m), len(m)
    if np.any(np.abs(m) < 1e-3):
        raise ValueError("a magnetic site has zero moment")
    q = np.atleast_2d(np.asarray(qpts, float))
    ia = np.array([b[0] for b in exchange.bonds])
    ja = np.array([b[1] for b in exchange.bonds])
    R = np.array([b[2] for b in exchange.bonds])
    J = np.array([b[4] for b in exchange.bonds])
    vec = R @ exchange.cell + exchange.positions[ja] - exchange.positions[ia]

    onsite = np.zeros(n)
    np.add.at(onsite, ia, J * sgn[ja])
    Jq = np.zeros((len(q), n, n), complex)
    ph = J * np.exp(1j * (q @ vec.T))
    for b in range(len(J)):
        Jq[:, ia[b], ja[b]] += ph[:, b]

    # energy Hessian for transverse tilts; negative -> wrong ground state
    hess = np.diag(onsite * sgn)[None] - Jq
    low = np.linalg.eigvalsh(hess).min()
    if strict and low < -tol * max(1.0, np.abs(onsite).max()):
        raise ValueError(
            f"the assumed magnetic order is unstable (Hessian {low:.3g} meV)"
        )
    M = (4.0 / np.abs(m))[None, :, None] * (
        np.diag(onsite)[None] - sgn[None, :, None] * Jq
    )
    return np.sort(np.abs(np.linalg.eigvals(M).real), axis=1)


def q_path(points, labels, n=60):
    """Straight segments between cartesian q-points.

    Returns (q, x, tick positions, tick labels). ``None`` in ``points``
    (with any label) marks a break, so that no line is drawn across it: the
    path then contains a NaN row.
    """
    q, x, ticks, names, pos, prev = [], [], [], [], 0.0, None
    for p, lab in zip(points, labels):
        if p is None:
            q.append(np.full(3, np.nan))
            x.append(pos)
            prev = None
            continue
        p = np.asarray(p, float)
        if prev is None:
            if names:
                names[-1] += "|" + lab
            else:
                ticks.append(pos)
                names.append(lab)
        else:
            length = np.linalg.norm(p - prev)
            for t in np.linspace(0, 1, n):
                q.append(prev + t * (p - prev))
                x.append(pos + t * length)
            pos += length
            ticks.append(pos)
            names.append(lab)
        prev = p
    return np.array(q), np.array(x), ticks, names
