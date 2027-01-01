"""Exchange constants and spin waves.

The spin-wave part is checked against closed-form dispersions, and the
TB2J part against an independent evaluation of the same force-theorem
expression (a double sum over eigenstates instead of a contour integral),
which fixes sign, factor of two and the R -> -R bookkeeping.
"""

import numpy as np
import pytest
from ase import Atoms

from slakonet.magnon import (
    Exchange,
    _occupation,
    exchange_tb2j,
    magnon_energies,
    spin_scf,
)

A = 4.17


def rocksalt_afm2(x="Ni", a=A):
    cell = a * np.array([[1, 0.5, 0.5], [0.5, 1, 0.5], [0.5, 0.5, 1]])
    frac = [[0] * 3, [0.5] * 3, [0.25] * 3, [0.75] * 3]
    return Atoms(f"{x}2O2", scaled_positions=frac, cell=cell, pbc=True)


def heisenberg(cell, frac, moments, shells):
    """Exchange object with J set by distance: shells = [(d, J), ...]."""
    cell = np.asarray(cell, float)
    pos = np.asarray(frac, float) @ cell
    bonds = []
    for i in range(len(pos)):
        for j in range(len(pos)):
            for R in np.ndindex(7, 7, 7):
                R = np.array(R) - 3
                d = np.linalg.norm(R @ cell + pos[j] - pos[i])
                for d0, J in shells:
                    if abs(d - d0) < 1e-3:
                        bonds.append((i, j, tuple(R), d, J))
    return Exchange(cell, pos, np.array(moments, float), bonds, [*range(len(pos))])


def test_ferromagnetic_cubic_dispersion():
    J, m = 3.0, 2.2
    ex = heisenberg(np.eye(3) * 3.0, [[0, 0, 0]], [m], [(3.0, J)])
    q = np.random.default_rng(0).random((5, 3)) * 2
    want = 4 * J / m * (6 - 2 * np.cos(3.0 * q).sum(axis=1))
    assert np.allclose(magnon_energies(ex, q)[:, 0], want)


def test_antiferromagnetic_chain_dispersion():
    # two-sublattice chain: omega = (4/m) 2|J| |sin(q d)|
    J, m, d = -5.0, 2.0, 2.0
    ex = heisenberg(
        np.diag([2 * d, 50, 50]), [[0, 0, 0], [0.5, 0, 0]], [m, -m], [(d, J)]
    )
    q = np.zeros((7, 3))
    q[:, 0] = np.linspace(0.05, 1.5, 7)
    want = 4 / m * 2 * abs(J) * np.abs(np.sin(q[:, 0] * d))
    got = magnon_energies(ex, q)
    assert np.allclose(got, want[:, None], atol=1e-6)


def test_wrong_ground_state_is_refused():
    ex = heisenberg(np.eye(3) * 3.0, [[0, 0, 0]], [2.0], [(3.0, -1.0)])
    with pytest.raises(ValueError, match="unstable"):
        magnon_energies(ex, [[0.3, 0.1, 0.0]])


def test_shell_average_restores_afm2_stability():
    """Unequal J_1 on parallel/antiparallel bonds makes AFM-II unstable."""
    at = rocksalt_afm2()
    ex = heisenberg(
        at.cell[:],
        [[0] * 3, [0.5] * 3],
        [2, -2],
        [(A / 2**0.5, 0.5), (A, -9.5)],
    )
    ex.bonds = [
        (*b[:4], b[4] + (0.03 if b[0] != b[1] and b[3] < 3 else 0))
        for b in ex.bonds
    ]
    x_point = [[0, 2 * np.pi / A, 0]]
    with pytest.raises(ValueError, match="unstable"):
        magnon_energies(ex, x_point)
    assert np.allclose(
        magnon_energies(ex.shell_averaged(), x_point), 0, atol=1e-3
    )


def test_neutron_exchange_reproduces_nio_band_top():
    """J_1, J_2 of Hutchings & Samuelsen: about 110-115 meV."""
    at = rocksalt_afm2()
    ex = heisenberg(
        at.cell[:],
        [[0] * 3, [0.5] * 3],
        [2, -2],
        [(A / 2**0.5, 1.37 / 2), (A, -19.01 / 2)],
    )
    w = magnon_energies(ex, [[np.pi / A, 2 * np.pi / A, 0]])
    assert w.max() == pytest.approx(109.5, abs=0.5)


def test_even_mesh_is_refused():
    with pytest.raises(ValueError, match="odd"):
        spin_scf(rocksalt_afm2(), None, [2, -2, 0, 0], kmesh=(4, 4, 4))


@pytest.fixture(scope="module")
def nio():
    from slakonet.optim import default_model

    model = default_model(elements=["Ni", "O"]).float()
    return spin_scf(
        rocksalt_afm2(),
        model,
        [2, -2, 0, 0],
        stoner_I={28: {2: 0.12}},
        kmesh=(5, 5, 5),
    )


def force_theorem_by_eigenstates(s, ia, ib, R):
    """J_ij(R) in meV from sum_nm (f_n - f_m)/(e_n - e_m) matrix elements."""
    nk, n = s.kmesh[0], len(s.kpts)
    eu, cu = np.linalg.eigh(s.h_spin(0))
    ed, cd = np.linalg.eigh(s.h_spin(1))
    fu, fd = (_occupation(e, s.fermi, s.kT) for e in (eu, ed))
    A_, B_ = np.where(s.orb_atom == ia)[0], np.where(s.orb_atom == ib)[0]
    delta = 2 * s.shift
    index = np.rint(s.kpts * nk).astype(int)
    total = 0.0
    # H(k) = sum_R H(R) e^{ikR}, so G_ij(R) G_ji(-R) carries e^{+iqR}
    for iq in range(n):
        kq = (index + index[iq]) % nk
        kq = kq[:, 0] * nk * nk + kq[:, 1] * nk + kq[:, 2]
        de = eu[:, :, None] - ed[kq][:, None, :]
        df = fu[:, :, None] - fd[kq][:, None, :]
        lim = -(fu * (1 - fu) / s.kT)[:, :, None]
        ratio = np.where(
            np.abs(de) > 1e-6, df / np.where(np.abs(de) > 1e-6, de, 1), lim
        )
        ma = np.einsum(
            "o,kon,kom->knm", delta[A_], cu[:, A_], cd[kq][:, A_].conj()
        )
        mb = np.einsum(
            "o,kon,kom->knm", delta[B_], cu[:, B_].conj(), cd[kq][:, B_]
        )
        chi = (ma * mb * ratio).sum() / n
        total += chi * np.exp(2j * np.pi * s.kpts[iq] @ np.array(R)) / n
    sign = np.sign(s.moments[ia] * s.moments[ib])
    return -1e3 * total.real / 4 * sign


def test_tb2j_matches_independent_force_theorem(nio, tmp_path):
    pytest.importorskip("TB2J")
    assert nio.converged and nio.gap > 0.1
    ex = exchange_tb2j(nio, ["Ni"], rcut=4.5, output_path=str(tmp_path))
    assert np.allclose(ex.moments, nio.moments[:2], atol=1e-3)
    seen = set()
    for i, j, R, d, J in ex.bonds:
        key = (round(d, 2), i == j)
        if key in seen:
            continue
        seen.add(key)
        ref = force_theorem_by_eigenstates(nio, i, j, R)
        assert J == pytest.approx(ref, abs=0.02 + 0.01 * abs(ref)), (i, j, R)
    assert len(seen) == 3
