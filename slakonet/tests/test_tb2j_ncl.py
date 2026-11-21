"""Tests for the SOC / non-collinear slakonet -> TB2J workflow."""

import numpy as np
import pytest
from ase.build import bulk

from slakonet.tb2j_ncl import (
    SOC_ZETA_CM1,
    default_lambda_soc,
    soc_onsite,
    spinor_hamiltonian,
)


@pytest.fixture(scope="module")
def nio_model():
    from slakonet.optim import default_model
    from slakonet.tb2j_interface import build_spin_model

    nio = bulk("NiO", "rocksalt", a=4.17)
    return nio, build_spin_model(
        nio,
        default_model(),
        stoner_I={28: {2: 0.12}},
        initial_moments=[2.0, 0.0],
        kmesh=(3, 3, 3),
        verbose=False,
    )


def test_soc_onsite_spectrum(nio_model):
    """Ni d shell: j = 5/2 at +zeta (x6) and j = 3/2 at -3 zeta/2 (x4)."""
    nio, sm = nio_model
    H = soc_onsite(sm.labels, nio)
    assert np.allclose(H, H.conj().T)
    d = [i for i, lab in enumerate(sm.labels) if lab.startswith("Ni1|d")]
    idx = np.array([2 * i + s for i in d for s in (0, 1)])
    zeta = SOC_ZETA_CM1["Ni"][2] / 219474.63 * 27.211386
    e = np.sort(np.linalg.eigvalsh(H[np.ix_(idx, idx)]))
    assert np.allclose(e, [-1.5 * zeta] * 4 + [zeta] * 6, atol=1e-10)
    assert default_lambda_soc()[53][1] > default_lambda_soc()[17][1]  # I > Cl


def test_spinor_hamiltonian_structure(nio_model):
    nio, sm = nio_model
    R, HR, SR, labels = spinor_hamiltonian(
        sm, axis=(1, 0, 0), soc_strength=0.0
    )
    assert HR.shape[1] == 2 * sm.HR_up.shape[1] and labels[1].endswith("|down")
    # spin along x: the up/down blocks are equal, the exchange is in the
    # off-diagonal (sigma_x) part
    assert np.allclose(HR[:, ::2, ::2], HR[:, 1::2, 1::2])
    assert np.allclose(HR[:, ::2, 1::2].real, 0.5 * (sm.HR_up - sm.HR_dn))
    # along z it reduces to the two collinear channels
    R, HR, SR, _ = spinor_hamiltonian(sm, axis=(0, 0, 1), soc_strength=0.0)
    assert np.allclose(HR[:, ::2, ::2], sm.HR_up) and np.allclose(
        HR[:, 1::2, 1::2], sm.HR_dn
    )


def test_soc_zero_reproduces_collinear(nio_model, tmp_path):
    pytest.importorskip("TB2J")
    from TB2J.io_exchange import SpinIO

    from slakonet.tb2j_interface import gen_exchange_slakonet
    from slakonet.tb2j_ncl import gen_exchange_slakonet_soc

    nio, sm = nio_model
    ex_cl, _ = gen_exchange_slakonet(
        nio,
        ["Ni"],
        spin_model=sm,
        kmesh=(3, 3, 3),
        nz=30,
        Rcut=4.3,
        output_path=str(tmp_path / "cl"),
        verbose=False,
    )
    for soc, out in ((0.0, "soc0"), (1.0, "soc1")):
        gen_exchange_slakonet_soc(
            nio,
            ["Ni"],
            spin_model=sm,
            soc_strength=soc,
            efermi=sm.efermi,
            kmesh=(3, 3, 3),
            nz=30,
            Rcut=4.3,
            output_path=str(tmp_path / out),
            verbose=False,
        )
    d0 = SpinIO.load_pickle(str(tmp_path / "soc0"))
    d1 = SpinIO.load_pickle(str(tmp_path / "soc1"))
    for key, J in ex_cl.exchange_Jdict.items():
        assert d0.exchange_Jdict[key] == pytest.approx(J, rel=1e-6, abs=1e-9)
        assert np.abs(d0.Jani_dict[key]).max() < 1e-9
        assert np.abs(d0.dmi_ddict[key]).max() < 1e-9
        # SOC on: rocksalt Ni-Ni bonds have an inversion centre -> no DMI
        assert np.abs(d1.dmi_ddict[key]).max() < 1e-8


def _spin_half():
    """(Sx, Sy, Sz) in units of hbar."""
    return (
        np.array([[0, 1], [1, 0]], complex) / 2,
        np.array([[0, -1j], [1j, 0]], complex) / 2,
        np.array([[1, 0], [0, -1]], complex) / 2,
    )


def _assemble(blocks):
    """(uu, ud, du, dd) -> one 2n x 2n matrix in up/down block layout."""
    uu, ud, du, dd = [np.asarray(b) for b in blocks]
    n = uu.shape[0]
    M = np.zeros((2 * n, 2 * n), complex)
    M[:n, :n], M[:n, n:], M[n:, :n], M[n:, n:] = uu, ud, du, dd
    return M


def _ls_from_L(L):
    """sum_a L_a S_a for a list of three [n, n] orbital matrices."""
    n = L[0].shape[0]
    M = np.zeros((2 * n, 2 * n), complex)
    for La, Sa in zip(L, _spin_half()):
        for su in range(2):
            for sv in range(2):
                M[su * n : (su + 1) * n, sv * n : (sv + 1) * n] += (
                    La * Sa[su, sv]
                )
    return M


def test_p_shell_LS_matches_cartesian_epsilon():
    """p-shell L.S against L built from the Cartesian epsilon tensor.

    Independent of the real <-> complex transformation soc.py uses, which
    is the point: that transformation carried a sign error on p_y until
    Nov 2026 and the resulting matrix was P (L.S) P with P = diag(-1,1,1),
    i.e. L.S with the spin y-axis reflected relative to the orbital frame.
    Its *eigenvalues* are those of L.S, so a spectrum test cannot see it --
    only a matrix comparison can, and only the matrix matters once it is
    mixed against H, which is what sets the sign of a DMI vector.
    """
    from slakonet.soc import _p_LS_blocks

    # (L_a)_{bc} = -i eps_{abc} in the Cartesian basis (px, py, pz)
    eps = np.zeros((3, 3, 3))
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        eps[a, b, c], eps[a, c, b] = 1.0, -1.0
    perm = [1, 2, 0]  # Cartesian (x, y, z) -> slakonet's (py, pz, px)
    L = [(-1j * eps[a])[np.ix_(perm, perm)] for a in range(3)]

    got = _assemble(_p_LS_blocks())
    assert np.abs(got - _ls_from_L(L)).max() < 1e-12
    # l = 1: j = 1/2 at -zeta (x2), j = 3/2 at +zeta/2 (x4)
    assert np.allclose(
        np.linalg.eigvalsh(got), [-1.0] * 2 + [0.5] * 4, atol=1e-12
    )


def test_d_shell_LS_matches_ladder_operators():
    """d-shell L.S against L built from the l = 2 ladder operators."""
    from slakonet.soc import _d_LS_blocks

    s2 = np.sqrt(2.0)
    # V[m, real] = <m | real>, m = -2 .. +2, Condon-Shortley phases
    V = np.zeros((5, 5), complex)
    V[0, 0], V[4, 0] = 1j / s2, -1j / s2  # dxy    =  i(|-2> - |+2>)/sqrt2
    V[1, 1], V[3, 1] = 1j / s2, 1j / s2  # dyz    =  i(|-1> + |+1>)/sqrt2
    V[2, 2] = 1.0  # dz2    =   |0>
    V[1, 3], V[3, 3] = 1 / s2, -1 / s2  # dxz    =   (|-1> - |+1>)/sqrt2
    V[0, 4], V[4, 4] = 1 / s2, 1 / s2  # dx2-y2 =   (|-2> + |+2>)/sqrt2

    m = np.arange(-2, 3, dtype=float)
    Lz = np.diag(m).astype(complex)
    Lp = np.zeros((5, 5), complex)
    for i in range(4):
        Lp[i + 1, i] = np.sqrt(6 - m[i] * (m[i] + 1))
    Lm = Lp.conj().T
    L = [V.conj().T @ A @ V for A in ((Lp + Lm) / 2, (Lp - Lm) / 2j, Lz)]

    got = _assemble(_d_LS_blocks())
    assert np.abs(got - _ls_from_L(L)).max() < 1e-12
    # l = 2: j = 3/2 at -3 zeta/2 (x4), j = 5/2 at +zeta (x6)
    assert np.allclose(
        np.linalg.eigvalsh(got), [-1.5] * 4 + [1.0] * 6, atol=1e-12
    )


@pytest.fixture(scope="module")
def wz_mno_dmi(tmp_path_factory):
    """DMI of wurtzite MnO at full and half SOC.

    Wurtzite (P6_3mc) has no inversion centre anywhere, so Moriya's rule
    does not kill D on any bond -- unlike the rocksalt NiO used above,
    where every Ni-Ni bond midpoint is an O site and D must vanish. It is
    also a wide-gap insulator in this model (~5.7 eV), which the force
    theorem needs: with E_F in a band the occupied subspace moves when SOC
    is switched on and D stops being first order in zeta. 4 atoms, ~30 s.
    """
    pytest.importorskip("TB2J")
    from TB2J.io_exchange import SpinIO

    from slakonet.optim import default_model
    from slakonet.tb2j_interface import build_spin_model
    from slakonet.tb2j_ncl import CM1_TO_HA, gen_exchange_slakonet_soc

    atoms = bulk("MnO", "wurtzite", a=3.30, c=5.30)
    sm = build_spin_model(
        atoms,
        default_model(),
        stoner_I={25: {2: 0.13}},
        initial_moments=[4.0, 0.0, 4.0, 0.0],
        kmesh=(3, 3, 3),
        verbose=False,
    )
    # Mn 3d, plus O 2p so the ligand p path is exercised too (neither is in
    # SOC_ZETA_CM1: it carries 3d metals and the halogens)
    lam = {25: {2: 310.0 * CM1_TO_HA}, 8: {1: 151.0 * CM1_TO_HA}}
    out = {}
    base = tmp_path_factory.mktemp("wzmno")
    for strength in (1.0, 0.5):
        path = str(base / f"soc{strength}")
        gen_exchange_slakonet_soc(
            atoms,
            ["Mn"],
            spin_model=sm,
            soc_strength=strength,
            lambda_soc=lam,
            efermi=sm.efermi,
            kmesh=(3, 3, 3),
            nz=30,
            Rcut=4.0,
            output_path=path,
            verbose=False,
        )
        out[strength] = SpinIO.load_pickle(path)
    return out[1.0], out[0.5]


def test_dmi_is_nonzero_on_a_noncentrosymmetric_lattice(wz_mno_dmi):
    """The positive counterpart to the NiO null test: D must NOT vanish.

    Guards against a workflow that returns zeros (or noise) for every
    structure and still passes every symmetry-forbidden check.
    """
    full, _ = wz_mno_dmi
    norms = {k: np.linalg.norm(D) for k, D in full.dmi_ddict.items()}
    assert len(norms) > 0
    dmax = max(norms.values())
    # well above the 1e-8 eV floor the NiO null test asserts
    assert dmax > 1e-6, f"max|D| = {dmax:.2e} eV, DMI is effectively zero"
    # and |D|/|J| must stay in the perturbative range: a metallic or
    # badly-integrated run gives |D| of order |J|, which is unphysical
    jmax = max(abs(v) for v in full.exchange_Jdict.values())
    assert 1e-4 < dmax / jmax < 0.2, f"|D|/|J| = {dmax / jmax:.3f}"


def test_dmi_is_antisymmetric(wz_mno_dmi):
    """D_ij = -D_ji, exactly -- it is built into the tensor's definition."""
    full, _ = wz_mno_dmi
    worst, checked = 0.0, 0
    for (R, i, j), D in full.dmi_ddict.items():
        mirror = (tuple(-np.asarray(R)), j, i)
        if mirror in full.dmi_ddict:
            checked += 1
            worst = max(
                worst,
                np.abs(
                    np.asarray(D) + np.asarray(full.dmi_ddict[mirror])
                ).max(),
            )
    assert checked > 0
    assert worst < 1e-12, f"max|D_ij + D_ji| = {worst:.2e} eV"


def test_dmi_is_first_order_in_the_soc_constant(wz_mno_dmi):
    """Halving zeta must halve D.

    DMI is first order in SOC, so |D(zeta)| / |D(zeta/2)| = 2. A constant
    offset would push the ratio to 1 and a purely second-order term to 4;
    the small excess over 2 seen here is the genuine d x p cross term,
    which is second order because it needs SOC on both sites.
    """
    full, half = wz_mno_dmi
    nfull = {k: np.linalg.norm(D) for k, D in full.dmi_ddict.items()}
    dmax = max(nfull.values())
    ratios = [
        nfull[k] / np.linalg.norm(half.dmi_ddict[k])
        for k in nfull
        if nfull[k] > 0.05 * dmax
    ]
    assert len(ratios) >= 4
    assert 1.8 < min(ratios) and max(ratios) < 2.4, (
        f"|D(zeta)|/|D(zeta/2)| spans {min(ratios):.3f}..{max(ratios):.3f}, "
        "expected ~2 (first order in SOC)"
    )
