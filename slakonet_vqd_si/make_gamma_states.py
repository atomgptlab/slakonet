"""
make_gamma_states.py -- VQD-fitted states at Gamma for the hardware runs.

1. Orbitals are assigned to computational basis states so that few
   qubit-wise commuting groups (measurement settings) are needed. This
   permutes H and leaves its eigenvalues unchanged.
2. All bands are fitted by VQD (circuit6, L-BFGS-B, noiseless).

Usage: python make_gamma_states.py Nb 1; python make_gamma_states.py ZrN 2
Out:   data/gamma_<MATERIAL>.npz
"""

import os
import sys

import numpy as np
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

from vqd_solver import PAD, compile_circuit, energy, state

HERE = os.path.dirname(os.path.abspath(__file__))


def embed(H, labels, n, pad):
    """Place H on the basis states `labels`; other states get energy pad."""
    M = np.eye(2**n, dtype=complex) * pad
    M[np.ix_(labels, labels)] = H
    return M


def settings(M):
    """Number of qubit-wise commuting groups, without the identity."""
    op = SparsePauliOp.from_operator(M).simplify(atol=1e-4)
    terms = [(a, b) for a, b in op.to_list() if set(a) != {"I"}]
    return len(SparsePauliOp.from_list(terms).group_commuting(True))


def relabel(H, n, restarts=40, steps=4000):
    """Simulated annealing over assignments of orbitals to basis states."""
    N, dim, mean = len(H), 2**n, np.trace(H).real / len(H)
    pairs = [(a, b) for a in range(N) for b in range(a) if abs(H[a, b]) > 1e-4]

    def cost(p):
        flips = {p[a] ^ p[b] for a, b in pairs}
        return sum(3.0 ** bin(x).count("1") for x in flips)

    rng = np.random.default_rng(0)
    best, count = None, None
    for _ in range(restarts):
        q = rng.permutation(dim)
        c, T = cost(q[:N]), 5.0
        for _ in range(steps):
            a, b = rng.integers(N), rng.integers(dim)
            q[[a, b]] = q[[b, a]]
            new = cost(q[:N])
            if new <= c or rng.random() < np.exp((c - new) / T):
                c = new
            else:
                q[[a, b]] = q[[b, a]]
            T *= 0.9985
        g = settings(embed(H, q[:N], n, mean))
        if count is None or g < count:
            best, count = q[:N].copy(), g
    return best, count


def fit(H, labels, n, reps, exact, tries=60):
    """VQD with restarts until each state is within 0.5 meV."""
    top = np.linalg.norm(H, 2) + PAD
    M = embed(H, labels, n, top)
    ops, angles, npar = compile_circuit("circuit6", n, reps)
    rng = np.random.default_rng(0)
    W, params, energies = M.copy(), [], []
    for target in exact:
        best = None
        for _ in range(tries):
            res = minimize(
                energy,
                rng.uniform(-np.pi, np.pi, npar),
                args=(ops, angles, n, W),
                method="L-BFGS-B",
                options={"maxiter": 3000, "maxfun": 10**6},
            )
            if best is None or res.fun < best.fun:
                best = res
            if best.fun - target < 5e-4:
                break
        psi = state(ops, angles, best.x, n)
        e = energy(best.x, ops, angles, n, M)
        params.append(best.x)
        energies.append(e)
        W = W + (top - e) * np.outer(psi, psi.conj())
    return np.array(params), np.array(energies)


def main():
    name, reps = sys.argv[1], int(sys.argv[2])
    d = np.load(f"{HERE}/data/ham_{name}.npz")
    i = int(np.abs(d["k"]).max(axis=1).argmin())
    assert np.abs(d["k"][i]).max() < 1e-9
    H = d["H"][i]
    n = int(np.ceil(np.log2(len(H))))
    mean = np.trace(H).real / len(H)
    exact = np.linalg.eigvalsh(H)
    before = settings(embed(H, np.arange(len(H)), n, mean))
    labels, after = relabel(H, n)
    params, fitted = fit(H, labels, n, reps, exact)
    err = 1e3 * np.abs(np.sort(fitted) - exact).max()
    print(f"{name}: settings {before} -> {after}, max error {err:.3f} meV")
    # On hardware the unused basis states sit at the mean orbital energy.
    np.savez(
        f"{HERE}/data/gamma_{name}.npz",
        H=embed(H, labels, n, mean),
        labels=labels,
        reps=reps,
        params=params,
        fitted=fitted,
        exact=exact,
    )


if __name__ == "__main__":
    main()
