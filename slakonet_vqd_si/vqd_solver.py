"""
vqd_solver.py -- noiseless statevector VQD used for the simulator results.

Implements the algorithm of jarvis-tools HermitianSolver.run_vqd (deflation
H_j = H + sum_i (E_max - e_i)|psi_i><psi_i|, with E_max from a VQE on -H) with
a compiled statevector simulator, so that the full parameter sweeps finish in
minutes. The circuits are the Qiskit circuits of QuantumCircuitLibrary; run

    python vqd_solver.py

to check the statevectors against qiskit.quantum_info.Statevector.

Dependencies: numpy, scipy, numba, qiskit.
"""

from functools import lru_cache

import numpy as np
from numba import njit
from scipy.optimize import minimize

PAD = 50.0  # eV above the spectrum, for matrices whose size is not 2^n
MAXITER = {2: 5000, 3: 5000, 4: 20000, 5: 20000}  # COBYLA
SPSA_ITER = 20000
GATES = {"ry": 0, "rz": 1, "rx": 2, "cx": 3, "cz": 4}


def library_circuit(name, n, reps):
    """circuit1..circuit6 of jarvis.core.circuits.QuantumCircuitLibrary."""
    from qiskit.circuit import ParameterVector, QuantumCircuit
    from qiskit.circuit.library import (
        EfficientSU2,
        PauliTwoDesign,
        RealAmplitudes,
    )

    if name == "circuit4":
        return RealAmplitudes(num_qubits=n, reps=reps)
    if name == "circuit5":
        return PauliTwoDesign(num_qubits=n, reps=reps, seed=50)
    if name == "circuit6":
        return EfficientSU2(num_qubits=n, reps=reps)
    rot = ["ry"] if name == "circuit1" else ["ry", "rz"]
    qc = QuantumCircuit(n)
    th = iter(ParameterVector("t", reps * len(rot) * n))
    for _ in range(reps):
        for q in range(n):
            for g in rot:
                getattr(qc, g)(next(th), q)
        if name == "circuit3":
            for q in range(n - 1):
                qc.cx(q, n - 1)
    return qc


@lru_cache(maxsize=None)
def compile_circuit(name, n, reps):
    """Gate list (type, qubit, qubit2, parameter index, fixed angle)."""
    qc = library_circuit(name, n, reps)
    while any(i.operation.name not in GATES for i in qc.data):
        new = qc.decompose(
            [
                i.operation.name
                for i in qc.data
                if i.operation.name not in GATES
            ]
        )
        if new == qc:
            raise ValueError("unsupported gate")
        qc = new
    index = {p: i for i, p in enumerate(qc.parameters)}
    ops, angles = [], []
    for ins in qc.data:
        g = ins.operation
        q = [qc.find_bit(b).index for b in ins.qubits]
        pid, ang = -1, 0.0
        if g.params:
            if hasattr(g.params[0], "parameters") and g.params[0].parameters:
                pid = index[next(iter(g.params[0].parameters))]
            else:
                ang = float(g.params[0])
        ops.append([GATES[g.name], q[0], q[1] if len(q) > 1 else -1, pid])
        angles.append(ang)
    return np.array(ops), np.array(angles), len(index)


@njit(cache=True)
def state(ops, angles, theta, n):
    dim = 1 << n
    psi = np.zeros(dim, dtype=np.complex128)
    psi[0] = 1.0
    for g in range(len(ops)):
        kind, q, t, pid = ops[g]
        b = 1 << q
        if kind >= 3:
            c = 1 << t
            for i in range(dim):
                if i & b and i & c:
                    if kind == 4:
                        psi[i] = -psi[i]
                    else:
                        psi[i], psi[i ^ c] = psi[i ^ c], psi[i]
            continue
        a = 0.5 * (theta[pid] if pid >= 0 else angles[g])
        cs, sn = np.cos(a), np.sin(a)
        for i in range(dim):
            if i & b:
                continue
            u, v = psi[i], psi[i | b]
            if kind == 0:
                psi[i], psi[i | b] = cs * u - sn * v, sn * u + cs * v
            elif kind == 1:
                psi[i], psi[i | b] = (cs - 1j * sn) * u, (cs + 1j * sn) * v
            else:
                psi[i] = cs * u - 1j * sn * v
                psi[i | b] = cs * v - 1j * sn * u
    return psi


@njit(cache=True)
def energy(theta, ops, angles, n, H):
    psi = state(ops, angles, theta, n)
    e = 0.0
    for i in range(len(psi)):
        s = 0j
        for j in range(len(psi)):
            s += H[i, j] * psi[j]
        e += (np.conj(psi[i]) * s).real
    return e


@njit(cache=True)
def spsa(x, ops, angles, n, H, niter, seed):
    """SPSA with the gain calibration of qiskit_algorithms.optimizers.SPSA:
    c = 0.2, exponents 0.602 and 0.101, and the learning rate set from 25
    sampled gradients so that the first step is 2 pi / 10 per parameter."""
    np.random.seed(seed)
    x = x.copy()
    c, avg = 0.2, 0.0
    for k in range(-25, niter):
        ck = c / (max(k, 0) + 1) ** 0.101
        d = np.where(np.random.random(len(x)) < 0.5, -1.0, 1.0)
        g = energy(x + ck * d, ops, angles, n, H)
        g = (g - energy(x - ck * d, ops, angles, n, H)) / (2 * ck)
        if k < 0:
            avg += abs(g) / 25
        else:
            a = 0.2 * np.pi / max(avg, 1e-10)
            x -= a / (k + 1) ** 0.602 * g * d
    return x


def vqe(H, circ, n, optimizer, rng):
    ops, angles, npar = circ
    x0 = rng.uniform(-2 * np.pi, 2 * np.pi, npar)
    args = (ops, angles, n, H)
    if optimizer == "COBYLA":
        x = minimize(
            energy,
            x0,
            args=args,
            method="COBYLA",
            options={"maxiter": MAXITER[n], "rhobeg": 1.0},
        ).x
    elif optimizer == "L_BFGS_B":
        x = minimize(
            energy,
            x0,
            args=args,
            method="L-BFGS-B",
            options={"maxiter": 15000, "maxfun": 15000 * (npar + 1)},
        ).x
    elif optimizer == "SPSA":
        x = spsa(x0, *args, SPSA_ITER, int(rng.integers(2**31)))
    else:
        raise ValueError(optimizer)
    return energy(x, *args), state(ops, angles, x, n)


def vqd(H, circuit="circuit6", reps=5, optimizer="COBYLA", seed=0):
    """All eigenvalues of H (N x N, eV) by VQD, in ascending order."""
    N = len(H)
    n = int(np.ceil(np.log2(N)))
    M = np.zeros((2**n, 2**n), dtype=np.complex128)
    M[:N, :N] = H
    top = np.linalg.norm(H, 2) + PAD
    for i in range(N, 2**n):
        M[i, i] = top
    circ = compile_circuit(circuit, n, reps)
    rng = np.random.default_rng(seed)
    e, _ = vqe(-M, circ, n, optimizer, rng)
    emax = -e
    vals = [emax] if N == 2 ** n else []  # E_max is itself the top band
    while len(vals) < N:
        e, psi = vqe(M, circ, n, optimizer, rng)
        vals.append(e)
        M = M + (emax - e) * np.outer(psi, psi.conj())
    return np.sort(vals)


if __name__ == "__main__":
    from qiskit.quantum_info import Statevector

    rng = np.random.default_rng(1)
    for name in [f"circuit{i}" for i in range(1, 7)]:
        for n in (2, 3, 4, 5):
            for reps in (1, 5, 6):
                ops, ang, npar = compile_circuit(name, n, reps)
                th = rng.uniform(-6, 6, npar)
                qc = library_circuit(name, n, reps)
                ref = Statevector(qc.assign_parameters(th)).data
                d = np.abs(ref - state(ops, ang, th, n)).max()
                assert d < 1e-12, (name, n, reps, d)
        print(name, "matches Qiskit")
