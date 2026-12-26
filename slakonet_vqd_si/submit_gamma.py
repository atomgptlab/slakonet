"""
submit_gamma.py -- submit the VQD-fitted states at Gamma to IBM Quantum.

Usage: python submit_gamma.py MATERIAL MAX_SECONDS [--submit]
Without --submit the circuits are only transpiled and checked.
In:    data/gamma_<MATERIAL>.npz (relabelled H, circuit parameters)
"""

import pathlib
import sys

import numpy as np
from qiskit import transpile
from qiskit.circuit.library import EfficientSU2
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService

name, max_seconds = sys.argv[1], int(sys.argv[2])
here = pathlib.Path(__file__).resolve().parent
d = np.load(here / "data" / f"gamma_{name}.npz")
n = int(np.log2(len(d["H"])))
ansatz = EfficientSU2(num_qubits=n, reps=int(d["reps"]))
op = SparsePauliOp.from_operator(d["H"]).simplify(atol=1e-6)
ideal = [
    Statevector(ansatz.assign_parameters(p)).expectation_value(op).real
    for p in d["params"]
]
error = 1e3 * np.abs(np.sort(ideal) - d["exact"]).max()
print(f"{name}: {len(op)} terms, max noiseless error {error:.3f} meV")
assert error < 1.0

key = (pathlib.Path.home() / ".ibm_quantum_key").read_text().strip()
service = QiskitRuntimeService(
    channel="ibm_quantum_platform", token=key, instance="CHM232"
)
backend = service.backend("ibm_boston")
circuit = transpile(
    ansatz.decompose(),
    backend,
    optimization_level=3,
    seed_transpiler=1,
)
observable = op.apply_layout(circuit.layout)
groups = SparsePauliOp.from_list(
    [(a, b) for a, b in op.to_list() if set(a) != {"I"} and abs(b) > 1e-4]
).group_commuting(qubit_wise=True)
print("depth", circuit.depth(), dict(circuit.count_ops()))
print("qubits", circuit.layout.final_index_layout())
print("settings", len(groups), "bands", len(d["params"]))

options = {
    "default_shots": 20480,
    "max_execution_time": max_seconds,
    "resilience_level": 2,
    "dynamical_decoupling": {"enable": True, "sequence_type": "XY4"},
    "twirling": {"enable_gates": True, "enable_measure": True},
    "resilience": {
        "zne_mitigation": True,
        "zne": {"noise_factors": [1, 3, 5]},
    },
}
estimator = EstimatorV2(mode=backend, options=options)
if "--submit" in sys.argv:
    job = estimator.run([(circuit, observable, d["params"])])
    print("job", job.job_id())
