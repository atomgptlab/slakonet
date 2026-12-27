"""
submit_devices.py: repeat the hardware runs of the paper on one IBM device.

Usage: python submit_devices.py BACKEND [--submit]
Without --submit the circuits are only transpiled and checked.
In:    data/hardware_{raw,level1,zne}.json (Al states and Hamiltonians),
       data/gamma_{Nb,ZrN}.npz
Out:   data/devices/jobs_<BACKEND>.json (job identifiers)
"""

import json
import pathlib
import sys

import numpy as np
from qiskit import transpile
from qiskit.circuit.library import EfficientSU2
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService

DATA = pathlib.Path(__file__).resolve().parent / "data"
SHOTS = {"default_shots": 20480}
XY4 = {"dynamical_decoupling": {"enable": True, "sequence_type": "XY4"}}
ZNE = {
    "resilience_level": 2,
    "twirling": {"enable_gates": True, "enable_measure": True},
    "resilience": {
        "zne_mitigation": True,
        "zne": {"noise_factors": [1, 3, 5]},
    },
}
RAW = {
    "resilience_level": 0,
    "dynamical_decoupling": {"enable": False},
    "twirling": {"enable_gates": False, "enable_measure": False},
}
# label: (material, options, limit on the quantum time in seconds)
RUNS = {
    "Al_raw": ("Al", {**SHOTS, **RAW}, 290),
    "Al_level1": ("Al", {**SHOTS, **XY4, "resilience_level": 1}, 300),
    "Al_zne": ("Al", {**SHOTS, **XY4, **ZNE}, 890),
    "Nb_raw": ("Nb", {**SHOTS, **RAW}, 130),
    "Nb_level1": ("Nb", {**SHOTS, **XY4, "resilience_level": 1}, 140),
    "Nb_zne": ("Nb", {**SHOTS, **XY4, **ZNE}, 365),
    "ZrN_raw": ("ZrN", {**SHOTS, **RAW}, 440),
    "ZrN_level1": ("ZrN", {**SHOTS, **XY4, "resilience_level": 1}, 450),
    "ZrN_zne": ("ZrN", {**SHOTS, **XY4, **ZNE}, 1290),
}


def load(material):
    """List of (ansatz, operator, parameters, noiseless energies)."""
    if material == "Al":
        out = []
        for p in json.loads((DATA / "hardware_zne.json").read_text())["pubs"]:
            op = SparsePauliOp.from_list(list(p["observable"].items()))
            x = np.array(p["parameters"])
            out.append((EfficientSU2(2, reps=1), op, x, p["noiseless"]))
        return out
    d = np.load(DATA / f"gamma_{material}.npz")
    n = int(np.log2(len(d["H"])))
    op = SparsePauliOp.from_operator(d["H"]).simplify(atol=1e-6)
    return [
        (EfficientSU2(n, reps=int(d["reps"])), op, d["params"], d["fitted"])
    ]


def main():
    name, submit = sys.argv[1], "--submit" in sys.argv
    key = (pathlib.Path.home() / ".ibm_quantum_key").read_text().strip()
    service = QiskitRuntimeService(
        channel="ibm_quantum_platform", token=key, instance="CHM232"
    )
    backend = service.backend(name)
    pubs = {}
    for material in ("Al", "Nb", "ZrN"):
        pubs[material] = []
        for ansatz, op, params, ideal in load(material):
            e = [
                Statevector(ansatz.assign_parameters(p))
                .expectation_value(op)
                .real
                for p in params
            ]
            assert np.abs(np.array(e) - ideal).max() < 1e-5
            circuit = transpile(
                ansatz.decompose(),
                backend,
                optimization_level=3,
                seed_transpiler=1,
            )
            pubs[material].append(
                (circuit, op.apply_layout(circuit.layout), params)
            )
            print(
                name,
                material,
                "cz",
                circuit.count_ops().get("cz"),
                "qubits",
                circuit.layout.final_index_layout(),
                "states",
                len(params),
                flush=True,
            )
    out = DATA / "devices" / f"jobs_{name}.json"
    jobs = json.loads(out.read_text()) if out.exists() else {}
    for label, (material, options, limit) in RUNS.items():
        options = {**options, "max_execution_time": limit}
        estimator = EstimatorV2(mode=backend, options=options)
        if submit and label not in jobs:
            jobs[label] = estimator.run(pubs[material]).job_id()
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(jobs, indent=1))
            print(name, label, jobs[label], flush=True)


if __name__ == "__main__":
    main()
