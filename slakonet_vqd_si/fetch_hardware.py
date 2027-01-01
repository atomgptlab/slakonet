"""Download one finished IBM Estimator job (read-only) to JSON.

Usage: python fetch_hardware.py LABEL JOB_ID OUTDIR
The API key is read from ~/.ibm_quantum_key and is never written out.
"""

import json
import pathlib
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_ibm_runtime import QiskitRuntimeService


def reduce_circuit(circuit):
    """Drop the idle device qubits; return circuit and kept indices."""
    active = sorted(
        {circuit.find_bit(q).index for ins in circuit.data for q in ins.qubits}
    )
    small = QuantumCircuit(len(active), global_phase=circuit.global_phase)
    for ins in circuit.data:
        idx = [active.index(circuit.find_bit(q).index) for q in ins.qubits]
        small.append(ins.operation, idx)
    return small, active


def reduce_observable(terms, active, n):
    """Restrict device-wide Pauli labels to the active qubits."""
    out = {}
    for lab, c in terms.items():
        idle = [lab[n - 1 - q] for q in range(n) if q not in active]
        assert set(idle) <= {"I"}, "observable acts on an idle qubit"
        out["".join(lab[n - 1 - q] for q in reversed(active))] = float(c)
    return out


label, job_id, outdir = sys.argv[1:4]
key = (pathlib.Path.home() / ".ibm_quantum_key").read_text().strip()
service = QiskitRuntimeService(channel="ibm_quantum_platform", token=key)
job = service.job(job_id)
result = job.result()
inputs = job.inputs

pubs = []
for pub, res in zip(inputs["pubs"], result):
    circuit, obs = pub[0], pub[1]
    params = pub[2] if len(pub) > 2 else None
    params = np.array(getattr(params, "as_array", lambda: params)())
    small, active = reduce_circuit(circuit)
    obs = getattr(obs, "tolist", lambda: obs)()
    obs = np.atleast_1d(np.array(obs, dtype=object))
    assert all(o == obs.flat[0] for o in obs.flat)
    terms = reduce_observable(obs.flat[0], active, circuit.num_qubits)
    op = SparsePauliOp.from_list(list(terms.items()))
    # Noiseless energies of the submitted states, for checking.
    ideal = [
        float(
            Statevector(small.assign_parameters(p)).expectation_value(op).real
        )
        for p in params
    ]
    pubs.append(
        {
            "device_qubits": active,
            "depth": circuit.depth(),
            "ops": dict(circuit.count_ops()),
            "observable": terms,
            "parameters": params.tolist(),
            "exact": np.linalg.eigvalsh(op.to_matrix()).tolist(),
            "noiseless": ideal,
            "evs": np.asarray(res.data.evs).tolist(),
            "stds": np.asarray(res.data.stds).tolist(),
            "metadata": str(res.metadata),
        }
    )
out = {
    "label": label,
    "job_id": job_id,
    "backend": job.backend().name,
    "created": str(job.creation_date),
    "usage_seconds": job.usage(),
    "options": str(inputs.get("options")),
    "tags": job.tags,
    "metadata": str(result.metadata),
    "pubs": pubs,
}
path = pathlib.Path(outdir) / f"hardware_{label}.json"
path.write_text(json.dumps(out, indent=1))
print("saved", path, len(pubs), "pubs")
