"""Download one finished Gamma-point job (read-only) to JSON.

Usage: python fetch_gamma.py MATERIAL JOB_ID
In:    data/gamma_<MATERIAL>.npz
Out:   data/hardware_gamma_<MATERIAL>.json
"""

import json
import pathlib
import sys

import numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService

name, job_id = sys.argv[1:3]
data = pathlib.Path(__file__).resolve().parent / "data"
key = (pathlib.Path.home() / ".ibm_quantum_key").read_text().strip()
service = QiskitRuntimeService(channel="ibm_quantum_platform", token=key)
job = service.job(job_id)
res = job.result()[0].data
states = np.load(data / f"gamma_{name}.npz")
out = {
    "material": name,
    "job_id": job_id,
    "backend": job.backend().name,
    "created": str(job.creation_date),
    "usage_seconds": job.usage(),
    "noiseless": states["fitted"].tolist(),
    "evs": np.asarray(res.evs).tolist(),
    "stds": np.asarray(res.stds).tolist(),
    "noise_factors": [1, 3, 5],
    "evs_noise_factors": np.asarray(res.evs_noise_factors).tolist(),
    "stds_noise_factors": np.asarray(res.stds_noise_factors).tolist(),
}
path = data / f"hardware_gamma_{name}.json"
path.write_text(json.dumps(out, indent=1))
print("saved", path.name, out["usage_seconds"], "s")
