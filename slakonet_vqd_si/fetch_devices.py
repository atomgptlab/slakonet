"""
fetch_devices.py: download the finished jobs of submit_devices.py.

Usage: python fetch_devices.py BACKEND
In:    data/devices/jobs_<BACKEND>.json
Out:   data/devices/results_<BACKEND>.json; prints the errors in meV
"""

import json
import pathlib
import sys

import numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService

from submit_devices import DATA, RUNS, load


def main():
    name = sys.argv[1]
    key = (pathlib.Path.home() / ".ibm_quantum_key").read_text().strip()
    service = QiskitRuntimeService(
        channel="ibm_quantum_platform", token=key, instance="CHM232"
    )
    folder = DATA / "devices"
    jobs = json.loads((folder / f"jobs_{name}.json").read_text())
    out = {}
    for label, job_id in jobs.items():
        job = service.job(job_id)
        if str(job.status()) != "DONE":
            print(name, label, job.status())
            continue
        ideal = [list(map(float, p[3])) for p in load(RUNS[label][0])]
        r = {
            "job_id": job_id,
            "backend": job.backend().name,
            "created": str(job.creation_date),
            "usage_seconds": job.usage(),
            "noiseless": ideal,
            "evs": [],
            "stds": [],
        }
        for res in job.result():
            for k in (
                "evs",
                "stds",
                "evs_noise_factors",
                "stds_noise_factors",
            ):
                if hasattr(res.data, k):
                    v = np.asarray(getattr(res.data, k)).tolist()
                    r.setdefault(k, []).append(v)
        out[label] = r
        d = 1e3 * (np.concatenate(r["evs"]) - np.concatenate(ideal))
        s = 1e3 * np.concatenate(r["stds"])
        print(
            f"{name} {label}: MAE {np.abs(d).mean():.1f} meV,",
            f"largest {d[np.abs(d).argmax()]:.0f},",
            f"mean standard error {s.mean():.1f},",
            f"within 2 s.e. {(np.abs(d) < 2 * s).sum()}/{len(d)},",
            f"{r['usage_seconds']} s",
        )
    (folder / f"results_{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
