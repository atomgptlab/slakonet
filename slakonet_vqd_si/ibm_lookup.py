"""Read-only: list instances/backends and try to fetch the three jobs."""

import pathlib
from qiskit_ibm_runtime import QiskitRuntimeService

key = (pathlib.Path.home() / ".ibm_quantum_key").read_text().strip()


def safe(e):
    return f"{type(e).__name__}: {e}".replace(key, "<KEY>")[:500]


JOBS = [
    "dchk67e3bgfs73dm8os0",
    "dchk67m3bgfs73dm8ot0",
    "dchk67kf4m3s73cc1f4g",
    "d7fjjt21u7fs739m3geg",
]
try:
    svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=key)
    inst = svc.instances()
except Exception as e:
    raise SystemExit("LOGIN FAILED " + safe(e)) from None
for i in inst:
    print("INSTANCE", i.get("name"), "| plan", i.get("plan"))
    try:
        s = QiskitRuntimeService(
            channel="ibm_quantum_platform", token=key, instance=i["crn"]
        )
        print("  backends", [b.name for b in s.backends()])
    except Exception as e:
        print("  backends:", safe(e))
        continue
    try:
        print("  usage", s.usage())
    except Exception as e:
        print("  usage:", safe(e))
    for j in JOBS:
        try:
            job = s.job(j)
            print(
                "  JOB", j, job.status(), job.backend().name, job.creation_date
            )
        except Exception as e:
            print("  JOB", j, safe(e))
