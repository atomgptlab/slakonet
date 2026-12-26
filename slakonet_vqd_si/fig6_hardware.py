"""
fig6_hardware.py -- reproduces main-text Fig. 6.

Retrieves the IBM Quantum hardware job (workload d7fjjt21u7fs739m3geg, backend
ibm_boston) via the Qiskit Runtime service and plots the 50 energy evaluations
of the VQE optimization with their ensemble (shot-noise) standard errors.

Requires a saved IBM Quantum account (qiskit-ibm-runtime).

Run:  python fig6_hardware.py
Out:  fig_hardware.pdf, hw_job.json
"""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from qiskit_ibm_runtime import QiskitRuntimeService  # noqa: E402

JOB_ID = "d7fjjt21u7fs739m3geg"
ACCOUNT = "default-ibm-quantum-platform"


def main():
    service = QiskitRuntimeService(name=ACCOUNT)
    job = service.job(JOB_ID)
    print("backend:", job.backend().name, "status:", job.status())

    data = job.result()[0].data
    evs = np.asarray(data.evs).ravel()  # 50 expectation values
    err = np.asarray(data.ensemble_standard_error).ravel()  # shot-noise errors
    json.dump(
        {
            "evs": evs.tolist(),
            "err": err.tolist(),
            "backend": job.backend().name,
        },
        open("hw_job.json", "w"),
    )

    x = np.arange(1, len(evs) + 1)
    best = np.minimum.accumulate(evs)
    i = int(np.argmin(evs))
    print(f"best <H> = {evs[i]:.4f} +/- {err[i]:.4f} eV at evaluation {i + 1}")

    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    ax.errorbar(
        x,
        evs,
        yerr=err,
        fmt="o",
        ms=3.5,
        lw=0.6,
        color="tab:blue",
        ecolor="gray",
        capsize=1.5,
        alpha=0.65,
        label="hardware energy evaluations",
        zorder=2,
    )
    ax.plot(
        x,
        best,
        color="tab:red",
        lw=1.7,
        label="best-so-far estimate",
        zorder=3,
    )
    ax.scatter(
        [i + 1],
        [evs[i]],
        s=70,
        facecolor="none",
        edgecolor="k",
        lw=1.3,
        zorder=5,
    )
    ax.annotate(
        rf"min $= {evs[i]:.2f}\pm{err[i]:.2f}$ eV",
        (i + 1, evs[i]),
        xytext=(i + 6, evs[i] + 0.8),
        fontsize=8.5,
        zorder=6,
        arrowprops=dict(arrowstyle="->", color="k", lw=0.8),
    )
    ax.set_xlabel("energy evaluation")
    ax.set_ylabel(r"$\langle H \rangle$  (eV)")
    ax.set_title(
        "VQE optimization on ibm_boston (aluminum, 2 qubits)", fontsize=10
    )
    ax.set_xlim(0, len(evs) + 1)
    ax.set_ylim(evs.min() - 0.3, evs.max() + 1.1)
    ax.legend(
        fontsize=8.5,
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.9,
        borderaxespad=0.3,
    )
    plt.tight_layout()
    plt.savefig("fig_hardware.pdf", bbox_inches="tight")
    print("saved fig_hardware.pdf, hw_job.json")


if __name__ == "__main__":
    main()
