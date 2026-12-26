"""
run_vqd.py -- all noiseless VQD results of the paper.

    python run_vqd.py bands    data/vqd_bands_<material>.npz (circuit6, COBYLA;
                               reps=5, or 6 for the 5-qubit Si_spd)
    python run_vqd.py lbfgs    same as bands with L_BFGS_B instead of COBYLA
                               (data/vqd_lbfgs_<material>.npz)
    python run_vqd.py sweep    data/sweep_Si.csv (6 circuits x reps 1-10 x 3
                               optimizers, all Si k-points)
    python run_vqd.py single   ground state of Al at L (circuit6, reps=1)
    python run_vqd.py summary  numbers quoted in the text and tables

`bands` and `lbfgs` accept material names to run only those.

Needs data/ham_*.npz from make_hamiltonians.py. Each minimization starts from
one random point; the seed is the k-point index. Set NPROC to choose the
number of worker processes (default 8). On 16 cores `bands` and `sweep` take
about 10 minutes each.
"""

import csv
import os
import sys
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np  # noqa: E402

from vqd_solver import compile_circuit, vqd, vqe  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MATS = ["Al", "Si", "Si_spd", "Ta", "V", "Nb", "ZrN"]
REPS = {"Si_spd": 6}  # 5 qubits; reps=5 has too few parameters
OPTS = ["COBYLA", "SPSA", "L_BFGS_B"]
NPROC = int(os.environ.get("NPROC", 8))


def ham(name):
    return np.load(f"{DATA}/ham_{name}.npz")["H"]


def one(job):
    name, ik, circuit, reps, opt = job
    return vqd(ham(name)[ik], circuit, reps, opt, seed=ik)


def warm_up():
    for opt in OPTS:  # compile once before forking
        vqd(
            np.diag([0.0, 1.0, 2.0, 3.0]).astype(complex),
            reps=1,
            optimizer=opt,
        )


def run_bands(opt="COBYLA", tag="bands"):
    mats = sys.argv[2:] or MATS
    jobs = [
        (m, i, "circuit6", REPS.get(m, 5), opt)
        for m in reversed(mats)
        for i in range(len(ham(m)))
    ]
    with Pool(NPROC) as p:
        res = p.map(one, jobs, chunksize=1)
    for m in mats:
        e = np.array([r for r, j in zip(res, jobs) if j[0] == m])
        np.savez_compressed(
            f"{DATA}/vqd_{tag}_{m}.npz",
            vqd=e,
            exact=np.linalg.eigvalsh(ham(m)),
        )


def run_sweep():
    H = ham("Si")
    exact = np.linalg.eigvalsh(H)
    keys = [
        (f"circuit{c}", r, o)
        for r in range(10, 0, -1)
        for c in range(1, 7)
        for o in OPTS
    ]
    jobs = [("Si", i, *k) for k in keys for i in range(len(H))]
    with Pool(NPROC) as p:
        res = np.array(p.map(one, jobs, chunksize=4))
    res = res.reshape(len(keys), len(H), -1)
    with open(f"{DATA}/sweep_Si.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["circuit", "reps", "optimizer", "n_params", "MAE_meV"])
        for (c, r, o), e in sorted(zip(keys, res), key=lambda t: t[0]):
            mae = 1e3 * np.abs(e - exact).mean()
            w.writerow([c, r, o, compile_circuit(c, 3, r)[2], f"{mae:.6g}"])


def run_single():
    d = np.load(f"{DATA}/ham_Al.npz")
    i = [j for j, k in enumerate(d["k"]) if np.allclose(k, 0.5)][0]
    H = d["H"][i]
    e, _ = vqe(
        H,
        compile_circuit("circuit6", 2, 1),
        2,
        "COBYLA",
        np.random.default_rng(i),
    )
    x = np.linalg.eigvalsh(H)[0]
    print(f"Al, L: exact {x:.4f} VQE {e:.4f} eV, rel. {abs((e - x) / x):.1e}")


def summary():
    for tag, m in [(t, m) for t in ("bands", "lbfgs") for m in MATS]:
        d = np.load(f"{DATA}/vqd_{tag}_{m}.npz")
        err = 1e3 * np.abs(d["vqd"] - d["exact"])
        above = 100 * (err.max(1) > 40).mean()
        print(
            f"{tag} {m:6s} nk={len(err)} N={err.shape[1]} "
            f"MAE={err.mean():.3f} meV "
            f"max={err.max():.2f} k>40meV={above:.1f}% "
            f"per band={np.round(err.mean(0), 3)}"
        )


if __name__ == "__main__":
    what = sys.argv[1]
    if what in ("bands", "lbfgs", "sweep"):
        warm_up()
    {
        "bands": run_bands,
        "lbfgs": lambda: run_bands("L_BFGS_B", "lbfgs"),
        "sweep": run_sweep,
        "single": run_single,
        "summary": summary,
    }[what]()
