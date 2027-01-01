# Supplementary scripts for SlaKoNet-VQD

Runnable Python scripts and data for the figures and tables of the revised version of
[arXiv:2607.09761](https://arxiv.org/abs/2607.09761).
Figures are written to `figures/`.

## Dependencies
```
numpy  scipy<1.16  matplotlib  torch  slakonet==2026.7.26  jarvis-tools  qiskit  numba  pylatexenc
```
SciPy 1.16 and later use a much slower pure-Python COBYLA. The VQD step needs
only `numpy`, `scipy`, `numba` and `qiskit`, so it can run in its own
environment if `numba` conflicts with the NumPy that SlakoNet uses.

## Files
| Script | Produces | Output |
|--------|----------|--------|
| `fig_schematics.py` | Fig. 1a (workflow), Fig. 1b (ansatz) | `fig_pipeline.pdf`, `fig_ansatz.pdf` |
| `make_hamiltonians.py` | H(k) for the six VQD materials | `data/ham_*.npz` |
| `vqd_solver.py` | statevector VQD solver; run it to check against Qiskit | (imported) |
| `run_vqd.py` | all VQD results (Table I, Sec. III.A, sweep) | `data/vqd_*.npz`, `data/sweep_Si.csv` |
| `fig_vqd_bands.py` | Fig. 2 (VQD bands, six materials) | `fig_bandstructure_prb.pdf` |
| `fig_si_bands.py` | Fig. S1 (Si, `s,p` vs `s,p,d`) | `fig_si_bands.pdf` |
| `fig_sweep.py` | Fig. 3 (ansatz and optimizer sweep) | `fig_sweep.pdf` |
| `fetch_hardware.py` | finished IBM jobs, read-only (needs an API key in `~/.ibm_quantum_key` and access to the instance) | `data/hardware_*.json` |
| `make_gamma_states.py` | Nb and ZrN states at Gamma for the hardware runs | `data/gamma_*.npz` |
| `submit_gamma.py` | submits them to IBM Quantum (only with `--submit`; uses QPU time) | (prints the job ID) |
| `fetch_gamma.py` | finished Nb and ZrN jobs, read-only | `data/hardware_gamma_*.json` |
| `submit_devices.py` | runs of Fig. 4 and Table S2 on one device (only with `--submit`; uses QPU time) | `data/devices/jobs_*.json` |
| `fetch_devices.py` | finished runs of `submit_devices.py`, read-only | `data/devices/results_*.json` |
| `fig_hardware.py` | Fig. 4 (IBM hardware) and the errors quoted in the text | `fig_hardware_bands.pdf` |
| `ibm_lookup.py` | lists the instances, backends and jobs a key can see | (prints) |
| `fig8_dmft_metals.py` | Table S1 (DMFT, metals) | `dmft_metals.json`, `fig_dmft.pdf` |
| `fig9_cuprate_La2CuO4.py` | Fig. 5 (DMFT, La2CuO4) | `fig_dmft_cuprate.pdf`, `dmft_cuprate.json` |
| `common.py` | shared routines (IPT-DMFT, SlakoNet k-grid, DOS) and POSCARs | (imported) |

Not used in the revised paper: `fig6_hardware.py` (first hardware run) and
`si_wannier_Si.py` (DFT+Wannier comparison; it still passes Cartesian k-points,
which SlakoNet does not expect).

## Usage
```bash
cd slakonet_vqd_si
python make_hamiltonians.py       # ~1 min per material on CPU
python run_vqd.py single          # Sec. III.A
python run_vqd.py bands           # Table I, COBYLA
python run_vqd.py lbfgs           # Table I, L-BFGS-B
python run_vqd.py sweep           # Si sweep
python run_vqd.py summary         # numbers quoted in the text
python fig_vqd_bands.py; python fig_sweep.py; python fig_schematics.py
python fig_hardware.py            # Fig. 4, from the saved job data
python fig_si_bands.py            # ~1 min on CPU
python fig8_dmft_metals.py        # ~4 min on CPU
python fig9_cuprate_La2CuO4.py    # ~1 min on CPU
```

To download the hardware data again (requires `qiskit-ibm-runtime`):
```bash
python fetch_devices.py ibm_boston     # Fig. 4; also ibm_chicago, ibm_fez
# earlier runs in Table S2:
python fetch_hardware.py raw dchk67e3bgfs73dm8os0 data
python fetch_hardware.py level1 dchk67m3bgfs73dm8ot0 data
python fetch_hardware.py zne dchk67kf4m3s73cc1f4g data
python fetch_gamma.py Nb dcnurb63bgfs73dvdcs0
python fetch_gamma.py ZrN dcnurb4f4m3s73cl6h4g
```

## Notes
- Exact reference energies in `data/hardware_*.json` come from diagonalizing the
  observables submitted with each job.
- The IPT-DMFT impurity solver in `common.py` is evaluated at particle-hole
  symmetry (half filling); the reported quasiparticle weights are illustrative
  of trends rather than converged self-consistent predictions.
- For the cuprate, restricting the DMFT bath to the +/-1.5 eV manifold around
  E_F is a proxy for single-band Cu-d downfolding; it overestimates Z relative
  to a rigorous orbital-projected downfolding.
- All results use SlaKoNet version 2026.7.26 with its default parameters, which
  are downloaded on first use. Earlier versions have a different default.
- SlakoNet takes k-points in fractional coordinates. The DMFT scripts use
  32^3 (metals) and 12^3 (La2CuO4) k-grids; N(E_F) is per spin.
