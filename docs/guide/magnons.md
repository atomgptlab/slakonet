# Exchange constants and magnons

`slakonet.magnon` takes a SlaKoNet Hamiltonian to a spin-wave spectrum in three
steps: a collinear Stoner mean field, exchange constants from the magnetic force
theorem (evaluated by [TB2J](https://github.com/mailhexu/TB2J)), and linear
spin-wave theory.

```bash
pip install "slakonet[magnon]"
python slakonet/examples/nio_magnons.py
```

```python
from slakonet.magnon import spin_scf, exchange_tb2j, magnon_energies

s = spin_scf(atoms, model, moments=[2, -2, 0, 0],
             stoner_I={28: {2: 0.12}}, kmesh=(9, 9, 9))
ex = exchange_tb2j(s, ["Ni"], rcut=9.0)          # meV
w = magnon_energies(ex.shell_averaged(), qpts)   # qpts in 1/Angstrom
```

Exchange constants follow TB2J: \(E = -\sum_{i \neq j} J_{ij}\, e_i \cdot e_j\)
with unit vectors and both orderings of each pair, so \(J > 0\) is ferromagnetic
and the energy per bond is \(-2J\).

## The Stoner parameter is an input

NiO in the AFM-II structure, `slakonet_v1a`, 9x9x9 mesh, 9 Angstrom cutoff:

| \(I_d\) (Ha) | Ni moment (\(\mu_B\)) | gap (eV) | \(-2J_2\) (meV) | magnon maximum (meV) |
|---|---|---|---|---|
| 0.10 | 1.47 | 0.42 | 23.2 | 203 |
| 0.12 | 1.60 | 0.36 | 18.4 | 142 |
| 0.15 | 1.72 | 0.28 | 12.2 | 84 |
| neutron fit | | | 19.0 | 114 |

The default of 0.037 Ha gives no moment at all. The sign and range of the exchange
are robust; its magnitude is not, and agreement at one value of \(I_d\) is not a
prediction. Fix \(I_d\) from something other than the magnons, and report it.

## Shell averaging

Force-theorem constants carry the symmetry of the magnetic state. In cubic NiO the
nearest-neighbour \(J_1\) then differs by about 0.05 meV between parallel and
antiparallel bonds, enough to destabilise the zero mode at X. `shell_averaged()`
uses one value per distance, as fits to neutron data do. `magnon_energies` raises an
error when the assumed order is unstable rather than returning a spectrum.

Spin-orbit coupling is not included, so there is no anisotropy gap.
