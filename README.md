# TEMONA tutorials: atomistic simulation of thermal transport

Hands-on tutorials of the TEMONA group (Department of Physics, University of Cagliari) on molecular dynamics and lattice dynamics of crystalline silicon. Each folder contains a PDF handout, the input files and the analysis scripts. All inputs run on a workstation in minutes.

| Folder | Handout | Topic | Codes |
| --- | --- | --- | --- |
| `MD/` | `MD_tutorial.pdf` | Timestep, ensembles, equilibration, RDF, Maxwell-Boltzmann statistics | LAMMPS, Python |
| `AEMD/` | `AEMD_tutorial.pdf` | Thermal conductivity from approach-to-equilibrium MD | LAMMPS, Python |
| `BTE/` | `BTE_kaldo_tutorial.pdf` | Phonons, lifetimes and thermal conductivity from the Boltzmann transport equation | LAMMPS (PHONON package), kALDo |
| `BTE_ALAMODE/` | `BTE_ALAMODE_tutorial.pdf` | The same calculation of `BTE/` with ALAMODE, and a mode-by-mode comparison of the two codes | LAMMPS, ALAMODE |

Suggested order: `MD`, `AEMD`, `BTE`, `BTE_ALAMODE`. The two BTE tutorials share the potential, the supercell, the q-point mesh and the temperature, so their results can be compared directly.

## Requirements

- LAMMPS with the `MANYBODY` package; the `BTE` tutorial also needs the `PHONON` package (`dynamical_matrix`, `third_order`).
- Python 3 with `numpy` and `matplotlib`; `ase` for the BTE tutorials.
- [kALDo](https://github.com/nanotheorygroup/kaldo) for `BTE/`.
- [ALAMODE](https://github.com/ttadano/alamode) 1.5 for `BTE_ALAMODE/` (programs `alm`, `anphon` and the Python tools `displace.py`, `extract.py`).

The tutorials were tested with LAMMPS 29 Aug 2024, a development version of kALDo (April 2026), ALAMODE 1.5.0 and ASE 3.22. The kALDo functions and keywords used by the scripts are also present in the current version on GitHub.

## Reference results (default inputs)

| Tutorial | Quantity | Value |
| --- | --- | --- |
| MD | NVE drift of the total energy, 512 atoms, 1 fs | -1.5e-4 eV/ps |
| AEMD | kappa, Tersoff, 8x8x40 cells (Lz = 21.7 nm), one seed | 1.96 W/m/K |
| BTE (kALDo) | kappa at 300 K, SW, 5x5x5 mesh, RTA / self-consistent | 373.1 / 453.0 W/m/K |
| BTE_ALAMODE | kappa at 300 K, SW, 5x5x5 mesh, RTA | 367.3 W/m/K |

These values validate the setup; they are not converged results. The convergence studies are part of the assignments.

## Building the handouts

The LaTeX sources are in `*/doc/`. The input files are included in the handouts directly from the folders, so the PDFs always show the current inputs.

```bash
./make_pdfs.sh
```
