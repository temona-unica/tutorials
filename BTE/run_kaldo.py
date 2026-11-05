#!/usr/bin/env python3
"""
run_kaldo.py

Harmonic and anharmonic lattice dynamics of crystalline Si (Stillinger-Weber)
with kaldo, starting from the force constants computed by LAMMPS.

Reads
    si_relaxed.lmp        relaxed unit cell            (in.00_relax_and_ifcs.lmp)
    si_supercell.lmp      supercell after "replicate"  (in.00_relax_and_ifcs.lmp)
    Dyn.form, THIRD       second- and third-order IFCs (in.00_relax_and_ifcs.lmp)
Writes
    replicated_atoms.xyz  supercell read by kaldo together with Dyn.form and THIRD
    dynmat/               phonon and conductivity data (reused by plot_kaldo.py)
    plots/                dispersion and DOS data       (reused by plot_kaldo.py)
"""

import warnings
import numpy as np
from ase.io import lammpsdata, write
from kaldo.forceconstants import ForceConstants
from kaldo.phonons import Phonons
from kaldo.conductivity import Conductivity
import kaldo.controllers.plotter as plotter

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Settings: keep them identical in plot_kaldo.py
# ----------------------------------------------------------------------------
NREP = 3             # must match "replicate" in in.00_relax_and_ifcs.lmp
KMESH = 5            # q-point mesh KMESH x KMESH x KMESH for lifetimes and kappa
KDOS = 20            # finer mesh used only for the DOS (harmonic, cheap)
TEMPERATURE = 300    # K
IS_CLASSIC = False   # False: Bose-Einstein populations; True: classical populations
FOLDER = "dynmat"    # kaldo stores here everything it computes

supercell = (NREP, NREP, NREP)


def read_lmp(fname):
    # LAMMPS type 1 -> Si (Z = 14)
    return lammpsdata.read_lammps_data(fname, Z_of_type={1: 14}, sort_by_id=True,
                                       units="metal", style="atomic")


def replicate_like_lammps(unit, nrep):
    """Supercell with the atom order of the LAMMPS "replicate" command.

    LAMMPS loops over the replicas with the x index running fastest, while
    ase.Atoms.repeat() runs the z index fastest. kaldo assigns the columns of
    Dyn.form and THIRD to the atoms of replicated_atoms.xyz in the order they
    appear, so the two orders must coincide.
    """
    sc = None
    for k in range(nrep[2]):
        for j in range(nrep[1]):
            for i in range(nrep[0]):
                block = unit.copy()
                block.translate(i * unit.cell[0] + j * unit.cell[1] + k * unit.cell[2])
                sc = block if sc is None else sc + block
    sc.set_cell(unit.cell[:] * np.array(nrep)[:, None])
    return sc


# ----------------------------------------------------------------------------
# 1. Geometry: unit cell and supercell consistent with the LAMMPS IFC files
# ----------------------------------------------------------------------------
atoms = read_lmp("si_relaxed.lmp")
print(f"Unit cell: {len(atoms)} atoms, a = {atoms.cell.lengths()[0] * np.sqrt(2):.4f} A")

replicated = replicate_like_lammps(atoms, supercell)
reference = read_lmp("si_supercell.lmp")
d = np.linalg.solve(reference.cell[:].T, (replicated.positions - reference.positions).T).T
mismatch = np.abs((d - np.rint(d)) @ reference.cell[:]).max()
if mismatch > 1e-4:
    raise RuntimeError(f"replicated_atoms.xyz does not match si_supercell.lmp "
                       f"(max deviation {mismatch:.3f} A): check NREP.")
write("replicated_atoms.xyz", replicated, format="extxyz")
print(f"Supercell: {supercell}, {len(replicated)} atoms (atom order checked against LAMMPS)")

# ----------------------------------------------------------------------------
# 2. Force constants: Dyn.form (second order) and THIRD (third order)
# ----------------------------------------------------------------------------
forceconstants = ForceConstants.from_folder(folder=".", supercell=supercell, format="lammps")

# ----------------------------------------------------------------------------
# 3. Phonons on the q-point mesh
# ----------------------------------------------------------------------------
phonons = Phonons(forceconstants=forceconstants, kpts=(KMESH, KMESH, KMESH),
                  is_classic=IS_CLASSIC, temperature=TEMPERATURE,
                  folder=FOLDER, storage="numpy")

# Acoustic sum rule check: the first q-point of the mesh is Gamma
print("Frequencies at Gamma (THz):", np.array2string(phonons.frequency[0], precision=4))

# ----------------------------------------------------------------------------
# 4. Dispersion along G-X-W-K-G-L and DOS
# ----------------------------------------------------------------------------
# Reduced coordinates of the fcc special points (same values used with ALAMODE)
special_points = {"G": [0, 0, 0], "X": [0.5, 0, 0.5], "W": [0.5, 0.25, 0.75],
                  "K": [0.375, 0.375, 0.75], "L": [0.5, 0.5, 0.5]}
kpath = atoms.cell.bandpath(path="GXWKGL", npoints=250, special_points=special_points)
plotter.plot_dispersion(phonons, with_velocity=True, is_showing=False,
                        manually_defined_path=kpath)

phonons_dos = Phonons(forceconstants=forceconstants, kpts=(KDOS, KDOS, KDOS),
                      is_classic=IS_CLASSIC, temperature=TEMPERATURE,
                      folder=FOLDER + "_dos", storage="numpy")
plotter.plot_dos(phonons_dos, bandwidth=0.05, n_points=400, is_showing=False)

# ----------------------------------------------------------------------------
# 5. Thermal conductivity: relaxation time approximation and full solution
# ----------------------------------------------------------------------------
rta = Conductivity(phonons=phonons, method="rta", n_iterations=0, storage="numpy")
kappa_rta = rta.conductivity.sum(axis=0)

sc = Conductivity(phonons=phonons, method="sc", n_iterations=100, tolerance=0.1,
                  storage="numpy")
kappa_sc = sc.conductivity.sum(axis=0)

np.set_printoptions(precision=2, suppress=True)
print(f"\nThermal conductivity at {TEMPERATURE} K, {KMESH}x{KMESH}x{KMESH} mesh")
print(f"  RTA            : {np.trace(kappa_rta) / 3:8.2f} W/m/K")
print(kappa_rta)
print(f"  self-consistent: {np.trace(kappa_sc) / 3:8.2f} W/m/K")
print(kappa_sc)
