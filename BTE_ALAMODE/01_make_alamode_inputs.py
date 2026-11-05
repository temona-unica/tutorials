#!/usr/bin/env python3
"""
01_make_alamode_inputs.py

Build the supercell and write every ALAMODE input file of the tutorial.

Reads
    si_relaxed.lmp           relaxed Si unit cell written by in.00_relax.lmp
Writes
    si_supercell.lmp         54-atom supercell (3x3x3), LAMMPS format readable by
                             ALAMODE's displace.py and extract.py
    alm_suggest.in           ALM, MODE = suggest  (displacement patterns)
    alm_harmonic.in          ALM, MODE = optimize (second-order IFCs)
    alm_cubic.in             ALM, MODE = optimize (third-order IFCs)
    anphon_bands.in          ANPHON, MODE = phonons, dispersion along G-X-W-K-G-L
    anphon_dos.in            ANPHON, MODE = phonons, DOS, heat capacity, participation ratio
    anphon_sps.in            ANPHON, MODE = phonons, three-phonon scattering phase space
    anphon_rta.in            ANPHON, MODE = RTA, lifetimes and thermal conductivity

Why a script? ALAMODE needs the lattice vectors (in Bohr) and the fractional
positions of the supercell in the SAME Cartesian frame used by LAMMPS, because
displacements and forces are exchanged as Cartesian vectors. Writing them by
hand is error prone, so we take them directly from the LAMMPS data file.
"""

import numpy as np
from ase.io import lammpsdata

# ----------------------------------------------------------------------------
# Settings (keep them consistent with the kaldo tutorial)
# ----------------------------------------------------------------------------
NREP = 3                 # supercell = NREP x NREP x NREP primitive cells
KMESH = 5                # q-point mesh for lifetimes and thermal conductivity
KDOS = 20                # finer q-point mesh, used only for the DOS (cheap)
TEMPERATURE = 300        # K
MASS_SI = 28.0855        # amu, same value used in the LAMMPS inputs
CUTOFF_CUBIC = 7.3       # Bohr (3.86 A): cubic IFCs up to second neighbours
PREFIX = "si"

BOHR = 0.52917721092     # Angstrom (same constant used by ALAMODE)

# ----------------------------------------------------------------------------
# Read the relaxed primitive cell and build the supercell
# ----------------------------------------------------------------------------
prim = lammpsdata.read_lammps_data("si_relaxed.lmp", Z_of_type={1: 14},
                                   sort_by_id=True, units="metal", style="atomic")
sc = prim.repeat((NREP, NREP, NREP))

# ALAMODE's LAMMPS parser expects "Atoms" as the last section, with 5 columns
# (id type x y z) and no image flags: ASE writes exactly this format.
lammpsdata.write_lammps_data("si_supercell.lmp", sc, units="metal", atom_style="atomic")

# Read it back, so that cell and positions are exactly those seen by displace.py
sc = lammpsdata.read_lammps_data("si_supercell.lmp", Z_of_type={1: 14},
                                 sort_by_id=True, units="metal", style="atomic")
nat = len(sc)


def cell_block(cell_A):
    """&cell block: lattice factor (Angstrom -> Bohr), then vectors in Angstrom."""
    lines = [f"  {1.0 / BOHR:.10f}   # lattice factor: Angstrom -> Bohr"]
    for v in cell_A:
        lines.append("  " + "  ".join(f"{x:16.10f}" for x in v))
    return "\n".join(lines)


def position_block(atoms):
    frac = atoms.get_scaled_positions(wrap=True)
    return "\n".join(f"  1  {s[0]:.12f}  {s[1]:.12f}  {s[2]:.12f}" for s in frac)


def write(fname, text):
    with open(fname, "w") as f:
        f.write(text)


common_alm = f"""&cell
{cell_block(sc.cell[:])}
/

&cutoff
  Si-Si None {CUTOFF_CUBIC}   # harmonic: all pairs in the supercell; cubic: {CUTOFF_CUBIC} Bohr
/

&position
{position_block(sc)}
/
"""

write("alm_suggest.in", f"""&general
  PREFIX = {PREFIX}
  MODE = suggest
  NAT = {nat}; NKD = 1
  KD = Si
/

&interaction
  NORDER = 2      # 1: harmonic only, 2: harmonic + cubic
/

{common_alm}""")

write("alm_harmonic.in", f"""&general
  PREFIX = {PREFIX}_harm
  MODE = optimize
  NAT = {nat}; NKD = 1
  KD = Si
/

&optimize
  DFSET = DFSET_harmonic
/

&interaction
  NORDER = 1
/

{common_alm}""")

write("alm_cubic.in", f"""&general
  PREFIX = {PREFIX}_cubic
  MODE = optimize
  NAT = {nat}; NKD = 1
  KD = Si
/

&optimize
  DFSET = DFSET_cubic
  FC2XML = {PREFIX}_harm.xml   # harmonic IFCs are kept fixed
/

&interaction
  NORDER = 2
/

{common_alm}""")

# ----------------------------------------------------------------------------
# ANPHON inputs: the primitive cell, in the same Cartesian frame
# ----------------------------------------------------------------------------
prim_cell = cell_block(prim.cell[:])
general = f"""  NKD = 1; KD = Si
  MASS = {MASS_SI}"""

# Reduced coordinates of the fcc special points (same values as in run_kaldo.py)
kpath = """  G 0.000 0.000 0.000  X 0.500 0.000 0.500  60
  X 0.500 0.000 0.500  W 0.500 0.250 0.750  30
  W 0.500 0.250 0.750  K 0.375 0.375 0.750  20
  K 0.375 0.375 0.750  G 0.000 0.000 0.000  60
  G 0.000 0.000 0.000  L 0.500 0.500 0.500  50"""

write("anphon_bands.in", f"""&general
  PREFIX = {PREFIX}_bands
  MODE = phonons
  FCSXML = {PREFIX}_harm.xml
{general}
/

&cell
{prim_cell}
/

&kpoint
  1    # KPMODE = 1: band structure along lines
{kpath}
/

&analysis
  PRINTVEL = 1   # group velocities along the path
/
""")

write("anphon_dos.in", f"""&general
  PREFIX = {PREFIX}_dos
  MODE = phonons
  FCSXML = {PREFIX}_harm.xml
{general}
  EMIN = 0; EMAX = 650; DELTA_E = 1    # DOS energy grid (cm^-1)
  TMIN = 0; TMAX = 1000; DT = 10       # temperatures for the thermodynamic functions
/

&cell
{prim_cell}
/

&kpoint
  2    # KPMODE = 2: uniform mesh
  {KDOS} {KDOS} {KDOS}
/

&analysis
  DOS = 1        # phonon DOS and thermodynamic functions (heat capacity)
  PRINTPR = 1    # participation ratio
/
""")

write("anphon_sps.in", f"""&general
  PREFIX = {PREFIX}_sps_{KMESH}
  MODE = phonons
  FCSXML = {PREFIX}_harm.xml
{general}
  TMIN = {TEMPERATURE}; TMAX = {TEMPERATURE}; DT = 10    # Bose factors at this temperature
/

&cell
{prim_cell}
/

&kpoint
  2
  {KMESH} {KMESH} {KMESH}
/

&analysis
  SPS = 2        # three-phonon scattering phase space weighted by Bose factors
/
""")

write("anphon_rta.in", f"""&general
  PREFIX = {PREFIX}_rta_{KMESH}
  MODE = RTA
  FCSXML = {PREFIX}_cubic.xml
{general}
  TMIN = {TEMPERATURE}; TMAX = {TEMPERATURE}; DT = 10    # same temperature used with kaldo
  ISMEAR = -1                          # tetrahedron method for the energy delta functions
/

&cell
{prim_cell}
/

&kpoint
  2
  {KMESH} {KMESH} {KMESH}
/

&analysis
  KAPPA_SPEC = 1   # spectral thermal conductivity kappa(omega)
/
""")

print(f"Supercell: {nat} atoms ({NREP}x{NREP}x{NREP} primitive cells)")
print("Lattice vectors of the supercell (Angstrom):")
print(np.array2string(sc.cell[:], precision=6, suppress_small=True))
print("Wrote si_supercell.lmp, alm_*.in, anphon_*.in")
