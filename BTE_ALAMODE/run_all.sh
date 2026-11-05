#!/bin/bash
# run_all.sh : the whole ALAMODE workflow, stage by stage (read the PDF first).
# Set the four paths below for your machine.
LMP=${LMP:-lmp}                                       # LAMMPS executable
ALAMODE_BIN=${ALAMODE_BIN:-$HOME/alamode/_build}      # folder with alm/ and anphon/
export ALAMODE_TOOLS=${ALAMODE_TOOLS:-$HOME/alamode/tools}
MPIRUN=${MPIRUN:-"mpirun -np 4"}                      # launcher for anphon
set -e

echo "== Stage 0: relax the unit cell (LAMMPS)"
${LMP} -in in.00_relax.lmp > lammps_relax.log

echo "== Stage 1: supercell and ALAMODE input files"
python 01_make_alamode_inputs.py

echo "== Stage 2: displacement patterns (ALM, MODE = suggest)"
${ALAMODE_BIN}/alm/alm alm_suggest.in > alm_suggest.log

echo "== Stage 3: displaced supercells, forces (LAMMPS), DFSET files"
LMP=${LMP} ./02_run_forces.sh

echo "== Stage 4: fit of the force constants (ALM, MODE = optimize)"
${ALAMODE_BIN}/alm/alm alm_harmonic.in > alm_harmonic.log
${ALAMODE_BIN}/alm/alm alm_cubic.in    > alm_cubic.log
grep "Fitting error" alm_harmonic.log alm_cubic.log

echo "== Stage 5: phonons, DOS, phase space and thermal conductivity (ANPHON)"
${MPIRUN} ${ALAMODE_BIN}/anphon/anphon anphon_bands.in > anphon_bands.log
${MPIRUN} ${ALAMODE_BIN}/anphon/anphon anphon_dos.in   > anphon_dos.log
${MPIRUN} ${ALAMODE_BIN}/anphon/anphon anphon_sps.in   > anphon_sps.log
${MPIRUN} ${ALAMODE_BIN}/anphon/anphon anphon_rta.in   > anphon_rta.log

echo "== Stage 6: plots"
python plot_alamode.py
