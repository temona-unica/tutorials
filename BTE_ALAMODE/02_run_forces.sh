#!/bin/bash
# 02_run_forces.sh : generate displaced supercells, compute forces, build DFSET files
# Set the paths below for your machine.
LMP=${LMP:-lmp}                                  # LAMMPS executable
ALAMODE_TOOLS=${ALAMODE_TOOLS:-$HOME/alamode/tools}   # displace.py, extract.py
set -e

# (1) displacement patterns -> displaced structures
python ${ALAMODE_TOOLS}/displace.py --LAMMPS si_supercell.lmp --prefix harm  --mag 0.01 \
       -pf si.pattern_HARMONIC > displace.log
python ${ALAMODE_TOOLS}/displace.py --LAMMPS si_supercell.lmp --prefix cubic --mag 0.04 \
       -pf si.pattern_ANHARM3 >> displace.log

# (2) one LAMMPS force calculation per displaced structure
for f in harm*.lammps cubic*.lammps; do
    tag=${f%.lammps}
    ${LMP} -log none -screen none -var cfg ${f} -var out XFSET.${tag} \
           -in in.forces.lmp
done

# (3) collect displacements and forces (Rydberg atomic units) into DFSET files
python ${ALAMODE_TOOLS}/extract.py --LAMMPS si_supercell.lmp XFSET.harm*  > DFSET_harmonic
python ${ALAMODE_TOOLS}/extract.py --LAMMPS si_supercell.lmp XFSET.cubic* > DFSET_cubic
echo "harmonic configurations: $(ls harm*.lammps | wc -l)"
echo "cubic configurations   : $(ls cubic*.lammps | wc -l)"
