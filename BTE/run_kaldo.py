from ase.build import bulk
from ase.io import lammpsdata
from kaldo.forceconstants import ForceConstants
from kaldo.conductivity import Conductivity
from kaldo.phonons import Phonons
from ase.io import read,write
import kaldo.controllers.plotter as plotter
import matplotlib
import numpy as np
import warnings

warnings.filterwarnings("ignore")

atoms=lammpsdata.read_lammps_data('si_relaxed.lmp',Z_of_type={1:14},sort_by_id='True',units = 'metal',style = 'atomic')
'''
this will read the lammps datafile. The atomic species in the datafile are provided as numbers '1, 2, ...' so we have
to tell ASE which is which using a dictionary where we pass the atomic number per each type (in this case just 1 : Silicon)

Z_of_type={1:14}

'''



nrep = 3
supercell = np.array([nrep, nrep, nrep])
write('replicated_atoms.xyz',format ='extxyz',images=atoms.copy().repeat(supercell))
'''
replicating the cell according of the number of replicas we specified in in.dynmat
'''

# Print reminder information
print('Supercell structures and LAMMPS input generated.')
print('Supercell dimension is: ' + str(supercell))

forceconstants = ForceConstants.from_folder(folder='.',supercell=supercell,format='lammps') #creating the forceconstants object

kx=3
ky=3
kz=3
kpts = [kx, ky, kz]
temperature = 300
is_classic = False
k_label = str(kx) + '_' + str(ky) + '_' + str(kz)

# Create a phonon object
phonons = Phonons(forceconstants=forceconstants,kpts=kpts,is_classic=is_classic,temperature=temperature,folder='dynmat',storage='numpy')
'''
this will create the phonon object specifying also the k-mesh to calculate the phonon and anharmonic properties in the reciprocal space
A finer mesh will increase calculation time.
is_classic = False, True will tell if the phonon population is quantum or classical
In folder='dynmat' all the results will be saved and you can change the name as you wish
'''

kpath=atoms.cell.bandpath(path='GXUGL',npoints=200,special_points={'G': [0, 0, 0], 'X': [0.5, 0, 0.5], 'K': [0.375, 0.375, 0.375], 'U': [0.625, 0.25, 0.625], 'L': [0.5, 0.5, 0.5]})
plotter.plot_dispersion(phonons,with_velocity=True,is_showing=False,manually_defined_path=kpath)
plotter.plot_dos(phonons,p_atoms=None,bandwidth=0.1,n_points=200,filename='dos',is_showing=False)
'''
kpath is the object containing the symmetry point for the calculation of the dispersion relations and are referred to your structure
(in fact are a property of the atoms object).
Plotter.plot_dispersion will plot and save them, along with the group velocities along the same direction.
Plotter.plot_dos will plot and save the density of vibrational states, where you can change the number of points and the bandwidth
of the gaussian function used for smoothing it.
is_showing=False,True is a flag to plot it on-the-fly but for the moment let's turn it off as we will only save the data
'''

# Calculate conductivity  with  relaxation time approximation (rta)
print('\n')
rta_cond_matrix = Conductivity(phonons=phonons, method='rta').conductivity.sum(axis=0)
print('Rta conductivity (W/mK): %.3f'%(np.mean(np.diag(rta_cond_matrix))))
print(rta_cond_matrix)

# Calculate conductivity  with  self-consistent approach (sc)
print('\n')
sc_cond_matrix = Conductivity(phonons=phonons, method='sc',n_iterations=20).conductivity.sum(axis=0)
print('Self-consistent conductivity (W/mK): %.3f'%(np.mean(np.diag(sc_cond_matrix))))
print(sc_cond_matrix)
'''
these two will calculate the thermal conductivity according to the two different methods. It will print the mean value and also the
thermal conductivity tensor. Once you calculate these data for a given set of kx,ky,kz it will be saved in the folder='dynmat'
and accessible for later, if you change just one of these it will calculate them from scratch.
'''
