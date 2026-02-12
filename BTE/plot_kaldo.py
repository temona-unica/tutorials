from ase.build import bulk
from ase.io import lammpsdata
from kaldo.forceconstants import ForceConstants
from kaldo.conductivity import Conductivity
from kaldo.phonons import Phonons
from ase.io import read,write
import kaldo.controllers.plotter as plotter
import matplotlib.pyplot as plt
import numpy as np
import warnings

warnings.filterwarnings("ignore")

def cumulative_cond_cal(observables, kappa_tensor, prefactor=1/3):

    """Compute cumulative conductivity based on either frequnecy or mean-free path

       input:
       observables: (ndarray) either phonon frequnecy or mean-free path
       cond_tensor: (ndarray) conductivity tensor
       prefactor: (float) prefactor to average kappa tensor, 1/3 for bulk material

       ouput:
       observeables: (ndarray) sorted phonon frequency or mean-free path
       kappa_cond (ndarray) cumulative conductivity

    """

    # Sum over kappa by directions
    kappa = np.einsum('maa->m', prefactor * kappa_tensor)

    # Sort observables
    observables_argsort_indices = np.argsort(observables)
    cumulative_kappa = np.cumsum(kappa[observables_argsort_indices])
    return observables[observables_argsort_indices], cumulative_kappa

atoms=lammpsdata.read_lammps_data('si_relaxed.lmp',Z_of_type={1:14},sort_by_id='True',units = 'metal',style = 'atomic')


nrep = 3
supercell = np.array([nrep, nrep, nrep])
write('replicated_atoms.xyz',format ='extxyz',images=atoms.copy().repeat(supercell))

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

# Derive symbols for high symmetry directions in Brillouin zone
dispersion = np.loadtxt('plots/'+k_label+'/dispersion')
point_names = np.loadtxt('plots/'+k_label+'/point_names', dtype=str)

point_names_list = []
for point_name in point_names:
    if point_name == 'G':
        point_name = r'$\Gamma$'
    elif point_name == 'U':
        point_name = 'U=K'
    point_names_list.append(point_name)

# Load in the "tick-mark" values for these symbols
q = np.loadtxt('plots/'+k_label+'/q')
Q = np.loadtxt('plots/'+k_label+'/Q_val')
dos_Si = np.load('plots/'+k_label+'/dos.npy')

fig = plt.figure()
plt.plot(q, dispersion, 'r-', ms=1)
for i in range(1, 4):
    plt.axvline(x=Q[i], ymin=0, ymax=2, ls='--',  lw=2, c="k")
plt.ylabel('Frequency (THz)', fontsize=14)
plt.xlabel(r'Wave vector ($\frac{2\pi}{a}$)', fontsize=14)
plt.yticks(np.arange(0, 30, 5))
plt.xticks(Q, point_names_list)
plt.ylim([0, 18])
plt.xlim([Q[0], Q[-1]])
dosax = fig.add_axes([0.91, .11, .17, .77])
for d in np.expand_dims(dos_Si[1],0):
    dosax.plot(d, dos_Si[0],c='r')
dosax.set_yticks([])
dosax.set_xticks([])
dosax.set_xlabel("DOS")
dosax.set_ylim([0, 18])
plt.savefig('dispersion.png')
plt.show()
plt.close(fig)



frequency = phonons.frequency.flatten(order='C')
heat_capacity = phonons.heat_capacity.flatten(order='C')
bandwidth = phonons.bandwidth.flatten(order='C')
phase_space = phonons.phase_space.flatten(order='C')
pr = phonons.participation_ratio.flatten(order='C')

fig=plt.figure()
plt.scatter(frequency[3:], 1e23 * heat_capacity[3:], s=5)  # Get rid of the first three non-physical modes while plotting
plt.xlabel("$\\nu$ (THz)", fontsize=16)
plt.ylabel(r"$C_{v} \ (10^{23} \ J/K)$", fontsize=16)
plt.legend(loc=2,frameon = False)
plt.savefig('heat_capacity.png')
plt.show()
plt.close(fig)

# Plot phonon bandwidth vs frequency
print('\n')
fig=plt.figure()
plt.plot(frequency[3:],bandwidth[3:],'.',markersize=10,label= 'broadening shape: ' + str(phonons.broadening_shape))
plt.ylabel('$\Gamma$ (THz)', fontsize=16)
plt.xlabel("$\\nu$ (THz)", fontsize=16)
plt.ylim([bandwidth.min(), bandwidth.max()])
plt.legend(loc=2,frameon = False)
plt.savefig('bandwidth.png')
plt.show()
plt.close(fig)

# Plot phase space vs frequency
print('\n')
fig=plt.figure()
plt.plot(frequency[3:], phase_space[3:], '.', markersize=10)
plt.ylabel ("Phase space", fontsize=16)
plt.xlabel("$\\nu$ (THz)", fontsize=16)
plt.savefig('phase-space.png')
plt.show()
plt.close(fig)

# Plot participation ratio vs frequency
print('\n')
fig=plt.figure()
plt.plot(frequency[3:], phase_space[3:], '.', markersize=10)
plt.ylabel ("PR", fontsize=16)
plt.xlabel("$\\nu$ (THz)", fontsize=16)
plt.savefig('PR.png')
plt.show()
plt.close(fig)


# Load in scattering rate
scattering_rate = np.load('dynmat/'+k_label+'/300/quantum/bandwidth.npy', allow_pickle=True)

# Derive lifetime, which is inverse of scattering rate
life_time = scattering_rate ** (-1)

# Denote lists to intake mean free path in each direction
mean_free_path = []
for i in range(3):
    mean_free_path.append(np.loadtxt('dynmat/'+k_label+'/300/quantum/rta/mean_free_path_'+ str(i) + '.dat'))

# Convert list to numpy array and compute norm for mean free path
# Convert the unit from angstrom  to nanometer
mean_free_path = np.array(mean_free_path).T
mean_free_path_norm = np.linalg.norm(mean_free_path.reshape(-1, 3), axis=1) / 10.0

print('\n')
fig=plt.figure()
plt.scatter(frequency.flatten(order='C'),life_time,s=10, marker='o')
plt.yscale('log')
plt.ylabel(r'$\tau \ (ps)$', fontsize=14)
plt.xlabel('Frequency (THz)', fontsize=14)
plt.savefig('tau.png')
plt.show()
plt.close(fig)

print('\n')
fig=plt.figure()
plt.scatter(frequency.flatten(order='C'),mean_free_path_norm,s=10, marker='o')
plt.yscale('log')
plt.ylabel(r'$\lambda$ (nm)', fontsize=14)
plt.xlabel('Frequency (THz)', fontsize=14)
plt.savefig('mfp.png')
plt.show()
plt.close(fig)


group_velocity = np.load('dynmat/'+k_label+'/velocity.npy')
# Compute norm of group velocity
# Convert the unit from angstrom / picosecond to kilometer/ second
group_velocity_norm = np.linalg.norm(group_velocity.reshape(-1, 3), axis=1) / 10.0

print('\n')
fig=plt.figure()
plt.scatter(frequency.flatten(order='C'),group_velocity_norm, s=10, marker='o')
# plt.yscale('log')
plt.ylabel(r'$v_g$ (km/s)', fontsize=14)
plt.xlabel('Frequency (THz)', fontsize=14)
plt.savefig('group_vel.png')
plt.show()
plt.close(fig)

# Denote zeros to intake kappa tensor
kappa_tensor = np.zeros([mean_free_path.shape[0], 3, 3])
for i in range(3):
    for j in range(3):
        kappa_tensor[:, i, j] = np.loadtxt('dynmat/'+k_label+'/300/quantum/rta/conductivity_' + str(i) + '_' + str(j) + '.dat')
# Sum over the 0th dimension to recover 3-by-3 kappa matrix
kappa_matrix = kappa_tensor.sum(axis=0)
print("Bulk thermal conductivity: %.1f W m^-1 K^-1\n" %np.mean(np.diag(kappa_matrix)))
print("kappa matrix: ")
print(kappa_matrix)
print('\n')

# Compute kappa in per mode and cumulative representations
kappa_per_mode = kappa_tensor.sum(axis=-1).sum(axis=1)
freq_sorted, kappa_cum_wrt_freq = cumulative_cond_cal(frequency.flatten(order='C'), kappa_tensor)
lambda_sorted, kappa_cum_wrt_lambda = cumulative_cond_cal(mean_free_path_norm, kappa_tensor)

fig=plt.figure()
plt.scatter(frequency.flatten(order='C'), kappa_per_mode, s=10, marker='o')
plt.ylabel(r'$\kappa_{\rm per \ mode}$ (W/mK)',fontsize=14)
plt.xlabel('Frequency (THz)', fontsize=14)
plt.savefig('k_permode.png')
plt.show()
plt.close(fig)

fig=plt.figure()
plt.plot(freq_sorted, kappa_cum_wrt_freq, 'r')
plt.ylabel(r'$\kappa_{cumulative, \omega}$  (W/mK)',fontsize=14)
plt.xlabel('Frequency (THz)', fontsize=14)
plt.savefig('kcum_freq.png')
plt.show()
plt.close(fig)

fig=plt.figure()
plt.plot(lambda_sorted, kappa_cum_wrt_lambda, 'r')
plt.ylabel(r'$\kappa_{cumulative, \lambda}$  (W/mK)',fontsize=14)
plt.xlabel(r'$\lambda$ (nm)', fontsize=14)
plt.xscale('log')
plt.xlim(0.1,1e3)
plt.savefig('kcum_mfp.png')
plt.show()
plt.close(fig)
