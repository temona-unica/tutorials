#!/usr/bin/env python3
"""
plot_kaldo.py

Diagnostic plots of the harmonic and anharmonic properties computed by
run_kaldo.py. Nothing is recomputed: kaldo reloads the arrays stored in
dynmat/ and plots/, provided that the settings below are the same used in
run_kaldo.py.

Writes
    fig_*.png             figures (same names as in the ALAMODE tutorial)
    modes_kaldo.dat       per-mode table on the full q-mesh
"""

import warnings
import numpy as np
import matplotlib.pyplot as plt
from ase.io import lammpsdata
from kaldo.forceconstants import ForceConstants
from kaldo.phonons import Phonons
from kaldo.conductivity import Conductivity

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Settings: identical to run_kaldo.py
# ----------------------------------------------------------------------------
NREP = 3
KMESH = 5
KDOS = 20
TEMPERATURE = 300
IS_CLASSIC = False
FOLDER = "dynmat"

KB = 1.380649e-23        # J/K
HBAR = 1.054571817e-34   # J s

atoms = lammpsdata.read_lammps_data("si_relaxed.lmp", Z_of_type={1: 14}, sort_by_id=True,
                                    units="metal", style="atomic")
forceconstants = ForceConstants.from_folder(folder=".", supercell=(NREP, NREP, NREP),
                                            format="lammps")
phonons = Phonons(forceconstants=forceconstants, kpts=(KMESH, KMESH, KMESH),
                  is_classic=IS_CLASSIC, temperature=TEMPERATURE,
                  folder=FOLDER, storage="numpy")
rta = Conductivity(phonons=phonons, method="rta", n_iterations=0, storage="numpy")

# ----------------------------------------------------------------------------
# Per-mode observables, flattened over (q-point, branch)
# ----------------------------------------------------------------------------
physical = phonons.physical_mode.flatten()        # False for the acoustic modes at Gamma
frequency = phonons.frequency.flatten()           # THz
heat_capacity = phonons.heat_capacity.flatten()   # J/K per mode
scattering_rate = phonons.bandwidth.flatten()     # 1/tau, in 1/ps
phase_space = phonons.phase_space.flatten()
participation_ratio = phonons.participation_ratio.flatten()
velocity = phonons.velocity.reshape(-1, 3)        # Angstrom/ps

with np.errstate(divide="ignore"):
    lifetime = np.where(physical, 1.0 / scattering_rate, 0.0)       # ps
group_velocity = np.linalg.norm(velocity, axis=1) / 10.0            # Angstrom/ps -> km/s
mfp = np.linalg.norm(rta.mean_free_path.reshape(-1, 3), axis=1) / 10.0   # Angstrom -> nm

kappa_tensor = rta.conductivity                                     # (n_modes, 3, 3), W/m/K
kappa_mode = np.einsum("maa->m", kappa_tensor) / 3.0                # 1/3 of the trace

# Consistency check: the sum over modes is the conductivity printed by run_kaldo.py
print(f"RTA thermal conductivity, sum over modes: {kappa_mode.sum():.2f} W/m/K")

p = physical
np.savetxt("modes_kaldo.dat",
           np.column_stack([frequency[p], heat_capacity[p], scattering_rate[p], lifetime[p],
                            group_velocity[p], mfp[p], kappa_mode[p]]),
           header="freq(THz) Cv(J/K) 1/tau(1/ps) tau(ps) vg(km/s) mfp(nm) kappa_mode(W/mK)",
           fmt="%.6e")


def scatter(x, y, xlabel, ylabel, fname, logy=False):
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.plot(x, y, ".", ms=3)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 1. Dispersion and DOS
# ----------------------------------------------------------------------------
k_label = f"{KMESH}_{KMESH}_{KMESH}"
q = np.loadtxt(f"plots/{k_label}/q")
dispersion = np.loadtxt(f"plots/{k_label}/dispersion")
Q = np.loadtxt(f"plots/{k_label}/Q_val")
names = np.loadtxt(f"plots/{k_label}/point_names", dtype=str)
names = [r"$\Gamma$" if n in ("G", r"$\Gamma$") else n for n in names]
dos = np.load(f"plots/{KDOS}_{KDOS}_{KDOS}/dos.npy")   # row 0: frequency, row 1: DOS

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 4), sharey=True,
                               gridspec_kw={"width_ratios": [4, 1], "wspace": 0.05})
ax1.plot(q, dispersion, "-", color="C0", lw=1.2)
for x in Q[1:-1]:
    ax1.axvline(x, color="k", lw=0.6)
ax1.set_xticks(Q)
ax1.set_xticklabels(names)
ax1.set_xlim(Q[0], Q[-1])
ax1.set_ylim(0, None)
ax1.set_ylabel("Frequency (THz)")
ax2.plot(dos[1] / dos[1].max(), dos[0], color="C0")
ax2.set_xticks([])
ax2.set_xlabel("DOS")
fig.savefig("fig_dispersion_dos.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------
# 2. Heat capacity, scattering rate, phase space, participation ratio
# ----------------------------------------------------------------------------
scatter(frequency[p], 1e23 * heat_capacity[p], "Frequency (THz)",
        r"$c_\mu$ ($10^{-23}$ J/K)", "fig_heat_capacity.png")
scatter(frequency[p], scattering_rate[p], "Frequency (THz)",
        r"$1/\tau$ (ps$^{-1}$)", "fig_scattering_rate.png")
scatter(frequency[p], phase_space[p], "Frequency (THz)",
        "Phase space (kaldo units)", "fig_phase_space.png")
scatter(frequency[p], participation_ratio[p], "Frequency (THz)",
        "Participation ratio", "fig_participation_ratio.png")

# ----------------------------------------------------------------------------
# 3. Lifetimes, group velocities, mean free paths
# ----------------------------------------------------------------------------
scatter(frequency[p], lifetime[p], "Frequency (THz)", r"$\tau$ (ps)",
        "fig_lifetime.png", logy=True)
scatter(frequency[p], group_velocity[p], "Frequency (THz)", r"$|v_g|$ (km/s)",
        "fig_group_velocity.png")
scatter(frequency[p], mfp[p], "Frequency (THz)", r"$\lambda$ (nm)",
        "fig_mfp.png", logy=True)

# ----------------------------------------------------------------------------
# 4. Per-mode and cumulative conductivity
# ----------------------------------------------------------------------------
scatter(frequency[p], kappa_mode[p], "Frequency (THz)",
        r"$\kappa_\mu$ (W m$^{-1}$ K$^{-1}$)", "fig_kappa_per_mode.png")


def cumulative(observable, contribution):
    """Sort the modes by an observable and accumulate their contribution to kappa."""
    order = np.argsort(observable)
    return observable[order], np.cumsum(contribution[order])


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5))
ax1.plot(*cumulative(frequency[p], kappa_mode[p]))
ax1.set_xlabel("Frequency (THz)")
ax1.set_ylabel(r"$\kappa_{\rm cum}(\nu)$ (W m$^{-1}$ K$^{-1}$)")
ax2.plot(*cumulative(mfp[p], kappa_mode[p]))
ax2.set_xscale("log")
ax2.set_xlabel(r"$\lambda$ (nm)")
ax2.set_ylabel(r"$\kappa_{\rm cum}(\lambda)$ (W m$^{-1}$ K$^{-1}$)")
fig.tight_layout()
fig.savefig("fig_kappa_cumulative.png", dpi=200)
plt.close(fig)

# ----------------------------------------------------------------------------
# 5. Heat capacity per mode as a function of temperature (fine DOS mesh)
# ----------------------------------------------------------------------------
phonons_dos = Phonons(forceconstants=forceconstants, kpts=(KDOS, KDOS, KDOS),
                      is_classic=IS_CLASSIC, temperature=TEMPERATURE,
                      folder=FOLDER + "_dos", storage="numpy")
omega = 2 * np.pi * 1e12 * phonons_dos.frequency.flatten()
omega = omega[phonons_dos.physical_mode.flatten()]
temperatures = np.linspace(10, 1000, 100)
cv = []
for T in temperatures:
    x = HBAR * omega / (KB * T)
    cv.append(np.mean(x**2 * np.exp(x) / np.expm1(x)**2))
fig, ax = plt.subplots(figsize=(4.5, 3.5))
ax.plot(temperatures, cv, label="quantum (Bose-Einstein)")
ax.axhline(1.0, color="k", ls="--", lw=0.8, label=r"classical, $k_B$ per mode")
ax.set_xlabel("Temperature (K)")
ax.set_ylabel(r"$C_V$ per mode ($k_B$)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("fig_heat_capacity_vs_T.png", dpi=200)
plt.close(fig)

print("Figures written: fig_*.png; per-mode table: modes_kaldo.dat")
