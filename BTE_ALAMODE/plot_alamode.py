#!/usr/bin/env python3
"""
plot_alamode.py

Turn the ANPHON output files into the same diagnostic plots produced by
plot_kaldo.py in the kaldo tutorial, and check that the per-mode data
reproduce the thermal conductivity printed by ANPHON.

Reads
    si_bands.bands, si_dos.dos          dispersion and DOS        (anphon_bands.in, anphon_dos.in)
    si_dos.thermo                       heat capacity vs T        (anphon_dos.in)
    si_dos.mesh.pr                      participation ratio       (anphon_dos.in)
    si_sps_<k>.sps_Bose                 scattering phase space    (anphon_sps.in)
    si_rta_<k>.result, si_rta_<k>.kl    lifetimes, velocities, kappa (anphon_rta.in)
Writes
    fig_*.png                           figures (same names as in the kaldo tutorial)
    modes_alamode.dat                   per-mode table on the full q-mesh
"""

import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Settings (must match 01_make_alamode_inputs.py)
# ----------------------------------------------------------------------------
KMESH = 5
TEMPERATURE = 300.0
RESULT = f"si_rta_{KMESH}.result"
KL = f"si_rta_{KMESH}.kl"

# Physical constants and unit conversions
KB = 1.380649e-23                 # J/K
HBAR = 1.054571817e-34            # J s
CM1_TO_THZ = 0.0299792458         # 1 cm^-1 = 0.02998 THz
BOHR_M = 0.52917721092e-10        # m


# ----------------------------------------------------------------------------
# Parser for the .result file of MODE = RTA
# ----------------------------------------------------------------------------
def read_result(fname, temperature):
    """Return per-mode arrays on the irreducible mesh and the mesh weights.

    The file contains, for each irreducible q-point and branch, the group
    velocities of all symmetry-equivalent q-points (m/s) and the linewidth
    Gamma (half width at half maximum, cm^-1) at each temperature.
    """
    with open(fname) as f:
        lines = f.read().splitlines()

    i = lines.index("#SYSTEM")
    volume_bohr3 = float(lines[i + 2])          # primitive cell volume

    i = lines.index("#KPOINT")
    nkirr = int(lines[i + 2])
    weights = np.array([float(lines[i + 3 + n].split()[-1]) for n in range(nkirr)])

    i = lines.index("#TEMPERATURE")
    tmin, tmax, dt = (float(x) for x in lines[i + 1].split())
    temps = np.arange(tmin, tmax + 0.5 * dt, dt)
    it = int(np.argmin(np.abs(temps - temperature)))

    # frequencies
    i = lines.index("##Phonon Frequency") + 2
    freq = []
    while not lines[i].startswith("##END"):
        freq.append(float(lines[i].split()[2]))
        i += 1
    nbranch = len(freq) // nkirr
    freq = np.array(freq).reshape(nkirr, nbranch)

    # velocities and linewidths
    vel2 = np.zeros((nkirr, nbranch))           # |v|^2 (m/s)^2
    gamma = np.zeros((nkirr, nbranch))          # HWHM (cm^-1)
    i = 0
    while i < len(lines):
        if lines[i].startswith("#GAMMA_EACH"):
            ik, ib = (int(x) - 1 for x in lines[i + 1].split())
            neq = int(lines[i + 2])
            v = np.array([[float(x) for x in lines[i + 3 + n].split()] for n in range(neq)])
            vel2[ik, ib] = np.mean(np.sum(v**2, axis=1))
            gamma[ik, ib] = float(lines[i + 3 + neq + it])
            i += 3 + neq + len(temps)
        i += 1

    # ANPHON averages Gamma over degenerate branches (within 0.01 cm^-1) before
    # computing kappa; we do the same, otherwise the sum over modes differs by ~1%.
    for ik in range(nkirr):
        start = 0
        for ib in range(1, nbranch + 1):
            if ib == nbranch or abs(freq[ik, ib] - freq[ik, start]) > 0.01:
                gamma[ik, start:ib] = gamma[ik, start:ib].mean()
                start = ib
    return freq, vel2, gamma, weights, volume_bohr3


freq_cm, vel2, gamma_cm, weights, vol_bohr3 = read_result(RESULT, TEMPERATURE)
nkirr, nbranch = freq_cm.shape
nk_full = KMESH**3
mult = np.rint(weights * nk_full).astype(int)   # multiplicity of each irreducible point

# Physical (non-zero) modes: drop the three acoustic modes at Gamma
physical = (freq_cm > 1e-3) & (gamma_cm > 0)

freq_thz = freq_cm * CM1_TO_THZ
omega = 2 * np.pi * freq_thz * 1e12              # rad/s
gamma_rad_ps = 2 * np.pi * gamma_cm * CM1_TO_THZ  # HWHM in rad/ps
with np.errstate(divide="ignore"):
    tau_ps = np.where(physical, 1.0 / (2.0 * gamma_rad_ps), 0.0)   # tau = 1 / (2 Gamma)
scattering_rate = np.where(physical, 2.0 * gamma_rad_ps, 0.0)      # 1/tau in 1/ps
vg = np.sqrt(vel2)                                                 # m/s
mfp_nm = vg * tau_ps * 1e-3                                        # (m/s)(ps) -> nm

x = np.where(physical, HBAR * omega / (KB * TEMPERATURE), 1.0)
heat_capacity = np.where(physical, KB * x**2 * np.exp(x) / np.expm1(x)**2, 0.0)  # J/K per mode

volume_m3 = vol_bohr3 * BOHR_M**3
# per-mode scalar conductivity (1/3 of the trace), W/m/K, for ONE q-point of the full mesh
kappa_mode = heat_capacity * vel2 * tau_ps * 1e-12 / (3.0 * volume_m3 * nk_full)

# Consistency check with the value printed by ANPHON
kappa_sum = np.sum(mult[:, None] * kappa_mode)
kl = np.loadtxt(KL)
kl = kl if kl.ndim == 1 else kl[np.argmin(np.abs(kl[:, 0] - TEMPERATURE))]
kappa_anphon = (kl[1] + kl[5] + kl[9]) / 3.0
print(f"Thermal conductivity at {TEMPERATURE:.0f} K, {KMESH}x{KMESH}x{KMESH} mesh (RTA)")
print(f"  from {KL:20s}: {kappa_anphon:8.2f} W/m/K")
print(f"  rebuilt from modes  : {kappa_sum:8.2f} W/m/K")


def expand(a):
    """Repeat each irreducible q-point according to its multiplicity (full mesh)."""
    return np.repeat(a, mult, axis=0).flatten()


f_all = expand(freq_thz)
phys_all = expand(physical.astype(float)) > 0.5
data = {
    "frequency": f_all,
    "heat_capacity": expand(heat_capacity),
    "scattering_rate": expand(scattering_rate),
    "lifetime": expand(tau_ps),
    "group_velocity": expand(vg) * 1e-3,      # km/s
    "mfp": expand(mfp_nm),
    "kappa_mode": expand(kappa_mode),
}
np.savetxt("modes_alamode.dat",
           np.column_stack([data[k][phys_all] for k in data]),
           header="freq(THz) Cv(J/K) 1/tau(1/ps) tau(ps) vg(km/s) mfp(nm) kappa_mode(W/mK)",
           fmt="%.6e")


def scatter(xv, yv, xlabel, ylabel, fname, logy=False):
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.plot(xv, yv, ".", ms=3)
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
with open("si_bands.bands") as f:
    labels = f.readline().split()[1:]
    ticks = np.array([float(t) for t in f.readline().split()[1:]])
bands = np.loadtxt("si_bands.bands")
kaxis = bands[:, 0] / ticks[-1]
dos = np.loadtxt("si_dos.dos")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 4), sharey=True,
                               gridspec_kw={"width_ratios": [4, 1], "wspace": 0.05})
ax1.plot(kaxis, bands[:, 1:] * CM1_TO_THZ, "-", color="C0", lw=1.2)
for t in ticks[1:-1] / ticks[-1]:
    ax1.axvline(t, color="k", lw=0.6)
ax1.set_xticks(ticks / ticks[-1])
ax1.set_xticklabels([r"$\Gamma$" if s == "G" else s for s in labels])
ax1.set_xlim(0, 1)
ax1.set_ylim(0, None)
ax1.set_ylabel("Frequency (THz)")
ax2.plot(dos[:, 1] / dos[:, 1].max(), dos[:, 0] * CM1_TO_THZ, color="C0")
ax2.set_xticks([])
ax2.set_xlabel("DOS")
fig.savefig("fig_dispersion_dos.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------
# 2. Heat capacity, scattering rate, phase space, participation ratio
# ----------------------------------------------------------------------------
p = phys_all
scatter(f_all[p], 1e23 * data["heat_capacity"][p], "Frequency (THz)",
        r"$c_\mu$ ($10^{-23}$ J/K)", "fig_heat_capacity.png")
scatter(f_all[p], data["scattering_rate"][p], "Frequency (THz)",
        r"$1/\tau$ (ps$^{-1}$)", "fig_scattering_rate.png")

sps = np.loadtxt(f"si_sps_{KMESH}.sps_Bose", comments="#")
sps = sps[np.isclose(sps[:, 3], TEMPERATURE)]
scatter(sps[:, 2] * CM1_TO_THZ, sps[:, 4] + sps[:, 5], "Frequency (THz)",
        r"$W^{+}+W^{-}$ (cm)", "fig_phase_space.png")

pr = np.loadtxt("si_dos.mesh.pr", comments="#")
scatter(pr[:, 2] * CM1_TO_THZ, pr[:, 3], "Frequency (THz)",
        "Participation ratio", "fig_participation_ratio.png")

# ----------------------------------------------------------------------------
# 3. Lifetimes, group velocities, mean free paths
# ----------------------------------------------------------------------------
scatter(f_all[p], data["lifetime"][p], "Frequency (THz)", r"$\tau$ (ps)",
        "fig_lifetime.png", logy=True)
scatter(f_all[p], data["group_velocity"][p], "Frequency (THz)", r"$|v_g|$ (km/s)",
        "fig_group_velocity.png")
scatter(f_all[p], data["mfp"][p], "Frequency (THz)", r"$\lambda$ (nm)",
        "fig_mfp.png", logy=True)

# ----------------------------------------------------------------------------
# 4. Per-mode and cumulative conductivity
# ----------------------------------------------------------------------------
scatter(f_all[p], data["kappa_mode"][p], "Frequency (THz)",
        r"$\kappa_\mu$ (W m$^{-1}$ K$^{-1}$)", "fig_kappa_per_mode.png")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5))
order = np.argsort(f_all[p])
ax1.plot(f_all[p][order], np.cumsum(data["kappa_mode"][p][order]))
ax1.set_xlabel("Frequency (THz)")
ax1.set_ylabel(r"$\kappa_{\rm cum}(\nu)$ (W m$^{-1}$ K$^{-1}$)")
order = np.argsort(data["mfp"][p])
ax2.plot(data["mfp"][p][order], np.cumsum(data["kappa_mode"][p][order]))
ax2.set_xscale("log")
ax2.set_xlabel(r"$\lambda$ (nm)")
ax2.set_ylabel(r"$\kappa_{\rm cum}(\lambda)$ (W m$^{-1}$ K$^{-1}$)")
fig.tight_layout()
fig.savefig("fig_kappa_cumulative.png", dpi=200)
plt.close(fig)

# heat capacity per primitive cell as a function of temperature
thermo = np.loadtxt("si_dos.thermo")
fig, ax = plt.subplots(figsize=(4.5, 3.5))
ax.plot(thermo[:, 0], thermo[:, 1] / 6.0, label="quantum (ANPHON)")
ax.axhline(1.0, color="k", ls="--", lw=0.8, label=r"classical, $k_B$ per mode")
ax.set_xlabel("Temperature (K)")
ax.set_ylabel(r"$C_V$ per mode ($k_B$)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("fig_heat_capacity_vs_T.png", dpi=200)
plt.close(fig)

print("Figures written: fig_*.png; per-mode table: modes_alamode.dat")
