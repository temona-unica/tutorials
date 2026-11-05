#!/usr/bin/env python3
"""
compare_with_kaldo.py

Compare the per-mode results of the two tutorials, computed with the same
potential, supercell, q-point mesh and temperature.

Reads
    modes_alamode.dat               written by plot_alamode.py (this folder)
    ../BTE/modes_kaldo.dat          written by plot_kaldo.py   (kaldo tutorial)
Writes
    fig_compare_codes.png
"""

import sys
import numpy as np
import matplotlib.pyplot as plt

kaldo_file = sys.argv[1] if len(sys.argv) > 1 else "../BTE/modes_kaldo.dat"
# columns: freq(THz) Cv(J/K) 1/tau(1/ps) tau(ps) vg(km/s) mfp(nm) kappa_mode(W/mK)
data = {"kaldo": np.loadtxt(kaldo_file), "ALAMODE": np.loadtxt("modes_alamode.dat")}

for code, d in data.items():
    print(f"{code:8s}: {len(d):6d} modes, kappa (RTA) = {d[:, 6].sum():7.2f} W/m/K")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
style = {"kaldo": dict(marker="o", ms=4, mfc="none", ls="none", color="C0"),
         "ALAMODE": dict(marker=".", ms=3, ls="none", color="C3")}
for code, d in data.items():
    axes[0].plot(d[:, 0], d[:, 3], label=code, **style[code])
    order = np.argsort(d[:, 0])
    axes[1].plot(d[order, 0], np.cumsum(d[order, 6]), color=style[code]["color"], label=code)
    order = np.argsort(d[:, 5])
    axes[2].plot(d[order, 5], np.cumsum(d[order, 6]), color=style[code]["color"], label=code)

axes[0].set_yscale("log")
axes[0].set_xlabel("Frequency (THz)")
axes[0].set_ylabel(r"$\tau$ (ps)")
axes[1].set_xlabel("Frequency (THz)")
axes[1].set_ylabel(r"$\kappa_{\rm cum}(\nu)$ (W m$^{-1}$ K$^{-1}$)")
axes[2].set_xscale("log")
axes[2].set_xlabel(r"$\lambda$ (nm)")
axes[2].set_ylabel(r"$\kappa_{\rm cum}(\lambda)$ (W m$^{-1}$ K$^{-1}$)")
for ax in axes:
    ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("fig_compare_codes.png", dpi=200)
print("Figure written: fig_compare_codes.png")
