#!/usr/bin/env python3
"""
plot_thermo.py

Plot the columns of a "clean" thermo file written by fix print, for example
thermo_clean_nvt_nve.dat, thermo_clean_npt.dat, aemd_energy.dat.
The column names are read from the "# ..." title line written by fix print.

Examples
    python plot_thermo.py thermo_clean_nvt_nve.dat                     # all columns vs time
    python plot_thermo.py thermo_clean_nvt_nve.dat --cols "Etot(eV)" "T(K)" --tmin 5
    python plot_thermo.py thermo_clean_nvt_nve.dat --cols "KE(eV)" "PE(eV)" --shift --tmin 5

--shift subtracts the mean of each column, so that KE and PE (or Etot) fluctuations
can be compared on the same axis. The script also prints mean, standard deviation
and the slope of a linear fit (drift per ps) of each column in the time window.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("file")
ap.add_argument("--cols", nargs="+", default=None, help="column names to plot (default: all)")
ap.add_argument("--x", default="time(ps)", help="column used as x axis (default: time(ps))")
ap.add_argument("--tmin", type=float, default=None, help="first x value to use")
ap.add_argument("--tmax", type=float, default=None, help="last x value to use")
ap.add_argument("--shift", action="store_true", help="subtract the mean of each column")
ap.add_argument("--plot", default=None, help="output PNG (default: <file>.png)")
args = ap.parse_args()

with open(args.file) as f:
    header = f.readline().lstrip("#").split()
data = np.loadtxt(args.file, comments="#", ndmin=2)
col = {name: i for i, name in enumerate(header)}
if args.x not in col:
    raise SystemExit(f"x column {args.x!r} not found; available: {header}")
x = data[:, col[args.x]]
mask = np.ones_like(x, dtype=bool)
if args.tmin is not None:
    mask &= x >= args.tmin
if args.tmax is not None:
    mask &= x <= args.tmax
names = args.cols or [h for h in header if h not in (args.x, "step")]

fig, axes = plt.subplots(len(names) if not args.shift else 1, 1, sharex=True,
                         figsize=(6, 2.2 * (len(names) if not args.shift else 1.6)), squeeze=False)
print(f"{'column':>12s} {'mean':>14s} {'std':>12s} {'drift/ps':>12s}")
for i, name in enumerate(names):
    y = data[mask, col[name]]
    slope = np.polyfit(x[mask], y, 1)[0] if mask.sum() > 2 else np.nan
    print(f"{name:>12s} {y.mean():14.6g} {y.std():12.4g} {slope:12.4g}")
    ax = axes[0, 0] if args.shift else axes[i, 0]
    ax.plot(x[mask], y - y.mean() if args.shift else y, lw=1, label=name)
    ax.set_ylabel(f"{name} - mean" if args.shift else name)
    if args.shift:
        ax.legend(frameon=False)
axes[-1, 0].set_xlabel(args.x)
fig.tight_layout()
out = args.plot or args.file.rsplit(".", 1)[0] + ".png"
fig.savefig(out, dpi=200)
print(f"Saved plot: {out}")
