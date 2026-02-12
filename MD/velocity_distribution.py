#!/usr/bin/env python3
"""
mb_velocity_check.py
Check Maxwell–Boltzmann velocity statistics from a LAMMPS dump containing vx vy vz.

Expected dump style:
  dump Dvel all custom 100 dump_vel.lammpstrj id type vx vy vz
  dump_modify Dvel sort id

Features:
- select atom type: --type int or "all" (single-species recommended for "all")
- frame range: --first / --last (inclusive) and --stride
- mass specification:
    --mass_amu 28.0855
  or for multi-type (analyze one type at a time):
    --mass_map "1:28.0855,2:12.011"
- outputs a PNG with:
    (i) component histogram p(vx) with Gaussian overlay
    (ii) speed histogram p(|v|) with Maxwell overlay
- estimates temperature from velocity variance (Gaussian MLE):
    sigma^2 = <(vx - <vx>)^2>,   T = m sigma^2 / kB
- removes COM drift by subtracting mean velocity vector (recommended)
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional
import numpy as np

K_B = 1.380649e-23               # J/K
AMU = 1.66053906660e-27          # kg
A_PER_PS_TO_M_PER_S = 100.0      # 1 Å/ps = 100 m/s


@dataclass
class VelFrame:
    timestep: int
    types: np.ndarray     # (N,)
    v: np.ndarray         # (N,3) Å/ps


def parse_mass_map(s: str) -> Dict[int, float]:
    out: Dict[int, float] = {}
    s = s.strip()
    if not s:
        return out
    for chunk in s.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        k, v = chunk.split(":")
        out[int(k.strip())] = float(v.strip())
    return out


def parse_vel_dump_frames(path: str) -> Iterator[VelFrame]:
    with open(path, "r") as f:
        while True:
            line = f.readline()
            if not line:
                return
            if not line.startswith("ITEM: TIMESTEP"):
                raise RuntimeError(f"Expected 'ITEM: TIMESTEP', got: {line.strip()}")
            ts = int(f.readline().strip())

            line = f.readline()
            if not line.startswith("ITEM: NUMBER OF ATOMS"):
                raise RuntimeError("Expected 'ITEM: NUMBER OF ATOMS'")
            natoms = int(f.readline().strip())

            line = f.readline()
            if not line.startswith("ITEM: BOX BOUNDS"):
                raise RuntimeError("Expected 'ITEM: BOX BOUNDS'")
            # skip 3 bounds lines
            f.readline(); f.readline(); f.readline()

            line = f.readline()
            if not line.startswith("ITEM: ATOMS"):
                raise RuntimeError("Expected 'ITEM: ATOMS'")
            cols = line.strip().split()[2:]
            idx = {c: i for i, c in enumerate(cols)}

            required = ["id", "type", "vx", "vy", "vz"]
            for r in required:
                if r not in idx:
                    raise RuntimeError(f"ATOMS must contain: {required}. Missing {r}")

            ids = np.empty(natoms, dtype=int)
            types = np.empty(natoms, dtype=int)
            v = np.empty((natoms, 3), dtype=float)

            for i in range(natoms):
                parts = f.readline().split()
                ids[i] = int(parts[idx["id"]])
                types[i] = int(parts[idx["type"]])
                v[i, 0] = float(parts[idx["vx"]])
                v[i, 1] = float(parts[idx["vy"]])
                v[i, 2] = float(parts[idx["vz"]])

            order = np.argsort(ids)
            yield VelFrame(timestep=ts, types=types[order], v=v[order])


def select_indices(types: np.ndarray, sel: str) -> np.ndarray:
    if sel.lower() == "all":
        return np.arange(types.size, dtype=int)
    t = int(sel)
    return np.where(types == t)[0]


def gaussian_pdf(x: np.ndarray, sigma: float) -> np.ndarray:
    return (1.0 / (np.sqrt(2.0 * np.pi) * sigma)) * np.exp(-0.5 * (x / sigma) ** 2)


def maxwell_speed_pdf(v: np.ndarray, T: float, m_kg: float) -> np.ndarray:
    a = m_kg / (2.0 * K_B * T)
    pref = 4.0 * np.pi * (a / np.pi) ** 1.5
    return pref * (v ** 2) * np.exp(-a * v ** 2)


def main():
    ap = argparse.ArgumentParser(description="Check Maxwell–Boltzmann velocity statistics from LAMMPS dump (vx vy vz).")
    ap.add_argument("dump", help="LAMMPS dump containing vx vy vz.")
    ap.add_argument("--type", default="all", help="Atom type to analyze (int) or 'all'.")
    ap.add_argument("--mass_amu", type=float, default=None,
                    help="Mass in amu (single-species). For Si: 28.0855")
    ap.add_argument("--mass_map", default="",
                    help="Type->mass map, e.g. '1:28.0855,2:12.011'. Used if --mass_amu not set.")
    ap.add_argument("--first", type=int, default=0, help="First frame index (0-based).")
    ap.add_argument("--last", type=int, default=-1, help="Last frame index (inclusive). -1 = until end.")
    ap.add_argument("--stride", type=int, default=1, help="Use every stride-th frame.")
    ap.add_argument("--bins", type=int, default=120, help="Histogram bins.")
    ap.add_argument("--component", choices=["x", "y", "z"], default="x", help="Component to histogram.")
    ap.add_argument("--T_target", type=float, default=None, help="Optional target T (K) to overlay.")
    ap.add_argument("--no_com_remove", action="store_true",
                    help="Disable COM drift removal (not recommended).")
    ap.add_argument("--plot", default="mb_velocity_check.png", help="Output plot filename (PNG).")
    args = ap.parse_args()

    if args.stride < 1:
        raise ValueError("--stride must be >= 1")
    if args.bins < 20:
        raise ValueError("--bins too small; use >= 50")

    mass_map = parse_mass_map(args.mass_map)

    # determine mass
    if args.mass_amu is not None:
        m_kg = args.mass_amu * AMU
    else:
        if args.type.lower() == "all":
            raise RuntimeError("For --type all, provide --mass_amu (single-species) or analyze one type at a time.")
        tsel = int(args.type)
        if tsel not in mass_map:
            raise RuntimeError(f"Type {tsel} not in --mass_map. Provide --mass_amu or --mass_map.")
        m_kg = mass_map[tsel] * AMU

    comp_idx = {"x": 0, "y": 1, "z": 2}[args.component]

    # collect vectors (so we can remove mean vector properly)
    v_all: List[np.ndarray] = []
    nframes = 0

    for iframe, fr in enumerate(parse_vel_dump_frames(args.dump)):
        if iframe < args.first:
            continue
        if args.last >= 0 and iframe > args.last:
            break
        if (iframe - args.first) % args.stride != 0:
            continue

        idx = select_indices(fr.types, args.type)
        if idx.size == 0:
            continue

        v_mps = fr.v[idx, :] * A_PER_PS_TO_M_PER_S
        v_all.append(v_mps)
        nframes += 1

    if nframes == 0:
        raise RuntimeError("No frames processed. Check --first/--last/--stride or selection type.")

    V = np.concatenate(v_all, axis=0)  # (M,3)
    if not args.no_com_remove:
        v_mean = V.mean(axis=0)
        V = V - v_mean
    else:
        v_mean = V.mean(axis=0)

    vcomp = V[:, comp_idx]
    speed = np.linalg.norm(V, axis=1)

    # "Fit" T from component variance: sigma^2 = <vx^2> (mean is ~0 after COM removal)
    sigma2 = float(np.mean(vcomp ** 2))
    sigma = float(np.sqrt(max(sigma2, 0.0)))
    T_fit = float(m_kg * sigma2 / K_B)

    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(9, 4.5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    # Component histogram
    ax1.hist(vcomp, bins=args.bins, density=True, alpha=0.6)
    x = np.linspace(np.min(vcomp), np.max(vcomp), 500)
    ax1.plot(x, gaussian_pdf(x, sigma), linewidth=2.0, label=f"Gaussian (T_fit={T_fit:.1f} K)")
    if args.T_target is not None:
        sigma_t = np.sqrt(K_B * args.T_target / m_kg)
        ax1.plot(x, gaussian_pdf(x, sigma_t), linewidth=2.0, linestyle="--",
                 label=f"Target (T={args.T_target:.1f} K)")
    ax1.set_xlabel(f"v{args.component} (m/s)")
    ax1.set_ylabel("probability density")
    ax1.set_title("MB component distribution")
    ax1.grid(True, alpha=0.25)
    ax1.legend()

    # Speed histogram
    ax2.hist(speed, bins=args.bins, density=True, alpha=0.6)
    v = np.linspace(0.0, np.max(speed), 600)
    ax2.plot(v, maxwell_speed_pdf(v, T_fit, m_kg), linewidth=2.0, label=f"Maxwell (T_fit={T_fit:.1f} K)")
    if args.T_target is not None:
        ax2.plot(v, maxwell_speed_pdf(v, args.T_target, m_kg), linewidth=2.0, linestyle="--",
                 label=f"Target (T={args.T_target:.1f} K)")
    ax2.set_xlabel("|v| (m/s)")
    ax2.set_ylabel("probability density")
    ax2.set_title("MB speed distribution")
    ax2.grid(True, alpha=0.25)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(args.plot, dpi=200)
    plt.close(fig)

    print("=== Maxwell–Boltzmann velocity check ===")
    print(f"Frames used             : {nframes}")
    print(f"Samples (atoms*frames)  : {V.shape[0]}")
    print(f"Type selection          : {args.type}")
    print(f"Mass (amu)              : {m_kg / AMU:.6f}")
    print(f"Mean velocity (m/s)     : {v_mean}")
    print(f"Component analyzed      : v{args.component}")
    print(f"Sigma (m/s)             : {sigma:.6g}")
    print(f"Fitted temperature (K)  : {T_fit:.3f}")
    if args.T_target is not None:
        rel = (T_fit - args.T_target) / args.T_target * 100.0
        print(f"Target temperature (K)  : {args.T_target:.3f}")
        print(f"Relative error (%)      : {rel:.2f}")
    print(f"Saved plot              : {args.plot}")


if __name__ == "__main__":
    main()
