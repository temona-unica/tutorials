#!/usr/bin/env python3
"""
rdf_from_lammpstrj.py
Compute radial distribution functions g(r) from a LAMMPS dump trajectory (lammpstrj).

Features:
- select atom types: --type1 / --type2 can be integer types or "all"
- choose frame range: --first / --last (inclusive) and --stride
- periodic boundary conditions + minimum image convention (MIC)
- triclinic (non-orthogonal) cells supported via BOX BOUNDS xy xz yz

Recommended dump style:
  dump D1 all custom 100 dump_pos.lammpstrj id type x y z
  dump_modify D1 sort id

Also supports scaled coordinates (xs ys zs).
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from typing import Iterator, Dict, Optional, Tuple
import numpy as np


@dataclass
class Frame:
    timestep: int
    cell: np.ndarray      # (3,3), rows are a,b,c vectors in Å
    inv_cell: np.ndarray
    types: np.ndarray     # (N,)
    coords: np.ndarray    # (N,3) Cartesian Å


def cell_from_box_bounds(bounds: np.ndarray, triclinic: bool) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Orthogonal bounds: xlo xhi ; ylo yhi ; zlo zhi
    Triclinic bounds:  xlo xhi xy ; ylo yhi xz ; zlo zhi yz

    LAMMPS cell vectors:
      a = (lx, 0, 0)
      b = (xy, ly, 0)
      c = (xz, yz, lz)
    """
    if not triclinic:
        xlo, xhi = bounds[0, 0], bounds[0, 1]
        ylo, yhi = bounds[1, 0], bounds[1, 1]
        zlo, zhi = bounds[2, 0], bounds[2, 1]
        lx, ly, lz = xhi - xlo, yhi - ylo, zhi - zlo
        cell = np.array([[lx, 0.0, 0.0],
                         [0.0, ly, 0.0],
                         [0.0, 0.0, lz]], dtype=float)
        return cell, np.linalg.inv(cell), lx * ly * lz

    xlo, xhi, xy = bounds[0, 0], bounds[0, 1], bounds[0, 2]
    ylo, yhi, xz = bounds[1, 0], bounds[1, 1], bounds[1, 2]
    zlo, zhi, yz = bounds[2, 0], bounds[2, 1], bounds[2, 2]
    lx = xhi - xlo
    ly = yhi - ylo
    lz = zhi - zlo
    cell = np.array([[lx, 0.0, 0.0],
                     [xy, ly, 0.0],
                     [xz, yz, lz]], dtype=float)
    return cell, np.linalg.inv(cell), abs(np.linalg.det(cell))


def parse_dump_frames(path: str) -> Iterator[Frame]:
    """Streaming parser for LAMMPS dump. Supports orthogonal and triclinic boxes."""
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
            header = line.strip().split()
            triclinic = ("xy" in header) or ("xz" in header) or ("yz" in header)

            bounds = []
            for _ in range(3):
                bounds.append([float(x) for x in f.readline().split()])
            bounds = np.array(bounds, dtype=float)

            cell, inv_cell, _ = cell_from_box_bounds(bounds, triclinic=triclinic)

            line = f.readline()
            if not line.startswith("ITEM: ATOMS"):
                raise RuntimeError("Expected 'ITEM: ATOMS'")
            cols = line.strip().split()[2:]
            col_index: Dict[str, int] = {c: i for i, c in enumerate(cols)}

            if "id" not in col_index or "type" not in col_index:
                raise RuntimeError("ATOMS must contain 'id' and 'type'.")

            have_cart = all(k in col_index for k in ("x", "y", "z"))
            have_scaled = all(k in col_index for k in ("xs", "ys", "zs"))
            if not (have_cart or have_scaled):
                raise RuntimeError("ATOMS must contain either x y z or xs ys zs.")

            ids = np.empty(natoms, dtype=int)
            types = np.empty(natoms, dtype=int)
            coords = np.empty((natoms, 3), dtype=float)

            for i in range(natoms):
                parts = f.readline().split()
                ids[i] = int(parts[col_index["id"]])
                types[i] = int(parts[col_index["type"]])

                if have_cart:
                    coords[i, 0] = float(parts[col_index["x"]])
                    coords[i, 1] = float(parts[col_index["y"]])
                    coords[i, 2] = float(parts[col_index["z"]])
                else:
                    xs = float(parts[col_index["xs"]])
                    ys = float(parts[col_index["ys"]])
                    zs = float(parts[col_index["zs"]])
                    s = np.array([xs, ys, zs], dtype=float)
                    coords[i, :] = s @ cell  # rows are vectors

            order = np.argsort(ids)
            yield Frame(timestep=ts, cell=cell, inv_cell=inv_cell,
                        types=types[order], coords=coords[order])


def select_indices(types: np.ndarray, sel: str) -> np.ndarray:
    if sel.lower() == "all":
        return np.arange(types.size, dtype=int)
    t = int(sel)
    return np.where(types == t)[0]


def mic_displacements(dR: np.ndarray, inv_cell: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Minimum image convention for general (triclinic) cell."""
    ds = dR @ inv_cell.T
    ds -= np.rint(ds)
    return ds @ cell


def compute_rdf(
    dumpfile: str,
    type1: str,
    type2: str,
    nbins: int = 200,
    rmax: Optional[float] = None,
    first: int = 0,
    last: int = -1,
    stride: int = 1,
):
    if nbins < 10:
        raise ValueError("Use nbins >= 50 for decent resolution.")
    if stride < 1:
        raise ValueError("stride must be >= 1")

    counts = np.zeros(nbins, dtype=float)
    nframes = 0
    rho2: Optional[float] = None
    bin_edges: Optional[np.ndarray] = None
    N1_ref: Optional[int] = None

    for iframe, fr in enumerate(parse_dump_frames(dumpfile)):
        if iframe < first:
            continue
        if last >= 0 and iframe > last:
            break
        if (iframe - first) % stride != 0:
            continue

        idx1 = select_indices(fr.types, type1)
        idx2 = select_indices(fr.types, type2)
        if idx1.size == 0 or idx2.size == 0:
            continue

        vol = abs(np.linalg.det(fr.cell))
        if rho2 is None:
            rho2 = idx2.size / vol
        if N1_ref is None:
            N1_ref = int(idx1.size)

        if bin_edges is None:
            if rmax is None:
                lengths = np.linalg.norm(fr.cell, axis=1)  # rows are vectors
                rmax_eff = 0.5 * float(np.min(lengths))
            else:
                rmax_eff = float(rmax)
            rmax_eff = max(rmax_eff, 1e-6)
            bin_edges = np.linspace(0.0, rmax_eff, nbins + 1)

        coords1 = fr.coords[idx1, :]
        coords2 = fr.coords[idx2, :]

        dR = coords2[None, :, :] - coords1[:, None, :]
        dR = mic_displacements(dR, fr.inv_cell, fr.cell)
        dist = np.linalg.norm(dR, axis=2).ravel()

        same_sel = (
            (type1.lower() == "all" and type2.lower() == "all") or
            (type1.lower() != "all" and type2.lower() != "all" and int(type1) == int(type2))
        )
        if same_sel:
            dist = dist[dist > 1e-10]  # remove self distances

        hist, _ = np.histogram(dist, bins=bin_edges)
        counts += hist.astype(float)
        nframes += 1

    if nframes == 0:
        raise RuntimeError("No frames processed. Check --first/--last/--stride and dump format.")
    if rho2 is None or bin_edges is None or N1_ref is None or N1_ref == 0:
        raise RuntimeError("Failed to initialize normalization (empty selections?).")

    r_edges = bin_edges
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    shell_vol = (4.0 / 3.0) * np.pi * (r_edges[1:]**3 - r_edges[:-1]**3)

    norm = (nframes * N1_ref * rho2)
    g = counts / (norm * shell_vol)

    # coordination curve n(r)
    n_of_r = np.cumsum(g * rho2 * shell_vol)

    return r_centers, g, n_of_r, float(rho2), nframes


def main():
    ap = argparse.ArgumentParser(description="Compute RDF g(r) from LAMMPS dump (orthogonal or triclinic).")
    ap.add_argument("dump", help="LAMMPS dump file (lammpstrj).")
    ap.add_argument("--type1", default="all", help="Reference type (int) or 'all'.")
    ap.add_argument("--type2", default="all", help="Neighbor type (int) or 'all'.")
    ap.add_argument("--nbins", type=int, default=200, help="Number of RDF bins.")
    ap.add_argument("--rmax", type=float, default=None, help="Max r (Å). Default: 0.5 * shortest lattice vector.")
    ap.add_argument("--first", type=int, default=0, help="First frame index (0-based).")
    ap.add_argument("--last", type=int, default=-1, help="Last frame index (inclusive). -1 = until end.")
    ap.add_argument("--stride", type=int, default=1, help="Use every stride-th frame.")
    ap.add_argument("--out", default=None, help="Output filename. Default: rdf_TYPE1-TYPE2.dat")
    ap.add_argument("--plot", default=None, help="If set, save a PNG plot filename.")
    args = ap.parse_args()

    r, g, n_of_r, rho2, nframes = compute_rdf(
        dumpfile=args.dump,
        type1=args.type1,
        type2=args.type2,
        nbins=args.nbins,
        rmax=args.rmax,
        first=args.first,
        last=args.last,
        stride=args.stride,
    )

    out = args.out or f"rdf_{args.type1}-{args.type2}.dat"
    header = (
        f"RDF from {args.dump}\n"
        f"type1={args.type1} type2={args.type2} nbins={args.nbins} rmax={args.rmax}\n"
        f"first={args.first} last={args.last} stride={args.stride} frames_used={nframes}\n"
        f"rho2(1/A^3)={rho2:.6e}\n"
        f"columns: r[A] g(r) n(r)\n"
    )
    np.savetxt(out, np.c_[r, g, n_of_r], header=header, fmt="%.6f %.8f %.8f")
    print(f"Wrote: {out}  (frames used: {nframes})")

    if args.plot:
        import matplotlib.pyplot as plt
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot(r, g, "-", linewidth=2.0)
        ax.set_xlabel("r (Å)")
        ax.set_ylabel("g(r)")
        ax.set_title(f"RDF: type {args.type1} - type {args.type2} (frames={nframes})")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=200)
        plt.close(fig)
        print(f"Saved plot: {args.plot}")


if __name__ == "__main__":
    main()