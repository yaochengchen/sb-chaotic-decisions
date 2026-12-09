#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_rings.py -- radius- / energy-resolved basin statistics from existing runs (no new simulations).

Each 2D run (<tag>_grid.npz + <tag>_metrics.json) is cut into rings of the slice radius
    rho = sqrt(u^2 + v^2)      (origin_p, pplane: |p| ;  qplane, qplane_p0: |z|).
For origin_p runs of M1 every ring is also labelled by its relative energy
    dE = (rho^2/2 + U(z0) - U_saddle) / (U_saddle - U_min).
Per ring: number of counted pixels, fraction of boundary boxes, S_b and S_bb (box size --box),
merging distances between channel boundaries (worst p99 in pixels, worst fraction > 10 px).

Usage:
    python analyze_rings.py runs_wada/m1e_K3_k1_mu0.5_origin_p_metrics.json
    python analyze_rings.py runs_wada --pattern "*origin_p*_metrics.json" --nrings 15 --box 4
Writes <tag>_rings.csv and <tag>_rings.png next to the run.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

import wada_sb as W


def analyze(metrics_path, nrings, box, rmax=None):
    with open(metrics_path, encoding="utf-8") as fh:
        m = json.load(fh)
    pref = metrics_path[: -len("_metrics.json")]
    g = np.load(pref + "_grid.npz", allow_pickle=False)
    lab = g["labels"].astype(np.int64)
    if lab.ndim != 2:
        print("skip (not 2D):", metrics_path)
        return None
    u, v = g["u"], g["v"]
    UU, VV = np.meshgrid(u, v)
    rho = np.hypot(UU, VV)
    pix = float(u[1] - u[0])
    kind = m["family"]["kind"]
    present = m["fractions"]["present_channels"]
    if rmax is None:
        rmax = float(min(abs(u[0]), abs(u[-1]), abs(v[0]), abs(v[-1])))
    edges = np.linspace(0.0, rmax, nrings + 1)

    dE_of = None
    md = m["model"]
    land = m.get("landscape")
    if kind == "origin_p" and land is not None and "schedule" not in md:
        model = W.Model(md["K"], md["gamma"], md["kappa"], md["P"], md["mu"], md["hx"], md["hy"])
        z0 = m["family"].get("z0", [0.0, 0.0])
        U0 = float(model.U(z0[0], z0[1]))
        Us, bar = land["U_saddle"], land["barrier"]

        def _dE(r, U0=U0, Us=Us, bar=bar):
            return (0.5 * r * r + U0 - Us) / bar

        dE_of = _dE

    bnd, dist = W.boundary_maps(lab, present)
    rows = []
    for k in range(nrings):
        r0, r1 = float(edges[k]), float(edges[k + 1])
        region = (rho >= r0) & (rho < r1)

        def box_mask(b, shape, r0=r0, r1=r1):
            rc = rho[: shape[0] * b, : shape[1] * b].reshape(shape[0], b, shape[1], b).mean(axis=(1, 3))
            return (rc >= r0) & (rc < r1)

        be = W.basin_entropy(lab, pix, [box], 2, box_mask=box_mask)
        br = be["rows"][0] if be["rows"] else {}
        ms = W.merging_stats(bnd, dist, present, region)
        counted = region & W.is_counted(lab)
        row = dict(ring=k, rho_lo=r0, rho_hi=r1, rho_mid=0.5 * (r0 + r1),
                   dE_mid=None if dE_of is None else dE_of(0.5 * (r0 + r1)),
                   n_counted=int(counted.sum()),
                   frac_start_in_hole=float((region & (lab == W.LAB_START)).sum() / max(int(region.sum()), 1)),
                   unresolved=float((region & (lab == W.LAB_UNRESOLVED)).sum() / max(int(counted.sum()), 1)),
                   frac_boundary_boxes=br.get("frac_boundary"), S_b=br.get("S_b"), S_bb=br.get("S_bb"),
                   n_boxes=br.get("n_boxes"),
                   merging_worst_p99_px=ms["worst_p99_px"], merging_worst_frac_gt10px=ms["worst_frac_gt_10px"],
                   n_boundary_px=int(sum(int((bnd[c] & region).sum()) for c in present)))
        for c in present:
            row[f"ch{c}"] = float((region & (lab == c)).sum() / max(int(counted.sum()), 1))
        rows.append(row)

    out_csv = pref + "_rings.csv"
    keys = list(rows[0].keys())
    for r in rows:
        for kk in r:
            if kk not in keys:
                keys.append(kk)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [r["dE_mid"] if dE_of is not None else r["rho_mid"] for r in rows]
    xl = "dE (relative to saddle, units of barrier)" if dE_of is not None else "slice radius rho"
    fig, axs = plt.subplots(3, 1, figsize=(6, 7), dpi=150, sharex=True)
    axs[0].plot(xs, [r["merging_worst_p99_px"] if r["merging_worst_p99_px"] is not None else np.nan for r in rows], "o-")
    axs[0].set_ylabel("worst p99 boundary\ndistance (px)")
    axs[0].set_yscale("log")
    axs[1].plot(xs, [r["merging_worst_frac_gt10px"] if r["merging_worst_frac_gt10px"] is not None else np.nan
                     for r in rows], "o-")
    axs[1].set_ylabel("worst fraction\n> 10 px")
    axs[2].plot(xs, [r["S_b"] if r["S_b"] is not None else np.nan for r in rows], "o-", label="S_b")
    axs[2].plot(xs, [r["frac_boundary_boxes"] if r["frac_boundary_boxes"] is not None else np.nan for r in rows],
                "s-", label="boundary-box fraction")
    axs[2].set_yscale("log")
    axs[2].legend(fontsize=7)
    axs[2].set_xlabel(xl)
    axs[0].set_title(os.path.basename(pref) + f"  (box={box})", fontsize=7)
    fig.tight_layout()
    fig.savefig(pref + "_rings.png")
    plt.close(fig)
    print("wrote", out_csv)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="a *_metrics.json file or a run directory")
    ap.add_argument("--pattern", default="*_metrics.json")
    ap.add_argument("--nrings", type=int, default=15)
    ap.add_argument("--box", type=int, default=4)
    ap.add_argument("--rmax", type=float, default=None)
    a = ap.parse_args()
    if os.path.isdir(a.path):
        files = sorted(glob.glob(os.path.join(a.path, a.pattern)))
    else:
        files = [a.path]
    for f in files:
        if not os.path.exists(f[: -len("_metrics.json")] + "_grid.npz"):
            print("skip (no grid npz):", f)
            continue
        analyze(f, a.nrings, a.box, a.rmax)


if __name__ == "__main__":
    main()
