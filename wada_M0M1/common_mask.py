#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
common_mask.py -- hole-size comparison on a common analysis region, from existing runs (no new simulations).

Problem it addresses (runs_v2, v2_holes): the excluded "start inside a hole" region grows from 3 % (hole_frac 0.1)
to 52 % (hole_frac 0.45), and the qplane window L also changes with hole_frac.  So W, merging and S_b of the
different hole sizes were measured on different parts of phase space.

Here every run is restricted to the same set of initial conditions:
  * initial positions inside disks of radius  mask_frac x d_k  around every minimum k are excluded
    (d_k = distance from minimum k to the nearest non-minimum critical point, the same d used for the holes);
  * initial positions with |x| > window or |y| > window are excluded (default window = smallest half-width
    among the runs, so every run covers it).
Excluded pixels get label -4 and are skipped by every statistic, as in wada_sb.py.

Reported per run: counted pixels, channel fractions, grid-level Wada fraction (boundary 3x3 boxes that already
show every colour on the grid, no refinement), merging worst p99 in pixels and in physical units, worst fraction
> 10 px, S_b / S_bb / boundary-box fraction at the smallest box, alpha from boundary-box scaling.
The refined W (needs new trajectories) comes from the v3_holes preset of run_batch.py (--analysis-hole-frac).

Usage (in the folder that holds wada_sb.py):
    python common_mask.py runs_v2 --pattern "v2_m1_dE0.3_hf*_metrics.json" --mask-frac 0.45
Writes <out-prefix>.csv and <out-prefix>.png (default prefix: <dir>/common_mask_hf0.45).
"""
import argparse
import csv
import glob
import json
import math
import os

import numpy as np

import wada_sb as W


def min_to_critical_distances(land):
    mins = land["minima"]
    others = [c for c in land["critical_points"] if c["kind"] != "min"]
    d = []
    for c in mins:
        if others:
            d.append(min(math.hypot(c["x"] - o["x"], c["y"] - o["y"]) for o in others))
        else:
            d.append(min([math.hypot(c["x"] - o["x"], c["y"] - o["y"]) for o in mins if o is not c] + [1.0]) / 2.0)
    return d


def grid_level_wada(lab, present):
    """Fraction of boundary 3x3 boxes (no negative label inside) that show every present colour on the grid."""
    H, Wd = lab.shape
    offs = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)]
    stack = np.stack([lab[1 + di:H - 1 + di, 1 + dj:Wd - 1 + dj] for di, dj in offs])
    badbox = (stack < 0).any(0)
    pres = np.stack([(stack == c).any(0) for c in present])
    cnt = pres.sum(0)
    bnd = (cnt >= 2) & ~badbox
    nb = int(bnd.sum())
    if nb == 0:
        return None, 0
    return float((cnt[bnd] == len(present)).mean()), nb


def load_run(path):
    with open(path, encoding="utf-8") as fh:
        m = json.load(fh)
    pref = path[: -len("_metrics.json")]
    g = np.load(pref + "_grid.npz", allow_pickle=False)
    return m, pref, g["labels"].astype(np.int64), g["u"], g["v"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="run directory")
    ap.add_argument("--pattern", default="v2_m1_dE0.3_hf*_metrics.json")
    ap.add_argument("--mask-frac", type=float, default=0.45, help="radius of the common excluded disks / d_k")
    ap.add_argument("--window", type=float, default=None,
                    help="common half-width |x|,|y| <= window (default: smallest among the runs)")
    ap.add_argument("--box-sizes", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25])
    ap.add_argument("--out-prefix", default=None)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.path, a.pattern)))
    runs = []
    for f in files:
        m, pref, lab, u, v = load_run(f)
        kind = m["family"]["kind"]
        if lab.ndim != 2 or kind not in ("qplane", "qplane_p0") or m.get("landscape") is None:
            print("skip (needs a 2D qplane/qplane_p0 run with holes):", f)
            continue
        runs.append((f, m, pref, lab, u, v))
    if not runs:
        raise SystemExit("no suitable runs found")

    half = [min(abs(r[4][0]), abs(r[4][-1]), abs(r[5][0]), abs(r[5][-1])) for r in runs]
    window = a.window if a.window is not None else float(min(half))
    print(f"{len(runs)} runs; common window |x|,|y| <= {window:.4g}; mask radius = {a.mask_frac:g} x d_k")

    rows = []
    panels = []
    for (f, m, pref, lab0, u, v) in runs:
        land = m["landscape"]
        d = min_to_critical_distances(land)
        radii = [a.mask_frac * dk for dk in d]
        hole_r = (m.get("exit") or {}).get("radii") or land["hole_radii"]
        hf_run = float(np.median([hr / dk for hr, dk in zip(hole_r, d)]))
        if a.mask_frac < hf_run - 1e-9:
            print(f"  NOTE {os.path.basename(pref)}: mask_frac {a.mask_frac:g} < this run's hole_frac {hf_run:.3g}")
        UU, VV = np.meshgrid(u, v)
        lab = lab0.copy()
        fn = W.make_position_mask([(c["x"], c["y"]) for c in land["minima"]], radii)
        outside = (np.abs(UU) > window) | (np.abs(VV) > window)
        sel = (fn(UU, VV) | outside) & (lab != W.LAB_INVALID)
        lab[sel] = W.LAB_START
        pix = float(u[1] - u[0])
        fr = W.channel_fractions(lab, len(land["minima"]))
        present = fr["present_channels"]
        Wg, nb = grid_level_wada(lab, present) if len(present) >= 3 else (None, 0)
        mg = W.merging_test(lab, present) if len(present) >= 2 else {}
        be = W.basin_entropy(lab, pix, a.box_sizes, 2)
        r0 = be["rows"][0] if be["rows"] else {}
        p99 = mg.get("worst_p99_px")
        row = dict(tag=os.path.basename(pref), hole_frac=hf_run, pixel=pix,
                   n_counted=int(W.is_counted(lab).sum()),
                   unresolved=fr["unresolved"],
                   W_grid_level=Wg, n_boundary_boxes=nb,
                   merging_worst_p99_px=p99,
                   merging_worst_p99_phys=None if p99 is None else p99 * pix,
                   merging_worst_frac_gt10px=mg.get("worst_frac_gt_10px"),
                   S_b_smallest=r0.get("S_b"), S_bb_smallest=r0.get("S_bb"),
                   boundary_box_frac_smallest=r0.get("frac_boundary"),
                   alpha_boxes=be.get("alpha_from_boundary_fraction"),
                   W_refined_v2_full_region=(m.get("wada_grid") or {}).get("W"))
        for c in range(len(land["minima"])):
            row[f"ch{c}"] = fr.get(f"ch{c}")
        rows.append(row)
        panels.append((row["tag"], lab, [u[0] - pix / 2, u[-1] + pix / 2, v[0] - pix / 2, v[-1] + pix / 2],
                       len(land["minima"])))
        print(f"  {row['tag']}: hf={hf_run:.3g} counted={row['n_counted']} W_grid={Wg} "
              f"p99={p99} px ({row['merging_worst_p99_phys']}) frac>10px={row['merging_worst_frac_gt10px']}")

    prefix = a.out_prefix or os.path.join(a.path, f"common_mask_hf{a.mask_frac:g}")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(prefix + ".csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", prefix + ".csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(panels)
    fig, axs = plt.subplots(1, n, figsize=(3.2 * n, 3.4), dpi=150, squeeze=False)
    for ax, (tag, lab, ext, K) in zip(axs[0], panels):
        cmap, norm = W._cmap(K)
        ax.imshow(lab, origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_xlim(-window, window)
        ax.set_ylim(-window, window)
        ax.set_title(tag, fontsize=6)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(prefix + ".png")
    plt.close(fig)
    print("wrote", prefix + ".png")


if __name__ == "__main__":
    main()
