#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
m3_quick.py -- quick M3 test (minutes on many cores): with a bias field that makes one well the deepest,
does a slower pump raise the probability p_lowest of ending in that well, and what sets it?

Model: M2 of wada_sb.py (K = 3, kappa = 1, gamma = 0.5, mu: -1 -> 0.5 linear ramp, then held) plus a field
hx < 0, which makes the well at theta = pi the unique deepest one.  Initial conditions: z = 0, momenta uniform
in a DISK |p| < L (C3-symmetric, so without a field every channel has probability 1/3 exactly; the square
window used before was not symmetric).

Three competing expectations
  (1) "adiabatic":      slower pump -> follows the lowest state -> p_lowest -> 1
  (2) "chaos washes out": slower pump -> exponentially sensitive outcome -> p_lowest -> about 1/3
  (3) "transition state" (statistical, geometric): the decision is the first crossing of one of the saddles
      between the central well and the outer wells.  For a chaotic trajectory with energy E at that moment the
      branching follows the flux through each saddle,  w_k = max(0, E - U_s,k) / nu_k   (2 degrees of freedom,
      harmonic transverse frequency nu_k at saddle k),  p_k = w_k / sum w.
      Then p_lowest depends on the saddle splitting relative to the energy excess at escape, not on well depth.
The script measures p_lowest and the transition-state prediction per trajectory (using the landscape at the
pump value of the crossing), plus the Jacobi amplification Lambda of each trajectory (as in jacobi_quick.py).

Procedure
  phase 1: table of the critical points vs mu (central minimum, the saddles around it, their energies and
           transverse frequencies), on --mu-grid points, split over workers;
  phase 2: trajectories for every (hx, T_ramp, dt), split into --split chunks; first crossing of the dividing
           line through each saddle (perpendicular to centre -> saddle) is recorded with t, k, E, mu.
  The decision is classified per trajectory as 'crossed' (saddle crossing while the central well exists) or
  'drained' (still in the central well when it ceases to exist: the pitchfork near mu = 0 without field; with
  a field the central well merges earlier with one outer well, because the tilt h * r_s soon exceeds the tiny
  barriers ~ 0.01 of the decision window -- this is the adiabatic-like channel towards one well).
Defaults: hx = 0, -0.002, -0.005, -0.01, -0.02, -0.05 (the barriers in the decision window are ~ 0.001-0.01, so
small fields already matter);  T_ramp = 10, 30, 100, 300, 1000;  n = 4000 per point;  dt = 4e-3, and dt/2 repeats
for the two slowest ramps (--no-dt-check to skip).  6 x 7 x 4 = 168 trajectory tasks + table tasks.

Usage (folder that holds wada_sb.py and jacobi_quick.py):
    python m3_quick.py --hx 0 -0.05 --T-ramps 30 100 --n 1000 --no-dt-check --out m3_smoke    # < 1-2 min
    python m3_quick.py --out m3_quick
Outputs: <out>/m3_summary.csv, <out>/m3_saddle_table.json, <out>/m3_report.txt, <out>/m3_quick.png
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402

import wada_sb as W  # noqa: E402
from jacobi_quick import hess_U  # noqa: E402


# ----------------------------------------------------------------------------- models
def make_model(hx, T_ramp, args):
    ramp = W.PumpRamp(args.mu0, args.mu1, T_ramp, "linear")
    return W.Model(args.K, args.gamma, args.kappa, args.P, args.mu0, hx, 0.0, schedule=ramp)


def final_landscape(hx, args):
    m = W.Model(args.K, args.gamma, args.kappa, args.P, args.mu1, hx, 0.0)
    land = W.analyze_landscape(m, args.hole_frac)
    if len(land["minima"]) != args.K:
        raise SystemExit(f"hx={hx}: final landscape has {len(land['minima'])} minima, expected {args.K}")
    return land


def channel_of_angle(theta, thetas):
    d = [abs((theta - t + math.pi) % W.TWO_PI - math.pi) for t in thetas]
    return int(np.argmin(d))


# ----------------------------------------------------------------------------- phase 1: saddle table
def table_task(hx, mus, args):
    landF = final_landscape(hx, args)
    thF = [c["theta"] for c in landF["minima"]]
    base = W.Model(args.K, args.gamma, args.kappa, args.P, 0.0, hx, 0.0)
    K = args.K
    rows = []
    for mu in mus:
        L = W.analyze_landscape(base.frozen_copy(float(mu)), args.hole_frac)
        crit = L["critical_points"]
        mins = [c for c in crit if c["kind"] == "min"]
        row = dict(mu=float(mu), ok=False, cx=None, cy=None, n_min=len(mins),
                   sx=[None] * K, sy=[None] * K, sU=[None] * K, snu=[None] * K, U_center=None)
        if len(mins) >= 2:
            cen = min(mins, key=lambda c: c["r"])
            others = [c for c in mins if c is not cen]
            if cen["r"] < 0.5 * min(c["r"] for c in others):
                sad = [c for c in crit if c["kind"] == "saddle"]
                sad.sort(key=lambda c: math.hypot(c["x"] - cen["x"], c["y"] - cen["y"]))
                for s in sad[:len(others)]:
                    k = channel_of_angle(math.atan2(s["y"] - cen["y"], s["x"] - cen["x"]), thF)
                    if row["sx"][k] is None and s["eig"][1] > 0:
                        row["sx"][k] = s["x"]
                        row["sy"][k] = s["y"]
                        row["sU"][k] = s["U"]
                        row["snu"][k] = math.sqrt(s["eig"][1])
                row.update(ok=any(v is not None for v in row["sx"]), cx=cen["x"], cy=cen["y"], U_center=cen["U"])
        rows.append(row)
    return hx, rows


class SaddleTable:
    """Linear interpolation of the saddle table in mu (only between rows that both exist)."""

    def __init__(self, rows, K):
        rows = sorted(rows, key=lambda r: r["mu"])
        self.mu = np.array([r["mu"] for r in rows])
        self.ok = np.array([r["ok"] for r in rows])
        okm = self.mu[self.ok]
        # pump range in which the central well (and at least one saddle around it) exists
        self.mu_start = float(okm.min()) if okm.size else np.inf
        self.mu_end = float(okm.max()) if okm.size else -np.inf
        f = lambda v: np.nan if v is None else float(v)  # noqa: E731
        self.c = np.array([[f(r["cx"]), f(r["cy"])] for r in rows])
        self.s = np.array([[[f(r["sx"][k]), f(r["sy"][k]), f(r["sU"][k]), f(r["snu"][k])] for k in range(K)]
                           for r in rows])                                        # (G, K, 4)

    def at(self, mu):
        """Return (center (2,), saddles (K, 4)) or None."""
        G = self.mu.size
        i = int(np.searchsorted(self.mu, mu, side="right")) - 1
        if i < 0 or i >= G:
            return None
        if i == G - 1 or not self.ok[i + 1]:
            if not self.ok[i] or abs(mu - self.mu[i]) > 1e-12:
                return None
            return self.c[i], self.s[i]
        if not self.ok[i]:
            return None
        w = (mu - self.mu[i]) / (self.mu[i + 1] - self.mu[i])
        return (1 - w) * self.c[i] + w * self.c[i + 1], (1 - w) * self.s[i] + w * self.s[i + 1]


# ----------------------------------------------------------------------------- phase 2: trajectories
def traj_task(hx, T_ramp, dt, part, seed, rows, args):
    t0 = time.time()
    K = args.K
    model = make_model(hx, T_ramp, args)
    landF = final_landscape(hx, args)
    rmax = max(c["r"] for c in landF["minima"])
    exitf = W.HoleExit([(c["x"], c["y"]) for c in landF["minima"]], landF["hole_radii"], 20.0 * max(1.0, rmax))
    tab = SaddleTable(rows, K)
    be = W.Backend("numpy")
    n = args.n // args.split
    rng = np.random.default_rng(seed)
    rad = args.L * np.sqrt(rng.uniform(0.0, 1.0, n))
    ang = rng.uniform(0.0, W.TWO_PI, n)
    th = rng.uniform(0.0, W.TWO_PI, n)
    x = np.zeros(n)
    y = np.zeros(n)
    px = rad * np.cos(ang)
    py = rad * np.sin(ang)
    dx, dy, dpx, dpy = np.zeros(n), np.zeros(n), np.cos(th), np.sin(th)
    T = T_ramp + args.T_hold

    labels = np.full(n, W.LAB_UNRESOLVED, dtype=np.int64)
    tesc = np.full(n, np.inf)
    lam = np.full(n, np.nan)
    c_t = np.full(n, np.nan)
    c_k = np.full(n, -1, dtype=np.int64)
    c_E = np.full(n, np.nan)
    c_mu = np.full(n, np.nan)
    c_dU = np.full(n, np.nan)          # E - lowest open saddle energy at crossing
    c_split = np.full(n, np.nan)       # U_s(lowest-well saddle) - min_k U_s,k  (<= 0 if that saddle is lowest)
    p_tst = np.full((n, K), np.nan)
    idx = np.arange(n)
    crossed = np.zeros(n, dtype=bool)
    drained = np.zeros(n, dtype=bool)      # still in the central well when it ceased to exist
    d_mu = np.full(n, np.nan)
    drain_done = False

    def finish(hit, lab, t):
        g = idx[hit]
        labels[g] = lab[hit]
        tesc[g] = t
        lam[g] = np.log(np.sqrt(dx[hit] ** 2 + dy[hit] ** 2 + dpx[hit] ** 2 + dpy[hit] ** 2))

    low = int(np.argmin([c["U"] for c in landF["minima"]]))
    mu = model.mu_at(0.0)
    fx, fy = model.force(x, y, 0.0)
    hxx, hxy, hyy = hess_U(model, x, y, mu)
    h = 0.5 * dt
    nsteps = int(math.ceil(T / dt - 1e-9))
    for s_ in range(1, nsteps + 1):
        if idx.size == 0:
            break
        t_new = s_ * dt
        px = px + h * fx
        py = py + h * fy
        dpx = dpx - h * (hxx * dx + hxy * dy)
        dpy = dpy - h * (hxy * dx + hyy * dy)
        x = x + dt * px
        y = y + dt * py
        dx = dx + dt * dpx
        dy = dy + dt * dpy
        mu = model.mu_at(t_new)
        fx, fy = model.force(x, y, t_new)
        hxx, hxy, hyy = hess_U(model, x, y, mu)
        px = px + h * fx
        py = py + h * fy
        dpx = dpx - h * (hxx * dx + hxy * dy)
        dpy = dpy - h * (hxy * dx + hyy * dy)
        # ---- first crossing of a saddle dividing line
        g_idx = idx
        todo = ~crossed[g_idx]
        if todo.any():
            tb = tab.at(mu)
            if tb is not None:
                cen, sd = tb
                okk = np.isfinite(sd[:, 0])
                if okk.any():
                    vx = sd[:, 0] - cen[0]
                    vy = sd[:, 1] - cen[1]
                    rs = np.hypot(vx, vy)
                    ux = np.where(okk, vx / np.where(rs > 0, rs, 1.0), 0.0)
                    uy = np.where(okk, vy / np.where(rs > 0, rs, 1.0), 0.0)
                    j = np.nonzero(todo)[0]
                    qx = x[j] - cen[0]
                    qy = y[j] - cen[1]
                    proj = qx[:, None] * ux[None, :] + qy[:, None] * uy[None, :]       # (m, K)
                    proj = np.where(okk[None, :], proj, -np.inf)
                    kk = np.argmax(proj / np.where(okk, rs, 1.0)[None, :], axis=1)
                    hitc = proj[np.arange(j.size), kk] > rs[kk]
                    if hitc.any():
                        jj = j[hitc]
                        gg = g_idx[jj]
                        crossed[gg] = True
                        c_t[gg] = t_new
                        c_k[gg] = kk[hitc]
                        c_mu[gg] = mu
                        E = model.energy(x[jj], y[jj], px[jj], py[jj], t_new)
                        c_E[gg] = E
                        sU = np.where(okk, sd[:, 2], np.inf)
                        w = np.maximum(0.0, E[:, None] - sU[None, :]) / np.where(okk, sd[:, 3], 1.0)[None, :]
                        ws = w.sum(1)
                        good = ws > 0
                        pp = np.full((jj.size, K), np.nan)
                        pp[good] = w[good] / ws[good, None]
                        p_tst[gg] = pp
                        c_dU[gg] = E - np.min(sU)
                        if okk[low]:
                            c_split[gg] = sd[low, 2] - np.min(sU)
            if not drain_done and np.isfinite(tab.mu_end) and mu > tab.mu_end:
                # the central well has disappeared (pitchfork at mu ~ 0 without field; with a field it merges
                # with one outer well earlier): trajectories that never crossed a saddle are decided here
                gg = g_idx[~crossed[g_idx]]
                drained[gg] = True
                d_mu[gg] = mu
                drain_done = True
        lab = exitf(be, x, y, t_new)
        hit = lab != W.LAB_UNRESOLVED
        if hit.any():
            finish(hit, lab, t_new)
            keep = ~hit
            x, y, px, py, dx, dy, dpx, dpy, idx, fx, fy, hxx, hxy, hyy = (
                a[keep] for a in (x, y, px, py, dx, dy, dpx, dpy, idx, fx, fy, hxx, hxy, hyy))
    if idx.size:
        lam[idx] = np.log(np.sqrt(dx ** 2 + dy ** 2 + dpx ** 2 + dpy ** 2))
    return dict(hx=hx, T_ramp=T_ramp, dt=dt, part=part, labels=labels, tesc=tesc, lam=lam, c_t=c_t, c_k=c_k,
                c_E=c_E, c_mu=c_mu, c_dU=c_dU, c_split=c_split, p_tst=p_tst, low=low,
                drained=drained, d_mu=d_mu, mu_start=tab.mu_start, mu_end=tab.mu_end,
                U_minima=[c["U"] for c in landF["minima"]], seconds=time.time() - t0)


# ----------------------------------------------------------------------------- summary
def summarize(parts, K):
    cat = lambda k: np.concatenate([p[k] for p in parts])  # noqa: E731
    lab, lam, ck = cat("labels"), cat("lam"), cat("c_k")
    ptst = np.concatenate([p["p_tst"] for p in parts], axis=0)
    cmu, cdU, csp = cat("c_mu"), cat("c_dU"), cat("c_split")
    low = parts[0]["low"]
    Um = parts[0]["U_minima"]
    gap = sorted(Um)[1] - sorted(Um)[0]
    done = lab >= 0
    n = int(done.sum())
    out = dict(hx=parts[0]["hx"], T_ramp=parts[0]["T_ramp"], dt=parts[0]["dt"], n=n,
               unresolved=float((lab == W.LAB_UNRESOLVED).mean()), lowest_channel=low, U_gap_final=gap,
               cpu_seconds=float(sum(p["seconds"] for p in parts)))
    for k in range(K):
        out[f"p_ch{k}"] = float((lab[done] == k).mean()) if n else None
    pl = out[f"p_ch{low}"]
    out["p_lowest"] = pl
    out["p_lowest_se"] = math.sqrt(pl * (1 - pl) / n) if n else None
    cr = done & (ck >= 0)
    out["frac_crossed"] = float(cr.sum() / max(n, 1))
    out["cross_agrees_final"] = float((ck[cr] == lab[cr]).mean()) if cr.any() else None
    tst_ok = cr & np.isfinite(ptst[:, low])
    out["p_lowest_tst"] = float(np.mean(ptst[tst_ok, low])) if tst_ok.any() else None
    out["p_lowest_among_crossed"] = float((lab[tst_ok] == low).mean()) if tst_ok.any() else None
    out["p_lowest_not_crossed"] = float((lab[done & ~cr] == low).mean()) if (done & ~cr).any() else None
    dr = done & cat("drained")
    out["frac_drained"] = float(dr.sum() / max(n, 1))
    out["p_lowest_drained"] = float((lab[dr] == low).mean()) if dr.any() else None
    out["mu_central_well_start"] = parts[0]["mu_start"]
    out["mu_central_well_end"] = parts[0]["mu_end"]
    out["median_mu_cross"] = float(np.nanmedian(cmu[cr])) if cr.any() else None
    out["median_E_excess"] = float(np.nanmedian(cdU[cr])) if cr.any() else None
    out["median_saddle_split"] = float(np.nanmedian(csp[cr])) if cr.any() and np.isfinite(csp[cr]).any() else None
    out["lam_p50"] = float(np.nanpercentile(lam[done], 50)) if n else None
    out["lam_p90"] = float(np.nanpercentile(lam[done], 90)) if n else None
    if n:
        med = np.nanmedian(lam[done])
        lo_m = done & (lam <= med)
        hi_m = done & (lam > med)
        out["p_lowest_lowLambda"] = float((lab[lo_m] == low).mean()) if lo_m.any() else None
        out["p_lowest_highLambda"] = float((lab[hi_m] == low).mean()) if hi_m.any() else None
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="M3 quick test: bias field, pump rate and the lowest well")
    ap.add_argument("--hx", type=float, nargs="+", default=[0.0, -0.002, -0.005, -0.01, -0.02, -0.05])
    ap.add_argument("--T-ramps", type=float, nargs="+", default=[10, 30, 100, 300, 1000])
    ap.add_argument("--n", type=int, default=4000, help="trajectories per (hx, T_ramp, dt)")
    ap.add_argument("--split", type=int, default=4, help="chunks per (hx, T_ramp, dt) for parallelism")
    ap.add_argument("--L", type=float, default=0.3, help="radius of the initial-momentum disk")
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--P", type=float, default=4.0)
    ap.add_argument("--mu0", type=float, default=-1.0)
    ap.add_argument("--mu1", type=float, default=0.5)
    ap.add_argument("--T-hold", type=float, default=200.0)
    ap.add_argument("--dt", type=float, default=4e-3)
    ap.add_argument("--no-dt-check", action="store_true", help="skip the dt/2 repeats of the two slowest ramps")
    ap.add_argument("--hole-frac", type=float, default=0.3)
    ap.add_argument("--mu-grid", type=int, default=301, help="pump values in the saddle table")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="m3_quick")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.n % a.split:
        raise SystemExit("--n must be a multiple of --split")
    nw = a.workers or (os.cpu_count() or 1)
    t_wall = time.time()

    # ---- phase 1: saddle tables
    mus = np.linspace(a.mu0, a.mu1, a.mu_grid)
    chunks = [c for c in np.array_split(mus, max(1, min(16, a.mu_grid // 10))) if c.size]
    tjobs = [(hx, c) for hx in a.hx for c in chunks]
    W.log(f"phase 1: saddle tables, {len(tjobs)} tasks")
    tables = {hx: [] for hx in a.hx}
    with ProcessPoolExecutor(max_workers=max(1, min(nw, len(tjobs)))) as ex:
        futs = [ex.submit(table_task, hx, c, a) for hx, c in tjobs]
        for fu in as_completed(futs):
            hx, rows = fu.result()
            tables[hx].extend(rows)
    for hx in a.hx:
        tables[hx].sort(key=lambda r: r["mu"])
        okm = [r["mu"] for r in tables[hx] if r["ok"]]
        W.log(f"  hx={hx:g}: saddles around the central well for mu in "
              f"[{min(okm) if okm else float('nan'):.3f}, {max(okm) if okm else float('nan'):.3f}]")
    with open(os.path.join(a.out, "m3_saddle_table.json"), "w", encoding="utf-8") as fh:
        json.dump(W._jsonable({str(k): v for k, v in tables.items()}), fh, indent=1)

    # ---- phase 2: trajectories
    combos = [(hx, tr, a.dt) for hx in a.hx for tr in a.T_ramps]
    if not a.no_dt_check:
        for tr in sorted(a.T_ramps)[-2:]:
            combos += [(hx, tr, 0.5 * a.dt) for hx in a.hx]
    jobs = []
    for hx, tr, dt in combos:
        for part in range(a.split):
            # the seed depends on (part) only: every (hx, T_ramp, dt) point uses the same initial conditions,
            # so differences between points are not sampling noise, and the dt/2 repeat is a clean check
            jobs.append((hx, tr, dt, part, a.seed + part))
    jobs.sort(key=lambda j: -(j[1] + a.T_hold) / j[2])
    W.log(f"phase 2: {len(combos)} (hx, T_ramp, dt) points, {len(jobs)} tasks, n = {a.n} each")
    res = {}
    with ProcessPoolExecutor(max_workers=max(1, min(nw, len(jobs)))) as ex:
        futs = [ex.submit(traj_task, hx, tr, dt, part, sd, tables[hx], a) for hx, tr, dt, part, sd in jobs]
        done = 0
        for fu in as_completed(futs):
            r = fu.result()
            res.setdefault((r["hx"], r["T_ramp"], r["dt"]), []).append(r)
            done += 1
            if done % 10 == 0 or done == len(jobs):
                W.log(f"  {done}/{len(jobs)} tasks ({time.time() - t_wall:.0f}s)")
    summ = [summarize(res[k], a.K) for k in sorted(res.keys(), key=lambda k: (k[0], k[2], k[1]))]

    keys = []
    for o in summ:
        for k in o:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(a.out, "m3_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(summ)

    # ---- report
    fmt = lambda v, f="{:.3f}": "  -  " if v is None else f.format(v)  # noqa: E731
    L = ["m3_quick: p_lowest = share of the deepest well (field hx < 0 makes theta = pi the deepest)",
         "hx     T_ramp dt     | p_lowest +- se | crossed: share agree p_low p_TST | drained: share p_low | "
         "mu_cross E_excess split | Lam50 | p_low(lowLam) p_low(highLam)"]
    for o in summ:
        L.append(f"{o['hx']:+.3f} {o['T_ramp']:6g} {o['dt']:.0e} | {fmt(o['p_lowest'])} +- {fmt(o['p_lowest_se'])} | "
                 f"{fmt(o['frac_crossed'], '{:.2f}')} {fmt(o['cross_agrees_final'], '{:.2f}')} "
                 f"{fmt(o['p_lowest_among_crossed'])} {fmt(o['p_lowest_tst'])} | "
                 f"{fmt(o['frac_drained'], '{:.2f}')} {fmt(o['p_lowest_drained'])} | "
                 f"{fmt(o['median_mu_cross'], '{:+.3f}')} {fmt(o['median_E_excess'], '{:.4f}')} "
                 f"{fmt(o['median_saddle_split'], '{:+.4f}')} | {fmt(o['lam_p50'], '{:.2f}')} | "
                 f"{fmt(o.get('p_lowest_lowLambda'))} {fmt(o.get('p_lowest_highLambda'))}")
    L.append("")
    L.append("How to read: hx = 0 rows must give p_ch ~ 1/3 (symmetry check).  Compare p_lowest with 1 (adiabatic), "
             "1/3 (washed out) and p_TST (transition-state flux at the crossing).")
    L.append("'crossed' = share of trajectories whose decision is a saddle crossing while the central well exists; "
             "'agree' = that saddle leads to the final well (no recrossing); p_TST is compared with p_low of the "
             "crossed group.")
    L.append("'drained' = still in the central well when it ceased to exist (h = 0: pitchfork near mu = 0; h != 0: the "
             "central well merges with one outer well earlier, a tilt-driven, adiabatic-like channel).")
    for hx in a.hx:
        o = next((o for o in summ if o["hx"] == hx), None)
        if o is not None:
            L.append(f"hx={hx:+g}: central well with saddles exists for mu in "
                     f"[{o['mu_central_well_start']:.3f}, {o['mu_central_well_end']:.3f}]")
    rep = "\n".join(L)
    print(rep)
    with open(os.path.join(a.out, "m3_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(rep + "\n")

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(10, 8), dpi=140)
    for hx in a.hx:
        sel = sorted([o for o in summ if o["hx"] == hx and o["dt"] == a.dt], key=lambda o: o["T_ramp"])
        if not sel:
            continue
        T = [o["T_ramp"] for o in sel]
        l0, = axs[0, 0].plot(T, [o["p_lowest"] for o in sel], "o-", label=f"hx={hx:g} measured")
        axs[0, 0].plot(T, [np.nan if o["p_lowest_tst"] is None else o["p_lowest_tst"] for o in sel], "s--",
                       color=l0.get_color(), label=f"hx={hx:g} transition state")
        selh = sorted([o for o in summ if o["hx"] == hx and o["dt"] != a.dt], key=lambda o: o["T_ramp"])
        if selh:
            axs[0, 0].plot([o["T_ramp"] for o in selh], [o["p_lowest"] for o in selh], "x", color=l0.get_color(),
                           ms=9, label=f"hx={hx:g} dt/2")
        axs[0, 1].plot(T, [np.nan if o["median_E_excess"] is None else o["median_E_excess"] for o in sel], "o-",
                       color=l0.get_color(), label=f"E excess hx={hx:g}")
        axs[0, 1].plot(T, [np.nan if o["median_saddle_split"] is None else -o["median_saddle_split"] for o in sel],
                       "s--", color=l0.get_color(), label=f"-(saddle split) hx={hx:g}")
        axs[1, 0].plot(T, [np.nan if o["median_mu_cross"] is None else o["median_mu_cross"] for o in sel], "o-",
                       color=l0.get_color(), label=f"hx={hx:g}")
        axs[1, 1].plot(T, [o.get("p_lowest_lowLambda") for o in sel], "v-", color=l0.get_color(),
                       label=f"hx={hx:g} low Lambda")
        axs[1, 1].plot(T, [o.get("p_lowest_highLambda") for o in sel], "^--", color=l0.get_color(),
                       label=f"hx={hx:g} high Lambda")
    for ax in axs.ravel():
        ax.set_xscale("log")
        ax.set_xlabel("T_ramp")
    axs[0, 0].axhline(1 / 3, color="k", lw=0.6, ls=":")
    axs[0, 0].set_ylabel("p_lowest")
    axs[0, 0].set_title("p_lowest vs pump time (dotted: 1/3)", fontsize=9)
    axs[0, 1].set_yscale("log")
    axs[0, 1].set_title("median energy excess at crossing vs saddle splitting", fontsize=9)
    axs[1, 0].set_ylabel("median mu at saddle crossing")
    axs[1, 0].set_title("when the decision happens", fontsize=9)
    axs[1, 1].axhline(1 / 3, color="k", lw=0.6, ls=":")
    axs[1, 1].set_title("p_lowest for regular (low Lambda) vs chaotic (high Lambda) halves", fontsize=9)
    for ax in axs.ravel():
        ax.legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "m3_quick.png"))
    plt.close(fig)
    W.log(f"done in {time.time() - t_wall:.0f}s wall time -> {a.out}/")


if __name__ == "__main__":
    main()
