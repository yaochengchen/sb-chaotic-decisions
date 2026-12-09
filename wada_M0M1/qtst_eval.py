#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qtst_eval.py  v1.0 (2026-10-31) -- closes the two remaining transition-state items of the geodesic paper.

  Part A  (Sec. 7, per-trajectory flux estimate split by Lambda)
          Classical SB start (z = 0, momenta uniform in the disk |p| < L, exactly as m3_quick.py).  For every
          trajectory that crosses a saddle while the central well exists, the flux estimate
              w_k = max(0, E - U_s,k) / nu_k ,   p_k = w_k / sum w                                   [Eq. (tst)]
          is evaluated with that trajectory's OWN energy E and pump value mu at the crossing.  The crossed
          trajectories are split at the median of their Jacobi stretching Lambda; for each half the measured
          p_lowest is compared with the mean flux estimate.

  Part B  (Sec. 8, curvature-quantised selection, Eq. (qtst) evaluated along the pump)
          Truncated-Wigner ensemble of the vacuum of the mu0 well (x, y, px, py ~ N(0, hbar/2)), same model,
          holes, ramp and T_hold = 100 as qsb_wave.py.  At each trajectory's first saddle crossing both the
          classical estimate and the quantised one,
              w_k^Q = sum_n [1 + exp(-2 pi (E - U_s,k - hbar nu_k (n + 1/2)) / (hbar omega_u,k))]^(-1)  [Eq. (qtst)]
          are evaluated (nu_k: stable, omega_u,k: unstable curvature eigenvalue of the saddle).  The zero-parameter
          prediction of the quantum excess is
              Delta_pred = f_crossed * < p_low^Q - p_low^cl >_crossed ,
          compared with the measured Delta_meas = p_lowest(quantum) - p_lowest(TWA) read from
          overnight/qsb_vac_h<hbar>_Tr<T>/qsb_summary.csv (Table qvac of the paper).

Nothing here is fitted.  Saddles come from m3_quick/m3_saddle_table.json (phase 1 of m3_quick.py, same grid in mu);
the unstable eigenvalue is computed from the analytic Hessian at the interpolated saddle position.

Usage (in wada_M0M1, next to wada_sb.py, jacobi_quick.py, m3_quick.py):
    python qtst_eval.py --smoke                 # ~1 min: tiny n, two points, checks that everything runs
    python qtst_eval.py --out qtst_eval         # full run, CPU, roughly 10-30 min on 8-16 cores
Outputs: <out>/qtst_partA.csv, <out>/qtst_partB.csv, <out>/qtst_report.txt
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
from m3_quick import SaddleTable, final_landscape, make_model  # noqa: E402

VERSION = "1.0"


# ----------------------------------------------------------------------------- transition-state weights
def w_classical(dE, nu, ok):
    """dE, nu: (m, K).  Eq. (tst)."""
    w = np.where(ok, np.maximum(0.0, dE) / np.where(ok, nu, 1.0), 0.0)
    return w


def w_quantum(dE, nu, om_u, ok, hbar, nmax_extra=40):
    """Eq. (qtst): sum over transverse levels of the Kemble transmission (multiplied by hbar so that the
    hbar -> 0 limit equals w_classical)."""
    m, K = dE.shape
    dEf = np.where(ok, dE, -np.inf)
    nuf = np.where(ok, nu, 1.0)
    ouf = np.where(ok, om_u, 1.0)
    top = np.nanmax(np.where(ok, dE / (hbar * nuf), 0.0)) if ok.any() else 0.0
    nmax = int(max(0.0, math.ceil(top))) + nmax_extra
    n = np.arange(nmax + 1, dtype=float)[None, None, :]
    a = 2.0 * math.pi * (dEf[:, :, None] - hbar * nuf[:, :, None] * (n + 0.5)) / (hbar * ouf[:, :, None])
    a = np.clip(a, -700.0, 700.0)
    T = 0.5 * (1.0 + np.tanh(0.5 * a))
    w = hbar * T.sum(axis=2)
    return np.where(ok, w, 0.0)


def normalise(w):
    s = w.sum(axis=1)
    p = np.full_like(w, np.nan)
    good = s > 0
    p[good] = w[good] / s[good, None]
    return p


def unstable_freq(model, sx, sy, mu):
    """omega_u at the saddles: sqrt(-lambda_min(Hess U)).  sx, sy (K,) may contain NaN."""
    ok = np.isfinite(sx)
    xs = np.where(ok, sx, 0.0)
    ys = np.where(ok, sy, 0.0)
    hxx, hxy, hyy = hess_U(model, xs, ys, mu)
    tr = 0.5 * (hxx + hyy)
    disc = np.sqrt(0.25 * (hxx - hyy) ** 2 + hxy ** 2)
    lmin = tr - disc
    om = np.sqrt(np.maximum(-lmin, 0.0))
    return np.where(ok & (lmin < 0), om, np.nan)


# ----------------------------------------------------------------------------- trajectories
def run_task(task, rows, cfg):
    """task: dict(part, hx, T_ramp, dt, n, seed, init ('disk' | 'wigner'), L, hbar, T_hold, chunk)."""
    t0 = time.time()
    a = argparse.Namespace(**cfg)
    K = a.K
    hx, T_ramp, dt = task["hx"], task["T_ramp"], task["dt"]
    model = make_model(hx, T_ramp, a)
    landF = final_landscape(hx, a)
    rmax = max(c["r"] for c in landF["minima"])
    exitf = W.HoleExit([(c["x"], c["y"]) for c in landF["minima"]], landF["hole_radii"], 20.0 * max(1.0, rmax))
    tab = SaddleTable(rows, K)
    be = W.Backend("numpy")
    n = task["n"]
    rng = np.random.default_rng(task["seed"])
    if task["init"] == "disk":
        rad = task["L"] * np.sqrt(rng.uniform(0.0, 1.0, n))
        ang = rng.uniform(0.0, W.TWO_PI, n)
        x = np.zeros(n)
        y = np.zeros(n)
        px = rad * np.cos(ang)
        py = rad * np.sin(ang)
    else:
        sd = math.sqrt(task["hbar"] / 2.0)
        nz = rng.normal(0.0, sd, size=(n, 4))
        x, y, px, py = (nz[:, i].copy() for i in range(4))
    th = rng.uniform(0.0, W.TWO_PI, n)
    dx, dy, dpx, dpy = np.zeros(n), np.zeros(n), np.cos(th), np.sin(th)
    T = T_ramp + task["T_hold"]
    hbar = task.get("hbar")

    labels = np.full(n, W.LAB_UNRESOLVED, dtype=np.int64)
    lam = np.full(n, np.nan)
    c_k = np.full(n, -1, dtype=np.int64)
    c_E = np.full(n, np.nan)
    c_mu = np.full(n, np.nan)
    p_cl = np.full((n, K), np.nan)
    p_q = np.full((n, K), np.nan)
    idx = np.arange(n)
    crossed = np.zeros(n, dtype=bool)
    drained = np.zeros(n, dtype=bool)
    drain_done = False
    low = int(np.argmin([c["U"] for c in landF["minima"]]))

    def finish(hit, lab):
        g = idx[hit]
        labels[g] = lab[hit]
        lam[g] = np.log(np.sqrt(dx[hit] ** 2 + dy[hit] ** 2 + dpx[hit] ** 2 + dpy[hit] ** 2))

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
        # ---- first crossing of a saddle dividing line (same geometry as m3_quick.traj_task)
        g_idx = idx
        todo = ~crossed[g_idx]
        if todo.any():
            tb = tab.at(mu)
            if tb is not None:
                cen, sd_ = tb
                okk = np.isfinite(sd_[:, 0])
                if okk.any():
                    vx = sd_[:, 0] - cen[0]
                    vy = sd_[:, 1] - cen[1]
                    rs = np.hypot(vx, vy)
                    ux = np.where(okk, vx / np.where(rs > 0, rs, 1.0), 0.0)
                    uy = np.where(okk, vy / np.where(rs > 0, rs, 1.0), 0.0)
                    j = np.nonzero(todo)[0]
                    qx = x[j] - cen[0]
                    qy = y[j] - cen[1]
                    proj = qx[:, None] * ux[None, :] + qy[:, None] * uy[None, :]
                    proj = np.where(okk[None, :], proj, -np.inf)
                    kk = np.argmax(proj / np.where(okk, rs, 1.0)[None, :], axis=1)
                    hitc = proj[np.arange(j.size), kk] > rs[kk]
                    if hitc.any():
                        jj = j[hitc]
                        gg = g_idx[jj]
                        crossed[gg] = True
                        c_k[gg] = kk[hitc]
                        c_mu[gg] = mu
                        E = model.energy(x[jj], y[jj], px[jj], py[jj], t_new)
                        c_E[gg] = E
                        sU = np.where(okk, sd_[:, 2], np.nan)
                        nu = np.where(okk, sd_[:, 3], np.nan)
                        dE = E[:, None] - sU[None, :]
                        okm = np.broadcast_to(okk[None, :], dE.shape)
                        nuM = np.broadcast_to(nu[None, :], dE.shape)
                        p_cl[gg] = normalise(w_classical(dE, nuM, okm))
                        if hbar is not None:
                            om_u = unstable_freq(model, sd_[:, 0], sd_[:, 1], mu)
                            okq = okm & np.isfinite(om_u)[None, :]
                            ouM = np.broadcast_to(om_u[None, :], dE.shape)
                            p_q[gg] = normalise(w_quantum(dE, nuM, ouM, okq, hbar))
            if not drain_done and np.isfinite(tab.mu_end) and mu > tab.mu_end:
                gg = g_idx[~crossed[g_idx]]
                drained[gg] = True
                drain_done = True
        lab = exitf(be, x, y, t_new)
        hit = lab != W.LAB_UNRESOLVED
        if hit.any():
            finish(hit, lab)
            keep = ~hit
            x, y, px, py, dx, dy, dpx, dpy, idx, fx, fy, hxx, hxy, hyy = (
                a_[keep] for a_ in (x, y, px, py, dx, dy, dpx, dpy, idx, fx, fy, hxx, hxy, hyy))
    if idx.size:
        lam[idx] = np.log(np.sqrt(dx ** 2 + dy ** 2 + dpx ** 2 + dpy ** 2))
    return dict(task=task, labels=labels, lam=lam, c_k=c_k, c_E=c_E, c_mu=c_mu, p_cl=p_cl, p_q=p_q,
                crossed=crossed, drained=drained, low=low, seconds=time.time() - t0)


def merge(parts):
    out = dict(task=parts[0]["task"], low=parts[0]["low"], seconds=sum(p["seconds"] for p in parts))
    for k in ("labels", "lam", "c_k", "c_E", "c_mu", "crossed", "drained"):
        out[k] = np.concatenate([p[k] for p in parts])
    for k in ("p_cl", "p_q"):
        out[k] = np.concatenate([p[k] for p in parts], axis=0)
    return out


def mean_or_nan(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")


# ----------------------------------------------------------------------------- summaries
def summarise_A(r):
    lab, lam, low = r["labels"], r["lam"], r["low"]
    done = lab >= 0
    cr = done & r["crossed"] & np.isfinite(r["p_cl"][:, low])
    o = dict(hx=r["task"]["hx"], T_ramp=r["task"]["T_ramp"], n=int(done.sum()),
             f_crossed=float(cr.sum() / max(done.sum(), 1)),
             p_low=float((lab[done] == low).mean()),
             p_low_crossed=float((lab[cr] == low).mean()) if cr.any() else float("nan"),
             p_tst_crossed=mean_or_nan(r["p_cl"][cr, low]),
             agree_first_saddle=float((r["c_k"][cr] == lab[cr]).mean()) if cr.any() else float("nan"))
    if cr.any():
        med = np.nanmedian(lam[cr])
        lo = cr & (lam <= med)
        hi = cr & (lam > med)
        o.update(lam_med_crossed=float(med),
                 p_low_lowLam=float((lab[lo] == low).mean()), p_tst_lowLam=mean_or_nan(r["p_cl"][lo, low]),
                 E_cross_lowLam=float(np.nanmedian(r["c_E"][lo])),
                 p_low_highLam=float((lab[hi] == low).mean()), p_tst_highLam=mean_or_nan(r["p_cl"][hi, low]),
                 E_cross_highLam=float(np.nanmedian(r["c_E"][hi])),
                 mu_cross_lowLam=float(np.nanmedian(r["c_mu"][lo])),
                 mu_cross_highLam=float(np.nanmedian(r["c_mu"][hi])))
        # m3-style split (median over all decided trajectories), for comparison with the paper's numbers
        med_all = np.nanmedian(lam[done])
        o.update(p_low_lowLam_all=float((lab[done & (lam <= med_all)] == low).mean()),
                 p_low_highLam_all=float((lab[done & (lam > med_all)] == low).mean()))
    return o


def read_qsb(root, hbar, T_ramp, hx):
    path = os.path.join(root, f"qsb_vac_h{hbar:g}_Tr{T_ramp:g}", "qsb_summary.csv")
    if not os.path.isfile(path):
        return None
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                if row.get("mode") == "vacuum" and abs(float(row["hx"]) - hx) < 1e-12 and \
                        abs(float(row["hbar"]) - hbar) < 1e-12 and abs(float(row["T_ramp"]) - T_ramp) < 1e-9:
                    return float(row["p_lowest_q"]), float(row["p_lowest_twa"])
            except (KeyError, ValueError):
                continue
    return None


def summarise_B(r, qsb_root):
    lab, low = r["labels"], r["low"]
    t = r["task"]
    done = lab >= 0
    cr = done & r["crossed"] & np.isfinite(r["p_cl"][:, low]) & np.isfinite(r["p_q"][:, low])
    f_cr = float(cr.sum() / max(done.sum(), 1))
    pcl = mean_or_nan(r["p_cl"][cr, low])
    pq = mean_or_nan(r["p_q"][cr, low])
    o = dict(hbar=t["hbar"], hx=t["hx"], T_ramp=t["T_ramp"], n=int(done.sum()), f_crossed=f_cr,
             p_low_twa_here=float((lab[done] == low).mean()),
             p_low_crossed=float((lab[cr] == low).mean()) if cr.any() else float("nan"),
             p_tst_cl_crossed=pcl, p_tst_q_crossed=pq,
             delta_pred=f_cr * (pq - pcl),
             median_mu_cross=float(np.nanmedian(r["c_mu"][cr])) if cr.any() else float("nan"))
    m = read_qsb(qsb_root, t["hbar"], t["T_ramp"], t["hx"])
    if m is not None:
        o.update(p_low_q_meas=m[0], p_low_twa_meas=m[1], delta_meas=m[0] - m[1])
    else:
        o.update(p_low_q_meas=float("nan"), p_low_twa_meas=float("nan"), delta_meas=float("nan"))
    return o


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def f3(v):
    return "  nan" if v is None or not np.isfinite(v) else f"{v:.3f}"


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Per-trajectory and quantised transition-state estimates")
    ap.add_argument("--A-hx", type=float, nargs="+", default=[-0.005, -0.01, -0.02])
    ap.add_argument("--A-T-ramps", type=float, nargs="+", default=[100, 300, 1000])
    ap.add_argument("--A-n", type=int, default=4000)
    ap.add_argument("--B-hbar", type=float, nargs="+", default=[0.0025, 0.01])
    ap.add_argument("--B-hx", type=float, nargs="+", default=[-0.005, -0.01])
    ap.add_argument("--B-T-ramps", type=float, nargs="+", default=[10, 30, 100, 300])
    ap.add_argument("--B-n", type=int, default=8000)
    ap.add_argument("--split", type=int, default=8, help="chunks per point")
    ap.add_argument("--L", type=float, default=0.3)
    ap.add_argument("--dt", type=float, default=4e-3)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--P", type=float, default=4.0)
    ap.add_argument("--mu0", type=float, default=-1.0)
    ap.add_argument("--mu1", type=float, default=0.5)
    ap.add_argument("--hole-frac", type=float, default=0.3)
    ap.add_argument("--table", default=os.path.join("m3_quick", "m3_saddle_table.json"))
    ap.add_argument("--qsb-root", default="overnight", help="folder holding qsb_vac_h*_Tr*/qsb_summary.csv")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-A", action="store_true")
    ap.add_argument("--skip-B", action="store_true")
    ap.add_argument("--out", default="qtst_eval")
    args = ap.parse_args()
    if args.smoke:
        args.A_hx, args.A_T_ramps, args.A_n = [-0.01], [100], 400
        args.B_hbar, args.B_hx, args.B_T_ramps, args.B_n = [0.01], [-0.01], [30], 400
        args.split = 2
        if args.out == "qtst_eval":
            args.out = "qtst_smoke"
    os.makedirs(args.out, exist_ok=True)

    with open(args.table, encoding="utf-8") as fh:
        table = json.load(fh)

    def rows_for(hx):
        key = str(float(hx))
        if key not in table:
            raise SystemExit(f"hx={hx} not in {args.table} (available: {list(table)})")
        return table[key]

    cfg = dict(K=args.K, gamma=args.gamma, kappa=args.kappa, P=args.P, mu0=args.mu0, mu1=args.mu1,
               hole_frac=args.hole_frac)
    tasks = []
    sd = args.seed
    if not args.skip_A:
        for hx in args.A_hx:
            for Tr in args.A_T_ramps:
                for c in range(args.split):
                    sd += 1
                    tasks.append(dict(part="A", hx=hx, T_ramp=Tr, dt=args.dt, n=args.A_n // args.split, seed=sd,
                                      init="disk", L=args.L, hbar=None, T_hold=200.0, chunk=c))
    if not args.skip_B:
        for hb in args.B_hbar:
            for hx in args.B_hx:
                for Tr in args.B_T_ramps:
                    for c in range(args.split):
                        sd += 1
                        tasks.append(dict(part="B", hx=hx, T_ramp=Tr, dt=args.dt, n=args.B_n // args.split,
                                          seed=sd, init="wigner", L=args.L, hbar=hb, T_hold=100.0, chunk=c))
    # slowest first for better load balance
    tasks.sort(key=lambda t: -t["T_ramp"])
    W.log(f"qtst_eval v{VERSION}: {len(tasks)} tasks")
    groups = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_task, t, rows_for(t["hx"]), cfg) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            t = r["task"]
            key = (t["part"], t["hbar"], t["hx"], t["T_ramp"])
            groups.setdefault(key, []).append(r)
            if i % max(1, len(futs) // 20) == 0 or i == len(futs):
                W.log(f"  {i}/{len(futs)} tasks done ({time.time() - t0:.0f}s)")

    rowsA, rowsB = [], []
    for key in sorted(groups, key=lambda k: (k[0], k[1] or 0.0, k[2], k[3])):
        r = merge(groups[key])
        if key[0] == "A":
            rowsA.append(summarise_A(r))
        else:
            rowsB.append(summarise_B(r, args.qsb_root))
    write_csv(os.path.join(args.out, "qtst_partA.csv"), rowsA)
    write_csv(os.path.join(args.out, "qtst_partB.csv"), rowsB)

    L = [f"qtst_eval.py {VERSION}", f"args: {json.dumps(vars(args))}", ""]
    if rowsA:
        L += ["PART A  classical SB start (disk |p|<L), per-trajectory flux estimate Eq. (tst) at each trajectory's",
              "        own crossing energy; crossed trajectories split at their median Lambda",
              "  hx      Tr   | f_cr  agree | p_low  p_low|cr  TST|cr | low-Lam: meas  TST | high-Lam: meas  TST |"
              " m3-style split low/high"]
        for o in rowsA:
            L.append(f"  {o['hx']:+.3f} {o['T_ramp']:5.0f} | {f3(o['f_crossed'])} {f3(o['agree_first_saddle'])} | "
                     f"{f3(o['p_low'])} {f3(o['p_low_crossed'])}  {f3(o['p_tst_crossed'])} | "
                     f"{f3(o.get('p_low_lowLam'))} {f3(o.get('p_tst_lowLam'))} | "
                     f"{f3(o.get('p_low_highLam'))} {f3(o.get('p_tst_highLam'))} | "
                     f"{f3(o.get('p_low_lowLam_all'))}/"
                     f"{f3(o.get('p_low_highLam_all'))}")
        L.append("  Reading: if TST|half ~ meas|half for each half, the flux estimate is right trajectory by trajectory;")
        L.append("  if TST is the same for both halves while meas differs, the two halves differ in dynamics, not energy.")
        L.append("")
    if rowsB:
        L += ["PART B  vacuum Wigner ensemble; Eq. (tst) vs Eq. (qtst) at each trajectory's first saddle crossing",
              "  Delta_pred = f_crossed * <p_low^Q - p_low^cl>_crossed ;  Delta_meas = p_low(quantum) - p_low(TWA)"
              " from qsb_wave",
              "  hbar    hx      Tr  | f_cr  mu_cr  | TWA here  TWA qsb | TST_cl  TST_Q |  Delta_pred  Delta_meas"]
        for o in rowsB:
            L.append(f"  {o['hbar']:<7g} {o['hx']:+.3f} {o['T_ramp']:5.0f} | {f3(o['f_crossed'])} "
                     f"{o['median_mu_cross']:+.3f} | {f3(o['p_low_twa_here'])}    {f3(o['p_low_twa_meas'])} | "
                     f"{f3(o['p_tst_cl_crossed'])}  {f3(o['p_tst_q_crossed'])} |  {o['delta_pred']:+.3f}      "
                     f"{o['delta_meas']:+.3f}")
        dp = np.array([o["delta_pred"] for o in rowsB])
        dm = np.array([o["delta_meas"] for o in rowsB])
        ok = np.isfinite(dp) & np.isfinite(dm)
        if ok.sum() >= 3:
            L.append(f"  sign agreement {int((np.sign(dp[ok]) == np.sign(dm[ok])).sum())}/{int(ok.sum())};  "
                     f"median Delta_pred/Delta_meas = {np.median(dp[ok] / np.where(dm[ok] != 0, dm[ok], np.nan)):.2f};"
                     f"  Spearman-like rank corr = "
                     f"{np.corrcoef(np.argsort(np.argsort(dp[ok])), np.argsort(np.argsort(dm[ok])))[0, 1]:.2f}")
        L.append("  'TWA here' should reproduce 'TWA qsb' within ~0.01 (same model, holes, ramp, T_hold; n=8000).")
    L.append("")
    L.append(f"total wall time {time.time() - t0:.0f}s")
    rep = "\n".join(L)
    with open(os.path.join(args.out, "qtst_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(rep + "\n")
    print(rep)


if __name__ == "__main__":
    main()
