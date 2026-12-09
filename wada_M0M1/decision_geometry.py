#!/usr/bin/env python
"""
decision_geometry.py  v0.2 (2026-10-31)
Two classical tests for the TBDs of paper/main.tex (Secs. IV-VI).  numpy + multiprocessing, CPU only.
Needs wada_sb.py, jacobi_quick.py and adiabatic_decision.py in the same folder (and scipy for the latter).

Cases (as in the Landau runs; kappa = 1, mu: -1 -> 0.5 linear, hole_frac 0.3, z = 0, p uniform in [-L, L]^2):
    K3   = K=3, gamma=0.5,   P=4   (first order)
    K4P6 = K=4, gamma=0.375, P=6   (first order)
    K4P4 = K=4, gamma=0.15,  P=4   (second order)

mode ramp   (independent decision times, 'Jacobi field up to the decision')
    Velocity Verlet + its exact linearisation (as jacobi_quick.integrate_tangent) for n trajectories per
    (case, T_ramp), with three times per trajectory:
      t_exit    entry into a readout hole (the proxy used so far: mu_exit)
      t_sector  last change of the angular sector (index of the nearest final-minimum direction) before t_exit
      t_cell    last exit from the central cell r < r_s(mu(t)), r_s = distance of the lowest saddle of the
                frozen landscape from the central minimum (no outer wells yet -> always inside; no central
                well any more -> always outside)
    Lambda (log stretching of the tangent vector) is recorded at each time.  Report: quantiles of mu and of
    Lambda at the three times, slopes dLambda_q/dT_ramp, agreement of the final sector with the label.

mode frozen (adiabatic-band prediction of the slope of ln eps*(T_ramp))
    E(mu) of each initial-energy class from the adiabatic law  dE/dmu = -<|z|^2>/2  (microcanonical average
    over the central cell; equivalent to conservation of the phase volume below the saddle, checked and
    reported as Omega(E(mu), mu) / Omega_0).  For every frozen mu: microcanonical ensemble at E(mu) in the cell,
    frozen dynamics with the tangent vector, time-weighted stretching rate lambda(mu) = sum Lambda_i / sum t_i
    (trajectories above the saddle are followed until they leave the cell, r > 1.2 r_s).  Prediction:
        dLambda/dT_ramp = (1/Delta mu) * integral_{mu0}^{mu_up} lambda(mu) dmu ,   Delta mu = mu1 - mu0,
    reported for mu_up = mu_cross (barrier crossing of that class), the measured slow-ramp mu_exit, and (if the
    ramp mode ran first in the same --out) the slow-ramp median mu_cell.
    Compare with the measured slopes: K3  Lambda50 0.020, Lambda90 0.037, -ln eps*(0.1) 0.0354;
                                      K4P6 -ln eps* 0.016;  K4P4 -ln eps* 0.017.

v0.2 diagnostics for the K4P6 overestimate of the frozen-band slope (2-3x; K3 and K4P4 agree):
  --frozen-L0            frozen ensemble with radial momenta (angular momentum L = 0, as the ramped ensemble
                         that starts at z = 0) instead of random momentum directions.  If the K4 coupling
                         (r^4) mixes L too slowly, the all-L microcanonical ensemble is the wrong reference.
  --energy-checkpoints   mu values at which the ramp mode records the energy E = p^2/2 + U(x, t) of every
                         trajectory still inside (reported: median E vs the adiabatic prediction E(mu) of
                         the median initial-energy class; a mismatch means the adiabatic law, not the frozen
                         Lyapunov rate, is what fails).

Usage (folder with wada_sb.py):
  python decision_geometry.py --mode ramp --n 1000 --T-ramp 10 30 --cases K3 --out dg_smoke      # ~1 min
  python decision_geometry.py --mode both --out decision_geometry                                 # tens of minutes
Outputs: <out>/dg_ramp_summary.csv, dg_ramp_traj_<case>_Tr<T>.npz, dg_frozen_<case>.csv, dg_frozen.json,
         dg_report.txt, dg_ramp.png, dg_frozen.png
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
import jacobi_quick as JQ  # noqa: E402
import adiabatic_decision as AD  # noqa: E402

VERSION = "0.2.0 (2026-10-31)"
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")   # numpy >= 2 renamed trapz

CASES = {
    "K3": dict(K=3, gamma=0.5, P=4.0),
    "K4P6": dict(K=4, gamma=0.375, P=6.0),
    "K4P4": dict(K=4, gamma=0.15, P=4.0),
}
# measured references (jacobi_n1e4, jacobi_K4_*_n1e4): slope of -ln eps*(0.1) for T_ramp 100 -> 300,
# slow-ramp median mu_exit (T_ramp = 300)
REF = {
    "K3": dict(slope_lneps=0.034, mu_exit_slow=-0.388, mu_exit={10: 0.345, 30: -0.159, 100: -0.306, 300: -0.388}),
    "K4P6": dict(slope_lneps=0.016, mu_exit_slow=-0.131, mu_exit={10: 0.340, 30: 0.166, 100: -0.049, 300: -0.131}),
    "K4P4": dict(slope_lneps=0.017, mu_exit_slow=0.253, mu_exit={10: 0.500, 30: 0.355, 100: 0.286, 300: 0.253}),
}


def make_model(case, args, mu, schedule=None):
    c = CASES[case]
    return W.Model(c["K"], c["gamma"], args.kappa, c["P"], mu, 0.0, 0.0, schedule=schedule)


# ============================================================================= saddle-radius table
def _rs_point(case, mu, kappa):
    c = CASES[case]
    m = W.Model(c["K"], c["gamma"], kappa, c["P"], float(mu), 0.0, 0.0)
    info = AD.landscape_info(m, c["K"])
    if info is None:
        return float(mu), 0.0, float("nan"), 0.0          # no central well: always 'outside'
    rs = info["r_s"] if math.isfinite(info["U_s"]) else float("inf")
    return float(mu), rs, float(info["U_s"]), float(info["cen"]["U"])


def rs_table(case, args, pool):
    mus = np.linspace(args.mu0, args.mu1, args.n_tab)
    res = list(pool.map(_rs_point, [case] * mus.size, mus, [args.kappa] * mus.size))
    res.sort()
    tab = dict(mu=np.array([r[0] for r in res]), rs=np.array([r[1] for r in res]),
               Us=np.array([r[2] for r in res]), Uc=np.array([r[3] for r in res]))
    return tab


def rs_lookup(tab, mu):
    i = int(round((mu - tab["mu"][0]) / (tab["mu"][1] - tab["mu"][0])))
    i = min(max(i, 0), tab["mu"].size - 1)
    return tab["rs"][i]


# ============================================================================= mode ramp
def ramp_task(case, Tr, args, tab, seed):
    t_start = time.time()
    ramp = W.PumpRamp(args.mu0, args.mu1, Tr, "linear")
    model = make_model(case, args, args.mu0, schedule=ramp)
    final = make_model(case, args, args.mu1)
    land = W.analyze_landscape(final, args.hole_frac)
    K = CASES[case]["K"]
    if len(land["minima"]) != K:
        raise RuntimeError(f"{case}: {len(land['minima'])} final minima")
    centers = [(c["x"], c["y"]) for c in land["minima"]]
    rmax = max(c["r"] for c in land["minima"])
    exitf = W.HoleExit(centers, land["hole_radii"], 20.0 * max(1.0, rmax))
    th_k = np.array([c["theta"] for c in land["minima"]])
    be = W.Backend("numpy")
    n = args.n
    rng = np.random.default_rng(seed)
    p = rng.uniform(-args.L, args.L, size=(n, 2))          # same draw order as jacobi_quick.initial_conditions
    th = rng.uniform(0.0, W.TWO_PI, size=n)
    T = Tr + args.T_hold
    dt = args.dt

    out = {k: np.full(n, np.nan) for k in ("t_exit", "t_sector", "t_cell", "lam_exit", "lam_sector", "lam_cell")}
    out["label"] = np.full(n, W.LAB_UNRESOLVED, dtype=np.int64)
    out["sector_final"] = np.full(n, -1, dtype=np.int64)
    chk = sorted(float(m) for m in (getattr(args, "energy_checkpoints", None) or []))
    for m in chk:
        out[f"E_at_mu{m:+.3f}"] = np.full(n, np.nan)      # energy of the trajectories not yet exited
        out[f"in_at_mu{m:+.3f}"] = np.zeros(n, dtype=bool)

    x = np.zeros(n)
    y = np.zeros(n)
    px, py = p[:, 0].copy(), p[:, 1].copy()
    dx, dy = np.zeros(n), np.zeros(n)
    dpx, dpy = np.cos(th), np.sin(th)
    loff = np.zeros(n)                                     # log offset from renormalisation
    idx = np.arange(n)

    def sector_of(xa, ya):
        a = np.mod(np.arctan2(ya, xa), W.TWO_PI)
        d = np.abs(a[:, None] - th_k[None, :])
        d = np.minimum(d, W.TWO_PI - d)
        return np.argmin(d, axis=1)

    def lognorm(sel):
        return loff[sel] + 0.5 * np.log(dx[sel] ** 2 + dy[sel] ** 2 + dpx[sel] ** 2 + dpy[sel] ** 2)

    sec_prev = sector_of(x, y)
    inside_prev = np.zeros(n, dtype=bool) | (0.0 < rs_lookup(tab, args.mu0))
    mu = model.mu_at(0.0)
    fx, fy = model.force(x, y, 0.0)
    hxx, hxy, hyy = JQ.hess_U(model, x, y, mu)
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
        hxx, hxy, hyy = JQ.hess_U(model, x, y, mu)
        px = px + h * fx
        py = py + h * fy
        dpx = dpx - h * (hxx * dx + hxy * dy)
        dpy = dpy - h * (hxy * dx + hyy * dy)
        while chk and mu >= chk[0]:
            m = chk.pop(0)
            Ech = 0.5 * (px * px + py * py) + np.asarray(model.U(x, y, t_new), dtype=np.float64)
            out[f"E_at_mu{m:+.3f}"][idx] = Ech
            out[f"in_at_mu{m:+.3f}"][idx] = np.hypot(x, y) < rs_lookup(tab, mu)
        # renormalise the tangent vector now and then (overflow guard)
        if s_ % 256 == 0:
            nr = np.sqrt(dx * dx + dy * dy + dpx * dpx + dpy * dpy)
            big = nr > 1e30
            if big.any():
                loff[big] += np.log(nr[big])
                for a in (dx, dy, dpx, dpy):
                    a[big] /= nr[big]
        # decision-time bookkeeping
        sec = sector_of(x, y)
        ch = sec != sec_prev
        if ch.any():
            g = idx[ch]
            out["t_sector"][g] = t_new
            out["lam_sector"][g] = lognorm(ch)
        sec_prev = sec
        rs = rs_lookup(tab, mu)
        inside = np.hypot(x, y) < rs
        left = inside_prev & ~inside
        if left.any():
            g = idx[left]
            out["t_cell"][g] = t_new
            out["lam_cell"][g] = lognorm(left)
        inside_prev = inside
        lab = exitf(be, x, y, t_new)
        hit = lab != W.LAB_UNRESOLVED
        if hit.any():
            g = idx[hit]
            out["label"][g] = lab[hit]
            out["t_exit"][g] = t_new
            out["lam_exit"][g] = lognorm(hit)
            out["sector_final"][g] = sec[hit]
            keep = ~hit
            (x, y, px, py, dx, dy, dpx, dpy, loff, idx, fx, fy, hxx, hxy, hyy, sec_prev, inside_prev) = (
                a[keep] for a in (x, y, px, py, dx, dy, dpx, dpy, loff, idx, fx, fy, hxx, hxy, hyy, sec_prev,
                                  inside_prev))
    if idx.size:
        out["lam_exit"][idx] = loff + 0.5 * np.log(dx ** 2 + dy ** 2 + dpx ** 2 + dpy ** 2)
    for k in ("exit", "sector", "cell"):
        tt = out[f"t_{k}"]
        out[f"mu_{k}"] = np.array([ramp(t) if np.isfinite(t) else np.nan for t in tt])
    return case, Tr, out, time.time() - t_start


def q(a, p):
    a = a[np.isfinite(a)]
    return float(np.percentile(a, p)) if a.size else float("nan")


def summarise_ramp(results):
    rows = []
    for (case, Tr), o in sorted(results.items()):
        ok = o["label"] >= 0
        r = dict(case=case, T_ramp=Tr, n=int(o["label"].size), frac_exit=float(ok.mean()),
                 sector_equals_label=float((o["sector_final"][ok] == o["label"][ok]).mean()) if ok.any() else np.nan)
        for k in ("exit", "sector", "cell"):
            m = o[f"mu_{k}"][ok]
            lam = o[f"lam_{k}"][ok]
            r[f"mu_{k}_q10"] = q(m, 10)
            r[f"mu_{k}_q50"] = q(m, 50)
            r[f"mu_{k}_q90"] = q(m, 90)
            r[f"lam_{k}_q50"] = q(lam, 50)
            r[f"lam_{k}_q90"] = q(lam, 90)
            r[f"frac_{k}_defined"] = float(np.isfinite(o[f"t_{k}"][ok]).mean()) if ok.any() else np.nan
        # time between the last sector change / cell exit and the hole entry
        r["dt_sector_to_exit_q50"] = q(o["t_exit"][ok] - o["t_sector"][ok], 50)
        r["dt_cell_to_exit_q50"] = q(o["t_exit"][ok] - o["t_cell"][ok], 50)
        r["ref_mu_exit"] = REF[case]["mu_exit"].get(int(Tr), float("nan"))
        rows.append(r)
    slopes = []
    for case in sorted(set(r["case"] for r in rows)):
        sel = sorted([r for r in rows if r["case"] == case], key=lambda r: r["T_ramp"])
        for key in ("lam_exit_q50", "lam_exit_q90", "lam_sector_q50", "lam_sector_q90", "lam_cell_q50",
                    "lam_cell_q90"):
            pts = [(r["T_ramp"], r[key]) for r in sel if r["T_ramp"] >= 100 and np.isfinite(r[key])]
            if len(pts) >= 2:
                a, b = np.array(pts).T
                sl = float(np.polyfit(a, b, 1)[0])
                slopes.append(dict(case=case, quantity=key, slope_Tr_ge_100=sl, n_points=len(pts),
                                   ref_slope_lneps=REF[case]["slope_lneps"]))
    return rows, slopes


# ============================================================================= mode frozen
def cell_stats(model, E, R_cell, n_grid=301):
    """Uniform (microcanonical position) statistics of {U < E} within r < R_cell: mean r^2, area, phase volume,
    largest radius of the region."""
    xs = np.linspace(-R_cell, R_cell, n_grid)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    R2 = X * X + Y * Y
    U = np.asarray(model.U(X, Y), dtype=np.float64)
    reg = (U < E) & (R2 < R_cell * R_cell)
    dA = (xs[1] - xs[0]) ** 2
    if not reg.any():
        return dict(r2=0.0, area=0.0, omega=0.0, rmax=0.0)
    return dict(r2=float(R2[reg].mean()), area=float(reg.sum() * dA),
                omega=float(2.0 * math.pi * ((E - U)[reg]).sum() * dA), rmax=float(np.sqrt(R2[reg].max())))


def cell_radius(tab, mu, R_free):
    rs = rs_lookup(tab, mu)
    if rs == 0.0:
        return 0.0
    return R_free if not np.isfinite(rs) else rs


def adiabatic_energy(case, args, tab, E0, mus):
    """Integrate dE/dmu = -<r^2>_cell / 2 (RK2) from mu0 with E(mu0) = E0 (energies measured with U(0) = 0)."""
    E = np.full(mus.size, np.nan)
    ratio = np.full(mus.size, np.nan)
    E[0] = E0
    m0 = make_model(case, args, mus[0])
    om0 = cell_stats(m0, E0, cell_radius(tab, mus[0], args.R_free))["omega"]
    for i in range(mus.size - 1):
        a, b = mus[i], mus[i + 1]
        Ra, Rb = cell_radius(tab, a, args.R_free), cell_radius(tab, b, args.R_free)
        if Ra == 0.0 or Rb == 0.0:
            break
        ma, mb = make_model(case, args, a), make_model(case, args, b)
        k1 = -0.5 * cell_stats(ma, E[i], Ra)["r2"]
        Ep = E[i] + (b - a) * k1
        k2 = -0.5 * cell_stats(mb, Ep, Rb)["r2"]
        E[i + 1] = E[i] + 0.5 * (b - a) * (k1 + k2)
        Us = tab["Us"][int(round((b - tab["mu"][0]) / (tab["mu"][1] - tab["mu"][0])))]
        if not np.isfinite(Us) or E[i + 1] < Us:
            ratio[i + 1] = cell_stats(mb, E[i + 1], Rb)["omega"] / max(om0, 1e-300)
    return E, ratio


def frozen_task(case, ci, mu, E, R_cell, Us, args, seed):
    """Microcanonical ensemble at (mu, E) in the cell; stretching rate of the frozen dynamics."""
    t_start = time.time()
    model = make_model(case, args, mu)
    rng = np.random.default_rng(seed)
    n = args.n_mc
    st = cell_stats(model, E, R_cell)
    Rs = min(R_cell, 1.05 * st["rmax"] + 1e-9)
    xs, ys = [], []
    tries = 0
    while sum(a.size for a in xs) < n and tries < 200:
        m = 8 * n
        rr = Rs * np.sqrt(rng.uniform(0, 1, m))
        aa = rng.uniform(0, W.TWO_PI, m)
        x, y = rr * np.cos(aa), rr * np.sin(aa)
        ok = (np.asarray(model.U(x, y)) < E) & (rr < R_cell)
        xs.append(x[ok])
        ys.append(y[ok])
        tries += 1
    x = np.concatenate(xs)[:n]
    y = np.concatenate(ys)[:n]
    if x.size == 0:
        return case, ci, mu, dict(lam=np.nan, sigma=np.nan, surv=np.nan, tmean=np.nan, n=0), time.time() - t_start
    n = x.size
    pm = np.sqrt(np.maximum(0.0, 2.0 * (E - np.asarray(model.U(x, y)))))
    if getattr(args, "frozen_L0", False):
        ang = np.arctan2(y, x) + math.pi * rng.integers(0, 2, n)      # radial momentum: L = x py - y px = 0
    else:
        ang = rng.uniform(0, W.TWO_PI, n)
    px, py = pm * np.cos(ang), pm * np.sin(ang)
    d = rng.normal(size=(n, 4))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    dx, dy, dpx, dpy = d[:, 0].copy(), d[:, 1].copy(), d[:, 2].copy(), d[:, 3].copy()
    above = np.isfinite(Us) and E > Us
    r_esc = 1.2 * R_cell if above else np.inf
    T = args.T_frozen
    dt = args.dt
    h = 0.5 * dt
    loff = np.zeros(n)
    sig = np.zeros(n)
    lam_tot = np.zeros(n)
    t_tot = np.zeros(n)
    idx = np.arange(n)
    fx, fy = model.force(x, y)
    hxx, hxy, hyy = JQ.hess_U(model, x, y, mu)
    nsteps = int(math.ceil(T / dt - 1e-9))
    for s_ in range(1, nsteps + 1):
        if idx.size == 0:
            break
        hR, sw = JQ.ricci_weyl(hxx, hxy, hyy)
        sig[idx] += dt * np.sqrt(np.maximum(0.0, sw - hR))
        px = px + h * fx
        py = py + h * fy
        dpx = dpx - h * (hxx * dx + hxy * dy)
        dpy = dpy - h * (hxy * dx + hyy * dy)
        x = x + dt * px
        y = y + dt * py
        dx = dx + dt * dpx
        dy = dy + dt * dpy
        fx, fy = model.force(x, y)
        hxx, hxy, hyy = JQ.hess_U(model, x, y, mu)
        px = px + h * fx
        py = py + h * fy
        dpx = dpx - h * (hxx * dx + hxy * dy)
        dpy = dpy - h * (hxy * dx + hyy * dy)
        if s_ % 64 == 0:
            nr = np.sqrt(dx * dx + dy * dy + dpx * dpx + dpy * dpy)
            loff += np.log(nr)
            dx, dy, dpx, dpy = dx / nr, dy / nr, dpx / nr, dpy / nr
        if above:
            esc = np.hypot(x, y) > r_esc
            if esc.any():
                g = idx[esc]
                lam_tot[g] = loff[esc] + 0.5 * np.log(dx[esc] ** 2 + dy[esc] ** 2 + dpx[esc] ** 2 + dpy[esc] ** 2)
                t_tot[g] = s_ * dt
                keep = ~esc
                (x, y, px, py, dx, dy, dpx, dpy, loff, idx, fx, fy, hxx, hxy, hyy) = (
                    a[keep] for a in (x, y, px, py, dx, dy, dpx, dpy, loff, idx, fx, fy, hxx, hxy, hyy))
    if idx.size:
        lam_tot[idx] = loff + 0.5 * np.log(dx ** 2 + dy ** 2 + dpx ** 2 + dpy ** 2)
        t_tot[idx] = nsteps * dt
    res = dict(lam=float(lam_tot.sum() / max(t_tot.sum(), 1e-300)),       # time-weighted stretching rate
               lam_median_ftle=float(np.median(lam_tot / np.maximum(t_tot, 1e-300))),
               sigma=float(sig.sum() / max(t_tot.sum(), 1e-300)),
               surv=float((t_tot >= nsteps * dt - 1e-9).mean()), tmean=float(t_tot.mean()), n=int(n),
               above=bool(above))
    return case, ci, mu, res, time.time() - t_start


def energy_classes(args):
    rng = np.random.default_rng(12345)
    p = rng.uniform(-args.L, args.L, size=(200000, 2))
    E0 = 0.5 * (p ** 2).sum(1)
    qs = np.arange(5, 100, 10)                     # class midpoints: deciles 5, 15, ..., 95 %
    return qs, np.percentile(E0, qs)


# ============================================================================= reporting
def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def plot_ramp(rows, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for case in sorted(set(r["case"] for r in rows)):
        sel = sorted([r for r in rows if r["case"] == case], key=lambda r: r["T_ramp"])
        T = [r["T_ramp"] for r in sel]
        for k, ls in (("exit", "-o"), ("sector", "--s"), ("cell", ":^")):
            axs[0].semilogx(T, [r[f"mu_{k}_q50"] for r in sel], ls, label=f"{case} mu_{k}")
            axs[1].plot(T, [r[f"lam_{k}_q90"] for r in sel], ls, label=f"{case} Lambda90 at {k}")
    axs[0].axhline(0, color="0.5", lw=0.6)
    axs[0].set_xlabel("T_ramp")
    axs[0].set_ylabel("median mu at decision")
    axs[1].set_xlabel("T_ramp")
    axs[1].set_ylabel("Lambda_90")
    axs[0].legend(fontsize=6)
    axs[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dg_ramp.png"), dpi=130)
    plt.close(fig)


def plot_frozen(fro, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    cases = sorted(fro)
    fig, axs = plt.subplots(len(cases), 2, figsize=(11, 3.2 * len(cases)), squeeze=False)
    for i, case in enumerate(cases):
        d = fro[case]
        for j, qc in enumerate(d["qs"]):
            axs[i, 0].plot(d["mu"], d["E"][j], lw=0.8, label=f"E0 q{qc}")
            axs[i, 1].plot(d["mu"], d["lam"][j], lw=0.8)
        axs[i, 0].plot(d["tab_mu"], d["tab_Us"], "k--", lw=1, label="U_s")
        axs[i, 0].set_ylim(-0.05, 0.15)
        axs[i, 0].set_title(f"{case}: adiabatic E(mu) and saddle", fontsize=8)
        axs[i, 1].set_title(f"{case}: frozen stretching rate lambda(mu, E(mu))", fontsize=8)
        axs[i, 0].legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dg_frozen.png"), dpi=130)
    plt.close(fig)


# ============================================================================= main
def main(argv=None):
    ap = argparse.ArgumentParser(description="decision times and adiabatic-band slope prediction")
    ap.add_argument("--mode", choices=("ramp", "frozen", "both"), default="both")
    ap.add_argument("--cases", nargs="+", default=["K3", "K4P6", "K4P4"], choices=sorted(CASES))
    ap.add_argument("--T-ramp", type=float, nargs="+", default=[10.0, 30.0, 100.0, 300.0, 1000.0])
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--L", type=float, default=0.3)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--mu0", type=float, default=-1.0)
    ap.add_argument("--mu1", type=float, default=0.5)
    ap.add_argument("--T-hold", type=float, default=200.0)
    ap.add_argument("--dt", type=float, default=4e-3)
    ap.add_argument("--hole-frac", type=float, default=0.3)
    ap.add_argument("--n-tab", type=int, default=301, help="mu grid of the saddle-radius table")
    ap.add_argument("--R-free", type=float, default=2.0, help="cell radius while no outer wells exist")
    ap.add_argument("--n-mu", type=int, default=41, help="frozen mu grid")
    ap.add_argument("--mu-hi", type=float, default=0.0, help="largest frozen mu (cases stop where the cell ends)")
    ap.add_argument("--n-mc", type=int, default=400)
    ap.add_argument("--T-frozen", type=float, default=200.0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--frozen-L0", action="store_true",
                    help="frozen ensemble with radial momenta (L = 0), like the ramped ensemble started at z = 0")
    ap.add_argument("--energy-checkpoints", type=float, nargs="*", default=[],
                    help="ramp mode: record E of the trajectories still inside at these mu values")
    ap.add_argument("--out", default="decision_geometry")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    nw = args.workers or (os.cpu_count() or 1)
    if os.name == "nt":
        nw = min(nw, 60)          # ProcessPoolExecutor on Windows accepts at most 61 workers
    W.log(f"decision_geometry.py {VERSION}  mode={args.mode}  cases={args.cases}  workers={nw}")
    report = [f"decision_geometry.py {VERSION}", "args: " + json.dumps(vars(args)), ""]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=nw) as pool:
        tabs = {}
        for case in args.cases:
            tabs[case] = rs_table(case, args, pool)
            np.savez(os.path.join(args.out, f"dg_rs_table_{case}.npz"), **tabs[case])
            W.log(f"  {case}: saddle-radius table done ({time.time() - t0:.0f}s)")

        slow_cell = {}
        if args.mode in ("ramp", "both"):
            futs = []
            for ci, case in enumerate(args.cases):
                for ti, Tr in enumerate(args.T_ramp):
                    futs.append(pool.submit(ramp_task, case, Tr, args, tabs[case], args.seed + 1000 * ti))
            results = {}
            for fu in as_completed(futs):
                case, Tr, o, sec = fu.result()
                results[(case, Tr)] = o
                np.savez_compressed(os.path.join(args.out, f"dg_ramp_traj_{case}_Tr{Tr:g}.npz"), **o)
                W.log(f"  ramp {case} Tr={Tr:g} done in {sec:.0f}s")
            rows, slopes = summarise_ramp(results)
            write_csv(os.path.join(args.out, "dg_ramp_summary.csv"), rows)
            write_csv(os.path.join(args.out, "dg_ramp_slopes.csv"), slopes)
            plot_ramp(rows, args.out)
            report.append("RAMP: median mu at t_exit / t_sector / t_cell  (ref mu_exit)  |  Lambda90 at exit / "
                          "sector / cell  |  sector==label")
            for r in rows:
                report.append(f"  {r['case']:<5} Tr={r['T_ramp']:<6g} mu {r['mu_exit_q50']:+.3f} / "
                              f"{r['mu_sector_q50']:+.3f} / {r['mu_cell_q50']:+.3f}  (ref {r['ref_mu_exit']:+.3f})  | "
                              f"L90 {r['lam_exit_q90']:.2f} / {r['lam_sector_q90']:.2f} / {r['lam_cell_q90']:.2f}  | "
                              f"{r['sector_equals_label']:.3f}  exit {r['frac_exit']:.3f}")
            report.append("slopes of Lambda quantiles vs T_ramp (T_ramp >= 100) vs measured slope of -ln eps*:")
            for s in slopes:
                report.append(f"  {s['case']:<5} {s['quantity']:<15} {s['slope_Tr_ge_100']:.4f}   "
                              f"(ref {s['ref_slope_lneps']:.4f}, {s['n_points']} pts)")
            report.append("")
            for case in args.cases:
                sel = [r for r in rows if r["case"] == case]
                if sel:
                    slow = max(sel, key=lambda r: r["T_ramp"])
                    slow_cell[case] = slow["mu_cell_q50"]
            if args.energy_checkpoints:
                report.append("ENERGY CHECKPOINTS (ramp): median E of the trajectories still in the cell at mu, "
                              "vs adiabatic E(mu) of the median initial-energy class (E0 = 0.0286 for L = 0.3)")
                chk = sorted(float(m) for m in args.energy_checkpoints)
                for case in args.cases:
                    mus_c = np.array([args.mu0] + chk)
                    E_ad, _ = adiabatic_energy(case, args, tabs[case], 0.0286, mus_c)
                    line = f"  {case:<5} adiabatic : " + "  ".join(f"mu {m:+.2f}: {e:.4f}" for m, e in zip(chk, E_ad[1:]))
                    report.append(line)
                    for Tr in args.T_ramp:
                        o = results[(case, Tr)]
                        parts = []
                        for m in chk:
                            key = f"E_at_mu{m:+.3f}"
                            if key not in o:
                                continue
                            e = o[key][o[f"in_at_mu{m:+.3f}"]]
                            e = e[np.isfinite(e)]
                            parts.append(f"mu {m:+.2f}: {np.median(e):.4f} (n={e.size})" if e.size else f"mu {m:+.2f}: -")
                        report.append(f"  {case:<5} Tr={Tr:<6g}: " + "  ".join(parts))
                report.append("")

        if args.mode in ("frozen", "both"):
            qs, E0s = energy_classes(args)
            mus = np.linspace(args.mu0, args.mu_hi, args.n_mu)
            fro = {}
            futs = []
            meta = {}
            for case in args.cases:
                tab = tabs[case]
                Emat = np.full((qs.size, mus.size), np.nan)
                Rmat = np.full((qs.size, mus.size), np.nan)
                for j, E0 in enumerate(E0s):
                    Emat[j], Rmat[j] = adiabatic_energy(case, args, tab, float(E0), mus)
                meta[case] = (Emat, Rmat)
                for j in range(qs.size):
                    for i, mu in enumerate(mus):
                        Rc = cell_radius(tab, mu, args.R_free)
                        if Rc == 0.0 or not np.isfinite(Emat[j, i]):
                            continue
                        k = int(round((mu - tab["mu"][0]) / (tab["mu"][1] - tab["mu"][0])))
                        Us = tab["Us"][min(max(k, 0), tab["mu"].size - 1)]
                        futs.append(pool.submit(frozen_task, case, (j, i), float(mu), float(Emat[j, i]), Rc,
                                                float(Us), args, args.seed + 7 * j + 1009 * i))
                W.log(f"  frozen {case}: adiabatic energies done, tasks queued ({time.time() - t0:.0f}s)")
            lam = {c: np.full((qs.size, mus.size), np.nan) for c in args.cases}
            sigm = {c: np.full((qs.size, mus.size), np.nan) for c in args.cases}
            surv = {c: np.full((qs.size, mus.size), np.nan) for c in args.cases}
            done = 0
            for fu in as_completed(futs):
                case, (j, i), mu, res, sec = fu.result()
                lam[case][j, i] = res["lam"]
                sigm[case][j, i] = res["sigma"]
                surv[case][j, i] = res["surv"]
                done += 1
                if done % 50 == 0:
                    W.log(f"  frozen tasks {done}/{len(futs)}  ({time.time() - t0:.0f}s)")
            dmu = args.mu1 - args.mu0
            summary = {}
            report.append("FROZEN (adiabatic band): predicted slope dLambda/dT_ramp = (1/dmu) int lambda dmu"
                          + ("   [ensemble: radial momenta, L = 0]" if args.frozen_L0 else "   [ensemble: all L]"))
            for case in args.cases:
                tab = tabs[case]
                Emat, Rmat = meta[case]
                rows = []
                for j, qc in enumerate(qs):
                    Us_on = np.array([tab["Us"][min(max(int(round((m - tab["mu"][0]) /
                                                                   (tab["mu"][1] - tab["mu"][0]))), 0),
                                                       tab["mu"].size - 1)] for m in mus])
                    cross = np.nonzero(np.isfinite(Us_on) & (Emat[j] >= Us_on))[0]
                    mu_cross = float(mus[cross[0]]) if cross.size else float("nan")

                    def integ(mu_up, arr):
                        sel = (mus <= mu_up + 1e-12) & np.isfinite(arr)
                        if sel.sum() < 2:
                            return float("nan")
                        return float(_trapz(arr[sel], mus[sel]) / dmu)

                    row = dict(case=case, E0_quantile=int(qc), E0=float(E0s[j]), mu_cross=mu_cross,
                               slope_lam_to_cross=integ(mu_cross, lam[case][j]) if np.isfinite(mu_cross) else np.nan,
                               slope_lam_to_ref_exit=integ(REF[case]["mu_exit_slow"], lam[case][j]),
                               slope_sigma_to_ref_exit=integ(REF[case]["mu_exit_slow"], sigm[case][j]),
                               slope_lam_to_slow_cell=(integ(slow_cell[case], lam[case][j])
                                                       if case in slow_cell and np.isfinite(slow_cell[case])
                                                       else np.nan),
                               omega_ratio_min=float(np.nanmin(Rmat[j])) if np.isfinite(Rmat[j]).any() else np.nan,
                               omega_ratio_max=float(np.nanmax(Rmat[j])) if np.isfinite(Rmat[j]).any() else np.nan)
                    rows.append(row)
                write_csv(os.path.join(args.out, f"dg_frozen_{case}.csv"), rows)
                fro[case] = dict(qs=qs.tolist(), mu=mus.tolist(), E=Emat.tolist(), lam=lam[case].tolist(),
                                 sigma=sigm[case].tolist(), surv=surv[case].tolist(),
                                 tab_mu=tab["mu"].tolist(), tab_Us=tab["Us"].tolist(), rows=rows)
                vals = np.array([r["slope_lam_to_ref_exit"] for r in rows])
                summary[case] = dict(median=float(np.nanmedian(vals)), q90=float(np.nanpercentile(vals, 90))
                                     if np.isfinite(vals).any() else np.nan)
                report.append(f"  {case}: per E0 decile (5..95%): slope to ref mu_exit = "
                              + ", ".join(f"{v:.4f}" for v in vals))
                report.append(f"         median {summary[case]['median']:.4f}, 90th pct {summary[case]['q90']:.4f}  "
                              f"(measured -ln eps* slope {REF[case]['slope_lneps']:.4f}); mu_cross per class: "
                              + ", ".join(f"{r['mu_cross']:+.3f}" for r in rows))
                report.append("         Omega(E(mu),mu)/Omega0 below the saddle (check, should be ~1): "
                              + ", ".join(f"[{r['omega_ratio_min']:.3f},{r['omega_ratio_max']:.3f}]" for r in rows))
            with open(os.path.join(args.out, "dg_frozen.json"), "w", encoding="utf-8") as fh:
                json.dump(dict(version=VERSION, args=vars(args), cases=fro, summary=summary), fh, default=float)
            plot_frozen({c: dict(fro[c], E=np.array(fro[c]["E"]), lam=np.array(fro[c]["lam"])) for c in fro},
                        args.out)
    report.append(f"total {time.time() - t0:.0f}s")
    with open(os.path.join(args.out, "dg_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n")
    print("\n".join(report))
    W.log("done")


if __name__ == "__main__":
    main()
