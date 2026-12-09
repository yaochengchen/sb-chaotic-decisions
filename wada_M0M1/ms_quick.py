#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ms_quick.py -- multi-spin quick test (minutes on many cores): do the single-variable results survive in a real
simulated-bifurcation network?

Model: adiabatic SB (aSB, Goto, Tatsumura & Dixon, Sci. Adv. 2019), N coupled Kerr oscillators, Hamiltonian:
    H = sum_i a0 y_i^2 / 2 + V(x, t),
    V = sum_i [ K x_i^4 / 4 + (a0 - p(t)) x_i^2 / 2 ] - (c0/2) x.J.x - c0 h.x ,
    p(t) = p1 * min(t / T_ramp, 1),  then held for T_hold;   c0 = xi * a0 / (sigma_J * sqrt(N)).
Readout: s_i = sign(x_i) at t = T_ramp + T_hold.  Without field the label is taken modulo the global flip.
Instances: Sherrington-Kirkpatrick (Gaussian J, zero diagonal), N in --Ns, --n-inst instances each, ground
state by enumeration.  The origin loses stability at p_c = a0 - c0 * lambda_max(J) (reported).

Geometry (Eisenhart / pp-wave, as in jacobi_quick.py): the Jacobi equation is  xi'' = -a0 Hess V xi  with
Hess V = diag(3 K x_i^2 + a0 - p) - c0 J.  Ricci part = trace/N (isotropic), Weyl part = traceless part.
Local defocusing rate sigma = sqrt(a0 * max(0, -lambda_min(Hess V)));  Ricci-only rate sqrt(a0 * max(0, -trace/N)).

Tests (same logic as jacobi_quick.py):
  B  per-trajectory collapse of the flip probability onto Lambda_i + ln eps (spread ratio << 1, e.g. < 0.2);
  C  one fitted ell for all instances and ramps predicts eps* (|ln pred - ln meas| < 1);
  L  exponential law: per instance fit ln eps* = a - lambda_eff * T_ramp (slope and R^2);
  P  success probability p_gs (ground state, either of the Z2 pair) versus T_ramp, with the sensitivity;
  T  when the decision happens: pump value at the last sign change, compared with p_c.
Defaults: N = 4, 8, 16;  3 instances each;  T_ramp = 10, 30, 100, 300, 1000;  n = 2000;  12 eps values
1e-12 .. 1e-1;  dt = 0.02.  45 configurations x 14 tasks = 630 tasks; a few minutes on 144 cores.
For slow ramps eps* can fall below ~1e-13, where double precision ends; such points are reported as
'below_range' and left out of the exponential fit.  Check the step size with a second run at --dt 0.01.

Usage (folder that holds wada_sb.py and jacobi_quick.py):
    python ms_quick.py --Ns 4 --n-inst 1 --T-ramps 30 100 --n 500 --out ms_smoke      # < 1 min
    python ms_quick.py --out ms_quick
    python ms_quick.py --dt 0.01 --out ms_dt001                                        # step-size check
Outputs: <out>/ms_summary.csv, <out>/ms_instances.json, <out>/ms_fe.json, <out>/ms_report.txt, <out>/ms_quick.png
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
from jacobi_quick import collapse_x50, fit_ell  # noqa: E402


# ----------------------------------------------------------------------------- instances
def make_instance(N, seed, args):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, N))
    J = np.triu(A, 1)
    J = J + J.T
    h = args.field * rng.normal(size=N)
    sigma = float(np.std(J[np.triu_indices(N, 1)]))
    c0 = args.xi * args.a0 / (sigma * math.sqrt(N))
    lam_max = float(np.linalg.eigvalsh(J)[-1])
    p_c = args.a0 - c0 * lam_max
    codes = np.arange(2 ** N)
    S = 1.0 - 2.0 * ((codes[:, None] >> np.arange(N)[None, :]) & 1)          # bit 1 -> s = -1
    E = -0.5 * np.einsum("ci,ij,cj->c", S, J, S) - S @ h
    E_gs = float(E.min())
    return dict(N=N, seed=seed, J=J, h=h, c0=c0, sigma=sigma, lam_max=lam_max, p_c=p_c,
                E=E, E_gs=E_gs, gs_codes=[int(c) for c in np.nonzero(np.isclose(E, E_gs))[0]],
                gap=float(np.sort(np.unique(np.round(E, 12)))[1] - E_gs) if np.unique(np.round(E, 12)).size > 1 else 0.0)


def codes_of(x, zero_field):
    """Spin code (bit i set if x_i < 0); without field, canonical representative of the Z2 pair (s_0 = +1)."""
    N = x.shape[1]
    bits = (x < 0).astype(np.int64)
    if zero_field:
        flip = bits[:, 0] == 1
        bits[flip] = 1 - bits[flip]
    return (bits << np.arange(N)[None, :]).sum(1)


# ----------------------------------------------------------------------------- integration
def integrate_ms(inst, args, T_ramp, dt, x0, y0, d0=None, eig_every=10):
    """aSB Verlet (x' = a0 y, y' = -dV/dx) and optionally its exact linearisation for one tangent vector d0
    (shape (n, 2N): dx then dy).  Returns final codes, x, Lambda, curvature integrals, last sign-change time."""
    a0, K, c0 = args.a0, args.K, inst["c0"]
    J = inst["J"]
    hf = inst["h"]
    p1 = args.p1
    T = T_ramp + args.T_hold
    pump = lambda t: p1 * min(t / T_ramp, 1.0)  # noqa: E731
    x = x0.copy()
    y = y0.copy()
    n, N = x.shape
    tang = d0 is not None
    if tang:
        dx = d0[:, :N].copy()
        dy = d0[:, N:].copy()
    i_tot = np.zeros(n)
    i_ric = np.zeros(n)
    sgn = np.sign(x)
    t_last = np.zeros(n)

    def force(x, p):
        return -(K * x * x + a0 - p) * x + c0 * (x @ J) + c0 * hf

    def hess_dot(x, p, v):
        return (3.0 * K * x * x + a0 - p) * v - c0 * (v @ J)

    p = pump(0.0)
    F = force(x, p)
    h = 0.5 * dt
    nsteps = int(math.ceil(T / dt - 1e-9))
    for s in range(1, nsteps + 1):
        t_new = s * dt
        if tang and (s - 1) % eig_every == 0:
            H = -c0 * np.broadcast_to(J, (n, N, N)).copy()
            ii = np.arange(N)
            H[:, ii, ii] += 3.0 * K * x * x + a0 - p
            ev = np.linalg.eigvalsh(H)
            i_tot += eig_every * dt * np.sqrt(a0 * np.maximum(0.0, -ev[:, 0]))
            i_ric += eig_every * dt * np.sqrt(a0 * np.maximum(0.0, -ev.mean(1)))
        if tang:
            dy = dy - h * hess_dot(x, p, dx)
        y = y + h * F
        x = x + dt * a0 * y
        if tang:
            dx = dx + dt * a0 * dy
        p = pump(t_new)
        F = force(x, p)
        y = y + h * F
        if tang:
            dy = dy - h * hess_dot(x, p, dx)
        sg = np.sign(x)
        ch = (sg != sgn).any(1)
        if ch.any():
            t_last[ch] = t_new
            sgn = sg
    zero_field = not np.any(hf)
    out = dict(codes=codes_of(x, zero_field), x=x, t_last=t_last, I_tot=i_tot, I_ricci_only=i_ric)
    if tang:
        out["lam"] = np.log(np.sqrt((dx ** 2).sum(1) + (dy ** 2).sum(1)) / np.sqrt((d0 ** 2).sum(1)))
        out["lam_x"] = np.log(np.sqrt((dx ** 2).sum(1)) / np.sqrt((d0 ** 2).sum(1)))   # position part only
    return out


def initial_conditions(n, N, L, seed):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-L, L, size=(n, N))
    y0 = rng.uniform(-L, L, size=(n, N))
    d0 = rng.normal(size=(n, 2 * N))
    d0 /= np.sqrt((d0 ** 2).sum(1))[:, None]
    return x0, y0, d0


def task(kind, key, N, inst_seed, T_ramp, dt, eps, ic_seed, args):
    t0 = time.time()
    inst = make_instance(N, inst_seed, args)
    x0, y0, d0 = initial_conditions(args.n, N, args.L, ic_seed)
    if kind == "jacobi":
        r = integrate_ms(inst, args, T_ramp, dt, x0, y0, d0=d0, eig_every=args.eig_every)
        r.pop("x")
    else:
        if kind == "eps":
            x0 = x0 + eps * d0[:, :N]
            y0 = y0 + eps * d0[:, N:]
        r = integrate_ms(inst, args, T_ramp, dt, x0, y0)
        r = dict(codes=r["codes"])
    return kind, key, eps, r, time.time() - t0


# ----------------------------------------------------------------------------- assembly
def assemble(key, inst, T_ramp, dt, args, jac, base, epsd, seconds):
    E = inst["E"]
    codes = base["codes"]
    gs = set(inst["gs_codes"])
    zero_field = not np.any(inst["h"])
    if zero_field:   # canonical representatives of the ground-state pair
        N = inst["N"]
        canon = set()
        for c in gs:
            bits = (c >> np.arange(N)) & 1
            if bits[0] == 1:
                bits = 1 - bits
            canon.add(int((bits << np.arange(N)).sum()))
        gs = canon
    p_gs = float(np.mean([c in gs for c in codes]))
    e_mean = float(np.mean(E[codes]) - inst["E_gs"])
    agreeA = float((jac["codes"] == codes).mean())
    eps_list = np.array(sorted(epsd.keys()))
    flips, rows_f = [], []
    for e in eps_list:
        fl = (epsd[e]["codes"] != codes).astype(float)
        flips.append(fl)
        rows_f.append(dict(eps=float(e), n_pairs=int(fl.size), n_diff=int(fl.sum()), f=float(fl.mean())))
    flips = np.array(flips)
    lam = jac["lam"]
    It, Ir = jac["I_tot"], jac["I_ricci_only"]
    T = T_ramp + args.T_hold
    p_last = np.array([args.p1 * min(t / T_ramp, 1.0) for t in jac["t_last"]])
    try:
        from scipy.stats import spearmanr
        rho = float(spearmanr(lam, It).correlation)
    except Exception:
        rho = None
    em = W.eps_at_f(rows_f, 0.1)
    out = dict(N=inst["N"], inst_seed=inst["seed"], T_ramp=T_ramp, dt=dt, n=int(codes.size), cpu_seconds=seconds,
               c0=inst["c0"], p_c=inst["p_c"], gap=inst["gap"], n_gs=len(inst["gs_codes"]),
               p_gs=p_gs, p_gs_se=math.sqrt(max(p_gs * (1 - p_gs), 1e-12) / codes.size), E_excess_mean=e_mean,
               n_distinct_outcomes=int(np.unique(codes).size),
               label_agree_tangent_vs_plain=agreeA,
               lam_p50=float(np.percentile(lam, 50)), lam_p90=float(np.percentile(lam, 90)),
               I_tot_mean=float(It.mean()), I_ricci_only_mean=float(Ir.mean()),
               weyl_share=float(1.0 - Ir.sum() / max(It.sum(), 1e-300)), spearman_lambda_vs_Itot=rho,
               median_p_at_last_flip=float(np.median(p_last)),
               frac_decided_before_pc=float(np.mean(p_last < inst["p_c"])),
               median_t_last_over_T=float(np.median(jac["t_last"]) / T),
               eps_star_meas=em.get("value"), eps_star_meas_status=em.get("status"))
    return out, dict(eps=eps_list, flips=flips, lam=lam, rows_f=rows_f)


def main():
    ap = argparse.ArgumentParser(description="multi-spin aSB quick test of the geometric sensitivity law")
    ap.add_argument("--Ns", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--n-inst", type=int, default=3)
    ap.add_argument("--T-ramps", type=float, nargs="+", default=[10, 30, 100, 300, 1000])
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--L", type=float, default=0.1, help="initial x and y uniform in [-L, L]")
    ap.add_argument("--a0", type=float, default=1.0)
    ap.add_argument("--K", type=float, default=1.0)
    ap.add_argument("--xi", type=float, default=0.35, help="c0 = xi a0 / (sigma_J sqrt(N))")
    ap.add_argument("--p1", type=float, default=1.5)
    ap.add_argument("--field", type=float, default=0.0, help="std of random local fields h_i (0 = Z2 symmetric)")
    ap.add_argument("--T-hold", type=float, default=50.0)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--eig-every", type=int, default=10, help="steps between curvature eigen-decompositions")
    ap.add_argument("--eps-min", type=float, default=1e-12)
    ap.add_argument("--eps-max", type=float, default=1e-1)
    ap.add_argument("--eps-n", type=int, default=12)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="ms_quick")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    nw = a.workers or (os.cpu_count() or 1)
    t_wall = time.time()

    insts = []
    for N in a.Ns:
        for k in range(a.n_inst):
            insts.append((N, a.seed + 100 * N + k))
    info = []
    for N, sd in insts:
        I = make_instance(N, sd, a)
        info.append(dict(N=N, seed=sd, c0=I["c0"], p_c=I["p_c"], lam_max=I["lam_max"], E_gs=I["E_gs"],
                         n_gs=len(I["gs_codes"]), gap=I["gap"], J=I["J"], h=I["h"]))
        W.log(f"instance N={N} seed={sd}: p_c = {I['p_c']:.3f}, ground states = {len(I['gs_codes'])}, "
              f"gap = {I['gap']:.4f}")
    with open(os.path.join(a.out, "ms_instances.json"), "w", encoding="utf-8") as fh:
        json.dump(W._jsonable(info), fh, indent=1)

    eps_list = [float(e) for e in np.geomspace(a.eps_min, a.eps_max, a.eps_n)]
    combos = [(N, sd, tr, a.dt) for (N, sd) in insts for tr in a.T_ramps]
    jobs = []
    for ci, (N, sd, tr, dt) in enumerate(combos):
        ic = a.seed + 7 * sd          # same initial conditions for all ramps of one instance
        jobs.append(("jacobi", ci, N, sd, tr, dt, None, ic))
        jobs.append(("base", ci, N, sd, tr, dt, None, ic))
        for e in eps_list:
            jobs.append(("eps", ci, N, sd, tr, dt, e, ic))
    jobs.sort(key=lambda j: -(j[4] + a.T_hold) / j[5] * j[2] * (3.0 if j[0] == "jacobi" else 1.0))
    nwk = max(1, min(nw, len(jobs)))
    W.log(f"{len(combos)} configurations, {len(jobs)} tasks, {nwk} workers, n = {a.n}")
    got = {ci: dict(jac=None, base=None, eps={}, sec=0.0) for ci in range(len(combos))}
    with ProcessPoolExecutor(max_workers=nwk) as ex:
        futs = [ex.submit(task, *j, a) for j in jobs]
        done = 0
        for fu in as_completed(futs):
            kind, ci, e, r, sec = fu.result()
            got[ci]["sec"] += sec
            if kind == "jacobi":
                got[ci]["jac"] = r
            elif kind == "base":
                got[ci]["base"] = r
            else:
                got[ci]["eps"][e] = r
            done += 1
            if done % 20 == 0 or done == len(jobs):
                W.log(f"  {done}/{len(jobs)} tasks ({time.time() - t_wall:.0f}s)")
    results = []
    for ci, (N, sd, tr, dt) in enumerate(combos):
        inst = make_instance(N, sd, a)
        g = got[ci]
        results.append(assemble(ci, inst, tr, dt, a, g["jac"], g["base"], g["eps"], g["sec"]))

    # ---- B: collapse
    bins = np.linspace(-30.0, 15.0, 91)
    for (o, d) in results:
        c, fr, cnt, x50 = collapse_x50(d["lam"], d["eps"], d["flips"], bins)
        o["x50_collapse"] = x50
        d["coll"] = (c, fr)
    # ---- C: one ell
    le, err = fit_ell(results)
    for (o, d) in results:
        lam = d["lam"][np.isfinite(d["lam"])]
        rows_p = [dict(eps=float(e), f=float((lam > le - math.log(e)).mean())) for e in np.geomspace(1e-20, 1.0, 201)]
        ep = W.eps_at_f(rows_p, 0.1)
        o["ln_ell_fit"] = le
        o["eps_star_pred"] = ep.get("value")
        o["ln_pred_minus_meas"] = (math.log(o["eps_star_pred"]) - math.log(o["eps_star_meas"])
                                   if o["eps_star_pred"] and o["eps_star_meas"] else None)
    summ = [o for (o, _) in results]
    # ---- L: exponential law per instance
    law = []
    for N, sd in insts:
        sel = sorted([o for o in summ if o["inst_seed"] == sd and o["eps_star_meas"]], key=lambda o: o["T_ramp"])
        if len(sel) >= 3:
            T = np.array([o["T_ramp"] for o in sel])
            yv = np.log([o["eps_star_meas"] for o in sel])
            A = np.vstack([T, np.ones_like(T)]).T
            coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
            yh = A @ coef
            r2 = 1 - ((yv - yh) ** 2).sum() / max(((yv - yv.mean()) ** 2).sum(), 1e-300)
            law.append(dict(N=N, seed=sd, lambda_eff=float(-coef[0]), intercept=float(coef[1]), r2=float(r2),
                            n_points=int(T.size)))

    keys = []
    for o in summ:
        for k in o:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(a.out, "ms_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(summ)
    with open(os.path.join(a.out, "ms_fe.json"), "w", encoding="utf-8") as fh:
        json.dump(W._jsonable(dict(law=law, configs=[dict(N=o["N"], seed=o["inst_seed"], T_ramp=o["T_ramp"],
                                                            rows_f=d["rows_f"]) for (o, d) in results])), fh, indent=1)

    # ---- report
    fmt = lambda v, f="{:.3f}": "  -  " if v is None else f.format(v)  # noqa: E731
    L = [f"ms_quick (aSB, SK instances)  ln(ell) fitted = {le:.3f}  (mean squared log error {err:.3f})",
         "N  seed  T_ramp | p_c    p_last  before_pc | p_gs +- se  E_exc  #out | Lam50 Lam90 I_tot weyl | "
         "ln eps* meas pred | x50"]
    for o in summ:
        lm = math.log(o["eps_star_meas"]) if o["eps_star_meas"] else None
        lp = math.log(o["eps_star_pred"]) if o["eps_star_pred"] else None
        L.append(f"{o['N']:2d} {o['inst_seed']:5d} {o['T_ramp']:6g} | {o['p_c']:+.3f} {o['median_p_at_last_flip']:+.3f} "
                 f"{o['frac_decided_before_pc']:.2f} | {o['p_gs']:.3f} +- {o['p_gs_se']:.3f} {o['E_excess_mean']:.3f} "
                 f"{o['n_distinct_outcomes']:4d} | {o['lam_p50']:5.2f} {o['lam_p90']:5.2f} {o['I_tot_mean']:5.2f} "
                 f"{o['weyl_share']:.3f} | {fmt(lm, '{:7.2f}')} {fmt(lp, '{:7.2f}')} | {fmt(o['x50_collapse'], '{:6.2f}')}")
    lnm = [math.log(o["eps_star_meas"]) for o in summ if o["eps_star_meas"]]
    x50s = [o["x50_collapse"] for o in summ if o["x50_collapse"] is not None]
    L.append("")
    if len(lnm) >= 2 and len(x50s) >= 2:
        sp_e, sp_x = max(lnm) - min(lnm), max(x50s) - min(x50s)
        L.append(f"B  collapse: spread ln eps* = {sp_e:.2f}, spread x50 = {sp_x:.2f}, ratio = {sp_x / max(sp_e, 1e-9):.2f}"
                 "  (pass if < 0.2)")
    diffs = [abs(o["ln_pred_minus_meas"]) for o in summ if o["ln_pred_minus_meas"] is not None]
    if diffs:
        L.append(f"C  one-parameter prediction: max |ln pred - ln meas| = {max(diffs):.2f}  (pass if < 1)")
    for r in law:
        L.append(f"L  N={r['N']} seed={r['seed']}: ln eps* = {r['intercept']:.2f} - {r['lambda_eff']:.4f} T_ramp  "
                 f"(R^2 = {r['r2']:.3f}, {r['n_points']} points)")
    statuses = sorted(set(o["eps_star_meas_status"] for o in summ))
    L.append(f"eps* status values: {statuses}  ('below_range' means eps* < eps_min: lower --eps-min)")
    L.append("P  p_gs vs T_ramp per instance: see table (does a slower pump raise the success probability while the "
             "outcome becomes exponentially sensitive?)")
    L.append("T  p_last = pump value at the last sign change (median); before_pc = share decided before the origin "
             "loses stability (p < p_c).")
    rep = "\n".join(L)
    print(rep)
    with open(os.path.join(a.out, "ms_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(rep + "\n")

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(10, 8), dpi=140)
    for (o, d) in results:
        c, fr = d["coll"]
        axs[0, 0].plot(c, fr, "-", lw=0.9, label=f"N{o['N']} s{o['inst_seed']} Tr{o['T_ramp']:g}")
    axs[0, 0].set_xlabel("Lambda_i + ln eps")
    axs[0, 0].set_ylabel("flip fraction")
    axs[0, 0].set_title("B: collapse", fontsize=9)
    axs[0, 0].legend(fontsize=4, ncol=2)
    xm = [math.log(o["eps_star_meas"]) for o in summ if o["eps_star_meas"] and o["eps_star_pred"]]
    xp = [math.log(o["eps_star_pred"]) for o in summ if o["eps_star_meas"] and o["eps_star_pred"]]
    axs[0, 1].plot(xm, xp, "o")
    if xm:
        lo, hi = min(xm + xp) - 1, max(xm + xp) + 1
        axs[0, 1].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    axs[0, 1].set_xlabel("ln eps* measured")
    axs[0, 1].set_ylabel("ln eps* predicted (one ell)")
    axs[0, 1].set_title("C: one-parameter prediction", fontsize=9)
    for N, sd in insts:
        sel = sorted([o for o in summ if o["inst_seed"] == sd], key=lambda o: o["T_ramp"])
        T = [o["T_ramp"] for o in sel]
        l0, = axs[1, 0].plot(T, [math.log(o["eps_star_meas"]) if o["eps_star_meas"] else np.nan for o in sel], "o-",
                             label=f"N{N} s{sd}")
        axs[1, 1].plot(T, [o["p_gs"] for o in sel], "o-", color=l0.get_color(), label=f"N{N} s{sd}")
    axs[1, 0].set_xlabel("T_ramp")
    axs[1, 0].set_ylabel("ln eps*")
    axs[1, 0].set_title("L: exponential law (straight line = exp(-lambda T_ramp))", fontsize=9)
    axs[1, 0].legend(fontsize=5)
    axs[1, 1].set_xscale("log")
    axs[1, 1].set_xlabel("T_ramp")
    axs[1, 1].set_ylabel("p_gs")
    axs[1, 1].set_title("P: success probability", fontsize=9)
    axs[1, 1].legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "ms_quick.png"))
    plt.close(fig)
    W.log(f"done in {time.time() - t_wall:.0f}s wall time -> {a.out}/")


if __name__ == "__main__":
    main()
