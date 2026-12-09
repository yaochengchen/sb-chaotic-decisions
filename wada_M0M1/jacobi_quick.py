#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
jacobi_quick.py -- quick geometric test (minutes): does geodesic deviation (Jacobi field) explain the
sensitivity of the SB decision under a pump ramp, and which part of the curvature drives it?

Geometry.  Each trajectory is a null geodesic of the pp-wave ds^2 = dx^2 + dy^2 - 2 du dv - 2 U du^2.
A neighbouring geodesic obeys the Jacobi / geodesic-deviation equation  xi'' = -Hess U(x(t), t) xi,
and Hess U is the curvature component R_{u i u j}.  Split it as
    Hess U = hR * I + S,   hR = (trace)/2  (Ricci part: pump mu and the isotropic part of kappa|z|^P),
                           s  = |S|        (Weyl part: tidal shear from gamma Re(z^K) and the anisotropic
                                            part of kappa|z|^P).
Eigenvalues hR -/+ s.  Local defocusing rate sigma = sqrt(max(0, s - hR)).
    I_tot        = integral of sigma dt                         (geometric instability, both parts)
    I_ricci_only = integral of sqrt(max(0, -hR)) dt             (what the Ricci part alone would give)
    weyl_share   = 1 - I_ricci_only / I_tot                     (part of the instability that needs Weyl)

Tests (M2: mu0 -> mu1 linear ramp, origin_p family, same holes as wada_sb.py):
  A  sanity: labels of the tangent integrator == labels of wada_sb.integrate (same Verlet scheme).
  B  per-trajectory collapse: perturb each initial momentum by eps along the SAME direction as the initial
     Jacobi vector. Lambda_i uses the norm of delta=(xi,xi_dot), initially (0,e_hat).
     If this linearised amplification controls the outcome,
     the flip probability depends only on x = Lambda_i + ln(eps), for every T_ramp and gamma.
     Check: spread of x50 (flip probability 1/2) across configs << spread of ln eps* across configs.
  C  global prediction: f_pred(eps) = P(Lambda > ln(ell) - ln eps) with ONE fitted ell for all configs;
     compare eps*(f = 0.1) predicted vs measured.
  D  attribution: weyl_share, I_tot, mu at exit, versus T_ramp and gamma.

Default configs: gamma = 0.5 with T_ramp = 10, 30, 100, 300; gamma = 0.35 and 0.7 with T_ramp = 30, 100.
n = 2000 trajectories each, 10 eps values 1e-10 .. 1e-1.

Parallelism: every config is split into independent tasks (1 Jacobi integration + 1 base run + 1 run per eps),
all run at once in a process pool (--workers, default = number of CPUs, capped at the number of tasks).
8 configs x 12 tasks = 96 tasks, so on a many-core machine the wall time is about one integration of the
slowest config (T_ramp = 300): a few minutes.  numpy only (one thread per process); a GPU does not help at
these sizes (a few thousand trajectories per call are dominated by kernel-launch overhead).
Note: T_ramp = 300 at dt = 4e-3 was numerically marginal in runs_v2 (dt/2 agreement 0.88); read its row with
care, or add  --configs 0.5:300:0.002  to repeat it with dt = 2e-3.

Usage (folder that holds wada_sb.py):
    python jacobi_quick.py --n 1000 --configs 0.5:30 0.5:100 --out jq_smoke   # smoke test, < 1 min
    python jacobi_quick.py --out jacobi_quick                                 # default test
    python jacobi_quick.py --n 10000 --configs 0.5:10 0.5:30 0.5:100 0.5:300 0.5:300:0.002 \
        0.35:30 0.35:100 0.7:30 0.7:100 --out jacobi_n1e4                     # more statistics, 108 tasks
Outputs: <out>/jacobi_summary.csv, <out>/jacobi_collapse.csv, <out>/jacobi_fe.json, <out>/jacobi_report.txt,
         <out>/jacobi_quick.png, <out>/jacobi_config_*.npz (lossless per-trajectory caches).
 --fit-configs 0.5:10 0.5:30 selects training configurations only.
 --load-results <cached_directory> performs analysis without running trajectories.
 A selector may include K:P:gamma:Tr[:dt]; '*' is a wildcard for one field.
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


# ----------------------------------------------------------------------------- curvature
def hess_U(model, x, y, mu):
    """Analytic Hessian of U = gamma Re(z^K) + kappa |z|^P / P - mu |z|^2 / 2 - h.x  at pump value mu."""
    K, g = model.K, model.gamma
    c = g * K * (K - 1)
    if K - 2 >= 1:
        a, b = W.Model.zpow(x, y, K - 2)
    else:
        a, b = np.ones_like(x), np.zeros_like(x)
    hxx = c * a
    hyy = -c * a
    hxy = -c * b
    if model.kappa != 0.0:
        r2 = x * x + y * y
        P = model.P
        c1 = model.kappa * r2 ** (0.5 * (P - 2.0))
        if P >= 4.0:
            c2 = model.kappa * (P - 2.0) * r2 ** (0.5 * (P - 4.0))
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                c2 = np.where(r2 > 0, model.kappa * (P - 2.0) * r2 ** (0.5 * (P - 4.0)), 0.0)
        hxx = hxx + c1 + c2 * x * x
        hyy = hyy + c1 + c2 * y * y
        hxy = hxy + c2 * x * y
    hxx = hxx - mu
    hyy = hyy - mu
    return hxx, hxy, hyy


def ricci_weyl(hxx, hxy, hyy):
    hR = 0.5 * (hxx + hyy)
    s = np.sqrt((0.5 * (hxx - hyy)) ** 2 + hxy ** 2)
    return hR, s


# ----------------------------------------------------------------------------- tangent integration
def integrate_tangent(model, exitf, x0, y0, px0, py0, d0, T, dt, n_trace=3):
    """Velocity Verlet identical to wada_sb.integrate, plus its exact linearisation for one tangent vector
    d0 = (dx, dy, dpx, dpy) per trajectory.  Returns labels, exit times, Lambda, I_tot, I_ricci_only,
    I_weyl_driven (time with hR > 0 and s > hR), mu at exit, and a few traces (t, hR, s)."""
    be = W.Backend("numpy")
    n = x0.size
    labels = np.full(n, W.LAB_UNRESOLVED, dtype=np.int64)
    tesc = np.full(n, np.inf)
    lam = np.full(n, np.nan)
    i_tot = np.zeros(n)
    i_ric = np.zeros(n)
    i_wdr = np.zeros(n)
    mu_exit = np.full(n, np.nan)
    x, y, px, py = x0.copy(), y0.copy(), px0.copy(), py0.copy()
    dx, dy, dpx, dpy = (d0[:, 0].copy(), d0[:, 1].copy(), d0[:, 2].copy(), d0[:, 3].copy())
    nrm0 = np.sqrt((d0 ** 2).sum(1))
    idx = np.arange(n)
    traces = {int(i): dict(t=[], hR=[], s=[], mu=[]) for i in range(min(n_trace, n))}

    def finish(hit, t):
        g = idx[hit]
        labels[g] = lab[hit]
        tesc[g] = t
        nr = np.sqrt(dx[hit] ** 2 + dy[hit] ** 2 + dpx[hit] ** 2 + dpy[hit] ** 2)
        lam[g] = np.log(nr / nrm0[g])
        mu_exit[g] = model.mu_at(t)

    lab = exitf(be, x, y, 0.0)
    hit = lab != W.LAB_UNRESOLVED
    if hit.any():
        finish(hit, 0.0)
        keep = ~hit
        x, y, px, py, dx, dy, dpx, dpy, idx = (a[keep] for a in (x, y, px, py, dx, dy, dpx, dpy, idx))
    mu = model.mu_at(0.0)
    fx, fy = model.force(x, y, 0.0)
    hxx, hxy, hyy = hess_U(model, x, y, mu)
    h = 0.5 * dt
    nsteps = int(math.ceil(T / dt - 1e-9))
    for s_ in range(1, nsteps + 1):
        if idx.size == 0:
            break
        t_new = s_ * dt
        # geometric integrals with the curvature at the start of the step
        hR, sw = ricci_weyl(hxx, hxy, hyy)
        sig = np.sqrt(np.maximum(0.0, sw - hR))
        i_tot[idx] += dt * sig
        i_ric[idx] += dt * np.sqrt(np.maximum(0.0, -hR))
        i_wdr[idx] += dt * np.where(hR > 0, sig, 0.0)
        for k, tr in traces.items():
            pos = np.nonzero(idx == k)[0]
            if pos.size and (s_ % 25 == 1):
                j = int(pos[0])
                tr["t"].append((s_ - 1) * dt)
                tr["hR"].append(float(hR[j]))
                tr["s"].append(float(sw[j]))
                tr["mu"].append(float(mu))
        # Verlet + linearisation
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
        lab = exitf(be, x, y, t_new)
        hit = lab != W.LAB_UNRESOLVED
        if hit.any():
            finish(hit, t_new)
            keep = ~hit
            x, y, px, py, dx, dy, dpx, dpy, idx, fx, fy, hxx, hxy, hyy = (
                a[keep] for a in (x, y, px, py, dx, dy, dpx, dpy, idx, fx, fy, hxx, hxy, hyy))
    if idx.size:   # unresolved at T
        nr = np.sqrt(dx ** 2 + dy ** 2 + dpx ** 2 + dpy ** 2)
        lam[idx] = np.log(nr / nrm0[idx])
    return dict(labels=labels, tesc=tesc, lam=lam, I_tot=i_tot, I_ricci_only=i_ric, I_weyl_driven=i_wdr,
                mu_exit=mu_exit, traces=traces)


# ----------------------------------------------------------------------------- one configuration
def build(gamma, T_ramp, args):
    ramp = W.PumpRamp(args.mu0, args.mu1, T_ramp, "linear")
    model = W.Model(args.K, gamma, args.kappa, args.P, args.mu0, 0.0, 0.0, schedule=ramp)
    final = model.frozen_copy(args.mu1)
    land = W.analyze_landscape(final, args.hole_frac)
    if len(land["minima"]) != args.K:
        raise SystemExit(f"gamma={gamma}: found {len(land['minima'])} minima, expected {args.K}")
    rmax = max(c["r"] for c in land["minima"])
    exitf = W.HoleExit([(c["x"], c["y"]) for c in land["minima"]], land["hole_radii"], 20.0 * max(1.0, rmax))
    return model, exitf, land


def initial_conditions(n, L, seed):
    """Same initial momenta p and perturbation angles th for every task of one config."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(-L, L, size=(n, 2))
    th = rng.uniform(0.0, W.TWO_PI, size=n)
    return p, th


def task(kind, ci, gamma, T_ramp, dt, eps, seed, args):
    """One independent piece of work (runs in a worker process).
    kind = 'jacobi' (tangent integration), 'base' (unperturbed labels) or 'eps' (perturbed labels)."""
    t0 = time.time()
    model, exitf, land = build(gamma, T_ramp, args)
    T = T_ramp + args.T_hold
    n = args.n
    p, th = initial_conditions(n, args.L, seed)
    x0 = np.zeros(n)
    y0 = np.zeros(n)
    if kind == "jacobi":
        d0 = np.stack([np.zeros(n), np.zeros(n), np.cos(th), np.sin(th)], axis=1)
        tg = integrate_tangent(model, exitf, x0, y0, p[:, 0], p[:, 1], d0, T, dt)
        tg["land"] = dict(U_min=land["U_min"], U_saddle=land["U_saddle"], barrier=land["barrier"])
        return kind, ci, eps, tg, time.time() - t0
    be = W.Backend("numpy")
    px0 = p[:, 0] if kind == "base" else p[:, 0] + eps * np.cos(th)
    py0 = p[:, 1] if kind == "base" else p[:, 1] + eps * np.sin(th)
    lab, _, _ = W.integrate_chunked(be, model, exitf, x0, y0, px0, py0, T, dt, 1_000_000)
    return kind, ci, eps, lab, time.time() - t0


def assemble_config(gamma, T_ramp, dt, args, tg, lab0, eps_labels, seconds):
    """Combine the tasks of one config into the summary row and the arrays used by tests B and C."""
    n = args.n
    okA = (lab0 >= 0) & (tg["labels"] >= 0)
    agreeA = float((lab0[okA] == tg["labels"][okA]).mean()) if okA.any() else None
    eps_list = np.array(sorted(eps_labels.keys()))
    flips = []
    rows_f = []
    for eps in eps_list:
        l1 = eps_labels[eps]
        ok = (lab0 >= 0) & (l1 >= 0)
        fl = np.where(ok, (l1 != lab0).astype(float), np.nan)
        flips.append(fl)
        nd = int(np.nansum(fl))
        rows_f.append(dict(eps=float(eps), n_pairs=int(ok.sum()), n_diff=nd, f=float(nd / max(int(ok.sum()), 1))))
    flips = np.array(flips)                     # (n_eps, n)
    land = tg["land"]
    lam = tg["lam"]
    It, Ir, Iw = tg["I_tot"], tg["I_ricci_only"], tg["I_weyl_driven"]
    good = np.isfinite(lam) & np.isfinite(tg["tesc"])
    try:
        from scipy.stats import spearmanr
        rho_lam_I = float(spearmanr(lam[good], It[good]).correlation) if good.sum() > 10 else None
    except Exception:
        rho_lam_I = None
    eps_meas = W.eps_at_f(rows_f, 0.1)
    out = dict(gamma=gamma, T_ramp=T_ramp, dt=dt, n=n, cpu_seconds=seconds,
               U_min=land["U_min"], U_saddle=land["U_saddle"], barrier=land["barrier"],
               label_agree_tangent_vs_integrate=agreeA,
               unresolved=float((tg["labels"] == W.LAB_UNRESOLVED).mean()),
               median_exit_time=float(np.median(tg["tesc"][good])) if good.any() else None,
               median_mu_at_exit=float(np.nanmedian(tg["mu_exit"])),
               lam_p50=float(np.nanpercentile(lam, 50)), lam_p90=float(np.nanpercentile(lam, 90)),
               lam_p99=float(np.nanpercentile(lam, 99)),
               I_tot_mean=float(np.mean(It[good])), I_ricci_only_mean=float(np.mean(Ir[good])),
               I_weyl_driven_mean=float(np.mean(Iw[good])),
               weyl_share=float(1.0 - np.sum(Ir[good]) / max(np.sum(It[good]), 1e-300)),
               spearman_lambda_vs_Itot=rho_lam_I,
               eps_star_meas=eps_meas.get("value"), eps_star_meas_status=eps_meas.get("status"))
    W.log(f"config gamma={gamma:g} T_ramp={T_ramp:g} dt={dt:g}: Lambda p50/p90 = "
          f"{out['lam_p50']:.2f}/{out['lam_p90']:.2f}, weyl_share = {out['weyl_share']:.3f}, "
          f"eps* = {out['eps_star_meas']}, label agreement A = {agreeA}")
    return out, dict(eps=eps_list, flips=flips, lam=lam, rows_f=rows_f, traces=tg["traces"])


# ----------------------------------------------------------------------------- analysis
def collapse_x50(lam, eps_list, flips, bins):
    xs = (lam[None, :] + np.log(eps_list)[:, None]).ravel()
    fl = flips.ravel()
    ok = np.isfinite(xs) & np.isfinite(fl)
    xs, fl = xs[ok], fl[ok]
    centers, frac, cnt = [], [], []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (xs >= a) & (xs < b)
        if m.sum() >= 20:
            centers.append(0.5 * (a + b))
            frac.append(float(fl[m].mean()))
            cnt.append(int(m.sum()))
    x50 = None
    for i in range(1, len(frac)):
        if frac[i - 1] < 0.5 <= frac[i]:
            w = (0.5 - frac[i - 1]) / (frac[i] - frac[i - 1])
            x50 = centers[i - 1] + w * (centers[i] - centers[i - 1])
            break
    return centers, frac, cnt, x50


def config_matches(o, selectors):
    """Selectors are gamma:Tr[:dt], optionally prefixed K:P; '*' matches any field."""
    if selectors is None:
        return True
    for selector in selectors:
        fields = selector.split(":")
        keys = ["gamma", "T_ramp", "dt"] if len(fields) <= 3 else ["K", "P", "gamma", "T_ramp", "dt"]
        if len(fields) not in (2, 3, 4, 5):
            raise ValueError(f"invalid configuration selector: {selector}")
        if all(v == "*" or math.isclose(float(o[k]), float(v), rel_tol=1e-10, abs_tol=1e-12)
               for k, v in zip(keys, fields)):
            return True
    return False


def fit_ell(results, fit_configs=None):
    """Fit the full f(eps) curve on training configurations only; never use held-out outcomes."""
    training = [(o, d) for o, d in results if config_matches(o, fit_configs)]
    if not training:
        raise ValueError("--fit-configs matched no configurations")
    grid = np.linspace(-15.0, 10.0, 501)
    best, best_err = None, np.inf
    for le in grid:
        err, m = 0.0, 0
        for (_, d) in training:
            lam = d["lam"][np.isfinite(d["lam"])]
            for r in d["rows_f"]:
                if 0.01 <= r["f"] <= 0.6 and r["n_diff"] >= 5:
                    fp = float((lam > le - math.log(r["eps"])).mean())
                    fp = max(fp, 0.5 / max(lam.size, 1))
                    err += (math.log(fp) - math.log(r["f"])) ** 2
                    m += 1
        if m and err / m < best_err:
            best, best_err = le, err / m
    if best is None:
        raise ValueError("training configurations contain no usable f(eps) observations")
    return best, best_err


def save_config(path, o, d):
    """Portable, pickle-free cache including the paired outcomes needed for future refits."""
    meta = dict(schema=1, summary=o, rows_f=d["rows_f"], traces=d.get("traces", {}))
    np.savez_compressed(path, metadata=json.dumps(W._jsonable(meta)),
                        lam=d["lam"], eps=d["eps"], flips=d["flips"])


def load_configs(directories):
    results = []
    for directory in directories:
        from pathlib import Path
        paths = sorted(Path(directory).glob("jacobi_config_*.npz"))
        if not paths:
            raise ValueError(f"no saved per-configuration arrays in {directory}; old summary tables cannot recover them")
        for path in paths:
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["metadata"]))
                d = dict(lam=z["lam"].copy(), eps=z["eps"].copy(), flips=z["flips"].copy(),
                         rows_f=meta["rows_f"], traces=meta["traces"])
            results.append((meta["summary"], d))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--configs", nargs="+",
                    default=["0.5:10", "0.5:30", "0.5:100", "0.5:300", "0.35:30", "0.35:100", "0.7:30", "0.7:100"],
                    help="gamma:T_ramp[:dt] entries")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--L", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--P", type=float, default=4.0)
    ap.add_argument("--mu0", type=float, default=-1.0)
    ap.add_argument("--mu1", type=float, default=0.5)
    ap.add_argument("--T-hold", type=float, default=200.0)
    ap.add_argument("--dt", type=float, default=4e-3)
    ap.add_argument("--hole-frac", type=float, default=0.3)
    ap.add_argument("--eps-min", type=float, default=1e-10)
    ap.add_argument("--eps-max", type=float, default=1e-1)
    ap.add_argument("--eps-n", type=int, default=10)
    ap.add_argument("--workers", type=int, default=None,
                    help="worker processes (default: number of CPUs, capped at the number of tasks)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--fit-configs", nargs="+", help="training selectors gamma:Tr[:dt] or K:P:gamma:Tr[:dt]; '*' allowed")
    ap.add_argument("--load-results", nargs="+", help="refit saved arrays from these directories without simulations")
    ap.add_argument("--ln-ell", type=float, help="use a previously trained log length without refitting")
    ap.add_argument("--no-plot", action="store_true", help="write data and report without importing matplotlib")
    ap.add_argument("--cache-only", action="store_true", help="save trajectory caches; defer all calibration to collector")
    ap.add_argument("--out", default="jacobi_quick")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfgs = []
    for c in a.configs:
        parts = c.split(":")
        g, tr = float(parts[0]), float(parts[1])
        dt = float(parts[2]) if len(parts) > 2 else a.dt
        cfgs.append((g, tr, dt))

    if a.fit_configs and not a.load_results and a.ln_ell is None:
        if not any(config_matches(dict(K=a.K, P=a.P, gamma=g, T_ramp=tr, dt=dt), a.fit_configs)
                   for g, tr, dt in cfgs):
            ap.error("--fit-configs matched no configurations; no simulations started")

    eps_list = [float(e) for e in np.geomspace(a.eps_min, a.eps_max, a.eps_n)]
    jobs = []
    for ci, (g, tr, dt) in enumerate(cfgs):
        seed = a.seed + 1000 * ci
        jobs.append(("jacobi", ci, g, tr, dt, None, seed))
        jobs.append(("base", ci, g, tr, dt, None, seed))
        for e in eps_list:
            jobs.append(("eps", ci, g, tr, dt, e, seed))
    nw = a.workers or (os.cpu_count() or 1)
    nw = max(1, min(nw, len(jobs)))
    # slowest first (long ramps, small dt, Jacobi tasks) so the pool finishes evenly
    jobs.sort(key=lambda j: -((j[3] + a.T_hold) / j[4]) * (1.5 if j[0] == "jacobi" else 1.0))
    W.log(f"{len(cfgs)} configs, {len(jobs)} tasks, {nw} worker processes, n = {a.n}")
    got = {ci: dict(jacobi=None, base=None, eps={}, sec=0.0) for ci in range(len(cfgs))}
    t_wall = time.time()
    with ProcessPoolExecutor(max_workers=nw) as ex:
        if a.load_results:
            jobs = []
        futs = [ex.submit(task, j[0], j[1], j[2], j[3], j[4], j[5], j[6], a) for j in jobs]
        done = 0
        for fu in as_completed(futs):
            kind, ci, e, res, sec = fu.result()
            got[ci]["sec"] += sec
            if kind == "jacobi":
                got[ci]["jacobi"] = res
            elif kind == "base":
                got[ci]["base"] = res
            else:
                got[ci]["eps"][e] = res
            done += 1
            if done % 10 == 0 or done == len(jobs):
                W.log(f"  {done}/{len(jobs)} tasks done ({time.time() - t_wall:.0f}s)")
    results = load_configs(a.load_results) if a.load_results else []
    for ci, (g, tr, dt) in enumerate([] if a.load_results else cfgs):
        r = got[ci]
        o, d = assemble_config(g, tr, dt, a, r["jacobi"], r["base"], r["eps"], r["sec"])
        o.update(K=a.K, P=a.P, kappa=a.kappa, mu0=a.mu0, mu1=a.mu1,
                 L=a.L, seed=a.seed + 1000 * ci, T_hold=a.T_hold, hole_frac=a.hole_frac)
        results.append((o, d))
        save_config(os.path.join(a.out, f"jacobi_config_{ci:03d}.npz"), o, d)
    W.log(f"all tasks finished in {time.time() - t_wall:.0f}s wall time")

    if a.cache_only:
        W.log("cache-only: no length calibration or sensitivity prediction performed")
        return

    # ---- B: collapse
    bins = np.linspace(-25.0, 15.0, 81)
    coll_rows = []
    for (o, d) in results:
        c, fr, cnt, x50 = collapse_x50(d["lam"], d["eps"], d["flips"], bins)
        o["x50_collapse"] = x50
        for xc, fv, nv in zip(c, fr, cnt):
            coll_rows.append(dict(gamma=o["gamma"], T_ramp=o["T_ramp"], dt=o["dt"], x=xc, flip_frac=fv, n=nv))
        d["coll"] = (c, fr)
    # ---- C: one ell for all
    le, err = fit_ell(results, a.fit_configs) if a.ln_ell is None else (a.ln_ell, None)
    for (o, d) in results:
        o["fit_role"] = "external_calibration" if a.ln_ell is not None else ("train" if config_matches(o, a.fit_configs) else "held_out")
        lam = d["lam"][np.isfinite(d["lam"])]
        rows_p = [dict(eps=float(e), f=float((lam > le - math.log(e)).mean()), n_diff=999)
                  for e in np.geomspace(1e-16, 1.0, 161)]
        ep = W.eps_at_f(rows_p, 0.1)
        o["ln_ell_fit"] = le
        o["eps_star_pred"] = ep.get("value")
        o["ln_eps_star_pred_quantile"] = float(le - np.quantile(lam, 0.9))
        if o["eps_star_pred"] and o["eps_star_meas"]:
            o["ln_pred_minus_meas"] = math.log(o["eps_star_pred"]) - math.log(o["eps_star_meas"])
        else:
            o["ln_pred_minus_meas"] = None

    summ = [o for (o, _) in results]
    keys = list(summ[0].keys())
    for o in summ:
        for k in o:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(a.out, "jacobi_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(summ)
    with open(os.path.join(a.out, "jacobi_collapse.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["gamma", "T_ramp", "dt", "x", "flip_frac", "n"])
        w.writeheader()
        w.writerows(coll_rows)
    with open(os.path.join(a.out, "jacobi_fe.json"), "w", encoding="utf-8") as fh:
        json.dump(W._jsonable([dict(K=o["K"], P=o["P"], gamma=o["gamma"], T_ramp=o["T_ramp"], dt=o["dt"],
                                    fit_role=o["fit_role"], rows_f=d["rows_f"])
                               for (o, d) in results]), fh, indent=1)
    with open(os.path.join(a.out, "jacobi_fit.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(ln_ell=le, training_loss=err, fit_configs=a.fit_configs,
                       external_calibration=a.ln_ell is not None, loaded_directories=a.load_results,
                       objective="mean squared log-probability error, observations with 0.01<=f<=0.6 and n_diff>=5",
                       grid=dict(min=-15, max=10, step=.05),
                       configurations=[{k:o[k] for k in ("K","P","gamma","T_ramp","dt","n","seed","fit_role")}
                                       for o in summ]), fh, indent=2)

    # ---- report
    lines = []
    lines.append(f"jacobi_quick  ln(ell) = {le:.3f}; training full-curve mean squared log error = {err}")
    lines.append(f"fit selectors: {a.fit_configs}; external calibration: {a.ln_ell is not None}")
    lines.append("K P gamma T_ramp dt | role | agreeA | mu_exit | Lam50 Lam90 | I_tot weyl_share | ln eps*_meas ln eps*_pred | x50")
    for o in summ:
        lm = math.log(o["eps_star_meas"]) if o["eps_star_meas"] else float("nan")
        lp = math.log(o["eps_star_pred"]) if o["eps_star_pred"] else float("nan")
        x50 = o["x50_collapse"] if o["x50_collapse"] is not None else float("nan")
        ag = o["label_agree_tangent_vs_integrate"]
        lines.append(f"{o['K']} {o['P']:g} {o['gamma']:5g} {o['T_ramp']:6g} {o['dt']:.0e} | {o['fit_role']} | {ag if ag is None else round(ag, 4)} | "
                     f"{o['median_mu_at_exit']:+.3f} | {o['lam_p50']:5.2f} {o['lam_p90']:5.2f} | "
                     f"{o['I_tot_mean']:6.2f} {o['weyl_share']:.3f} | {lm:7.2f} {lp:7.2f} | {x50:6.2f}")
    lnm = [math.log(o["eps_star_meas"]) for o in summ if o["eps_star_meas"]]
    x50s = [o["x50_collapse"] for o in summ if o["x50_collapse"] is not None]
    sp_eps = (max(lnm) - min(lnm)) if len(lnm) >= 2 else None
    sp_x50 = (max(x50s) - min(x50s)) if len(x50s) >= 2 else None
    lines.append("")
    agrees = [o["label_agree_tangent_vs_integrate"] for o in summ if o["label_agree_tangent_vs_integrate"] is not None]
    lines.append(f"A  integrator sanity: min label agreement = {min(agrees) if agrees else None}  (expect >= 0.99)")
    if sp_eps is not None and sp_x50 is not None:
        lines.append(f"B  collapse: spread of ln eps* across configs = {sp_eps:.2f}; spread of x50 = {sp_x50:.2f}; "
                     f"ratio = {sp_x50 / max(sp_eps, 1e-9):.2f}  (geometry explains sensitivity if ratio << 1, e.g. < 0.2)")
    diffs = [abs(o["ln_pred_minus_meas"]) for o in summ if o["ln_pred_minus_meas"] is not None]
    if diffs:
        lines.append(f"C  one-parameter prediction: max |ln eps*_pred - ln eps*_meas| = {max(diffs):.2f}")
    for role in ("train", "held_out", "external_calibration"):
        ds = [abs(o["ln_pred_minus_meas"]) for o in summ if o["fit_role"] == role and o["ln_pred_minus_meas"] is not None]
        if ds:
            lines.append(f"  {role}: {len(ds)} configs; max log error {max(ds):.3f}; factor {math.exp(max(ds)):.3f}")
    lines.append("D  attribution: see weyl_share and median mu at exit per row (decision before mu = 0 with high "
                 "weyl_share = 'Weyl makes the decision, the pump sets when').")
    rep = "\n".join(lines)
    print(rep)
    with open(os.path.join(a.out, "jacobi_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(rep + "\n")

    if a.no_plot:
        return

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(10, 8), dpi=140)
    for (o, d) in results:
        c, fr = d["coll"]
        axs[0, 0].plot(c, fr, "-", lw=1.2, label=f"g={o['gamma']:g} Tr={o['T_ramp']:g}")
    axs[0, 0].set_xlabel("Lambda_i + ln eps")
    axs[0, 0].set_ylabel("flip fraction")
    axs[0, 0].set_title("B: collapse (curves should coincide)", fontsize=9)
    axs[0, 0].legend(fontsize=6)
    xm = [math.log(o["eps_star_meas"]) for o in summ if o["eps_star_meas"] and o["eps_star_pred"]]
    xp = [math.log(o["eps_star_pred"]) for o in summ if o["eps_star_meas"] and o["eps_star_pred"]]
    axs[0, 1].plot(xm, xp, "o")
    if xm:
        lo, hi = min(xm + xp) - 1, max(xm + xp) + 1
        axs[0, 1].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    axs[0, 1].set_xlabel("ln eps* measured")
    axs[0, 1].set_ylabel("ln eps* predicted from Lambda (one ell)")
    axs[0, 1].set_title("C: one-parameter prediction", fontsize=9)
    for g in sorted(set(o["gamma"] for o in summ)):
        sel = sorted([o for o in summ if o["gamma"] == g], key=lambda o: o["T_ramp"])
        axs[1, 0].plot([o["T_ramp"] for o in sel], [o["I_tot_mean"] for o in sel], "o-", label=f"I_tot g={g:g}")
        axs[1, 0].plot([o["T_ramp"] for o in sel], [o["lam_p90"] for o in sel], "s--", label=f"Lambda p90 g={g:g}")
    ax2 = axs[1, 0].twinx()
    for g in sorted(set(o["gamma"] for o in summ)):
        sel = sorted([o for o in summ if o["gamma"] == g], key=lambda o: o["T_ramp"])
        ax2.plot([o["T_ramp"] for o in sel], [o["weyl_share"] for o in sel], "^:", label=f"weyl share g={g:g}")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("weyl share")
    axs[1, 0].set_xlabel("T_ramp")
    axs[1, 0].set_title("D: geometric instability and Weyl share", fontsize=9)
    axs[1, 0].legend(fontsize=6, loc="upper left")
    ax2.legend(fontsize=6, loc="lower right")
    pick = [d for (o, d) in results if o["gamma"] == 0.5 and o["T_ramp"] == 100.0]
    if pick:
        for k, tr in pick[0]["traces"].items():
            axs[1, 1].plot(tr["mu"], tr["s"], "-", lw=1, label=f"s (Weyl), traj {k}")
            axs[1, 1].plot(tr["mu"], tr["hR"], "--", lw=1, label=f"hR (Ricci), traj {k}")
        axs[1, 1].axhline(0, color="k", lw=0.5)
        axs[1, 1].set_xlabel("mu(t)")
        axs[1, 1].set_title("curvature along 3 trajectories (g=0.5, Tr=100); unstable where s > hR", fontsize=8)
        axs[1, 1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "jacobi_quick.png"))
    plt.close(fig)
    W.log(f"wrote {a.out}/jacobi_summary.csv, jacobi_collapse.csv, jacobi_fe.json, jacobi_report.txt, jacobi_quick.png")


if __name__ == "__main__":
    main()
