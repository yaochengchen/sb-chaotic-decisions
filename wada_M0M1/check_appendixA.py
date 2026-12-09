#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_appendixA.py -- the two numerical checks quoted in Appendix A of the paper.

1) Jacobi field against finite differences.
   jacobi_quick.integrate_tangent propagates the tangent vector with the exact linearisation of the Verlet map
   and the analytic Hessian.  Here the same Verlet steps are repeated without exit checks up to a fixed time,
   once with the tangent and twice with the initial momentum shifted by +-eps along the tangent direction.
   Reported: relative difference |J_fd - J_tangent| / |J_tangent| of the phase-space vector (x, y, px, py).

2) GPU against CPU labels.
   wada_sb.integrate with the numpy backend and with torch on a GPU, same initial momenta (origin family,
   square [-L, L]^2), same holes and hold time as the ramped runs of the paper.  Reported: fraction of
   identical labels and the number of different ones.

Usage (folder that holds wada_sb.py and jacobi_quick.py):
    python check_appendixA.py                         # part 1 on CPU; part 2 if CUDA torch is present
    python check_appendixA.py --device cuda:0 --out check_appendixA.txt
    python check_appendixA.py --skip-gpu              # part 1 only
Run time: part 1 well under a minute; part 2 a few minutes (numpy dominates).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import time  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

import wada_sb as W  # noqa: E402
import jacobi_quick as J  # noqa: E402


def setup(T_ramp, gamma=0.5):
    a = SimpleNamespace(K=3, kappa=1.0, P=4.0, mu0=-1.0, mu1=0.5, hole_frac=0.3)
    model, exitf, _ = J.build(gamma, T_ramp, a)
    return model, exitf


def verlet_fixed(model, x, y, px, py, T, dt, d=None):
    """Velocity Verlet as in wada_sb.integrate, no exit check; with d = (dx, dy, dpx, dpy) also its
    linearisation as in jacobi_quick.integrate_tangent."""
    x, y, px, py = x.copy(), y.copy(), px.copy(), py.copy()
    if d is not None:
        dx, dy, dpx, dpy = (d[:, k].copy() for k in range(4))
        hxx, hxy, hyy = J.hess_U(model, x, y, model.mu_at(0.0))
    fx, fy = model.force(x, y, 0.0)
    h = 0.5 * dt
    nsteps = int(round(T / dt))
    for s in range(1, nsteps + 1):
        t_new = s * dt
        px = px + h * fx
        py = py + h * fy
        x = x + dt * px
        y = y + dt * py
        if d is not None:
            dpx = dpx - h * (hxx * dx + hxy * dy)
            dpy = dpy - h * (hxy * dx + hyy * dy)
            dx = dx + dt * dpx
            dy = dy + dt * dpy
        fx, fy = model.force(x, y, t_new)
        px = px + h * fx
        py = py + h * fy
        if d is not None:
            hxx, hxy, hyy = J.hess_U(model, x, y, model.mu_at(t_new))
            dpx = dpx - h * (hxx * dx + hxy * dy)
            dpy = dpy - h * (hxy * dx + hyy * dy)
    out = np.stack([x, y, px, py], 1)
    if d is None:
        return out
    return out, np.stack([dx, dy, dpx, dpy], 1)


def check_tangent(log, n, eps_list, dt, seed):
    rng = np.random.default_rng(seed)
    log("Part 1: Jacobi tangent (exact Verlet linearisation, analytic Hessian) vs central differences")
    log(f"  n = {n} initial momenta in [-0.3, 0.3]^2 at z = 0, random unit momentum directions, dt = {dt:g}")
    worst = 0.0
    for T_ramp in (30.0, 100.0):
        model, _ = setup(T_ramp)
        for frac in (0.4, 0.7):
            T = frac * T_ramp
            px0 = rng.uniform(-0.3, 0.3, n)
            py0 = rng.uniform(-0.3, 0.3, n)
            x0 = np.zeros(n)
            y0 = np.zeros(n)
            th = rng.uniform(0.0, 2.0 * np.pi, n)
            e = np.stack([np.cos(th), np.sin(th)], 1)
            d0 = np.zeros((n, 4))
            d0[:, 2:] = e
            _, dT = verlet_fixed(model, x0, y0, px0, py0, T, dt, d0)
            lam = np.log(np.linalg.norm(dT, axis=1))
            for eps in eps_list:
                zp = verlet_fixed(model, x0, y0, px0 + eps * e[:, 0], py0 + eps * e[:, 1], T, dt)
                zm = verlet_fixed(model, x0, y0, px0 - eps * e[:, 0], py0 - eps * e[:, 1], T, dt)
                fd = (zp - zm) / (2.0 * eps)
                rel = np.linalg.norm(fd - dT, axis=1) / np.linalg.norm(dT, axis=1)
                worst = max(worst, float(rel.max())) if eps == eps_list[0] else worst
                log(f"  T_r = {T_ramp:5.0f}, t = {T:6.1f} (mu = {model.mu_at(T):+.2f}), eps = {eps:.0e}: "
                    f"Lambda median {np.median(lam):5.2f} max {lam.max():5.2f} | relative difference "
                    f"median {np.median(rel):.1e}, 99% {np.quantile(rel, 0.99):.1e}, max {rel.max():.1e}")
    log(f"  largest relative difference at eps = {eps_list[0]:.0e}: {worst:.1e}")


def check_gpu(log, device, m, dt, T_hold, chunk):
    try:
        import torch
    except ImportError:
        log("Part 2: torch not installed; skipped.")
        return
    if device.startswith("cuda") and not torch.cuda.is_available():
        log(f"Part 2: no CUDA device visible to torch; skipped (run on the GPU server, --device {device}).")
        return
    log(f"Part 2: labels of wada_sb.integrate, numpy (CPU) vs torch ({device}); "
        f"{m}x{m} momenta in [-0.3, 0.3]^2 at z = 0, dt = {dt:g}, hold {T_hold:g}")
    be_c = W.Backend("numpy")
    be_g = W.Backend("torch", device)
    if device.startswith("cuda"):
        log(f"  GPU: {torch.cuda.get_device_name(torch.device(device))}")
    u, _ = W.pixel_centers(-0.3, 0.3, m)
    PX, PY = np.meshgrid(u, u, indexing="xy")
    px0, py0 = PX.ravel(), PY.ravel()
    x0 = np.zeros_like(px0)
    y0 = np.zeros_like(px0)
    for T_ramp in (10.0, 30.0, 100.0):
        model, exitf = setup(T_ramp)
        T = T_ramp + T_hold
        t0 = time.time()
        lc, tc, _ = W.integrate_chunked(be_c, model, exitf, x0, y0, px0, py0, T, dt, chunk)
        t1 = time.time()
        lg, tg, _ = W.integrate_chunked(be_g, model, exitf, x0, y0, px0, py0, T, dt, chunk)
        t2 = time.time()
        same = lc == lg
        fin = np.isfinite(tc) & np.isfinite(tg)
        dtmax = float(np.max(np.abs(tc[fin] - tg[fin]))) if fin.any() else float("nan")
        log(f"  T_r = {T_ramp:5.0f}: identical labels {same.mean():.6f} ({int((~same).sum())} of {same.size} "
            f"differ); largest exit-time difference {dtmax:.3g}; CPU {t1 - t0:.0f} s, GPU {t2 - t1:.0f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200, help="trajectories for part 1")
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-6, 1e-7, 1e-5])
    ap.add_argument("--m", type=int, default=100, help="grid side for part 2 (m*m trajectories)")
    ap.add_argument("--dt", type=float, default=4e-3)
    ap.add_argument("--T-hold", type=float, default=200.0)
    ap.add_argument("--chunk", type=int, default=1000000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-gpu", action="store_true")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--out", default="check_appendixA.txt")
    args = ap.parse_args()
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    log("check_appendixA.py (2026-12-08)")
    check_tangent(log, args.n, args.eps, args.dt, args.seed)
    if not args.skip_gpu:
        check_gpu(log, args.device, args.m, args.dt, args.T_hold, args.chunk)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
