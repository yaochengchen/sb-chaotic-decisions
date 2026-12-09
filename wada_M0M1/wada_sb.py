#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wada_sb.py -- M0 / M1 / M2 of the project
"Geodesic scattering and Wada decision boundaries in multistate simulated bifurcation".

One complex variable z = x + i y, unit mass:

    H = |p|^2 / 2 + U(x, y, t)
    U = gamma * Re(z^K) + kappa * |z|^P / P - mu(t) * |z|^2 / 2 - (hx * x + hy * y)

Every trajectory is the projection of a null geodesic of the Brinkmann pp-wave
    ds^2 = dx^2 + dy^2 - 2 du dv - H(x, y, u) du^2 ,   H = 2 U .
The pure K-fold term gamma*Re(z^K) is harmonic (vacuum, pure Weyl curvature);
-mu|z|^2/2 is pure Ricci (the SB pump); kappa|z|^P/P contributes to both.

M0  kappa = mu = h = 0, gamma = 1/2: Rossetto, de Andrade, Muller, Chaos 36, 063136 (2026),
    arXiv:2601.09101 (V_n = Re(z^n)/2).  Exit = escape r >= R_esc, channel = floor(theta / (2 pi / K)).
M1  kappa > 0 (confining for P > K, or P == K with kappa/P > |gamma|), frozen pump mu, local field h.
    The K valleys become K wells.  Exit = first entry into an absorbing "readout hole", a disk around
    each local minimum (a leaky Hamiltonian system).
M2  as M1 but with a pump ramp mu(t): mu0 -> mu1 over T_ramp (linear or smooth), then held at mu1.
    Holes are those of the final landscape (mu = mu1); optionally switched on only after --hole-start-time.
    The landscape is tracked along the ramp (number of minima, saddle/min energies, origin type).

Labels:   0..K-1 exit channel / hole ;  -1 unresolved (no exit before T) ;
          -2 invalid initial condition  ; -3 reached r >= R_far (potential not confining) ;
          -4 started inside a hole (t_exit = 0); excluded from all statistics unless --keep-start-in-hole.

Integration: velocity Verlet (kick-drift-kick, time-dependent force evaluated at the step times), fixed dt,
vectorized (numpy, or torch on CPU/GPU), exit checked every step.
Checks: dt-halving on a random subset, DOP853 (scipy) on a smaller subset, energy drift (frozen pump only).
v0.3: Wada refinement promotion points re-checked with dt/2 (W_verified) and DOP853 (subset);
      sensitivity scale eps* from f(eps) (eps_f0p1, eps_f0p01); --analysis-hole-frac common analysis mask;
      'lowest_well' (channel of the deepest minimum and its share) when a field h breaks the K-fold symmetry.
      Note: verify_energy records E at the exit step (M0: r >= R_esc, where |U| is large), so its value is
      dominated by the last step and does not reflect drift before the decision.

Diagnostics: exit-basin map, exit-time map, zoom sequence, basin entropy S_b / boundary basin entropy S_bb
(Daza et al. 2016), uncertainty exponent from boundary-box scaling and from direct f(eps) sampling
(Grebogi et al. 1983), Wada grid test with on-demand refinement (Daza et al. 2015), merging-type
boundary-coincidence test (Daza et al. 2018), escape-time survival curve, critical points of U with
their Ricci (trace) and Weyl (traceless norm) parts.

Usage examples (see README_运行说明.txt and run_batch.py):
    python wada_sb.py --model m0 --K 3 --family pplane --res 1000
    python wada_sb.py --model m1 --K 3 --kappa 1 --mu 0.5 --dE 0.3 --family qplane --res 800
    python wada_sb.py --model m2 --K 3 --kappa 1 --mu0 -1 --mu1 0.5 --T-ramp 100 --family origin_p --res 600
    add  --backend torch --device cuda:0  to use a GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

VERSION = "0.3.0 (2026-10-30)"
TWO_PI = 2.0 * math.pi
LAB_UNRESOLVED = -1
LAB_INVALID = -2
LAB_FAR = -3
LAB_START = -4
EXCLUDED = (LAB_INVALID, LAB_START)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def is_counted(lab):
    """Initial conditions that enter the statistics (not invalid, not started inside a hole)."""
    return (lab != LAB_INVALID) & (lab != LAB_START)


# =============================================================================== backend
class Backend:
    """Minimal array backend: numpy (CPU) or torch (CPU/GPU), float64 throughout."""

    def __init__(self, name="numpy", device="cpu"):
        self.name = name
        self.device = device
        if name == "torch":
            import torch
            self.torch = torch
            self.dev = torch.device(device)
            if self.dev.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
        elif name != "numpy":
            raise ValueError(f"unknown backend {name}")

    def f64(self, a):
        a = np.ascontiguousarray(a, dtype=np.float64)
        if self.name == "numpy":
            return a.copy()
        return self.torch.from_numpy(a.copy()).to(self.dev)

    def to_np(self, a):
        if self.name == "numpy":
            return np.asarray(a)
        return a.detach().cpu().numpy()

    def atan2(self, y, x):
        return np.arctan2(y, x) if self.name == "numpy" else self.torch.atan2(y, x)

    def mod2pi(self, a):
        return np.mod(a, TWO_PI) if self.name == "numpy" else self.torch.remainder(a, TWO_PI)

    def floor_long(self, a):
        if self.name == "numpy":
            return np.floor(a).astype(np.int64)
        return self.torch.floor(a).long()

    def full_long_like(self, a, v):
        if self.name == "numpy":
            return np.full(a.shape, v, dtype=np.int64)
        return self.torch.full(a.shape, v, dtype=self.torch.long, device=a.device)

    def where(self, c, a, b):
        return np.where(c, a, b) if self.name == "numpy" else self.torch.where(c, a, b)

    def any(self, m):
        return bool(m.any())

    def nonzero(self, m):
        if self.name == "numpy":
            return np.nonzero(m)[0]
        return self.torch.nonzero(m, as_tuple=False).flatten()

    def arange_long(self, n):
        if self.name == "numpy":
            return np.arange(n, dtype=np.int64)
        return self.torch.arange(n, device=self.dev, dtype=self.torch.long)

    def sync(self):
        if self.name == "torch" and self.dev.type == "cuda":
            self.torch.cuda.synchronize(self.dev)


# =============================================================================== pump schedule
class PumpRamp:
    """mu(t) = mu0 + (mu1 - mu0) * s(min(t / T_ramp, 1)),  s(z) = z (linear) or 3z^2 - 2z^3 (smooth)."""

    def __init__(self, mu0, mu1, T_ramp, shape="linear"):
        if T_ramp <= 0:
            raise ValueError("T_ramp must be > 0")
        if shape not in ("linear", "smooth"):
            raise ValueError("ramp shape must be linear or smooth")
        self.mu0 = float(mu0)
        self.mu1 = float(mu1)
        self.T_ramp = float(T_ramp)
        self.shape = shape

    def __call__(self, t):
        z = min(max(float(t) / self.T_ramp, 0.0), 1.0)
        s = z if self.shape == "linear" else z * z * (3.0 - 2.0 * z)
        return self.mu0 + (self.mu1 - self.mu0) * s

    def describe(self):
        return dict(mu0=self.mu0, mu1=self.mu1, T_ramp=self.T_ramp, shape=self.shape)


# =============================================================================== model
class Model:
    """U = gamma Re(z^K) + kappa |z|^P / P - mu(t) |z|^2 / 2 - hx x - hy y  (numpy, torch, floats).
    With schedule=None the pump is frozen at self.mu; with a schedule, mu(t) is used whenever t is given
    and self.mu (set to mu0) when t is None (initial-condition energies)."""

    def __init__(self, K, gamma=0.5, kappa=0.0, P=4.0, mu=0.0, hx=0.0, hy=0.0, schedule=None):
        if int(K) != K or K < 2:
            raise ValueError("K must be an integer >= 2")
        self.K = int(K)
        self.gamma = float(gamma)
        self.kappa = float(kappa)
        self.P = float(P)
        self.mu = float(mu)
        self.hx = float(hx)
        self.hy = float(hy)
        self.schedule = schedule

    def frozen_copy(self, mu):
        return Model(self.K, self.gamma, self.kappa, self.P, mu, self.hx, self.hy, schedule=None)

    def mu_at(self, t=None):
        if self.schedule is None or t is None:
            return self.mu
        return self.schedule(t)

    @staticmethod
    def zpow(x, y, m):
        """Real and imaginary parts of z^m, m >= 1, by repeated multiplication."""
        a, b = x, y
        for _ in range(m - 1):
            a, b = a * x - b * y, a * y + b * x
        return a, b

    def U(self, x, y, t=None):
        mu = self.mu_at(t)
        a, _ = self.zpow(x, y, self.K)
        u = self.gamma * a
        r2 = x * x + y * y
        if self.kappa != 0.0:
            u = u + self.kappa * r2 ** (0.5 * self.P) / self.P
        if mu != 0.0:
            u = u - 0.5 * mu * r2
        if self.hx != 0.0 or self.hy != 0.0:
            u = u - self.hx * x - self.hy * y
        return u

    def force(self, x, y, t=None):
        """F = -grad U.  d/dx Re(z^K) = K Re(z^(K-1)),  d/dy Re(z^K) = -K Im(z^(K-1))."""
        mu = self.mu_at(t)
        a, b = self.zpow(x, y, self.K - 1)
        gk = self.gamma * self.K
        fx = -gk * a
        fy = gk * b
        if self.kappa != 0.0:
            r2 = x * x + y * y
            c = self.kappa * r2 ** (0.5 * (self.P - 2.0))
            fx = fx - c * x
            fy = fy - c * y
        if mu != 0.0:
            fx = fx + mu * x
            fy = fy + mu * y
        if self.hx != 0.0 or self.hy != 0.0:
            fx = fx + self.hx
            fy = fy + self.hy
        return fx, fy

    def energy(self, x, y, px, py, t=None):
        return self.U(x, y, t) + 0.5 * (px * px + py * py)

    def confining(self):
        if self.kappa <= 0.0:
            return False
        if self.P > self.K:
            return True
        if self.P == self.K:
            return self.kappa / self.P > abs(self.gamma)
        return False

    def describe(self):
        d = dict(K=self.K, gamma=self.gamma, kappa=self.kappa, P=self.P, mu=self.mu,
                 hx=self.hx, hy=self.hy, confining=self.confining())
        if self.schedule is not None:
            d["schedule"] = self.schedule.describe()
        return d


# =============================================================================== exits
class EscapeExit:
    """M0: exit when r >= R; channel from the polar angle, sectors [k 2pi/K, (k+1) 2pi/K)."""

    t_on = 0.0

    def __init__(self, K, R):
        self.K = int(K)
        self.R = float(R)
        self.R2 = self.R * self.R
        self.alpha = TWO_PI / self.K

    def __call__(self, be, x, y, t=None):
        r2 = x * x + y * y
        th = be.mod2pi(be.atan2(y, x))
        ch = be.floor_long(th / self.alpha) % self.K
        return be.where(r2 >= self.R2, ch, be.full_long_like(x, LAB_UNRESOLVED))

    def event(self, x, y, t=None):
        return self.R2 - (x * x + y * y)

    def event_label(self, x, y):
        th = math.atan2(y, x) % TWO_PI
        return int(math.floor(th / self.alpha)) % self.K

    def describe(self):
        return dict(kind="escape", R_esc=self.R, n_channels=self.K)


class HoleExit:
    """M1/M2: absorbing disks (readout holes) around the local minima, active for t >= t_on;
    safety exit at r >= R_far (always active)."""

    def __init__(self, centers, radii, R_far, t_on=0.0):
        self.centers = [(float(a), float(b)) for a, b in centers]
        self.radii = [float(r) for r in radii]
        self.r2 = [r * r for r in self.radii]
        self.R_far = float(R_far)
        self.R_far2 = self.R_far ** 2
        self.K = len(self.centers)
        self.t_on = float(t_on)

    def __call__(self, be, x, y, t=None):
        lab = be.full_long_like(x, LAB_UNRESOLVED)
        if t is None or t >= self.t_on:
            for k in range(self.K - 1, -1, -1):
                cx, cy = self.centers[k]
                d2 = (x - cx) ** 2 + (y - cy) ** 2
                lab = be.where(d2 <= self.r2[k], be.full_long_like(x, k), lab)
        far = (x * x + y * y) >= self.R_far2
        return be.where(far, be.full_long_like(x, LAB_FAR), lab)

    def _g(self, x, y):
        return [(x - cx) ** 2 + (y - cy) ** 2 - r2 for (cx, cy), r2 in zip(self.centers, self.r2)]

    def event(self, x, y, t=None):
        gf = self.R_far2 - (x * x + y * y)
        if t is not None and t < self.t_on:
            return gf
        return min(min(self._g(x, y)), gf)

    def event_label(self, x, y):
        g = self._g(x, y)
        gf = self.R_far2 - (x * x + y * y)
        k = int(np.argmin(g))
        return LAB_FAR if gf < g[k] else k

    def describe(self):
        return dict(kind="holes", centers=self.centers, radii=self.radii, R_far=self.R_far,
                    n_channels=self.K, t_on=self.t_on)


# =============================================================================== integrator
def integrate(be, model, exitf, x0, y0, px0, py0, T, dt, record_energy=False, verbose=False):
    """Velocity Verlet with exit check after every step.  Returns numpy (labels, t_exit, E_final)."""
    n = int(len(x0))
    labels = np.full(n, LAB_UNRESOLVED, dtype=np.int64)
    tesc = np.full(n, np.inf)
    Efin = np.full(n, np.nan) if record_energy else None
    if n == 0:
        return labels, tesc, Efin
    x, y, px, py = be.f64(x0), be.f64(y0), be.f64(px0), be.f64(py0)
    idx = be.arange_long(n)

    def record(hit, lab, t, x, y, px, py, idx):
        hi = be.nonzero(hit)
        g = be.to_np(idx[hi])
        labels[g] = be.to_np(lab[hi])
        tesc[g] = t
        if record_energy:
            Efin[g] = be.to_np(model.energy(x[hi], y[hi], px[hi], py[hi], t))
        return ~hit

    lab = exitf(be, x, y, 0.0)
    hit = lab != LAB_UNRESOLVED
    if be.any(hit):
        keep = record(hit, lab, 0.0, x, y, px, py, idx)
        x, y, px, py, idx = x[keep], y[keep], px[keep], py[keep], idx[keep]
    fx, fy = model.force(x, y, 0.0)
    nsteps = int(math.ceil(T / dt - 1e-9))
    h = 0.5 * dt
    n_act = int(idx.shape[0])
    report = max(1, nsteps // 10)
    t_start = time.time()
    for s in range(1, nsteps + 1):
        if n_act == 0:
            break
        t_new = s * dt
        px = px + h * fx
        py = py + h * fy
        x = x + dt * px
        y = y + dt * py
        fx, fy = model.force(x, y, t_new)
        px = px + h * fx
        py = py + h * fy
        lab = exitf(be, x, y, t_new)
        hit = lab != LAB_UNRESOLVED
        if be.any(hit):
            keep = record(hit, lab, t_new, x, y, px, py, idx)
            x, y, px, py = x[keep], y[keep], px[keep], py[keep]
            fx, fy, idx = fx[keep], fy[keep], idx[keep]
            n_act = int(idx.shape[0])
        if verbose and s % report == 0:
            log(f"    step {s}/{nsteps}  t={t_new:.3g}  active={n_act}/{n}  "
                f"elapsed={time.time() - t_start:.1f}s")
    if record_energy and n_act > 0:
        g = be.to_np(idx)
        Efin[g] = be.to_np(model.energy(x, y, px, py, nsteps * dt))
    be.sync()
    return labels, tesc, Efin


def integrate_chunked(be, model, exitf, x0, y0, px0, py0, T, dt, chunk, record_energy=False,
                      verbose=False):
    n = len(x0)
    labels = np.full(n, LAB_UNRESOLVED, dtype=np.int64)
    tesc = np.full(n, np.inf)
    Efin = np.full(n, np.nan) if record_energy else None
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        if verbose and n > chunk:
            log(f"  chunk {a}-{b} of {n}")
        l, t, e = integrate(be, model, exitf, x0[a:b], y0[a:b], px0[a:b], py0[a:b], T, dt,
                            record_energy=record_energy, verbose=verbose)
        labels[a:b] = l
        tesc[a:b] = t
        if record_energy:
            Efin[a:b] = e
    return labels, tesc, Efin


def mark_start(labels, tesc, enabled):
    """Exits at t = 0 (initial condition inside a hole) -> LAB_START."""
    if not enabled:
        return labels
    m = (labels >= 0) & (tesc == 0.0)
    labels = labels.copy()
    labels[m] = LAB_START
    return labels


# =============================================================================== families
class Family:
    """Initial-condition families: a 1D or 2D slice (u, v) -> (x, y, px, py, valid)."""

    KINDS = ("pplane", "qplane", "origin_p", "qplane_p0", "circle1d")

    def __init__(self, kind, model, E=None, pmode="tangential", phi=0.0, z0=(0.0, 0.0), r0=1.0):
        if kind not in self.KINDS:
            raise ValueError(f"family must be one of {self.KINDS}")
        self.kind = kind
        self.model = model
        self.E = None if E is None else float(E)
        self.pmode = pmode
        self.phi = float(phi)
        self.z0 = (float(z0[0]), float(z0[1]))
        self.r0 = float(r0)
        self.dims = 1 if kind == "circle1d" else 2
        if kind in ("pplane", "qplane") and self.E is None:
            raise ValueError(f"family {kind} needs an energy E")
        if kind == "pplane":
            self._prep_xaxis()

    def _prep_xaxis(self):
        """pplane: y0 = 0, x0 = outermost root of U(x0, 0) = E - |p|^2/2 (Rossetto: x0 = (2E-|p|^2)^(1/n))."""
        m = self.model
        xmax = 1.0
        while float(m.U(xmax, 0.0)) <= self.E + 1.0 and xmax < 1e6:
            xmax *= 2.0
        xs = np.linspace(0.0, xmax, 200001)
        Ux = m.U(xs, np.zeros_like(xs))
        i0 = int(np.argmin(Ux))
        tail = Ux[i0:]
        self.x_lo = float(xs[i0])
        self.U_lo = float(Ux[i0])
        self.xmax = float(xmax)
        self.U_hi = float(m.U(xmax, 0.0))
        tol = 1e-12 * max(1.0, float(np.abs(tail).max()))
        self.xaxis_monotone = bool(np.all(np.diff(tail) >= -tol))

    def states(self, u, v=None):
        m = self.model
        u = np.asarray(u, dtype=np.float64)
        if self.kind == "circle1d":
            x = self.r0 * np.cos(u)
            y = self.r0 * np.sin(u)
            px = np.zeros_like(u)
            py = np.zeros_like(u)
            valid = np.ones(u.shape, dtype=bool)
            return x, y, px, py, valid
        v = np.asarray(v, dtype=np.float64)
        if self.kind == "pplane":
            px, py = u.copy(), v.copy()
            target = self.E - 0.5 * (u * u + v * v)
            valid = (target >= self.U_lo) & (target <= self.U_hi)
            lo = np.full(u.shape, self.x_lo)
            hi = np.full(u.shape, self.xmax)
            zero = np.zeros(u.shape)
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                below = (m.U(mid, zero) - target) < 0.0
                lo = np.where(below, mid, lo)
                hi = np.where(below, hi, mid)
            x = np.where(valid, 0.5 * (lo + hi), 0.0)
            y = np.zeros(u.shape)
            return x, y, px, py, valid
        if self.kind == "qplane":
            x, y = u.copy(), v.copy()
            ek = self.E - m.U(x, y)
            valid = ek >= 0.0
            pm = np.sqrt(2.0 * np.maximum(ek, 0.0))
            r = np.hypot(x, y)
            with np.errstate(divide="ignore", invalid="ignore"):
                if self.pmode == "tangential":
                    ex = np.where(r > 0, -y / r, 0.0)
                    ey = np.where(r > 0, x / r, 1.0)
                elif self.pmode == "radial":
                    ex = np.where(r > 0, x / r, 1.0)
                    ey = np.where(r > 0, y / r, 0.0)
                elif self.pmode == "fixed":
                    ex = np.full(u.shape, math.cos(self.phi))
                    ey = np.full(u.shape, math.sin(self.phi))
                else:
                    raise ValueError("pmode must be tangential, radial or fixed")
            return x, y, pm * ex, pm * ey, valid
        if self.kind == "origin_p":
            x = np.full(u.shape, self.z0[0])
            y = np.full(u.shape, self.z0[1])
            return x, y, u.copy(), v.copy(), np.ones(u.shape, dtype=bool)
        if self.kind == "qplane_p0":
            return u.copy(), v.copy(), np.zeros(u.shape), np.zeros(u.shape), np.ones(u.shape, dtype=bool)
        raise ValueError(self.kind)

    def axis_names(self):
        return {"pplane": ("p_x", "p_y"), "qplane": ("x", "y"), "origin_p": ("p_x", "p_y"),
                "qplane_p0": ("x", "y"), "circle1d": ("theta_0", "")}[self.kind]

    def describe(self):
        d = dict(kind=self.kind, E=self.E, dims=self.dims)
        if self.kind == "qplane":
            d.update(pmode=self.pmode, phi=self.phi)
        if self.kind == "origin_p":
            d.update(z0=self.z0)
        if self.kind == "circle1d":
            d.update(r0=self.r0)
        if self.kind == "pplane":
            d.update(x_lo=self.x_lo, U_lo=self.U_lo, xaxis_monotone=self.xaxis_monotone)
        return d


def make_position_mask(centers, radii):
    """v0.3 analysis mask: True where the initial position lies inside one of the disks (centers, radii).
    Used to exclude the same region of initial conditions for runs with different readout holes."""
    cs = [(float(a), float(b)) for a, b in centers]
    r2s = [float(r) ** 2 for r in radii]

    def mask_fn(x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        m = np.zeros(x.shape, dtype=bool)
        for (cx, cy), r2 in zip(cs, r2s):
            m |= (x - cx) ** 2 + (y - cy) ** 2 <= r2
        return m

    return mask_fn


def apply_mask(lab, x, y, mask_fn):
    """Relabel masked (non-invalid) initial conditions as LAB_START, in place.  Returns the number relabelled
    that were not already LAB_START."""
    if mask_fn is None:
        return 0
    mm = mask_fn(x, y).reshape(lab.shape) & (lab != LAB_INVALID)
    n_new = int((mm & (lab != LAB_START)).sum())
    lab[mm] = LAB_START
    return n_new


def make_sim(be, model, exitf, family, T, dt, chunk, exclude_start=True, mask_fn=None):
    """Return sim_uv(u, v) -> (labels, t_exit) for arbitrary slice coordinates."""

    def sim_uv(u, v=None):
        u = np.asarray(u, dtype=np.float64)
        x, y, px, py, valid = family.states(u, v)
        lab = np.full(u.shape, LAB_INVALID, dtype=np.int64)
        te = np.full(u.shape, np.nan)
        labf = lab.reshape(-1)
        tef = te.reshape(-1)
        vi = np.nonzero(valid.reshape(-1))[0]
        if vi.size:
            l, t, _ = integrate_chunked(be, model, exitf, x.reshape(-1)[vi], y.reshape(-1)[vi],
                                        px.reshape(-1)[vi], py.reshape(-1)[vi], T, dt, chunk)
            labf[vi] = mark_start(l, t, exclude_start)
            tef[vi] = t
        apply_mask(lab, x, y, mask_fn)
        return lab, te

    return sim_uv


def pixel_centers(a, b, n):
    d = (b - a) / n
    return a + (np.arange(n) + 0.5) * d, d


# =============================================================================== landscape
def _grad(model, x, y):
    fx, fy = model.force(x, y)
    return -fx, -fy


def _hess(model, x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    h = 1e-5 * np.maximum(1.0, np.hypot(x, y))
    gxp, gyp = _grad(model, x + h, y)
    gxm, gym = _grad(model, x - h, y)
    gxq, gyq = _grad(model, x, y + h)
    gxn, gyn = _grad(model, x, y - h)
    hxx = (gxp - gxm) / (2 * h)
    hyx = (gyp - gym) / (2 * h)
    hxy = (gxq - gxn) / (2 * h)
    hyy = (gyq - gyn) / (2 * h)
    return hxx, 0.5 * (hxy + hyx), hyy


def search_radius(model):
    if not model.confining():
        return 5.0
    r = 0.5
    hmag = math.hypot(model.hx, model.hy)
    while r < 1e4:
        # confinement must beat the worst-case K-fold term, then dominate the pump and field terms
        conf_eff = model.kappa * r ** model.P / model.P - abs(model.gamma) * r ** model.K
        rest = 0.5 * abs(model.mu) * r * r + hmag * r
        if conf_eff > 10.0 * rest + 1.0:
            break
        r *= 1.25
    return r


def analyze_landscape(model, hole_frac):
    """Critical points of the frozen potential (model.mu, model.schedule ignored)."""
    model = model.frozen_copy(model.mu)
    rs = search_radius(model)
    rr = np.linspace(0.02 * rs, rs, 60)
    tt = np.linspace(0.0, TWO_PI, 120, endpoint=False)
    R, TH = np.meshgrid(rr, tt)
    x = np.concatenate([[0.0, 1e-3], (R * np.cos(TH)).ravel()])
    y = np.concatenate([[0.0, 2e-3], (R * np.sin(TH)).ravel()])
    with np.errstate(all="ignore"):
        x, y = _newton_critical(model, x, y, rs)
    return _finish_landscape(model, x, y, rs, hole_frac)


def _newton_critical(model, x, y, rs):
    for _ in range(400):
        gx, gy = _grad(model, x, y)
        a, b, d = _hess(model, x, y)
        det = a * d - b * b
        det = np.where(np.abs(det) < 1e-300, 1e-300, det)
        sx = -(d * gx - b * gy) / det
        sy = -(-b * gx + a * gy) / det
        sn = np.hypot(sx, sy)
        cap = 0.25 * np.maximum(1.0, np.hypot(x, y))
        fac = np.where(sn > cap, cap / sn, 1.0)
        x = x + fac * sx
        y = y + fac * sy
        bad = ~np.isfinite(x) | ~np.isfinite(y) | (np.hypot(x, y) > 10 * rs)
        x = np.where(bad, np.nan, x)
        y = np.where(bad, np.nan, y)
    return x, y


def _finish_landscape(model, x, y, rs, hole_frac):
    with np.errstate(all="ignore"):
        gx, gy = _grad(model, x, y)
        conv = np.isfinite(x) & (np.hypot(gx, gy) < 1e-8)
    pts = []
    for xi, yi in zip(x[conv], y[conv]):
        tol = 1e-5 * max(1.0, math.hypot(xi, yi))
        if not any(math.hypot(xi - p[0], yi - p[1]) < tol for p in pts):
            pts.append((float(xi), float(yi)))
    crit = []
    for xi, yi in pts:
        a, b, d = _hess(model, np.array([xi]), np.array([yi]))
        Hm = np.array([[a[0], b[0]], [b[0], d[0]]])
        ev = np.linalg.eigvalsh(Hm)
        crit.append(dict(x=xi, y=yi, r=math.hypot(xi, yi), theta=math.atan2(yi, xi) % TWO_PI,
                         U=float(model.U(xi, yi)), eig=[float(ev[0]), float(ev[1])],
                         ricci_trace=float(a[0] + d[0]),
                         weyl_norm=float(math.hypot(0.5 * (a[0] - d[0]), b[0]))))
    s = max([max(abs(c["eig"][0]), abs(c["eig"][1])) for c in crit] + [1e-12])
    for c in crit:
        e0, e1 = c["eig"]
        if max(abs(e0), abs(e1)) < 1e-3 * s:
            c["kind"] = "degenerate"
        elif e0 > 0:
            c["kind"] = "min"
        elif e1 < 0:
            c["kind"] = "max"
        else:
            c["kind"] = "saddle"
    minima = sorted([c for c in crit if c["kind"] == "min"], key=lambda c: c["theta"])
    others = [c for c in crit if c["kind"] != "min"]
    radii = []
    for c in minima:
        if others:
            dmin = min(math.hypot(c["x"] - o["x"], c["y"] - o["y"]) for o in others)
        else:
            dmin = min([math.hypot(c["x"] - o["x"], c["y"] - o["y"]) for o in minima if o is not c]
                       + [1.0]) / 2.0
        radii.append(hole_frac * dmin)
    sad = [c for c in others if c["kind"] in ("saddle", "degenerate")]
    U_min = min([c["U"] for c in minima]) if minima else float("nan")
    U_s = min([c["U"] for c in sad]) if sad else (max([c["U"] for c in others]) if others else float("nan"))
    warnings = []
    for i in range(len(minima)):
        for j in range(i + 1, len(minima)):
            dd = math.hypot(minima[i]["x"] - minima[j]["x"], minima[i]["y"] - minima[j]["y"])
            if radii[i] + radii[j] >= dd:
                warnings.append(f"holes {i} and {j} overlap")
    origin = [c for c in crit if c["r"] < 1e-6]
    return dict(search_radius=rs, critical_points=crit, minima=minima, hole_radii=radii,
                U_min=U_min, U_saddle=U_s, barrier=U_s - U_min, warnings=warnings,
                origin_kind=origin[0]["kind"] if origin else None)


def landscape_track(model, mus, hole_frac):
    """Landscape summary along a list of frozen pump values (M2)."""
    rows = []
    for mu in mus:
        L = analyze_landscape(model.frozen_copy(float(mu)), hole_frac)
        rows.append(dict(mu=float(mu), n_min=len(L["minima"]),
                         r_min=[c["r"] for c in L["minima"]],
                         U_min=L["U_min"] if L["minima"] else None,
                         U_saddle=L["U_saddle"], barrier=L["barrier"] if L["minima"] else None,
                         origin_kind=L["origin_kind"],
                         n_saddle=sum(1 for c in L["critical_points"] if c["kind"] == "saddle")))
    return rows


# =============================================================================== diagnostics
def channel_fractions(lab, K):
    nonvalid = lab == LAB_INVALID
    counted = is_counted(lab)
    n = int(counted.sum())
    out = dict(n_counted=n, unresolved=float((lab == LAB_UNRESOLVED).sum() / max(n, 1)),
               far=float((lab == LAB_FAR).sum() / max(n, 1)),
               start_in_hole=float((lab == LAB_START).sum() / max(int((~nonvalid).sum()), 1)))
    for k in range(K):
        out[f"ch{k}"] = float((lab == k).sum() / max(n, 1))
    present = [k for k in range(K) if (lab == k).any()]
    out["present_channels"] = present
    return out


def _fit_slope(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    if ok.sum() < 3:
        return None
    A = np.vstack([xs[ok], np.ones(ok.sum())]).T
    coef, *_ = np.linalg.lstsq(A, ys[ok], rcond=None)
    yhat = A @ coef
    ss = float(((ys[ok] - yhat) ** 2).sum())
    st = float(((ys[ok] - ys[ok].mean()) ** 2).sum())
    return dict(slope=float(coef[0]), intercept=float(coef[1]), n=int(ok.sum()),
                r2=float(1 - ss / st) if st > 0 else None)


def basin_entropy(lab, pix, box_sizes, dims, box_mask=None):
    """Daza et al. 2016.  Boxes containing invalid or start-in-hole ICs are skipped; unresolved (-1) and
    far (-3) count as colors.  box_mask(b, centers...) optional for ring restriction (see analyze_rings)."""
    rows = []
    for b in box_sizes:
        if dims == 2:
            H, W = lab.shape
            H2, W2 = (H // b) * b, (W // b) * b
            if H2 == 0 or W2 == 0:
                continue
            L = lab[:H2, :W2].reshape(H2 // b, b, W2 // b, b)
            ax = (1, 3)
        else:
            n = lab.shape[0]
            n2 = (n // b) * b
            if n2 == 0:
                continue
            L = lab[:n2].reshape(n2 // b, b)
            ax = (1,)
        bad = ((L == LAB_INVALID) | (L == LAB_START)).any(axis=ax)
        if box_mask is not None:
            bad = bad | ~box_mask(b, bad.shape)
        cols = [c for c in np.unique(L) if c not in EXCLUDED]
        if not cols:
            continue
        counts = np.stack([(L == c).sum(axis=ax) for c in cols]).astype(float)
        tot = counts.sum(0)
        ok = (~bad) & (tot > 0)
        if ok.sum() == 0:
            continue
        p = counts[:, ok] / tot[ok]
        with np.errstate(divide="ignore", invalid="ignore"):
            S = -np.where(p > 0, p * np.log(p), 0.0).sum(0)
        nb = int((S > 1e-12).sum())
        rows.append(dict(box=int(b), eps=float(b * pix), S_b=float(S.mean()),
                         S_bb=float(S[S > 1e-12].mean()) if nb else 0.0,
                         frac_boundary=float(nb / S.size), n_boxes=int(S.size)))
    fit_frac = _fit_slope([math.log(r["eps"]) for r in rows if r["frac_boundary"] > 0],
                          [math.log(r["frac_boundary"]) for r in rows if r["frac_boundary"] > 0])
    fit_Sb = _fit_slope([math.log(r["eps"]) for r in rows if r["S_b"] > 0],
                        [math.log(r["S_b"]) for r in rows if r["S_b"] > 0])
    return dict(rows=rows,
                alpha_from_boundary_fraction=None if fit_frac is None else fit_frac["slope"],
                alpha_from_Sb=None if fit_Sb is None else fit_Sb["slope"],
                fit_boundary_fraction=fit_frac, fit_Sb=fit_Sb,
                Sbb_gt_ln2_all_boxes=bool(rows) and all(r["S_bb"] > math.log(2) for r in rows))


def boundary_maps(lab, present):
    """B_c = boundary pixels of {lab == c} vs the merged rest (4-neighbour, both pixels counted;
    pixels touching unresolved/invalid/far/start-in-hole are excluded) and the distance map to each B_c."""
    from scipy import ndimage
    valid = lab >= 0
    bad = ndimage.binary_dilation(~valid, structure=np.ones((3, 3), dtype=bool))
    H, W = lab.shape
    bnd = {}
    for c in present:
        A = lab == c
        Bc = np.zeros_like(A)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sA = np.zeros_like(A)
            sv = np.zeros_like(valid)
            sl_dst = (slice(max(di, 0), H + min(di, 0)), slice(max(dj, 0), W + min(dj, 0)))
            sl_src = (slice(max(-di, 0), H + min(-di, 0)), slice(max(-dj, 0), W + min(-dj, 0)))
            sA[sl_dst] = A[sl_src]
            sv[sl_dst] = valid[sl_src]
            Bc |= valid & sv & (A != sA)
        bnd[c] = Bc & ~bad
    dist = {c: ndimage.distance_transform_edt(~bnd[c]) for c in present if bnd[c].any()}
    return bnd, dist


def merging_stats(bnd, dist, present, region=None):
    pairs = []
    for c in present:
        for d in present:
            if c == d or c not in dist or d not in dist:
                continue
            sel = bnd[c] if region is None else (bnd[c] & region)
            if not sel.any():
                continue
            dv = dist[d][sel]
            pairs.append(dict(c=int(c), d=int(d), n=int(dv.size), median=float(np.median(dv)),
                              p90=float(np.percentile(dv, 90)), p99=float(np.percentile(dv, 99)),
                              max=float(dv.max()), frac_gt_3px=float((dv > 3).mean()),
                              frac_gt_10px=float((dv > 10).mean())))
    return dict(pairs=pairs,
                worst_p99_px=max([p["p99"] for p in pairs]) if pairs else None,
                worst_frac_gt_10px=max([p["frac_gt_10px"] for p in pairs]) if pairs else None)


def merging_test(lab, present):
    """Boundary-coincidence test in the spirit of the merging method (Daza et al. 2018).
    For every ordered pair (c, d) the distribution of the distance (pixels) from points of B_c to the nearest
    point of B_d.  Wada: all distances stay O(1 pixel) at every resolution; non-Wada: a finite fraction of B_c
    lies far from B_d, and that distance in pixels grows with the resolution."""
    bnd, dist = boundary_maps(lab, present)
    out = merging_stats(bnd, dist, present)
    out["n_boundary_px"] = {int(c): int(bnd[c].sum()) for c in present}
    return out


def wada_grid_test(lab, uc, vc, sim_uv, K, present, n_samples, qmax, rng, dims,
                   sim_check=None, dop_check=None, dop_n=0):
    """Grid test (Daza et al. 2015): a boundary box (pixel + 8 neighbours in 2D; adjacent pair in 1D)
    is refined along the segments joining points of different colour (j / 2^q, odd j) with newly computed
    trajectories until it shows every present colour (Wada point) or q = qmax.

    v0.3: every refinement point that first brings a new colour into a box ("promotion point") is stored.
    sim_check (same simulator with dt/2) re-integrates all of them; W_verified counts a box as complete only
    if each colour comes from the grid itself or from a promotion point confirmed with dt/2.  Only the first
    point per (box, colour) is checked, so W_verified is a lower bound.  dop_check (DOP853) re-integrates a
    random subset of dop_n promotion points."""
    present = list(present)
    ncol = len(present)
    if ncol < 3:
        return dict(skipped=f"only {ncol} channels present; Wada needs >= 3")
    if dims == 2:
        H, W = lab.shape
        offs = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)]
        stack = np.stack([lab[1 + di:H - 1 + di, 1 + dj:W - 1 + dj] for di, dj in offs])
        badbox = (stack < 0).any(0)
        pres = np.stack([(stack == c).any(0) for c in range(K)])
        cnt = pres[present].sum(0)
        bnd = (cnt >= 2) & ~badbox
        ii, jj = np.nonzero(bnd)
        nb = int(ii.size)
        if nb == 0:
            return dict(n_boundary_boxes=0)
        sel = rng.choice(nb, size=min(n_samples, nb), replace=False)
        ci, cj = ii[sel] + 1, jj[sel] + 1
        colors = pres[:, ii[sel], jj[sel]].T.copy()
        seg_box, ua, va, ub, vb = [], [], [], [], []
        for di, dj in offs:
            if di == 0 and dj == 0:
                continue
            m = lab[ci + di, cj + dj] != lab[ci, cj]
            bx = np.nonzero(m)[0]
            seg_box.append(bx)
            ua.append(uc[cj[bx]])
            va.append(vc[ci[bx]])
            ub.append(uc[cj[bx] + dj])
            vb.append(vc[ci[bx] + di])
        seg_box = np.concatenate(seg_box)
        ua, va, ub, vb = map(np.concatenate, (ua, va, ub, vb))
    else:
        a, b = lab[:-1], lab[1:]
        bnd = (a >= 0) & (b >= 0) & (a != b)
        ii = np.nonzero(bnd)[0]
        nb = int(ii.size)
        if nb == 0:
            return dict(n_boundary_boxes=0)
        sel = rng.choice(nb, size=min(n_samples, nb), replace=False)
        i0 = ii[sel]
        colors = np.zeros((sel.size, K), dtype=bool)
        colors[np.arange(sel.size), lab[i0]] = True
        colors[np.arange(sel.size), lab[i0 + 1]] = True
        seg_box = np.arange(sel.size)
        ua, ub = uc[i0], uc[i0 + 1]
        va = vb = None
    m = colors.shape[0]
    init_colors = colors.copy()
    init_complete = colors[:, present].all(1)
    complete = init_complete.copy()
    history = []
    last_promo = 0
    promo_box, promo_col, promo_u, promo_v = [], [], [], []
    for q in range(1, qmax + 1):
        act = ~complete[seg_box]
        if not act.any():
            break
        fr = np.arange(1, 2 ** q, 2) / 2 ** q
        sb = np.repeat(seg_box[act], fr.size)
        f = np.tile(fr, int(act.sum()))
        pu = np.repeat(ua[act], fr.size) + f * (np.repeat(ub[act], fr.size) - np.repeat(ua[act], fr.size))
        if dims == 2:
            pv = np.repeat(va[act], fr.size) + f * (np.repeat(vb[act], fr.size) - np.repeat(va[act], fr.size))
            labs, _ = sim_uv(pu, pv)
        else:
            pv = None
            labs, _ = sim_uv(pu)
        before = colors[:, present].sum(1)
        ok = labs >= 0
        labc = np.where(ok, labs, 0)
        newc = ok & ~colors[sb, labc]
        if newc.any():
            idn = np.nonzero(newc)[0]
            key = sb[idn] * (K + 1) + labc[idn]
            _, first = np.unique(key, return_index=True)
            seln = idn[first]
            promo_box.append(sb[seln])
            promo_col.append(labc[seln])
            promo_u.append(pu[seln])
            promo_v.append(pv[seln] if dims == 2 else np.zeros(seln.size))
        colors[sb[ok], labs[ok]] = True
        after = colors[:, present].sum(1)
        promoted = int((after > before).sum())
        complete = colors[:, present].all(1)
        if promoted:
            last_promo = q
        history.append(dict(q=q, n_new_points=int(pu.size), promoted=promoted,
                            W=float(complete.mean())))
        log(f"    Wada grid q={q}: new points={pu.size}, promoted={promoted}, W={complete.mean():.4f}")
    W = float(complete.mean())
    se = math.sqrt(max(W * (1 - W), 1e-12) / m)
    ncount = colors[:, present].sum(1)
    distr = {int(j): float((ncount == j).mean()) for j in range(2, ncol + 1)}
    conv = None
    if len(history) >= 3:
        conv = float(history[-1]["W"] - history[-3]["W"])
    verification = None
    if sim_check is not None or (dop_check is not None and dop_n > 0):
        if promo_box:
            pb = np.concatenate(promo_box)
            pc = np.concatenate(promo_col)
            pu_all = np.concatenate(promo_u)
            pv_all = np.concatenate(promo_v)
        else:
            pb = pc = np.zeros(0, dtype=np.int64)
            pu_all = pv_all = np.zeros(0)
        verification = dict(n_promotion_points=int(pb.size))
        if sim_check is not None:
            if pb.size:
                log(f"    Wada grid: re-checking {pb.size} promotion points with dt/2")
                l2, _ = sim_check(pu_all, pv_all if dims == 2 else None)
                conf = l2 == pc
                colors_v = init_colors.copy()
                colors_v[pb[conf], pc[conf]] = True
                Wv = float(colors_v[:, present].all(1).mean())
                verification.update(dt_half_confirmed=float(conf.mean()), W_verified=Wv)
            else:
                verification.update(dt_half_confirmed=None, W_verified=W)
            log(f"    Wada grid: W_verified(dt/2) = {verification['W_verified']:.4f}  "
                f"(confirmed fraction {verification['dt_half_confirmed']})")
        if dop_check is not None and dop_n > 0 and pb.size:
            sub = rng.choice(pb.size, size=min(dop_n, pb.size), replace=False)
            log(f"    Wada grid: DOP853 on {sub.size} promotion points")
            l3 = dop_check(pu_all[sub], pv_all[sub] if dims == 2 else None)
            verification.update(dop853_n=int(sub.size), dop853_confirmed=float((l3 == pc[sub]).mean()))
    return dict(n_boundary_boxes=nb, n_sampled=int(m), W=W,
                W_ci95=[max(0.0, W - 1.96 * se), min(1.0, W + 1.96 * se)],
                W_at_grid_level=float(init_complete.mean()), color_count_distribution=distr,
                last_promotion_q=last_promo, qmax=qmax, W_change_last_two_levels=conv,
                converged=bool(last_promo < qmax), history=history,
                W_verified=None if verification is None else verification.get("W_verified"),
                promotion_verification=verification)


def uncertainty_scan(family, sim_uv, urange, vrange, eps_list, n, rng):
    """Direct f(eps): fraction of eps-separated pairs with different exits (Grebogi et al. 1983)."""
    us, vs = [], []
    tries = 0
    while sum(len(a) for a in us) < n and tries < 200:
        tries += 1
        m = 4 * n
        u = rng.uniform(urange[0], urange[1], m)
        v = rng.uniform(vrange[0], vrange[1], m) if family.dims == 2 else None
        *_, valid = family.states(u, v)
        us.append(u[valid])
        if family.dims == 2:
            vs.append(v[valid])
    u0 = np.concatenate(us)[:n]
    v0 = np.concatenate(vs)[:n] if family.dims == 2 else None
    l0, _ = sim_uv(u0, v0)
    rows = []
    for eps in eps_list:
        if family.dims == 2:
            ang = rng.uniform(0, TWO_PI, u0.size)
            l1, _ = sim_uv(u0 + eps * np.cos(ang), v0 + eps * np.sin(ang))
        else:
            l1, _ = sim_uv(u0 + eps * rng.choice([-1.0, 1.0], u0.size))
        ok = (l0 >= 0) & (l1 >= 0)
        nd = int((l0[ok] != l1[ok]).sum())
        rows.append(dict(eps=float(eps), n_pairs=int(ok.sum()), n_diff=nd,
                         f=float(nd / max(int(ok.sum()), 1))))
        log(f"    f(eps): eps={eps:.2e}  f={rows[-1]['f']:.4f}  pairs={rows[-1]['n_pairs']}")
    sel = [r for r in rows if 0 < r["f"] <= 0.3 and r["n_diff"] >= 10]
    fit = _fit_slope([math.log(r["eps"]) for r in sel], [math.log(r["f"]) for r in sel])
    return dict(rows=rows, alpha=None if fit is None else fit["slope"], fit=fit,
                eps_f0p1=eps_at_f(rows, 0.1), eps_f0p01=eps_at_f(rows, 0.01))


def eps_at_f(rows, target):
    """v0.3: sensitivity scale eps* where f(eps) first reaches `target` (log-log interpolation between the
    bracketing eps values).  status 'below_range' if f(eps_min) >= target already (eps* < eps_min),
    'above_range' if f never reaches target."""
    rs = sorted(rows, key=lambda r: r["eps"])
    if not rs:
        return dict(value=None, status="no_data")
    if rs[0]["f"] >= target:
        return dict(value=None, status="below_range", bound=rs[0]["eps"])
    for a, b in zip(rs[:-1], rs[1:]):
        if b["f"] >= target:
            if a["f"] > 0:
                la, lb = math.log(a["eps"]), math.log(b["eps"])
                fa, fb = math.log(a["f"]), math.log(b["f"])
                w = (math.log(target) - fa) / (fb - fa) if fb != fa else 1.0
                return dict(value=float(math.exp(la + w * (lb - la))), status="ok")
            return dict(value=float(b["eps"]), status="upper_bound")
    return dict(value=None, status="above_range", bound=rs[-1]["eps"])


def survival_curve(tesc, counted, T, dt):
    te = tesc[counted]
    n = te.size
    if n == 0:
        return dict(n=0)
    ts = np.geomspace(max(dt, 1e-4), T, 240)
    srt = np.sort(te)
    P = 1.0 - np.searchsorted(srt, ts, side="right") / n
    win = (P < 0.3) & (P > max(1e-3, 30.0 / n))
    fe = _fit_slope(ts[win], np.log(P[win])) if win.sum() >= 3 else None
    fp = _fit_slope(np.log(ts[win]), np.log(P[win])) if win.sum() >= 3 else None
    finite = te[np.isfinite(te)]
    return dict(n=int(n), t=ts.tolist(), P=P.tolist(),
                exp_rate=None if fe is None else -fe["slope"], exp_fit_r2=None if fe is None else fe["r2"],
                power_exponent=None if fp is None else -fp["slope"], power_fit_r2=None if fp is None else fp["r2"],
                median_exit_time=float(np.median(finite)) if finite.size else None,
                P_at_T=float((~np.isfinite(te)).mean()))


def _agree_split(lab_a, lab_b, t_ref):
    """Label agreement split at the median reference exit time.  Long chaotic transients are expected
    to disagree between integrators (sensitive dependence); short ones should agree."""
    both = (lab_a != LAB_UNRESOLVED) & (lab_b != LAB_UNRESOLVED)
    if not both.any():
        return None
    tm = float(np.median(t_ref[both]))
    early = both & (t_ref <= tm)
    late = both & (t_ref > tm)
    return dict(t_split=tm,
                agree_early=float((lab_a[early] == lab_b[early]).mean()) if early.any() else None,
                agree_late=float((lab_a[late] == lab_b[late]).mean()) if late.any() else None)


def verify_dt_half(be, model, exitf, st, lab_ref, te_ref, T, dt, chunk):
    x, y, px, py = st
    l2, t2, _ = integrate_chunked(be, model, exitf, x, y, px, py, T, 0.5 * dt, chunk)
    both = (lab_ref != LAB_UNRESOLVED) & (l2 != LAB_UNRESOLVED)
    agree = float((lab_ref[both] == l2[both]).mean()) if both.any() else None
    dt_med = float(np.median(np.abs(te_ref[both] - t2[both]))) if both.any() else None
    status = float(((lab_ref == LAB_UNRESOLVED) != (l2 == LAB_UNRESOLVED)).mean())
    return dict(n=int(x.size), label_agreement=agree, median_abs_exit_time_diff=dt_med,
                resolved_status_change_frac=status, split=_agree_split(lab_ref, l2, te_ref))


def verify_energy(be, model, exitf, st, T, dt, chunk):
    x, y, px, py = st
    E0 = model.energy(x, y, px, py)
    _, _, Ef = integrate_chunked(be, model, exitf, x, y, px, py, T, dt, chunk, record_energy=True)
    d = np.abs(Ef - E0)
    rel = d / np.maximum(np.abs(E0), 1.0)
    return dict(n=int(x.size), median_abs=float(np.nanmedian(d)), p99_abs=float(np.nanpercentile(d, 99)),
                max_abs=float(np.nanmax(d)), max_rel=float(np.nanmax(rel)))


def verify_dop853(model, exitf, st, lab_ref, te_ref, T):
    x, y, px, py = st
    labs, tes = dop853_labels(model, exitf, x, y, px, py, T)
    both = (lab_ref != LAB_UNRESOLVED) & (labs != LAB_UNRESOLVED)
    return dict(n=int(x.size),
                label_agreement=float((lab_ref[both] == labs[both]).mean()) if both.any() else None,
                median_abs_exit_time_diff=float(np.median(np.abs(te_ref[both] - tes[both]))) if both.any() else None,
                resolved_status_change_frac=float(((lab_ref == LAB_UNRESOLVED) != (labs == LAB_UNRESOLVED)).mean()),
                split=_agree_split(lab_ref, labs, te_ref))


def dop853_labels(model, exitf, x, y, px, py, T):
    """Exit labels and times with scipy DOP853 (rtol 1e-11, atol 1e-12), one trajectory at a time."""
    from scipy.integrate import solve_ivp
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    px = np.asarray(px, dtype=np.float64).reshape(-1)
    py = np.asarray(py, dtype=np.float64).reshape(-1)

    def rhs(t, s):
        fx, fy = model.force(s[0], s[1], t)
        return [s[2], s[3], fx, fy]

    def ev(t, s):
        return exitf.event(s[0], s[1], t)

    ev.terminal = True
    ev.direction = -1
    labs = np.full(x.size, LAB_UNRESOLVED, dtype=np.int64)
    tes = np.full(x.size, np.inf)
    for i in range(x.size):
        s0 = [float(x[i]), float(y[i]), float(px[i]), float(py[i])]
        if exitf.event(s0[0], s0[1], 0.0) <= 0:
            labs[i] = exitf.event_label(s0[0], s0[1])
            tes[i] = 0.0
            continue
        sol = solve_ivp(rhs, (0.0, T), s0, method="DOP853", rtol=1e-11, atol=1e-12, events=ev)
        if sol.t_events[0].size:
            s = sol.y_events[0][0]
            labs[i] = exitf.event_label(s[0], s[1])
            tes[i] = sol.t_events[0][0]
    return labs, tes


# =============================================================================== plotting
def _cmap(K):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    base = list(plt.get_cmap("tab10").colors) if K <= 10 else list(plt.get_cmap("tab20").colors)
    # -4 start-in-hole (light pink), -3 far (black), -2 invalid (white), -1 unresolved (gray), 0..K-1
    cols = [(1.0, 0.85, 0.9), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.6, 0.6, 0.6)] + base[:K]
    cmap = ListedColormap(cols)
    norm = BoundaryNorm(np.arange(-4.5, K, 1.0), cmap.N)
    return cmap, norm


def plot_2d(lab, te, ext, names, K, title, path_basin, path_time):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap, norm = _cmap(K)
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=150)
    ax.imshow(lab, origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest", aspect="auto")
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path_basin)
    plt.close(fig)
    with np.errstate(invalid="ignore", divide="ignore"):
        lt = np.where(np.isfinite(te) & (te > 0), np.log10(np.where(te > 0, te, 1.0)), np.nan)
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=150)
    im = ax.imshow(lt, origin="lower", extent=ext, cmap="viridis", interpolation="nearest", aspect="auto")
    fig.colorbar(im, ax=ax, label="log10 exit time")
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path_time)
    plt.close(fig)


def plot_1d(lab, te, uc, K, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap, norm = _cmap(K)
    fig, axs = plt.subplots(2, 1, figsize=(8, 4.5), dpi=150, sharex=True)
    axs[0].imshow(lab[None, :], extent=[uc[0], uc[-1], 0, 1], cmap=cmap, norm=norm,
                  interpolation="nearest", aspect="auto")
    axs[0].set_yticks([])
    axs[0].set_title(title, fontsize=8)
    ok = np.isfinite(te) & (te > 0)
    axs[1].semilogy(uc[ok], te[ok], ",", color="k")
    axs[1].set_xlabel("theta_0")
    axs[1].set_ylabel("exit time")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_zoom(panels, names, K, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap, norm = _cmap(K)
    n = len(panels)
    fig, axs = plt.subplots(1, n, figsize=(4.2 * n, 4.0), dpi=150)
    axs = np.atleast_1d(axs)
    for ax, (lab, ext, t) in zip(axs, panels):
        ax.imshow(lab, origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest", aspect="auto")
        ax.set_title(t, fontsize=8)
        ax.set_xlabel(names[0])
        ax.set_ylabel(names[1])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_landscape(model, land, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rmax = 1.3 * max([c["r"] for c in land["critical_points"]] + [1.0])
    g = np.linspace(-rmax, rmax, 501)
    X, Y = np.meshgrid(g, g)
    Z = model.U(X, Y)
    lo, hi = land["U_min"], land["U_saddle"] + 2 * max(land["barrier"], 1e-9)
    fig, ax = plt.subplots(figsize=(6, 5.4), dpi=150)
    cs = ax.contourf(X, Y, np.clip(Z, lo, hi), levels=40, cmap="cividis")
    fig.colorbar(cs, ax=ax, label="U (clipped)")
    mk = {"min": "o", "saddle": "x", "max": "^", "degenerate": "s"}
    for c in land["critical_points"]:
        ax.plot(c["x"], c["y"], mk[c["kind"]], color="r", ms=5)
    for c, r in zip(land["minima"], land["hole_radii"]):
        ax.add_patch(plt.Circle((c["x"], c["y"]), r, fill=False, color="w", lw=1))
    ax.set_aspect("equal")
    ax.set_title("U, critical points (o min, x saddle, ^ max, s degenerate), holes", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_track(track, ramp, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mus = [r["mu"] for r in track]
    fig, axs = plt.subplots(2, 1, figsize=(6, 5), dpi=150, sharex=True)
    axs[0].plot(mus, [r["n_min"] for r in track], "o-")
    axs[0].set_ylabel("number of minima")
    axs[1].plot(mus, [r["U_saddle"] for r in track], "x-", label="U_saddle")
    axs[1].plot(mus, [r["U_min"] if r["U_min"] is not None else np.nan for r in track], "o-", label="U_min")
    axs[1].set_xlabel("mu")
    axs[1].legend(fontsize=7)
    axs[0].set_title(f"landscape along the ramp {ramp.mu0:g} -> {ramp.mu1:g} (T_ramp={ramp.T_ramp:g})", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# =============================================================================== json
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# =============================================================================== main
def build_parser():
    p = argparse.ArgumentParser(description="M0/M1/M2 basin, Wada and escape analysis for K-fold SB potentials")
    p.add_argument("--model", choices=["m0", "m1", "m2"], required=True)
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--gamma", type=float, default=0.5, help="coefficient of Re(z^K) (Rossetto: 1/2)")
    p.add_argument("--kappa", type=float, default=0.0)
    p.add_argument("--P", type=float, default=4.0, help="confinement power (Kerr: 4)")
    p.add_argument("--mu", type=float, default=0.0, help="frozen pump (m0/m1)")
    p.add_argument("--mu0", type=float, default=-1.0, help="m2: pump at t = 0")
    p.add_argument("--mu1", type=float, default=0.5, help="m2: pump after the ramp")
    p.add_argument("--T-ramp", type=float, default=100.0, help="m2: ramp duration")
    p.add_argument("--T-hold", type=float, default=200.0, help="m2: time at mu1 after the ramp (T = T_ramp + T_hold)")
    p.add_argument("--ramp-shape", choices=["linear", "smooth"], default="linear")
    p.add_argument("--hole-start-time", type=float, default=0.0, help="m2: holes active only for t >= this")
    p.add_argument("--track-n", type=int, default=21, help="m2: number of mu values for the landscape track")
    p.add_argument("--hx", type=float, default=0.0)
    p.add_argument("--hy", type=float, default=0.0)
    p.add_argument("--family", choices=list(Family.KINDS), default="pplane")
    p.add_argument("--E", type=float, default=None, help="absolute energy (M0 default 1; M2 at t=0)")
    p.add_argument("--dE", type=float, default=None,
                   help="M1: E = U_saddle + dE * (U_saddle - U_min)  (ignored if --E is given)")
    p.add_argument("--pmode", choices=["tangential", "radial", "fixed"], default="tangential")
    p.add_argument("--phi", type=float, default=0.0)
    p.add_argument("--z0", type=float, nargs=2, default=[0.0, 0.0])
    p.add_argument("--r0", type=float, default=None, help="circle1d radius (M0 default 1)")
    p.add_argument("--L", type=float, default=None, help="half-width of the default square slice")
    p.add_argument("--res", type=int, default=800, help="2D grid points per axis")
    p.add_argument("--res1d", type=int, default=20000)
    p.add_argument("--urange", type=float, nargs=2, default=None)
    p.add_argument("--vrange", type=float, nargs=2, default=None)
    p.add_argument("--T", type=float, default=None, help="max time (M0 50, M1 300, M2 T_ramp + T_hold)")
    p.add_argument("--dt", type=float, default=None, help="time step (M0 1e-3, M1/M2 4e-3)")
    p.add_argument("--R-esc", type=float, default=5.0, help="M0 escape radius (Rossetto: 5)")
    p.add_argument("--hole-frac", type=float, default=0.3,
                   help="hole radius / distance from minimum to nearest non-minimum critical point")
    p.add_argument("--keep-start-in-hole", action="store_true",
                   help="count initial conditions that start inside a hole (default: excluded, label -4)")
    p.add_argument("--analysis-hole-frac", type=float, default=None,
                   help="v0.3, m1/m2: also exclude (label -4) initial positions inside disks of radius "
                        "analysis_hole_frac x (min-to-critical-point distance) around every minimum; the "
                        "dynamics still uses --hole-frac.  Gives a common analysis region across hole sizes.")
    p.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    p.add_argument("--device", default="cpu")
    p.add_argument("--chunk", type=int, default=None)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--box-sizes", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25])
    p.add_argument("--wada-samples", type=int, default=1000)
    p.add_argument("--wada-qmax", type=int, default=11)
    p.add_argument("--no-wada-verify", action="store_true",
                   help="v0.3: skip the dt/2 re-check of Wada refinement promotion points")
    p.add_argument("--wada-dop-n", type=int, default=100,
                   help="v0.3: number of promotion points re-checked with DOP853 (0 = off)")
    p.add_argument("--feps-samples", type=int, default=4000)
    p.add_argument("--feps-min", type=float, default=1e-7)
    p.add_argument("--feps-max", type=float, default=1e-1)
    p.add_argument("--feps-n", type=int, default=13)
    p.add_argument("--verify-n", type=int, default=20000)
    p.add_argument("--dop-n", type=int, default=200)
    p.add_argument("--zoom-center", type=float, nargs=2, default=None)
    p.add_argument("--zoom-levels", type=int, default=3)
    p.add_argument("--zoom-factor", type=float, default=10.0)
    p.add_argument("--zoom-res", type=int, default=None)
    p.add_argument("--out", default="runs")
    p.add_argument("--tag", default=None)
    return p


def run(args):
    t_all = time.time()
    rng = np.random.default_rng(args.seed)
    be = Backend(args.backend, args.device)
    chunk = args.chunk or (4_000_000 if args.backend == "torch" else 1_000_000)
    exclude_start = not args.keep_start_in_hole
    notes = []
    land = None
    track = None
    ramp = None

    if args.model == "m0":
        if args.kappa or args.mu or args.hx or args.hy:
            notes.append("m0 with nonzero kappa/mu/h: still uses escape exits")
        model = Model(args.K, args.gamma, args.kappa, args.P, args.mu, args.hx, args.hy)
        exitf = EscapeExit(args.K, args.R_esc)
        E = 1.0 if args.E is None else args.E
        T = 50.0 if args.T is None else args.T
        dt = 1e-3 if args.dt is None else args.dt
        r0 = 1.0 if args.r0 is None else args.r0
    else:
        if args.model == "m1":
            model = Model(args.K, args.gamma, args.kappa, args.P, args.mu, args.hx, args.hy)
            final = model
        else:
            ramp = PumpRamp(args.mu0, args.mu1, args.T_ramp, args.ramp_shape)
            model = Model(args.K, args.gamma, args.kappa, args.P, args.mu0, args.hx, args.hy, schedule=ramp)
            final = model.frozen_copy(args.mu1)
        if not final.confining():
            notes.append("WARNING: potential is not confining (need P > K, or P == K and kappa/P > |gamma|); "
                         "trajectories can reach R_far (label -3)")
        land = analyze_landscape(final, args.hole_frac)
        notes += land["warnings"]
        if len(land["minima"]) < 2:
            raise SystemExit(f"found {len(land['minima'])} minima in the (final) landscape; holes need >= 2.")
        if len(land["minima"]) != args.K:
            notes.append(f"found {len(land['minima'])} minima for K={args.K}")
        rmax_w = max(c["r"] for c in land["minima"])
        exitf = HoleExit([(c["x"], c["y"]) for c in land["minima"]], land["hole_radii"],
                         20.0 * max(1.0, rmax_w), t_on=args.hole_start_time if args.model == "m2" else 0.0)
        if args.model == "m1":
            if args.E is not None:
                E = args.E
            elif args.dE is not None:
                E = land["U_saddle"] + args.dE * land["barrier"]
            else:
                E = land["U_saddle"] + 0.5 * land["barrier"]
                if args.family in ("pplane", "qplane"):
                    notes.append("no --E/--dE given: using dE = 0.5")
            T = 300.0 if args.T is None else args.T
        else:
            E = args.E
            if args.family in ("pplane", "qplane") and E is None:
                raise SystemExit("m2 with pplane/qplane needs --E (energy at t = 0, mu = mu0)")
            T = (args.T_ramp + args.T_hold) if args.T is None else args.T
            mus = np.linspace(args.mu0, args.mu1, max(2, args.track_n))
            log(f"  tracking the landscape at {len(mus)} pump values")
            track = landscape_track(model, mus, args.hole_frac)
        dt = 4e-3 if args.dt is None else args.dt
        r0 = 0.5 * rmax_w if args.r0 is None else args.r0

    fam = Family(args.family, model, E=E, pmode=args.pmode, phi=args.phi, z0=args.z0, r0=r0)
    if args.family == "pplane" and not fam.xaxis_monotone:
        notes.append("WARNING: U(x,0) not monotone beyond its minimum; pplane root is the outermost-branch "
                     "bisection and may be ambiguous")
    Kc = exitf.K

    # ---- ranges
    if fam.dims == 1:
        urange = args.urange or [0.0, TWO_PI]
        vrange = None
    elif args.urange and args.vrange:
        urange, vrange = args.urange, args.vrange
    else:
        if args.L is not None:
            L = args.L
        elif args.model == "m0":
            L = 1.5
        elif args.family == "pplane":
            L = 1.02 * math.sqrt(2.0 * max(E - fam.U_lo, 1e-12))
        elif args.family in ("qplane", "qplane_p0") and args.model == "m1":
            L = 1.25 * (max(c["r"] for c in land["minima"]) + max(land["hole_radii"]))
        elif args.model == "m2":
            L = 0.3
        else:
            L = 2.0 * math.sqrt(2.0 * max(land["barrier"], 1e-12))
        urange = args.urange or [-L, L]
        vrange = args.vrange or [-L, L]

    if args.model == "m2":
        tag = args.tag or (f"m2_K{args.K}_{args.family}_k{args.kappa:g}_mu{args.mu0:g}to{args.mu1:g}"
                           f"_Tr{args.T_ramp:g}_{args.ramp_shape}_hf{args.hole_frac:g}_r{args.res}")
    else:
        tag = args.tag or (f"{args.model}_K{args.K}_{args.family}_k{args.kappa:g}_mu{args.mu:g}"
                           f"_h{args.hx:g},{args.hy:g}_E{E:.4g}_hf{args.hole_frac:g}_r"
                           f"{args.res if fam.dims == 2 else args.res1d}")
    os.makedirs(args.out, exist_ok=True)
    pref = os.path.join(args.out, tag)
    log(f"run {tag}  v{VERSION}  backend={args.backend}:{args.device}  E={E}  T={T}  dt={dt}")
    if land is not None:
        log(f"  (final) minima={len(land['minima'])}  U_min={land['U_min']:.5g}  U_saddle={land['U_saddle']:.5g}  "
            f"hole radii={['%.3g' % r for r in land['hole_radii']]}")
        plot_landscape(final, land, pref + "_landscape.png")
    if track is not None:
        plot_track(track, ramp, pref + "_track.png")

    mask_fn = None
    mask_info = None
    if args.analysis_hole_frac is not None:
        if land is None:
            raise SystemExit("--analysis-hole-frac needs a model with readout holes (m1/m2)")
        if args.family not in ("qplane", "qplane_p0"):
            notes.append(f"--analysis-hole-frac with family {args.family}: mask acts on initial positions only")
        a_r = [r / args.hole_frac * args.analysis_hole_frac for r in land["hole_radii"]]
        mask_fn = make_position_mask([(c["x"], c["y"]) for c in land["minima"]], a_r)
        mask_info = dict(analysis_hole_frac=args.analysis_hole_frac, radii=a_r)
        log(f"  analysis mask: hole_frac {args.analysis_hole_frac:g}, radii={['%.3g' % r for r in a_r]}")

    sim_uv = make_sim(be, model, exitf, fam, T, dt, chunk, exclude_start, mask_fn)
    sim_check = None if args.no_wada_verify else make_sim(be, model, exitf, fam, T, 0.5 * dt, chunk,
                                                          exclude_start, mask_fn)

    def dop_check(u, v=None):
        xs, ys, pxs, pys, valid = fam.states(u, v)
        labs, tes = dop853_labels(model, exitf, xs, ys, pxs, pys, T)
        labs = mark_start(labs, tes, exclude_start)
        labs = np.where(np.asarray(valid).reshape(-1), labs, LAB_INVALID)
        apply_mask(labs, np.asarray(xs).reshape(-1), np.asarray(ys).reshape(-1), mask_fn)
        return labs

    # ---- main grid
    t0 = time.time()
    if fam.dims == 2:
        uc, du = pixel_centers(urange[0], urange[1], args.res)
        vc, dv = pixel_centers(vrange[0], vrange[1], args.res)
        UU, VV = np.meshgrid(uc, vc)
        x, y, px, py, valid = fam.states(UU, VV)
        lab = np.full(UU.shape, LAB_INVALID, dtype=np.int64)
        te = np.full(UU.shape, np.nan)
        vi = np.nonzero(valid.ravel())[0]
        log(f"  grid {args.res}x{args.res}: {vi.size} valid initial conditions")
        l, t, _ = integrate_chunked(be, model, exitf, x.ravel()[vi], y.ravel()[vi], px.ravel()[vi],
                                    py.ravel()[vi], T, dt, chunk, verbose=True)
        lab.reshape(-1)[vi] = mark_start(l, t, exclude_start)
        te.reshape(-1)[vi] = t
        n_masked = apply_mask(lab, x, y, mask_fn)
        pix = du
        ext = [urange[0], urange[1], vrange[0], vrange[1]]
    else:
        uc, du = pixel_centers(urange[0], urange[1], args.res1d)
        vc = None
        x, y, px, py, valid = fam.states(uc)
        lab = np.full(uc.shape, LAB_INVALID, dtype=np.int64)
        te = np.full(uc.shape, np.nan)
        vi = np.nonzero(valid)[0]
        l, t, _ = integrate_chunked(be, model, exitf, x[vi], y[vi], px[vi], py[vi], T, dt, chunk, verbose=True)
        lab[vi] = mark_start(l, t, exclude_start)
        te[vi] = t
        n_masked = apply_mask(lab, x, y, mask_fn)
        pix = du
    t_grid = time.time() - t0
    log(f"  grid done in {t_grid:.1f}s")

    fr = channel_fractions(lab, Kc)
    present = fr["present_channels"]
    if fr["unresolved"] > 0.01:
        notes.append(f"unresolved fraction {fr['unresolved']:.3f} > 1%: increase T or check KAM islands")
    if fr["start_in_hole"] > 0.05:
        notes.append(f"{fr['start_in_hole']:.3f} of valid ICs start inside a hole (excluded={exclude_start})")
    np.savez_compressed(pref + "_grid.npz", labels=lab.astype(np.int8), t_exit=te.astype(np.float32),
                        u=uc, v=vc if vc is not None else np.array([]),
                        urange=np.array(urange), vrange=np.array(vrange if vrange else []))
    if args.model == "m2":
        title = (f"m2 K={args.K} kappa={args.kappa:g} mu {args.mu0:g}->{args.mu1:g} T_ramp={args.T_ramp:g} "
                 f"({args.ramp_shape}) {args.family}")
    else:
        title = (f"{args.model} K={args.K} kappa={args.kappa:g} mu={args.mu:g} h=({args.hx:g},{args.hy:g}) "
                 f"E={E:.4g} {args.family}")
    if fam.dims == 2:
        plot_2d(lab, te, ext, fam.axis_names(), Kc, title, pref + "_basin.png", pref + "_time.png")
    else:
        plot_1d(lab, te, uc, Kc, title, pref + "_basin1d.png")

    metrics = dict(version=VERSION, tag=tag, argv=sys.argv, model=model.describe(), exit=exitf.describe(),
                   family=fam.describe(), E=E, T=T, dt=dt, urange=urange, vrange=vrange,
                   res=args.res if fam.dims == 2 else args.res1d, backend=f"{args.backend}:{args.device}",
                   exclude_start_in_hole=exclude_start, grid_seconds=t_grid, fractions=fr)
    if land is not None:
        metrics["landscape"] = land
    if track is not None:
        metrics["landscape_track"] = track
    if mask_info is not None:
        mask_info["n_masked_extra"] = int(n_masked)
        mask_info["frac_masked_extra"] = float(n_masked / max(int((lab != LAB_INVALID).sum()), 1))
        metrics["analysis_mask"] = mask_info
    if land is not None and len(land["minima"]) >= 2:
        Us = [float(c["U"]) for c in land["minima"]]
        order = np.argsort(Us)
        gap = Us[int(order[1])] - Us[int(order[0])]
        if gap > 1e-9 * max(1.0, abs(land["barrier"])):
            k0 = int(order[0])
            metrics["lowest_well"] = dict(channel=k0, U=Us[k0], U_gap=float(gap),
                                          fraction=fr.get(f"ch{k0}"))
            log(f"  lowest well = channel {k0} (gap {gap:.4g}): fraction {fr.get(f'ch{k0}'):.4f}")

    # ---- diagnostics
    log("  basin entropy")
    metrics["basin_entropy"] = basin_entropy(lab, pix, args.box_sizes, fam.dims)
    if fam.dims == 2 and len(present) >= 2:
        log("  merging-type boundary coincidence")
        metrics["merging"] = merging_test(lab, present)
    if args.wada_samples > 0:
        log("  Wada grid test")
        metrics["wada_grid"] = wada_grid_test(lab, uc, vc, sim_uv, Kc, present, args.wada_samples,
                                              args.wada_qmax, rng, fam.dims, sim_check=sim_check,
                                              dop_check=dop_check, dop_n=args.wada_dop_n)
    if args.feps_samples > 0:
        log("  uncertainty f(eps)")
        eps_list = np.geomspace(args.feps_min, args.feps_max, args.feps_n)
        metrics["uncertainty"] = uncertainty_scan(fam, sim_uv, urange, vrange or [0, 0], eps_list,
                                                  args.feps_samples, rng)
    metrics["survival"] = survival_curve(te.ravel(), is_counted(lab.ravel()), T, dt)

    # ---- verification
    flat_ok = np.nonzero(is_counted(lab.ravel()))[0]
    if args.verify_n > 0 and flat_ok.size:
        sub = rng.choice(flat_ok, size=min(args.verify_n, flat_ok.size), replace=False)
        st = (x.ravel()[sub], y.ravel()[sub], px.ravel()[sub], py.ravel()[sub])
        log("  verification: dt/2")
        metrics["verify_dt_half"] = verify_dt_half(be, model, exitf, st, lab.ravel()[sub], te.ravel()[sub],
                                                   T, dt, chunk)
        if args.model != "m2":
            log("  verification: energy drift")
            metrics["verify_energy"] = verify_energy(be, model, exitf, st, T, dt, chunk)
    if args.dop_n > 0 and flat_ok.size:
        sub = rng.choice(flat_ok, size=min(args.dop_n, flat_ok.size), replace=False)
        st = (x.ravel()[sub], y.ravel()[sub], px.ravel()[sub], py.ravel()[sub])
        log("  verification: DOP853")
        metrics["verify_dop853"] = verify_dop853(model, exitf, st, lab.ravel()[sub], te.ravel()[sub], T)

    # ---- zoom
    if args.zoom_center is not None and fam.dims == 2:
        zr = args.zoom_res or args.res
        cu, cv = args.zoom_center
        hw_u = 0.5 * (urange[1] - urange[0])
        hw_v = 0.5 * (vrange[1] - vrange[0])
        panels = [(lab, ext, "full")]
        zinfo = []
        zfile = {}
        for lev in range(1, args.zoom_levels + 1):
            f = args.zoom_factor ** lev
            ur = [cu - hw_u / f, cu + hw_u / f]
            vr = [cv - hw_v / f, cv + hw_v / f]
            zu, zdu = pixel_centers(ur[0], ur[1], zr)
            zv, _ = pixel_centers(vr[0], vr[1], zr)
            ZU, ZV = np.meshgrid(zu, zv)
            log(f"  zoom level {lev}: x{f:g}")
            zl, zt = sim_uv(ZU, ZV)
            zext = [ur[0], ur[1], vr[0], vr[1]]
            panels.append((zl, zext, f"zoom x{f:g}"))
            zfr = channel_fractions(zl, Kc)
            zbe = basin_entropy(zl, zdu, args.box_sizes, 2)
            zm = merging_test(zl, zfr["present_channels"]) if len(zfr["present_channels"]) >= 2 else None
            zinfo.append(dict(level=lev, factor=f, urange=ur, vrange=vr, fractions=zfr, basin_entropy=zbe,
                              merging=zm))
            zfile[f"labels_L{lev}"] = zl.astype(np.int8)
            zfile[f"t_exit_L{lev}"] = zt.astype(np.float32)
        np.savez_compressed(pref + "_zoom.npz", **zfile)
        plot_zoom(panels, fam.axis_names(), Kc, pref + "_zoom.png")
        metrics["zoom"] = zinfo

    metrics["notes"] = notes
    metrics["total_seconds"] = time.time() - t_all
    with open(pref + "_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(_jsonable(metrics), fh, indent=1)
    log(f"done {tag} in {metrics['total_seconds']:.1f}s -> {pref}_metrics.json")
    for n_ in notes:
        log("  NOTE: " + n_)
    return metrics


def main(argv=None):
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    main()
