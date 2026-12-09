#!/usr/bin/env python
"""
qsb_wave.py  v0.1 (2026-10-30)
Quantised multistate SB unit = Schroedinger waves on the Eisenhart-Bargmann pp-wave of wada_sb.py.

    i hbar d_t psi = [ -hbar^2/2 Laplacian + U(x, y, t) - i W(x, y) ] psi
    U = gamma Re(z^K) + kappa |z|^P / P - mu(t) |z|^2 / 2 - hx x - hy y   (same Model / PumpRamp as wada_sb.py)

Geometry: on ds^2 = dx.dx + 2 dt ds - 2 U dt^2 the null geodesics are the classical SB trajectories and
the massless wave equation, with Phi = exp(i s / hbar) psi, is exactly the Schroedinger equation above.
hbar is the wavelength along the null direction; hbar -> 0 is geometric optics (= classical SB).

Readout: the classical absorbing holes of wada_sb.py (disks of radius hole_frac * d_k around the K minima
of the final landscape) become a complex absorbing potential W = W0 (1 - d^2/R_k^2)^2 inside hole k.
The probability absorbed in hole k is the quantum outcome probability P_k.  A weak CAP near the box edge
removes anything that would reach the boundary (reported as 'far').

Classical reference (same model, same holes): truncated Wigner (TWA) = classical trajectories sampled from
the Wigner function of the initial coherent state (Gaussian, variance hbar/2 in each of x, y, px, py),
integrated with wada_sb.integrate (velocity Verlet), plus the single classical trajectory of the centre.

Modes
  line    a line of coherent states.  --family origin_p: z = 0, p0 = s (cos phi, sin phi), s in [-L, L]
          (the SB start used in runs_v3 v3_m2 / jacobi_quick).  --family qline: q0 = c + s (cos phi, sin phi),
          tangential momentum at E = U_saddle + dE * barrier (static M1 qplane slices; use with --static).
          Metrics per (hbar, T_ramp):
            f_unc   fraction of packets whose outcome is not decided (max_k P_k < 0.9)
            f_allK  among undecided packets, fraction with every P_k > 0.05  ('quantum Wada signature';
                    classical prediction: -> Wada measure W as hbar -> 0; two-colour boundaries give 2 outcomes)
            H       mean outcome entropy;  L1 = mean sum_k |P_k(quantum) - P_k(TWA)|
          Prediction to test: f_unc ~ hbar^(alpha/2) with alpha the classical uncertainty exponent
          (runs_v3: alpha_feps = 0.96, 0.81, 0.69, 0.57, 0.47, 0.41, 0.31 for T_ramp = 10 ... 300).
  vacuum  the vacuum of the mu0 well (coherent state at z = 0, p = 0) for each --hx; P_k, p_lowest (deepest
          well), decision pump value (median mu of the absorption flux), quantum vs TWA.
          Predictions: hx = 0 gives 1/K (symmetry check); median decision mu from adiabatic_decision.py.

Cost: grid N ~ 2 Lbox pmax / (pi hbar) (auto), one FFT pair per step and state; --batch states at once.
  hbar = 0.01 -> N ~ 576;  0.005 -> ~1152;  0.0025 -> ~2304.  T = T_ramp + T_hold, dt default 5e-3.
  Use a GPU (--device cuda:0; torch); one process per GPU for different hbar values.
  Accuracy: repeat one configuration with --dt halved and with a larger --N; P_k should not move.

Usage (folder that holds wada_sb.py):
  python qsb_wave.py --mode line --hbar 0.02 0.01 --T-ramp 10 30 --n-line 9 --n-twa 500 --out qsb_smoke
  python qsb_wave.py --mode line --hbar 0.02 0.01 0.005 0.0025 --T-ramp 10 30 100 --device cuda:0 --out qsb_line
  python qsb_wave.py --mode vacuum --hbar 0.02 0.01 0.005 --T-ramp 10 30 100 300 \
      --hx 0 -0.005 -0.01 -0.02 --device cuda:1 --out qsb_vac
  python qsb_wave.py --mode line --family qline --static --dE 0.3 --L 1.0 --hbar 0.01 0.005 --out qsb_static
Outputs: <out>/qsb_summary.csv, <out>/qsb_report.txt, <out>/qsb_<tag>.npz, <out>/qsb_<tag>.png,
         <out>/qsb_fits.json (line mode, hbar scaling)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import wada_sb as W  # noqa: E402

VERSION = "0.1.0 (2026-10-30)"

# reference values from runs_v3 (v3_m2, K=3, gamma=0.5, kappa=1, P=4, mu -1 -> 0.5, origin_p);
# valid only for these default parameters
REF_ALPHA_FEPS = {10: 0.96, 30: 0.81, 50: 0.69, 100: 0.57, 150: 0.47, 200: 0.41, 300: 0.31}
REF_W_VERIFIED = {10: 0.28, 30: 0.686, 50: 0.961, 100: 0.987, 150: 0.986, 200: 0.988, 300: 0.985}
REF_MU_EXIT = {10: 0.345, 30: -0.159, 100: -0.306, 300: -0.388}     # jacobi_n1e4, classical ensemble


# ============================================================================= array backend
class Arr:
    """torch (CPU/GPU) when available, else numpy.  complex128 / float64 throughout."""

    def __init__(self, device="auto"):
        self.torch = None
        self.dev = None
        if device != "numpy":
            try:
                import torch
                if device == "auto":
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                self.torch = torch
                self.dev = torch.device(device)
            except ImportError:
                self.torch = None
        self.name = "numpy" if self.torch is None else f"torch:{self.dev}"

    def real(self, a):
        a = np.ascontiguousarray(a, dtype=np.float64)
        return a.copy() if self.torch is None else self.torch.from_numpy(a.copy()).to(self.dev)

    def cplx(self, a):
        a = np.ascontiguousarray(a, dtype=np.complex128)
        return a.copy() if self.torch is None else self.torch.from_numpy(a.copy()).to(self.dev)

    def zeros(self, shape):
        if self.torch is None:
            return np.zeros(shape, dtype=np.float64)
        return self.torch.zeros(shape, dtype=self.torch.float64, device=self.dev)

    def exp(self, a):
        return np.exp(a) if self.torch is None else self.torch.exp(a)

    def fft2(self, a):
        return np.fft.fft2(a, axes=(-2, -1)) if self.torch is None else self.torch.fft.fft2(a)

    def ifft2(self, a):
        return np.fft.ifft2(a, axes=(-2, -1)) if self.torch is None else self.torch.fft.ifft2(a)

    @staticmethod
    def abs2(a):
        return a.real * a.real + a.imag * a.imag

    def sum2(self, a):
        return a.sum(axis=(-2, -1)) if self.torch is None else a.sum(dim=(-2, -1))

    def np(self, a):
        if self.torch is None:
            return np.asarray(a)
        return a.detach().cpu().numpy()


# ============================================================================= model, holes, grid
def mu_function(args, T_ramp):
    if args.static:
        return (lambda t: args.mu1), None
    ramp = W.PumpRamp(args.mu0, args.mu1, T_ramp, args.ramp_shape)
    return ramp, ramp


def build_model(args, T_ramp, hx, hy=0.0):
    """Model with the pump schedule (or frozen at mu1 for --static), holes from the final landscape."""
    mu_of, ramp = mu_function(args, T_ramp)
    if args.static:
        model = W.Model(args.K, args.gamma, args.kappa, args.P, args.mu1, hx, hy)
    else:
        model = W.Model(args.K, args.gamma, args.kappa, args.P, args.mu0, hx, hy, schedule=ramp)
    final = W.Model(args.K, args.gamma, args.kappa, args.P, args.mu1, hx, hy)
    land = W.analyze_landscape(final, args.hole_frac)
    if len(land["minima"]) != args.K:
        raise SystemExit(f"hx={hx}: found {len(land['minima'])} minima of the final landscape, expected {args.K}")
    if land["warnings"]:
        W.log("  landscape warnings: " + "; ".join(land["warnings"]))
    centers = [(c["x"], c["y"]) for c in land["minima"]]
    radii = list(land["hole_radii"])
    rmax = max(c["r"] for c in land["minima"])
    exitf = W.HoleExit(centers, radii, 20.0 * max(1.0, rmax))
    deepest = int(np.argmin([c["U"] for c in land["minima"]]))
    return model, mu_of, land, centers, radii, exitf, deepest


class Grid:
    """Square box [-Lb, Lb)^2, N x N points; X[iy, ix] = x[ix], Y[iy, ix] = x[iy]."""

    def __init__(self, N, Lb):
        self.N = int(N)
        self.Lb = float(Lb)
        self.dx = 2.0 * Lb / N
        self.x = (np.arange(N) - N // 2) * self.dx
        self.X, self.Y = np.meshgrid(self.x, self.x, indexing="xy")
        k = 2.0 * math.pi * np.fft.fftfreq(N, d=self.dx)
        KX, KY = np.meshgrid(k, k, indexing="xy")
        self.K2 = KX * KX + KY * KY
        self.dA = self.dx * self.dx

    def pmax(self, hbar):
        return hbar * math.pi / self.dx


def auto_N(Lb, pmax, hbar, mult=32):
    n = int(math.ceil(2.0 * Lb * pmax / (math.pi * hbar)))
    return int(mult * math.ceil(n / mult))


def cap_setup(grid, centers, radii, W0, W0_edge, edge_frac):
    """Hole CAP (per hole, on a bounding slice) and edge CAP."""
    X, Y = grid.X, grid.Y
    Wh = np.zeros_like(X)
    slices = []
    for (cx, cy), R in zip(centers, radii):
        d2 = (X - cx) ** 2 + (Y - cy) ** 2
        inside = d2 < R * R
        prof = np.where(inside, (1.0 - d2 / (R * R)) ** 2, 0.0)
        Wh = Wh + W0 * prof
        ix = np.nonzero(np.abs(grid.x - cx) <= R + grid.dx)[0]
        iy = np.nonzero(np.abs(grid.x - cy) <= R + grid.dx)[0]
        if ix.size == 0 or iy.size == 0:
            raise SystemExit("hole outside the box: increase --Lbox")
        slices.append((slice(int(iy.min()), int(iy.max()) + 1), slice(int(ix.min()), int(ix.max()) + 1)))
    r = np.hypot(X, Y)
    Re = edge_frac * grid.Lb
    We = np.where(r > Re, W0_edge * ((r - Re) / (grid.Lb - Re)) ** 2, 0.0)
    # holes must not touch the edge CAP
    for (cx, cy), R in zip(centers, radii):
        if math.hypot(cx, cy) + R >= Re:
            raise SystemExit("a hole reaches the edge absorber: increase --Lbox")
    return Wh, We, slices


# ============================================================================= initial states
def coherent(grid, q0, p0, hbar):
    """Minimum-uncertainty packet, |psi|^2 ~ exp(-|r - q0|^2 / hbar): var hbar/2 in x, y, px, py
    (vacuum of the mu0 = -1 well, omega0 = 1, displaced to (q0, p0))."""
    X, Y = grid.X, grid.Y
    dxq, dyq = X - q0[0], Y - q0[1]
    g = np.exp(-(dxq * dxq + dyq * dyq) / (2.0 * hbar) + 1j * (p0[0] * dxq + p0[1] * dyq) / hbar)
    nrm = math.sqrt(float((np.abs(g) ** 2).sum() * grid.dA))
    return g / nrm


def line_points(args, model, land, mu_t0):
    """Centres (q0, p0) of the packets on the line; invalid points (qline below the energy) flagged."""
    s = np.linspace(-args.L, args.L, args.n_line)
    e = np.array([math.cos(args.phi), math.sin(args.phi)])
    if args.family == "origin_p":
        q = np.zeros((s.size, 2)) + np.asarray(args.center)[None, :]
        p = s[:, None] * e[None, :]
        return s, q, p, np.ones(s.size, dtype=bool)
    # qline: positions on the line, tangential momentum at E = U_saddle + dE * barrier (as wada_sb.py --dE)
    E = land["U_saddle"] + args.dE * land["barrier"]
    q = np.asarray(args.center)[None, :] + s[:, None] * e[None, :]
    frozen = model.frozen_copy(mu_t0)
    Uq = np.array([float(frozen.U(a, b)) for a, b in q])
    ok = Uq < E
    pm = np.sqrt(np.maximum(0.0, 2.0 * (E - Uq)))
    r = np.hypot(q[:, 0], q[:, 1])
    tx = np.where(r > 1e-12, -q[:, 1] / np.maximum(r, 1e-300), -e[1])
    ty = np.where(r > 1e-12, q[:, 0] / np.maximum(r, 1e-300), e[0])
    p = np.stack([pm * tx, pm * ty], axis=1)
    return s, q, p, ok


# ============================================================================= split-operator propagation
def propagate(ar, grid, U0, Wh, We, slices, psi0, hbar, dt, T, mu_of, static, rec_dt, stop_norm,
              snap_mu=(), tag=""):
    """Strang splitting  e^{-iV(t+dt)dt/2h} e^{-iT dt/h} e^{-iV(t)dt/2h}  with CAP in the potential halves.
    Returns records (t, mu, norm, absorbed per hole, <x>, <y>) and density snapshots of state 0."""
    B = psi0.shape[0]
    K = len(slices)
    psi = ar.cplx(psi0)
    kin = ar.cplx(np.exp(-1j * hbar * grid.K2 * dt / 2.0))
    U0d = ar.real(U0)
    R2d = ar.real(grid.X ** 2 + grid.Y ** 2)
    Xd = ar.real(grid.X)
    Yd = ar.real(grid.Y)
    Ahalf_np = np.exp(-(Wh + We) * dt / (2.0 * hbar))
    Ahalf = ar.real(Ahalf_np)
    loss = []
    for sl in slices:
        lk = 1.0 - Ahalf_np[sl] ** 2
        lk = np.where(Wh[sl] > 0, lk, 0.0)     # count only the hole part
        loss.append((sl, ar.real(lk)))
    absorbed = ar.zeros((B, K))
    dA = grid.dA
    c = dt / (2.0 * hbar)

    def vphase(t):
        mu = float(mu_of(t))
        return ar.exp((U0d - 0.5 * mu * R2d) * (-1j * c)) * Ahalf

    ph_static = vphase(0.0) if static else None

    def half(p, t):
        for k, (sl, lk) in enumerate(loss):
            sub = p[(slice(None),) + sl]
            absorbed[:, k] += ar.sum2(ar.abs2(sub) * lk) * dA
        return p * (ph_static if static else vphase(t))

    nsteps = int(math.ceil(T / dt - 1e-9))
    rec_every = max(1, int(round(rec_dt / dt)))
    rec = dict(t=[], mu=[], norm=[], absorbed=[], xm=[], ym=[])
    snaps = []
    snap_list = sorted(float(m) for m in snap_mu) if not static else []
    report = max(1, nsteps // 10)
    t0 = time.time()

    def record(t):
        rho = ar.abs2(psi)
        nrm = ar.sum2(rho) * dA
        xm = ar.sum2(rho * Xd) * dA
        ym = ar.sum2(rho * Yd) * dA
        nrm_np = ar.np(nrm)
        rec["t"].append(t)
        rec["mu"].append(float(mu_of(t)))
        rec["norm"].append(nrm_np)
        rec["absorbed"].append(ar.np(absorbed).copy())
        safe = np.maximum(nrm_np, 1e-300)
        rec["xm"].append(ar.np(xm) / safe)
        rec["ym"].append(ar.np(ym) / safe)
        return nrm_np

    record(0.0)
    st = max(1, grid.N // 512)
    for s_ in range(nsteps):
        t = s_ * dt
        psi = half(psi, t)
        psi = ar.ifft2(ar.fft2(psi) * kin)
        psi = half(psi, t + dt)
        t_new = (s_ + 1) * dt
        while snap_list and float(mu_of(t_new)) >= snap_list[0]:
            snaps.append(dict(mu=snap_list.pop(0), t=t_new, rho=ar.np(ar.abs2(psi[0]))[::st, ::st].copy()))
        if (s_ + 1) % rec_every == 0 or s_ == nsteps - 1:
            nrm = record(t_new)
            if float(np.max(nrm)) < stop_norm:
                W.log(f"    {tag} t={t_new:.4g}: all norms < {stop_norm:g}, stop")
                break
        if (s_ + 1) % report == 0:
            W.log(f"    {tag} step {s_ + 1}/{nsteps}  t={t_new:.4g}  mu={float(mu_of(t_new)):+.3f}  "
                  f"elapsed {time.time() - t0:.1f}s")
    out = {k: np.asarray(v) for k, v in rec.items()}
    return out, snaps


# ============================================================================= classical references
def twa(be, model, exitf, q0, p0, hbar, n, T, dt, seed, chunk):
    """Truncated Wigner: n classical trajectories per packet from its Gaussian Wigner function
    (common random numbers for all packets).  Returns labels (M, n) and exit times (M, n)."""
    rng = np.random.default_rng(seed)
    sd = math.sqrt(hbar / 2.0)
    nz = rng.normal(0.0, sd, size=(n, 4))
    M = q0.shape[0]
    x0 = (q0[:, 0][:, None] + nz[None, :, 0]).ravel()
    y0 = (q0[:, 1][:, None] + nz[None, :, 1]).ravel()
    px0 = (p0[:, 0][:, None] + nz[None, :, 2]).ravel()
    py0 = (p0[:, 1][:, None] + nz[None, :, 3]).ravel()
    lab, tesc, _ = W.integrate_chunked(be, model, exitf, x0, y0, px0, py0, T, dt, chunk)
    return lab.reshape(M, n), tesc.reshape(M, n)


def label_probs(lab, K):
    P = np.stack([(lab == k).mean(axis=-1) for k in range(K)], axis=-1)
    far = (lab == W.LAB_FAR).mean(axis=-1)
    unres = (lab == W.LAB_UNRESOLVED).mean(axis=-1)
    return P, far, unres


# ============================================================================= metrics
def outcome_metrics(P, valid=None, thr_dec=0.9, thr_present=0.05):
    """P (M, K) un-normalised hole probabilities.  Normalise over the holes (resolved part)."""
    if valid is None:
        valid = np.ones(P.shape[0], dtype=bool)
    s = P.sum(axis=1)
    ok = valid & (s > 1e-9)
    if not ok.any():
        return dict(f_unc=float("nan"), f_allK=float("nan"), H=float("nan"), resolved=float("nan"), n=0)
    Pn = P[ok] / s[ok, None]
    pmax = Pn.max(axis=1)
    unc = pmax < thr_dec
    allK = (Pn > thr_present).all(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.where(Pn > 0, Pn * np.log(Pn), 0.0).sum(axis=1)
    return dict(f_unc=float(unc.mean()),
                f_allK=float(allK[unc].mean()) if unc.any() else float("nan"),
                n_unc=int(unc.sum()), H=float(H.mean()), resolved=float(s[ok].mean()), n=int(ok.sum()))


def l1_distance(Pa, Pb, valid):
    sa = Pa.sum(axis=1)
    sb = Pb.sum(axis=1)
    ok = valid & (sa > 1e-9) & (sb > 1e-9)
    if not ok.any():
        return float("nan")
    return float(np.abs(Pa[ok] / sa[ok, None] - Pb[ok] / sb[ok, None]).sum(axis=1).mean())


def median_mu_from_flux(rec, state=0):
    """Median pump value of the total absorption (quantum decision time)."""
    tot = rec["absorbed"][:, state, :].sum(axis=1)
    if tot[-1] <= 1e-12:
        return float("nan"), float("nan")
    half = 0.5 * tot[-1]
    i = int(np.searchsorted(tot, half))
    i = min(max(i, 1), tot.size - 1)
    t0, t1 = rec["t"][i - 1], rec["t"][i]
    a0, a1 = tot[i - 1], tot[i]
    th = t0 + (t1 - t0) * (half - a0) / max(a1 - a0, 1e-300)
    m0, m1 = rec["mu"][i - 1], rec["mu"][i]
    return float(th), float(m0 + (m1 - m0) * (th - t0) / max(t1 - t0, 1e-300))


def median_mu_classical(tesc, mu_of):
    t = tesc[np.isfinite(tesc)]
    if t.size == 0:
        return float("nan"), float("nan")
    tm = float(np.median(t))
    return tm, float(mu_of(tm))


# ============================================================================= one configuration
def _pad_cat(arrs):
    """Concatenate (n_rec_i, B_i) record arrays along the state axis, NaN-padding the time axis."""
    n = max(a.shape[0] for a in arrs)
    out = []
    for a in arrs:
        a = np.asarray(a, dtype=np.float64)
        if a.shape[0] < n:
            a = np.concatenate([a, np.full((n - a.shape[0],) + a.shape[1:], np.nan)], axis=0)
        out.append(a)
    return np.concatenate(out, axis=1)


def grid_requirements(args, hx, hy, E_bound):
    """Box and momentum range from an energy bound.  During the ramp U(x,t) >= U(x, mu1) (mu(t) <= mu1), so the
    classically accessible set is inside {U(x, mu1) < E_bound}; for a frozen pump the energy is conserved."""
    final = W.Model(args.K, args.gamma, args.kappa, args.P, args.mu1, hx, hy)
    xs = np.linspace(-6.0, 6.0, 601)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    U = np.asarray(final.U(X, Y), dtype=np.float64)
    reg = U < E_bound
    rmax = float(np.sqrt((X[reg] ** 2 + Y[reg] ** 2).max())) if reg.any() else 0.0
    pneed = math.sqrt(max(0.0, 2.0 * (E_bound - float(U.min()))))
    Lb = max(args.Lbox, (rmax + 0.15) / args.edge_frac)
    pmax = max(args.pmax, 1.25 * pneed)
    if rmax + 0.15 > 0.98 * 6.0:
        W.log("  warning: accessible region reaches the probe box (|x| = 6); results near the edge unreliable")
    return Lb, pmax, rmax, pneed


def energy_bound(model, q, p, hbar):
    """Upper bound of the energy of coherent packets centred at (q, p) at t = 0 (4 sigma tails)."""
    sd = math.sqrt(hbar / 2.0)
    Ec = 0.5 * (p ** 2).sum(1) + np.array([float(model.U(a, b, 0.0)) for a, b in q])
    pm = np.sqrt((p ** 2).sum(1))
    return float(Ec.max() + 4.0 * sd * pm.max() + 16.0 * sd * sd + 0.02)


def setup_grid(args, hbar, centers, radii, Lb, pmax):
    N = args.N if args.N > 0 else auto_N(Lb, pmax, hbar)
    grid = Grid(N, Lb)
    Wh, We, slices = cap_setup(grid, centers, radii, args.W0, args.W0_edge, args.edge_frac)
    return grid, Wh, We, slices


def static_U(args, hx, hy, grid):
    """U without the pump term (the pump is added in propagate)."""
    m = W.Model(args.K, args.gamma, args.kappa, args.P, 0.0, hx, hy)
    return np.asarray(m.U(grid.X, grid.Y), dtype=np.float64)


def run_line(args, ar, be, hbar, T_ramp, out_dir):
    hx = args.hx[0]
    model, mu_of, land, centers, radii, exitf, deepest = build_model(args, T_ramp, hx)
    T = (args.T_static if args.static else T_ramp + args.T_hold)
    s, q, p, ok = line_points(args, model, land, float(mu_of(0.0)))
    if not ok.any():
        raise SystemExit("no valid packet on the line (qline: all points above the energy)")
    E_b = energy_bound(model, q[ok], p[ok], hbar)
    Lb, pmax, rmax, pneed = grid_requirements(args, hx, 0.0, E_b)
    grid, Wh, We, slices = setup_grid(args, hbar, centers, radii, Lb, pmax)
    U0 = static_U(args, hx, 0.0, grid)
    tag = (f"line_{args.family}{'_static' if args.static else ''}_h{hbar:g}_Tr{T_ramp:g}"
           + (f"_dE{args.dE:g}" if args.family == "qline" else "")
           + (f"_hf{args.hole_frac:g}" if args.hole_frac != 0.3 else "") + args.tag)
    W.log(f"[{tag}] E_bound={E_b:.3g} r_access={rmax:.3g} p_need={pneed:.3g} -> Lbox={Lb:.3g} pmax={pmax:.3g}; "
          f"N={grid.N} dx={grid.dx:.4g} pmax_grid={grid.pmax(hbar):.3g} dt={args.dt:g} T={T:g} "
          f"points={int(ok.sum())}/{s.size} backend={ar.name}")
    t0 = time.time()
    K = args.K
    M = s.size
    Pq = np.full((M, K), np.nan)
    normq = np.full(M, np.nan)
    recs = []
    snaps_all = []
    idx_ok = np.nonzero(ok)[0]
    for a in range(0, idx_ok.size, args.batch):
        sel = idx_ok[a:a + args.batch]
        psi0 = np.stack([coherent(grid, q[i], p[i], hbar) for i in sel])
        rec, snaps = propagate(ar, grid, U0, Wh, We, slices, psi0, hbar, args.dt, T, mu_of, args.static,
                               args.rec_dt, args.stop_norm, snap_mu=args.snap_mu if a == 0 else (),
                               tag=f"{tag} batch {a // args.batch + 1}")
        Pq[sel] = rec["absorbed"][-1]
        normq[sel] = rec["norm"][-1]
        recs.append((sel, rec))
        snaps_all += snaps
    tq = time.time() - t0
    # classical: TWA and centre trajectories
    t1 = time.time()
    labT, tesT = twa(be, model, exitf, q[ok], p[ok], hbar, args.n_twa, T, args.dt_cl, args.seed, args.chunk)
    Pt = np.full((M, K), np.nan)
    Pt[ok], _, _ = label_probs(labT, K)
    labc, tesc_c, _ = W.integrate_chunked(be, model, exitf, q[ok, 0].copy(), q[ok, 1].copy(),
                                          p[ok, 0].copy(), p[ok, 1].copy(), T, args.dt_cl, args.chunk)
    lab_centre = np.full(M, W.LAB_INVALID, dtype=np.int64)
    lab_centre[ok] = labc
    tc = time.time() - t1
    mq = outcome_metrics(np.nan_to_num(Pq), ok)
    mt = outcome_metrics(np.nan_to_num(Pt), ok)
    row = dict(mode="line", family=args.family, static=int(args.static), hbar=hbar, T_ramp=T_ramp, hx=hx,
               dE=args.dE if args.family == "qline" else "", hole_frac=args.hole_frac, tag=args.tag,
               N=grid.N, Lbox=round(Lb, 4), pmax_grid=round(grid.pmax(hbar), 4), dt=args.dt, n_pts=int(ok.sum()),
               f_unc_q=mq["f_unc"], f_unc_twa=mt["f_unc"], f_allK_q=mq["f_allK"], f_allK_twa=mt["f_allK"],
               n_unc_q=mq.get("n_unc", 0), H_q=mq["H"], H_twa=mt["H"],
               L1_q_twa=l1_distance(np.nan_to_num(Pq), np.nan_to_num(Pt), ok),
               resolved_q=mq["resolved"], left_norm_q=float(np.nanmean(normq)),
               sec_quantum=round(tq, 1), sec_classical=round(tc, 1))
    # save (batches may stop at different times: records padded with NaN to the longest batch)
    if recs:
        longest = max(recs, key=lambda sr: sr[1]["t"].size)[1]
        rec_t, rec_mu = longest["t"], longest["mu"]
        rec_xm = _pad_cat([r["xm"] for _, r in recs])
        rec_ym = _pad_cat([r["ym"] for _, r in recs])
        rec_norm = _pad_cat([r["norm"] for _, r in recs])
        rec_index = np.concatenate([sel for sel, _ in recs])
    else:
        rec_t = rec_mu = rec_xm = rec_ym = rec_norm = rec_index = np.zeros(0)
    np.savez_compressed(os.path.join(out_dir, f"qsb_{tag}.npz"), s=s, q=q, p=p, ok=ok, P_quantum=Pq,
                        norm_left=normq, P_twa=Pt, label_centre=lab_centre,
                        centers=np.asarray(centers), radii=np.asarray(radii),
                        rec_t=rec_t, rec_mu=rec_mu, rec_xm=rec_xm, rec_ym=rec_ym, rec_norm=rec_norm,
                        rec_index=rec_index,
                        snap_mu=np.array([d["mu"] for d in snaps_all]),
                        snap_rho=np.array([d["rho"] for d in snaps_all]) if snaps_all else np.zeros(0))
    plot_line(s, ok, Pq, Pt, lab_centre, K, tag, os.path.join(out_dir, f"qsb_{tag}.png"), snaps_all, grid)
    W.log(f"[{tag}] f_unc q/TWA = {row['f_unc_q']:.3f}/{row['f_unc_twa']:.3f}  "
          f"f_allK q/TWA = {row['f_allK_q']:.3f}/{row['f_allK_twa']:.3f}  L1 = {row['L1_q_twa']:.3f}  "
          f"({tq:.0f}s quantum, {tc:.0f}s classical)")
    return row


def run_vacuum(args, ar, be, hbar, T_ramp, hx, out_dir):
    model, mu_of, land, centers, radii, exitf, deepest = build_model(args, T_ramp, hx)
    T = (args.T_static if args.static else T_ramp + args.T_hold)
    E_b = energy_bound(model, np.zeros((1, 2)), np.zeros((1, 2)), hbar)
    Lb, pmax, rmax, pneed = grid_requirements(args, hx, 0.0, E_b)
    grid, Wh, We, slices = setup_grid(args, hbar, centers, radii, Lb, pmax)
    U0 = static_U(args, hx, 0.0, grid)
    tag = f"vac{'_static' if args.static else ''}_h{hbar:g}_Tr{T_ramp:g}_hx{hx:g}" + args.tag
    W.log(f"[{tag}] E_bound={E_b:.3g} r_access={rmax:.3g} -> Lbox={Lb:.3g} pmax={pmax:.3g}; "
          f"N={grid.N} dx={grid.dx:.4g} pmax_grid={grid.pmax(hbar):.3g} dt={args.dt:g} T={T:g} "
          f"deepest well {deepest} backend={ar.name}")
    t0 = time.time()
    psi0 = coherent(grid, (0.0, 0.0), (0.0, 0.0), hbar)[None]
    rec, snaps = propagate(ar, grid, U0, Wh, We, slices, psi0, hbar, args.dt, T, mu_of, args.static,
                           args.rec_dt, args.stop_norm, snap_mu=args.snap_mu, tag=tag)
    tq = time.time() - t0
    Pq = rec["absorbed"][-1, 0]
    t_med_q, mu_med_q = median_mu_from_flux(rec, 0)
    t1 = time.time()
    labT, tesT = twa(be, model, exitf, np.zeros((1, 2)), np.zeros((1, 2)), hbar, args.n_twa, T, args.dt_cl,
                     args.seed, args.chunk)
    Pt, far_t, unres_t = label_probs(labT, args.K)
    Pt = Pt[0]
    t_med_c, mu_med_c = median_mu_classical(tesT[0][labT[0] >= 0], mu_of)
    tc = time.time() - t1
    sq = float(Pq.sum())
    st_ = float(Pt.sum())
    row = dict(mode="vacuum", family="vacuum", static=int(args.static), hbar=hbar, T_ramp=T_ramp, hx=hx,
               dE="", hole_frac=args.hole_frac, tag=args.tag, N=grid.N, Lbox=round(Lb, 4),
               pmax_grid=round(grid.pmax(hbar), 4), dt=args.dt, n_pts=1, deepest=deepest,
               P_q=";".join(f"{v:.4f}" for v in Pq), P_twa=";".join(f"{v:.4f}" for v in Pt),
               p_lowest_q=float(Pq[deepest] / sq) if sq > 0 else float("nan"),
               p_lowest_twa=float(Pt[deepest] / st_) if st_ > 0 else float("nan"),
               resolved_q=sq, left_norm_q=float(rec["norm"][-1, 0]), far_twa=float(far_t[0]),
               mu_dec_q=mu_med_q, mu_dec_twa=mu_med_c, t_dec_q=t_med_q, t_dec_twa=t_med_c,
               sec_quantum=round(tq, 1), sec_classical=round(tc, 1))
    np.savez_compressed(os.path.join(out_dir, f"qsb_{tag}.npz"), rec_t=rec["t"], rec_mu=rec["mu"],
                        rec_norm=rec["norm"], rec_absorbed=rec["absorbed"], rec_xm=rec["xm"], rec_ym=rec["ym"],
                        P_quantum=Pq, P_twa=Pt, twa_exit_t=tesT[0], twa_labels=labT[0],
                        centers=np.asarray(centers), radii=np.asarray(radii), deepest=deepest,
                        snap_mu=np.array([d["mu"] for d in snaps]),
                        snap_rho=np.array([d["rho"] for d in snaps]) if snaps else np.zeros(0))
    plot_vacuum_single(rec, tesT[0], labT[0], mu_of, args.K, tag, os.path.join(out_dir, f"qsb_{tag}.png"),
                       snaps, grid)
    W.log(f"[{tag}] P_q = {row['P_q']}  P_TWA = {row['P_twa']}  p_lowest q/TWA = "
          f"{row['p_lowest_q']:.3f}/{row['p_lowest_twa']:.3f}  mu_dec q/TWA = {mu_med_q:+.3f}/{mu_med_c:+.3f}")
    return row


# ============================================================================= plots
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _snap_axes(fig, gs_row, snaps, grid, plt):
    if not snaps:
        return
    st = max(1, grid.N // 512)
    xs = grid.x[::st]
    ext = [xs[0], xs[-1], xs[0], xs[-1]]
    for j, d in enumerate(snaps[:6]):
        ax = fig.add_subplot(gs_row[j])
        ax.imshow(np.sqrt(d["rho"]), origin="lower", extent=ext, cmap="magma")
        ax.set_title(f"mu={d['mu']:+.2f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])


def plot_line(s, ok, Pq, Pt, labc, K, tag, path, snaps, grid):
    plt = _plt()
    cols = plt.cm.tab10(np.arange(K))
    fig = plt.figure(figsize=(11, 6.5))
    gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 0.9])
    for r, (P, name) in enumerate(((Pq, "quantum"), (Pt, "TWA"))):
        ax = fig.add_subplot(gs[r, :])
        sv = s[ok]
        Pn = P[ok] / np.maximum(P[ok].sum(axis=1, keepdims=True), 1e-300)
        bottom = np.zeros(sv.size)
        for k in range(K):
            ax.bar(sv, Pn[:, k], bottom=bottom, width=(s[1] - s[0]) if s.size > 1 else 0.01,
                   color=cols[k], edgecolor="none")
            bottom += Pn[:, k]
        lc = labc[ok]
        for k in range(K):
            m = lc == k
            ax.plot(sv[m], np.full(m.sum(), 1.04), "v", color=cols[k], ms=4)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel(f"P_k ({name})")
        if r == 1:
            ax.set_xlabel("s (line coordinate)")
    _snap_axes(fig, [gs[2, j] for j in range(6)], snaps, grid, plt)
    fig.suptitle(tag + "  (triangles: classical centre trajectory)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_vacuum_single(rec, tes, lab, mu_of, K, tag, path, snaps, grid):
    plt = _plt()
    cols = plt.cm.tab10(np.arange(K))
    fig = plt.figure(figsize=(11, 6))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.1, 0.9])
    ax = fig.add_subplot(gs[0, :3])
    for k in range(K):
        ax.plot(rec["mu"], rec["absorbed"][:, 0, k], color=cols[k], label=f"quantum hole {k}")
        tk = np.sort(tes[(lab == k) & np.isfinite(tes)])
        if tk.size:
            ax.step([float(mu_of(t)) for t in tk], np.arange(1, tk.size + 1) / lab.size, "--", color=cols[k],
                    where="post", label=f"TWA hole {k}")
    ax.set_xlabel("mu(t)")
    ax.set_ylabel("cumulative probability")
    ax.legend(fontsize=7)
    ax2 = fig.add_subplot(gs[0, 3:])
    ax2.plot(rec["t"], rec["norm"][:, 0], "k-", label="norm left")
    ax2.set_xlabel("t")
    ax2.set_ylabel("norm")
    ax2.legend(fontsize=7)
    _snap_axes(fig, [gs[1, j] for j in range(6)], snaps, grid, plt)
    fig.suptitle(tag, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_summary(rows, out_dir, args):
    plt = _plt()
    line = [r for r in rows if r["mode"] == "line"]
    vac = [r for r in rows if r["mode"] == "vacuum"]
    if line:
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        for k in sorted(set(line_key(r) for r in line)):
            sel = sorted([r for r in line if line_key(r) == k], key=lambda r: float(r["hbar"]))
            h = [float(r["hbar"]) for r in sel]
            lab = key_label(k)
            l, = axs[0].loglog(h, [max(float(r["f_unc_q"]), 1e-4) for r in sel], "o-", label=f"q {lab}")
            axs[0].loglog(h, [max(float(r["f_unc_twa"]), 1e-4) for r in sel], "x--", color=l.get_color())
            axs[1].semilogx(h, [float(r["f_allK_q"]) for r in sel], "o-", color=l.get_color(), label=f"q {lab}")
            axs[1].semilogx(h, [float(r["f_allK_twa"]) for r in sel], "x--", color=l.get_color())
            if k[0] == "origin_p" and k[1] in ("0", "0.0") and int(k[5]) in REF_W_VERIFIED:
                axs[1].axhline(REF_W_VERIFIED[int(k[5])], color=l.get_color(), lw=0.6, ls=":")
        axs[0].set_xlabel("hbar")
        axs[0].set_ylabel("f_unc (undecided packets)")
        axs[1].set_xlabel("hbar")
        axs[1].set_ylabel("f_allK (all K outcomes | undecided)")
        axs[0].legend(fontsize=7)
        axs[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "qsb_line_summary.png"), dpi=130)
        plt.close(fig)
    if vac:
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        for hb in sorted(set(r["hbar"] for r in vac)):
            for hx in sorted(set(r["hx"] for r in vac)):
                sel = sorted([r for r in vac if r["hbar"] == hb and r["hx"] == hx], key=lambda r: r["T_ramp"])
                if not sel:
                    continue
                T = [r["T_ramp"] for r in sel]
                l, = axs[0].semilogx(T, [r["p_lowest_q"] for r in sel], "o-", label=f"h={hb:g} hx={hx:g}")
                axs[0].semilogx(T, [r["p_lowest_twa"] for r in sel], "x--", color=l.get_color())
                axs[1].semilogx(T, [r["mu_dec_q"] for r in sel], "o-", color=l.get_color())
                axs[1].semilogx(T, [r["mu_dec_twa"] for r in sel], "x--", color=l.get_color())
        axs[0].set_xlabel("T_ramp")
        axs[0].set_ylabel("p_lowest (o quantum, x TWA)")
        axs[1].set_xlabel("T_ramp")
        axs[1].set_ylabel("median decision mu (o quantum, x TWA)")
        axs[0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "qsb_vacuum_summary.png"), dpi=130)
        plt.close(fig)


# ============================================================================= fits and report
def line_key(r):
    """Rows that differ only in hbar belong to one scaling series."""
    return (str(r.get("family", "")), str(r.get("static", "")), str(r.get("dE", "")),
            str(r.get("hole_frac", "")), str(r.get("tag", "")), float(r["T_ramp"]))


def key_label(k):
    fam, st, dE, hf, tag, Tr = k
    s = f"{fam}{' static' if st not in ('0', '0.0', 'False', '') else ''} Tr={Tr:g}"
    if dE not in ("", "nan"):
        s += f" dE={dE}"
    return s + (f" hf={hf}" if hf not in ("0.3", "") else "") + (f" {tag}" if tag else "")


def hbar_fits(rows):
    """ln f_unc = c + slope ln hbar for each series (line mode); slope vs the alpha/2 prediction.
    Points with f_unc = 0 or 1 (no information) are left out."""
    fits = []
    line = [r for r in rows if r["mode"] == "line"]
    for k in sorted(set(line_key(r) for r in line)):
        sel = [r for r in line if line_key(r) == k]
        for key in ("f_unc_q", "f_unc_twa"):
            pts = [(math.log(float(r["hbar"])), math.log(float(r[key]))) for r in sel
                   if np.isfinite(float(r[key])) and 0.0 < float(r[key]) < 1.0]
            if len(pts) >= 2:
                xs, ys = np.array(pts).T
                A = np.vstack([xs, np.ones_like(xs)]).T
                sl, ic = np.linalg.lstsq(A, ys, rcond=None)[0]
                ref = REF_ALPHA_FEPS.get(int(k[5]), float("nan")) / 2.0 if k[1] in ("0", "0.0") and k[0] == \
                    "origin_p" else float("nan")
                fits.append(dict(series=key_label(k), T_ramp=k[5], which=key, slope=float(sl), intercept=float(ic),
                                 n=len(pts), alpha_half_ref=ref))
    return fits


def write_outputs(rows, fits, out_dir, args):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(out_dir, "qsb_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(os.path.join(out_dir, "qsb_fits.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(fits=fits, args=vars(args), version=VERSION), fh, indent=1, default=str)
    L = [f"qsb_wave.py {VERSION}", "args: " + json.dumps(vars(args), default=str), ""]
    line = [r for r in rows if r["mode"] == "line"]
    if line:
        L.append("LINE  series | hbar | f_unc q / TWA | f_allK q / TWA | H q / TWA | L1 | resolved_q left_norm | N")
        for r in sorted(line, key=lambda r: (line_key(r), float(r["hbar"]))):
            L.append(f"  {key_label(line_key(r)):<28} | {float(r['hbar']):<7g} | "
                     f"{r['f_unc_q']:.3f} / {r['f_unc_twa']:.3f} | "
                     f"{r['f_allK_q']:.3f} / {r['f_allK_twa']:.3f} | {r['H_q']:.3f} / {r['H_twa']:.3f} | "
                     f"{r['L1_q_twa']:.3f} | {r['resolved_q']:.3f} {r['left_norm_q']:.2e} | {r['N']}")
        L.append("")
        L.append("hbar scaling  ln f_unc = c + slope ln hbar   (prediction: slope = alpha/2 from runs_v3)")
        for f in fits:
            L.append(f"  {f['series']:<28} {f['which']:<10} slope={f['slope']:.3f}  (alpha/2 ref "
                     f"{f['alpha_half_ref']:.3f}, n={f['n']})")
        L.append("quantum Wada signature: f_allK should approach the classical Wada measure as hbar -> 0;")
        L.append("  ramped origin family W_verified (runs_v3): "
                 + ", ".join(f"Tr{k}: {v}" for k, v in REF_W_VERIFIED.items()))
        L.append("  static q-plane: dE=0.3 W_v 0.995, dE=3 W_v 0.578; dE=0.3 with hf=0.1 W_v 0.758")
        L.append("")
    vac = [r for r in rows if r["mode"] == "vacuum"]
    if vac:
        L.append("VACUUM  hbar T_ramp hx | P_q | P_TWA | p_lowest q / TWA | mu_dec q / TWA | resolved left | N")
        for r in vac:
            L.append(f"  {r['hbar']:<7g} {r['T_ramp']:<6g} {r['hx']:<7g} | {r['P_q']} | {r['P_twa']} | "
                     f"{r['p_lowest_q']:.3f} / {r['p_lowest_twa']:.3f} | {r['mu_dec_q']:+.3f} / "
                     f"{r['mu_dec_twa']:+.3f} | {r['resolved_q']:.3f} {r['left_norm_q']:.2e} | {r['N']}")
        L.append("checks: hx = 0 -> P_k = 1/K (quantum exactly by symmetry up to grid; TWA within sampling);")
        L.append("        resolved_q + left_norm close to 1 (otherwise probability reached the edge absorber).")
        L.append("classical mu_exit reference (jacobi_n1e4, momentum square L=0.3, not the vacuum): "
                 + ", ".join(f"Tr{k}: {v:+.3f}" for k, v in REF_MU_EXIT.items()))
    with open(os.path.join(out_dir, "qsb_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


# ============================================================================= main
def build_parser():
    ap = argparse.ArgumentParser(description="quantised SB unit (Schroedinger on the Eisenhart-Bargmann pp-wave)")
    ap.add_argument("--mode", choices=("line", "vacuum"), default="line")
    ap.add_argument("--family", choices=("origin_p", "qline"), default="origin_p")
    ap.add_argument("--hbar", type=float, nargs="+", default=[0.02, 0.01, 0.005])
    ap.add_argument("--T-ramp", type=float, nargs="+", default=[10.0, 30.0, 100.0])
    ap.add_argument("--hx", type=float, nargs="+", default=[0.0], help="bias field(s); line mode uses the first")
    ap.add_argument("--static", action="store_true", help="frozen pump mu = mu1 (M1-type), T = --T-static")
    ap.add_argument("--T-static", type=float, default=300.0)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--P", type=float, default=4.0)
    ap.add_argument("--mu0", type=float, default=-1.0)
    ap.add_argument("--mu1", type=float, default=0.5)
    ap.add_argument("--ramp-shape", choices=("linear", "smooth"), default="linear")
    ap.add_argument("--T-hold", type=float, default=100.0)
    ap.add_argument("--hole-frac", type=float, default=0.3)
    ap.add_argument("--L", type=float, default=0.3, help="half-length of the line of packet centres")
    ap.add_argument("--n-line", type=int, default=41)
    ap.add_argument("--phi", type=float, default=0.3, help="line direction (rad)")
    ap.add_argument("--center", type=float, nargs=2, default=[0.0, 0.0])
    ap.add_argument("--dE", type=float, default=0.3,
                    help="qline: E = U_saddle + dE * (U_saddle - U_min) of the final landscape (as wada_sb.py)")
    ap.add_argument("--Lbox", type=float, default=3.0)
    ap.add_argument("--N", type=int, default=0, help="grid points per axis (0 = auto from --pmax)")
    ap.add_argument("--pmax", type=float, default=3.0, help="largest momentum the grid must resolve")
    ap.add_argument("--dt", type=float, default=4e-3, help="same as the classical runs; check with dt/2")
    ap.add_argument("--W0", type=float, default=0.5, help="hole CAP strength")
    ap.add_argument("--W0-edge", type=float, default=0.5)
    ap.add_argument("--edge-frac", type=float, default=0.85)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--rec-dt", type=float, default=0.25)
    ap.add_argument("--stop-norm", type=float, default=1e-4)
    ap.add_argument("--snap-mu", type=float, nargs="*", default=[-0.8, -0.5, -0.35, -0.2, 0.0, 0.3])
    ap.add_argument("--n-twa", type=int, default=2000)
    ap.add_argument("--dt-cl", type=float, default=4e-3)
    ap.add_argument("--chunk", type=int, default=1_000_000)
    ap.add_argument("--device", default="auto", help="auto | numpy | cpu | cuda | cuda:0 ...")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--tag", default="", help="suffix for output file names (e.g. _dthalf)")
    ap.add_argument("--out", default="qsb_out")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    ar = Arr(args.device)
    be = W.Backend("torch", str(ar.dev)) if ar.torch is not None else W.Backend("numpy")
    W.log(f"qsb_wave.py {VERSION}  backend {ar.name}  out={args.out}")
    rows = []
    T_list = [args.T_static] if args.static else args.T_ramp
    for hbar in args.hbar:
        for Tr in T_list:
            if args.mode == "line":
                rows.append(run_line(args, ar, be, hbar, Tr, args.out))
            else:
                for hx in args.hx:
                    rows.append(run_vacuum(args, ar, be, hbar, Tr, hx, args.out))
            write_outputs(rows, hbar_fits(rows), args.out, args)   # keep partial results
    fits = hbar_fits(rows)
    write_outputs(rows, fits, args.out, args)
    plot_summary(rows, args.out, args)
    W.log("done")


if __name__ == "__main__":
    main()
