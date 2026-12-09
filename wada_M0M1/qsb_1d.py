#!/usr/bin/env python
"""
qsb_1d.py  v0.2 (2026-12-09; v0.1 2026-10-31)
One-dimensional control for the quantum decision shift  delta_mu = mu_dec(quantum) - mu_dec(TWA) = 0.61 sqrt(hbar)
found in the 2-D unit (qsb_wave.py, vacuum mode, h_x = 0).

Model: the radial cut of the K = 3 unit along the escape direction,
    U(x, t) = -gamma x^3 + kappa x^4 / 4 - mu(t) x^2 / 2         (escape towards x > 0; confining for x < 0)
with the same ramp mu: mu0 -> mu1 in T_ramp, the vacuum of the mu0 well as initial state (variance hbar/2 in x
and p), a complex absorbing potential in the hole |x - x_min| < hole_frac * x_min around the final outer minimum,
and the truncated Wigner ensemble integrated with velocity Verlet.  Two readouts of the Wigner trajectories:
  hard    escape = first entry into the hole (v0.1; columns mu_dec_twa, delta_mu, unchanged)
  matched each trajectory carries a weight w with dw/dt = -2 W(x) w / hbar, W = the same hole (and edge) absorber as
          the wave; decision = the hole-absorbed probability reaches one half, for the wave and for the ensemble
          (the matched reference of the 2-D runs, night_classical.py; columns mu_half_q, mu_half_soft,
          delta_mu_matched).  mu_cond_soft / delta_mu_matched_cond use half of the finally absorbed probability,
          the level that defines mu_dec_q.

Why: in 2-D the wave leaves LATER than its Wigner ensemble.  A channel (adiabatic-transverse) argument predicts
    2-D:  delta_mu = (54 gamma^2 hbar)^(2/5) [ e_cl^(2/5) - e_q^(2/5) ],  e_cl = median(chi^2_4)/4 = 0.839,
          e_q = 1 - (sqrt 3 - 1)/2 = 0.634  (ground energy hbar*omega minus the rise of the transverse zero-point
          energy from omega/2 to sqrt(3) omega/2 at the Henon-Heiles saddle)      -> +0.099 (54 gamma^2 hbar)^(2/5)
    1-D:  no transverse mode: e_cl = median(chi^2_2)/4 = 0.347, e_q = 1/2            -> -0.103 (54 gamma^2 hbar)^(2/5)
i.e. the sign should FLIP in 1-D (quantum earlier).  If it does, the 2-D delay is the transverse zero-point effect;
if 1-D also gives a positive shift of similar size, the mechanism is one-dimensional (energy distribution of the
Wigner ensemble vs. the sharp quantum energy, quantum reflection).

Usage:
  python qsb_1d.py --hbar 0.02 0.01 0.005 0.0025 0.001 --T-ramp 30 100 300 --out qsb_1d
  (all (hbar, T_ramp) pairs run at once in a process pool, --workers; a couple of minutes on a many-core machine)
Outputs: <out>/qsb_1d_summary.csv, <out>/qsb_1d_report.txt, <out>/qsb_1d.png
v0.2 only adds the matched readout: with the same arguments and seed the v0.1 columns are reproduced exactly.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per worker process

import argparse  # noqa: E402
import csv  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402

VERSION = "0.2 (2026-12-09)"


def outer_minimum(gamma, kappa, mu):
    disc = 9 * gamma * gamma + 4 * kappa * mu
    return (3 * gamma + math.sqrt(disc)) / (2 * kappa) if disc > 0 else float("nan")


def inner_saddle(gamma, kappa, mu):
    disc = 9 * gamma * gamma + 4 * kappa * mu
    return (3 * gamma - math.sqrt(disc)) / (2 * kappa) if (disc > 0 and mu < 0) else float("nan")


def level_time(t, a, level):
    """First time at which the recorded, non-decreasing curve a(t) reaches `level` (linear interpolation); nan if never."""
    t, a = np.asarray(t, dtype=float), np.asarray(a, dtype=float)
    if a.size < 2 or not (a[-1] >= level):
        return float("nan")
    i = int(np.searchsorted(a, level))
    i = min(max(i, 1), a.size - 1)
    return float(t[i - 1] + (t[i] - t[i - 1]) * (level - a[i - 1]) / max(a[i] - a[i - 1], 1e-300))


def run(hbar, Tr, args):
    g, k, mu0, mu1 = args.gamma, args.kappa, args.mu0, args.mu1
    T = Tr + args.T_hold
    mu_of = lambda t: mu0 + (mu1 - mu0) * min(max(t / Tr, 0.0), 1.0)
    xm = outer_minimum(g, k, mu1)
    R = args.hole_frac * xm
    Lb = args.Lbox
    N = int(math.ceil(2 * Lb * args.pmax / (math.pi * hbar)))
    N = 32 * int(math.ceil(N / 32))
    dx = 2 * Lb / N
    x = (np.arange(N) - N // 2) * dx
    kk = 2 * math.pi * np.fft.fftfreq(N, d=dx)
    U0 = -g * x ** 3 + k * x ** 4 / 4                      # pump term added per step
    Wh = np.where(np.abs(x - xm) < R, args.W0 * (1 - ((x - xm) / R) ** 2) ** 2, 0.0)
    Re = args.edge_frac * Lb
    We = np.where(np.abs(x) > Re, args.W0_edge * ((np.abs(x) - Re) / (Lb - Re)) ** 2, 0.0)
    dt = args.dt
    kin = np.exp(-1j * hbar * kk ** 2 * dt / 2)
    Ahalf = np.exp(-(Wh + We) * dt / (2 * hbar))
    loss = np.where(Wh > 0, 1 - Ahalf ** 2, 0.0)
    psi = np.exp(-x ** 2 / (2 * hbar)).astype(np.complex128)
    psi /= math.sqrt(float((np.abs(psi) ** 2).sum() * dx))
    nsteps = int(math.ceil(T / dt - 1e-9))
    rec_every = max(1, int(round(args.rec_dt / dt)))
    t_rec, abs_rec, norm_rec = [0.0], [0.0], [1.0]
    absorbed = 0.0
    c = dt / (2 * hbar)

    def half(p, t):
        nonlocal absorbed
        absorbed += float((np.abs(p) ** 2 * loss).sum() * dx)
        return p * np.exp(-1j * c * (U0 - 0.5 * mu_of(t) * x ** 2)) * Ahalf

    t0 = time.time()
    for s_ in range(nsteps):
        t = s_ * dt
        psi = half(psi, t)
        psi = np.fft.ifft(np.fft.fft(psi) * kin)
        psi = half(psi, t + dt)
        if (s_ + 1) % rec_every == 0:
            nrm = float((np.abs(psi) ** 2).sum() * dx)
            t_rec.append((s_ + 1) * dt); abs_rec.append(absorbed); norm_rec.append(nrm)
            if nrm < args.stop_norm:
                break
    tq = time.time() - t0
    t_rec, abs_rec = np.array(t_rec), np.array(abs_rec)
    half_q = 0.5 * abs_rec[-1]
    i = int(np.searchsorted(abs_rec, half_q)); i = min(max(i, 1), abs_rec.size - 1)
    th_q = t_rec[i - 1] + (t_rec[i] - t_rec[i - 1]) * (half_q - abs_rec[i - 1]) / max(abs_rec[i] - abs_rec[i - 1], 1e-300)
    mu_q = mu_of(th_q)
    th_q_abs = level_time(t_rec, abs_rec, 0.5)            # matched protocol: hole-absorbed probability = 1/2
    mu_q_abs = mu_of(th_q_abs) if math.isfinite(th_q_abs) else float("nan")
    # ---- truncated Wigner
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    sd = math.sqrt(hbar / 2)
    xw = rng.normal(0.0, sd, args.n_twa)
    pw = rng.normal(0.0, sd, args.n_twa)
    tesc = np.full(args.n_twa, np.nan)
    alive = np.ones(args.n_twa, dtype=bool)
    # matched readout: survival weights, absorbed by the same W(x) as the wave (rate 2 W / hbar)
    wgt = np.ones(args.n_twa)
    soft = 0.0                                             # probability absorbed in the hole
    t_soft, abs_soft = [0.0], [0.0]

    def sink_factors(xx):
        d = (xx - xm) / R
        wh = np.where(np.abs(d) < 1.0, args.W0 * (1.0 - d * d) ** 2, 0.0)
        ax = np.abs(xx)
        we = np.where(ax > Re, args.W0_edge * ((ax - Re) / (Lb - Re)) ** 2, 0.0)
        tot = wh + we
        frac = -np.expm1(-tot * dt / hbar)                 # fraction lost in one application (as one half() of the wave)
        share = np.divide(wh, tot, out=np.zeros_like(tot), where=tot > 0)
        return frac, share

    def absorb(frac, share):
        nonlocal wgt, soft
        lost = wgt * frac
        wgt = wgt - lost
        soft += float((lost * share).sum()) / args.n_twa

    frac, share = sink_factors(xw)
    absorb(frac, share)                                    # first application of the first step

    def force(xx, t):
        return 3 * g * xx ** 2 - k * xx ** 3 + mu_of(t) * xx

    f = force(xw, 0.0)
    hdt = 0.5 * dt
    for s_ in range(nsteps):
        t = s_ * dt
        pw = pw + hdt * f
        xw = xw + dt * pw
        f = force(xw, t + dt)
        pw = pw + hdt * f
        hit = alive & (np.abs(xw - xm) < R)
        if hit.any():
            tesc[hit] = (s_ + 1) * dt
            alive &= ~hit
        far = alive & (np.abs(xw) > Lb)
        if far.any():
            alive &= ~far
        frac, share = sink_factors(xw)
        absorb(frac, share)                                # second application of this step
        if (s_ + 1) % rec_every == 0:
            t_soft.append((s_ + 1) * dt); abs_soft.append(soft)
        if not alive.any() and float(wgt.sum()) < 1e-10 * args.n_twa:
            break
        if s_ + 1 < nsteps:
            absorb(frac, share)                            # first application of the next step (same positions)
    if t_soft[-1] < nsteps * dt:                           # close the record at the last step reached
        t_soft.append(min((s_ + 1) * dt, nsteps * dt)); abs_soft.append(soft)
    tc = time.time() - t0
    te = tesc[np.isfinite(tesc)]
    mu_w = mu_of(float(np.median(te))) if te.size else float("nan")
    th_s_abs = level_time(t_soft, abs_soft, 0.5)
    mu_s_abs = mu_of(th_s_abs) if math.isfinite(th_s_abs) else float("nan")
    th_s_cond = level_time(t_soft, abs_soft, 0.5 * abs_soft[-1]) if abs_soft[-1] > 0 else float("nan")
    mu_s_cond = mu_of(th_s_cond) if math.isfinite(th_s_cond) else float("nan")
    Ew = 0.5 * (rng.normal(0.0, sd, 200000) ** 2 + rng.normal(0.0, sd, 200000) ** 2)
    return dict(hbar=hbar, T_ramp=Tr, N=N, dt=dt, mu_dec_q=mu_q, mu_dec_twa=mu_w, delta_mu=mu_q - mu_w,
                absorbed_q=float(abs_rec[-1]), left_norm_q=float(norm_rec[-1]), frac_escaped_twa=float(te.size / args.n_twa),
                E0_quantum=0.5 * hbar, E0_twa_median=float(np.median(Ew)),
                pred_1d=-(54 * g * g * hbar) ** 0.4 * (0.5 ** 0.4 - 0.347 ** 0.4),
                pred_2d=(54 * g * g * hbar) ** 0.4 * (0.839 ** 0.4 - 0.634 ** 0.4),
                sec_quantum=round(tq, 1), sec_twa=round(tc, 1),
                mu_half_q=mu_q_abs, mu_half_soft=mu_s_abs, delta_mu_matched=mu_q_abs - mu_s_abs,
                mu_cond_soft=mu_s_cond, delta_mu_matched_cond=mu_q - mu_s_cond,
                absorbed_soft=float(abs_soft[-1]), left_weight_soft=float(wgt.sum() / args.n_twa))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hbar", type=float, nargs="+", default=[0.02, 0.01, 0.005, 0.0025, 0.001])
    ap.add_argument("--T-ramp", type=float, nargs="+", default=[30.0, 100.0, 300.0])
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--mu0", type=float, default=-1.0)
    ap.add_argument("--mu1", type=float, default=0.5)
    ap.add_argument("--T-hold", type=float, default=200.0, help="hold after the ramp (200: the 1-D wave leaks more slowly than the 2-D one)")
    ap.add_argument("--hole-frac", type=float, default=0.3)
    ap.add_argument("--Lbox", type=float, default=3.0)
    ap.add_argument("--pmax", type=float, default=3.0)
    ap.add_argument("--dt", type=float, default=4e-3)
    ap.add_argument("--W0", type=float, default=0.5)
    ap.add_argument("--W0-edge", type=float, default=0.5)
    ap.add_argument("--edge-frac", type=float, default=0.85)
    ap.add_argument("--rec-dt", type=float, default=0.25)
    ap.add_argument("--stop-norm", type=float, default=1e-4)
    ap.add_argument("--n-twa", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--workers", type=int, default=None, help="worker processes (default: one per (hbar, T_ramp) pair)")
    ap.add_argument("--out", default="qsb_1d")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tasks = [(h, Tr) for h in args.hbar for Tr in args.T_ramp]
    nw = max(1, min(args.workers or (os.cpu_count() or 1), len(tasks)))
    print(f"qsb_1d.py {VERSION}: {len(tasks)} (hbar, T_ramp) pairs on {nw} worker processes", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=nw) as ex:
        futs = {ex.submit(run, h, Tr, args): (h, Tr) for h, Tr in tasks}
        for fu in as_completed(futs):
            r = fu.result()
            rows.append(r)
            print(f"hbar={r['hbar']:g} Tr={r['T_ramp']:g} N={r['N']}: mu_dec q/TWA = {r['mu_dec_q']:+.4f}/{r['mu_dec_twa']:+.4f}  "
                  f"delta = {r['delta_mu']:+.4f}  (pred 1D {r['pred_1d']:+.4f}, 2D {r['pred_2d']:+.4f})  "
                  f"matched delta = {r['delta_mu_matched']:+.4f}  "
                  f"left {r['left_norm_q']:.1e}  ({r['sec_quantum']}s + {r['sec_twa']}s)", flush=True)
    rows.sort(key=lambda r: (-r["hbar"], r["T_ramp"]))
    with open(os.path.join(args.out, "qsb_1d_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    L = [f"qsb_1d.py {VERSION}", f"args: {vars(args)}", "",
         "  hbar     T_ramp | mu_dec quantum | mu_dec TWA | delta_mu | 1-D channel prediction | 2-D prediction (for comparison)"]
    for r in rows:
        L.append(f"  {r['hbar']:<8g} {r['T_ramp']:<6g} | {r['mu_dec_q']:+.4f}        | {r['mu_dec_twa']:+.4f}    | "
                 f"{r['delta_mu']:+.4f}  | {r['pred_1d']:+.4f}                | {r['pred_2d']:+.4f}")
    L += ["", "matched readout (same continuous absorber for wave and Wigner trajectories; level = absorbed probability 1/2)",
          "  hbar     T_ramp | mu wave | mu TWA matched | delta_mu matched | delta_mu hard | same, level = half of final | absorbed wave / TWA"]
    for r in rows:
        L.append(f"  {r['hbar']:<8g} {r['T_ramp']:<6g} | {r['mu_half_q']:+.4f} | {r['mu_half_soft']:+.4f}        | "
                 f"{r['delta_mu_matched']:+.4f}          | {r['delta_mu']:+.4f}       | {r['delta_mu_matched_cond']:+.4f}"
                 f"                     | {r['absorbed_q']:.4f} / {r['absorbed_soft']:.4f}")
    L.append("")
    hs = sorted(set(r["hbar"] for r in rows))
    if len(hs) >= 2:
        dm = np.array([np.mean([r["delta_mu"] for r in rows if r["hbar"] == h]) for h in hs])
        ok = np.isfinite(dm) & (np.abs(dm) > 0)
        if ok.sum() >= 2:
            sl = np.polyfit(np.log(np.array(hs)[ok]), np.log(np.abs(dm[ok])), 1)[0]
            L.append(f"|delta_mu| vs hbar (ramp-averaged): exponent {sl:.3f}; sign(s): "
                     + ", ".join(f"{h:g}: {'+' if d > 0 else '-'}" for h, d in zip(hs, dm)))
    L.append("2-D measured (qsb_wave, h_x = 0): delta_mu = +0.020, +0.031, +0.043, +0.060, +0.083 for hbar = 1e-3, 2.5e-3, 5e-3, 1e-2, 2e-2 (mean over Tr = 30, 100, 300)")
    txt = "\n".join(L)
    open(os.path.join(args.out, "qsb_1d_report.txt"), "w").write(txt + "\n")
    print(txt)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4))
        for Tr in args.T_ramp:
            sel = [r for r in rows if r["T_ramp"] == Tr]
            ln, = ax.plot([r["hbar"] for r in sel], [r["delta_mu"] for r in sel], "o-", label=f"1-D hard, Tr={Tr:g}")
            ax.plot([r["hbar"] for r in sel], [r["delta_mu_matched"] for r in sel], "^--", color=ln.get_color(), mfc="none",
                    label=f"1-D matched, Tr={Tr:g}")
        hh = np.array(sorted(args.hbar))
        ax.plot(hh, -(54 * args.gamma ** 2 * hh) ** 0.4 * (0.5 ** 0.4 - 0.347 ** 0.4), "k--", label="1-D channel estimate")
        ax.plot(hh, (54 * args.gamma ** 2 * hh) ** 0.4 * (0.839 ** 0.4 - 0.634 ** 0.4), "k:", label="2-D channel estimate")
        ax.plot([1e-3, 2.5e-3, 5e-3, 1e-2, 2e-2], [0.020, 0.031, 0.043, 0.060, 0.083], "rs", label="2-D measured")
        ax.set_xscale("log"); ax.set_xlabel("hbar"); ax.set_ylabel("mu_dec(quantum) - mu_dec(TWA)"); ax.axhline(0, color="gray", lw=0.5)
        ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(args.out, "qsb_1d.png"), dpi=130)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
