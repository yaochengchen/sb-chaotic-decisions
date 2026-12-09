#!/usr/bin/env python
"""
adiabatic_decision.py  v0.1 (2026-10-30)
Decision point of the SB unit from the ergodic adiabatic invariant -- frozen landscapes only, no dynamics.

For each frozen pump value mu (hx, hy allowed):
  central well  = minimum nearest the origin (exists while the landscape has 1 or K+1 minima),
  U_s(mu)       = lowest saddle between the central well and the outer wells,
  Omega(E, mu)  = 2 pi * integral over A(E) of (E - U) dA,  A(E) = connected part of {U < E} holding the centre
                  (phase-space volume below E in the central well; 2D momentum disk area = 2 pi (E - U)).
Ergodic adiabatic invariant (Ott 1979; harmonic limit: the actions E/omega): Omega(E(mu), mu) = Omega_0.
Barrier crossing becomes possible at the first mu with E(mu) >= U_s(mu), i.e. with Omega_s(mu) <= Omega_0,
where Omega_s(mu) = Omega(U_s(mu), mu).  So one curve Omega_s(mu) gives the decision point for every start.

Classical start (z = 0): Omega_0 = Omega(E_0, mu0), E_0 = |p|^2 / 2, p uniform in the square [-L, L]^2
  (jacobi_quick / v3_m2 origin_p) or in the disk |p| < L (m3_quick).
Quantum vacuum (semiclassical, Weyl count 1/2 = ground state of a 2D oscillator): Omega_0 = (2 pi hbar)^2 / 2.
K = 3: Henon-Heiles check  E_HH = 9 gamma^2 (U_s - U_c) / |mu|^3  -> 1/6 as mu -> 0- (kappa term negligible),
  and the HH + harmonic-adiabatic closed form |mu_dec| = (54 gamma^2 E_0 / sqrt|mu0|)^(2/5).

The crossing mu is a lower bound for the decision: the trajectory still has to find the open channel, and
it is recorded only when it enters a readout hole (mu_exit in jacobi_quick).  Expect mu_exit(T_ramp) to
approach mu_cross from above as T_ramp grows (jacobi_n1e4: +0.345, -0.159, -0.306, -0.388 for Tr 10..300).

Usage (folder that holds wada_sb.py; needs scipy):
  python adiabatic_decision.py --out adiabatic_K3
  python adiabatic_decision.py --K 4 --P 6 --gamma 0.375 --out adiabatic_K4P6
  python adiabatic_decision.py --hx -0.01 --out adiabatic_hx-0.01
Outputs: <out>/adiabatic_table.csv, <out>/adiabatic_report.txt, <out>/adiabatic.json, <out>/adiabatic.png
"""
import argparse
import csv
import json
import math
import os

import numpy as np

import wada_sb as W

VERSION = "0.1.0 (2026-10-30)"
REF_MU_EXIT = {10: 0.345, 30: -0.159, 100: -0.306, 300: -0.388}


def landscape_info(model, K):
    land = W.analyze_landscape(model, 0.3)
    mins = land["minima"]
    if len(mins) == 1:
        cen, outer = mins[0], []
    elif len(mins) == K + 1:
        cen = min(mins, key=lambda c: c["r"])
        outer = [c for c in mins if c is not cen]
    else:
        return None                       # no separate central well any more
    sads = [c for c in land["critical_points"] if c["kind"] in ("saddle", "degenerate")]
    if outer:
        rout = min(math.hypot(c["x"] - cen["x"], c["y"] - cen["y"]) for c in outer)
        sads = [c for c in sads if math.hypot(c["x"] - cen["x"], c["y"] - cen["y"]) < rout]
    else:
        sads = []
    if sads:
        s = min(sads, key=lambda c: c["U"])
        return dict(cen=cen, n_outer=len(outer), U_s=s["U"], r_s=math.hypot(s["x"] - cen["x"], s["y"] - cen["y"]),
                    nu_s=math.sqrt(max(s["eig"][1], 0.0)), omega_u=math.sqrt(max(-s["eig"][0], 0.0)))
    return dict(cen=cen, n_outer=len(outer), U_s=float("inf"), r_s=float("nan"), nu_s=float("nan"),
                omega_u=float("nan"))


def omega_of_E(model, cen, E_list, R, n):
    """Phase volume of the central component of {U < E} for each E (box [-R, R]^2 around the centre)."""
    from scipy import ndimage
    xs = cen["x"] + np.linspace(-R, R, n)
    ys = cen["y"] + np.linspace(-R, R, n)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    U = np.asarray(model.U(X, Y), dtype=np.float64)
    dA = (xs[1] - xs[0]) ** 2
    ic = int(np.argmin(np.abs(ys - cen["y"])))
    jc = int(np.argmin(np.abs(xs - cen["x"])))
    out = []
    touches = []
    for E in E_list:
        mask = U < E
        if not mask[ic, jc]:
            out.append(0.0)
            touches.append(False)
            continue
        lab, _ = ndimage.label(mask)
        comp = lab == lab[ic, jc]
        out.append(float(2.0 * math.pi * ((E - U) * comp).sum() * dA))
        touches.append(bool(comp[0, :].any() or comp[-1, :].any() or comp[:, 0].any() or comp[:, -1].any()))
    return np.array(out), np.array(touches)


def first_crossing(mus, omega_s, omega0):
    """First mu (increasing) with Omega_s(mu) <= Omega_0, interpolated in log Omega."""
    for i in range(len(mus)):
        if np.isfinite(omega_s[i]) and omega_s[i] <= omega0:
            if i == 0 or not np.isfinite(omega_s[i - 1]):
                return float(mus[i])
            a, b = math.log(max(omega_s[i - 1], 1e-300)), math.log(max(omega_s[i], 1e-300))
            w = (math.log(omega0) - a) / (b - a) if b != a else 1.0
            return float(mus[i - 1] + w * (mus[i] - mus[i - 1]))
    return float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description="adiabatic-invariant decision point of the SB unit")
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--P", type=float, default=4.0)
    ap.add_argument("--mu0", type=float, default=-1.0)
    ap.add_argument("--mu-end", type=float, default=0.2, help="scan frozen mu from mu0 to here")
    ap.add_argument("--n-mu", type=int, default=241)
    ap.add_argument("--hx", type=float, default=0.0)
    ap.add_argument("--hy", type=float, default=0.0)
    ap.add_argument("--L", type=float, default=0.3, help="initial momentum half-width (square) / radius (disk)")
    ap.add_argument("--n-sample", type=int, default=20000)
    ap.add_argument("--hbar", type=float, nargs="*", default=[0.02, 0.01, 0.005, 0.0025, 0.001, 1e-4])
    ap.add_argument("--grid", type=int, default=601)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="adiabatic_out")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    W.log(f"adiabatic_decision.py {VERSION}")

    mus = np.linspace(args.mu0, args.mu_end, args.n_mu)
    rows = []
    for mu in mus:
        m = W.Model(args.K, args.gamma, args.kappa, args.P, float(mu), args.hx, args.hy)
        info = landscape_info(m, args.K)
        if info is None:
            rows.append(dict(mu=float(mu), central=0))
            continue
        cen = info["cen"]
        row = dict(mu=float(mu), central=1, n_outer=info["n_outer"], U_c=cen["U"], U_s=info["U_s"],
                   barrier=info["U_s"] - cen["U"], r_s=info["r_s"], nu_s=info["nu_s"], omega_u=info["omega_u"],
                   omega_c=math.sqrt(max(min(cen["eig"]), 0.0)))
        if math.isfinite(info["U_s"]):
            R = 1.15 * info["r_s"]
            om, touch = omega_of_E(m, cen, [info["U_s"] - 1e-12 * max(1.0, abs(info["U_s"]))], R, args.grid)
            row["Omega_s"] = float(om[0])
            row["Omega_s_touches_box"] = int(touch[0])
            if args.K == 3 and mu < 0:
                row["E_HH_saddle"] = 9.0 * args.gamma ** 2 * row["barrier"] / abs(mu) ** 3
        else:
            row["Omega_s"] = float("inf")
        rows.append(row)
        if len(rows) % 40 == 0:
            W.log(f"  mu={mu:+.3f}  barrier={row['barrier'] if math.isfinite(row['U_s']) else float('inf'):.4g}")
    mu_arr = np.array([r["mu"] for r in rows])
    om_s = np.array([r.get("Omega_s", np.nan) if r["central"] else np.nan for r in rows])

    # initial phase volumes at mu0
    m0 = W.Model(args.K, args.gamma, args.kappa, args.P, args.mu0, args.hx, args.hy)
    info0 = landscape_info(m0, args.K)
    if info0 is None:
        raise SystemExit("no central well at mu0")
    cen0 = info0["cen"]
    E_tab = cen0["U"] + np.linspace(0.0, max(0.2, 2.0 * args.L ** 2), 400)
    om_tab, touch0 = omega_of_E(m0, cen0, E_tab, 1.5, args.grid)
    if touch0.any():
        W.log("  warning: the central component at mu0 reaches the box for the largest energies")
    rng = np.random.default_rng(args.seed)
    p_sq = rng.uniform(-args.L, args.L, size=(args.n_sample, 2))
    rad = args.L * np.sqrt(rng.uniform(0.0, 1.0, args.n_sample))
    ang = rng.uniform(0.0, 2.0 * math.pi, args.n_sample)
    p_dk = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=1)
    res = {}
    for name, p in (("square", p_sq), ("disk", p_dk)):
        E0 = 0.5 * (p ** 2).sum(1)          # absolute energy of a start at z = 0 (U(0) = 0 for any hx)
        om0 = np.interp(E0, E_tab, om_tab)
        mu_dec = np.array([first_crossing(mu_arr, om_s, o) for o in om0])
        q = np.nanpercentile(mu_dec, [10, 25, 50, 75, 90])
        E0m = float(np.median(E0 - cen0["U"]))
        hh = (54.0 * args.gamma ** 2 * E0m / math.sqrt(abs(args.mu0))) ** 0.4 if args.K == 3 else float("nan")
        res[name] = dict(mu_dec_q10=q[0], mu_dec_q25=q[1], mu_dec_median=q[2], mu_dec_q75=q[3], mu_dec_q90=q[4],
                         frac_never=float(np.isnan(mu_dec).mean()), E0_median=E0m, HH_closed_form_mu=-hh)
    quantum = []
    for hb in args.hbar:
        om0 = (2.0 * math.pi * hb) ** 2 / 2.0
        mq = first_crossing(mu_arr, om_s, om0)
        E0 = float(np.interp(om0, om_tab, E_tab) - cen0["U"])
        # E0 = hbar * omega0 with omega0 = sqrt|mu0|  ->  |mu|^(5/2) = 54 gamma^2 hbar
        hh = (54.0 * args.gamma ** 2 * hb) ** 0.4 if args.K == 3 else float("nan")
        quantum.append(dict(hbar=hb, Omega0=om0, E0_equiv=E0, mu_cross=mq, HH_closed_form_mu=-hh))

    # outputs
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(args.out, "adiabatic_table.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(os.path.join(args.out, "adiabatic.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(version=VERSION, args=vars(args), classical=res, quantum=quantum), fh, indent=1,
                  default=str)
    L = [f"adiabatic_decision.py {VERSION}", "args: " + json.dumps(vars(args)), ""]
    first_outer = next((r["mu"] for r in rows if r.get("n_outer", 0) > 0), float("nan"))
    last_central = max([r["mu"] for r in rows if r["central"]], default=float("nan"))
    L.append(f"outer wells appear at mu ~ {first_outer:+.4f};  central well last seen at mu ~ {last_central:+.4f}")
    if args.K == 3:
        hh = [(r["mu"], r["E_HH_saddle"]) for r in rows if "E_HH_saddle" in r]
        if hh:
            L.append("Henon-Heiles check (E_HH at the saddle -> 1/6 = 0.1667 as mu -> 0-): "
                     + ", ".join(f"mu={a:+.3f}: {b:.4f}" for a, b in hh[-6:]))
    L.append("")
    L.append("classical start z=0 (crossing mu = lower bound of the decision; compare mu_exit as T_ramp grows)")
    for name, d in res.items():
        L.append(f"  {name:<6} L={args.L:g}: mu_cross median {d['mu_dec_median']:+.3f}  (q10 {d['mu_dec_q10']:+.3f}, "
                 f"q90 {d['mu_dec_q90']:+.3f}), never {d['frac_never']:.3f}, median E0 {d['E0_median']:.4f}, "
                 f"HH closed form {d['HH_closed_form_mu']:+.3f}")
    L.append("  mu_exit reference (jacobi_n1e4, square L=0.3): "
             + ", ".join(f"Tr{k}: {v:+.3f}" for k, v in REF_MU_EXIT.items()))
    L.append("")
    L.append("quantum vacuum (Omega_0 = (2 pi hbar)^2 / 2): crossing mu; tunnelling makes the true decision earlier")
    for d in quantum:
        L.append(f"  hbar={d['hbar']:<8g} E0_equiv={d['E0_equiv']:.4g}  mu_cross={d['mu_cross']:+.3f}  "
                 f"HH closed form {d['HH_closed_form_mu']:+.3f}")
    with open(os.path.join(args.out, "adiabatic_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        okm = np.isfinite(om_s)
        axs[0].semilogy(mu_arr[okm], om_s[okm], "k-", label="Omega_s(mu)")
        for d in quantum:
            axs[0].axhline(d["Omega0"], ls=":", lw=0.8)
            axs[0].text(mu_arr[0], d["Omega0"], f" hbar={d['hbar']:g}", fontsize=6, va="bottom")
        for name, d in res.items():
            axs[0].axvline(d["mu_dec_median"], ls="--", lw=0.8, label=f"median crossing ({name})")
        for v in REF_MU_EXIT.values():
            axs[0].axvline(v, color="r", lw=0.5)
        axs[0].set_xlabel("mu")
        axs[0].set_ylabel("phase volume of the central well up to the saddle")
        axs[0].legend(fontsize=7)
        bar = np.array([r.get("barrier", np.nan) if r["central"] else np.nan for r in rows])
        okb = np.isfinite(bar)
        axs[1].semilogy(mu_arr[okb], bar[okb], "k-", label="barrier U_s - U_c")
        if args.K == 3:
            mneg = mu_arr[(mu_arr < 0) & okb]
            axs[1].semilogy(mneg, np.abs(mneg) ** 3 / (54 * args.gamma ** 2), "b--", label="HH |mu|^3/(54 gamma^2)")
        axs[1].set_xlabel("mu")
        axs[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "adiabatic.png"), dpi=130)
        plt.close(fig)
    except Exception as exc:          # plotting is optional
        W.log(f"plot skipped: {exc}")
    W.log("done")


if __name__ == "__main__":
    main()
