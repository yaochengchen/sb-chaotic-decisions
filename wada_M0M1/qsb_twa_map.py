#!/usr/bin/env python
"""
qsb_twa_map.py  v0.1 (2026-10-31)
Truncated-Wigner (TWA) map of the ramped multistate-SB unit over (T_ramp, hbar, line direction) WITHOUT the
wave propagation.  Uses the model, line, hole and TWA functions of qsb_wave.py unchanged.

Why: the second batch showed quantum = TWA for the line metrics to O(hbar) (|Delta H|/ln3 <= 0.02 for hbar <= 0.005).
TWA costs ~20 s per line whatever hbar, so the (T_ramp, hbar) plane can be mapped in an hour, and a few full
quantum runs then confirm selected points.  Question: at fixed resolution x = sqrt(hbar/2)/eps*(T_ramp) (or at fixed
mean entropy H), does the three-outcome fraction f_allK follow the classical Wada measure W_v(T_ramp)?

Usage (folder that holds wada_sb.py and qsb_wave.py):
  python qsb_twa_map.py --T-ramp 5 10 15 20 30 50 --hbar 0.02 0.01 0.005 0.0025 0.001 0.0005 0.00025 0.0001 \
      --phi 0.05 0.12 0.19 0.26 0.3 0.33 0.40 0.47 --device cuda:1 --out overnight/twa_map
Outputs: <out>/twa_map_lines.csv (one row per line), <out>/twa_map_pooled.csv (pooled over directions, with a
bootstrap over lines), <out>/twa_map_report.txt, <out>/twa_map_P.npz (all outcome probabilities), <out>/twa_map.png
"""
import argparse
import csv
import os
import time

import numpy as np

import wada_sb as W
import qsb_wave as Q

VERSION = "0.1.0 (2026-10-31)"


def metrics_all(Pn, thr_dec, thr_list):
    """Pn: normalised (n, K) probabilities.  f_unc, H/lnK, K*minP among undecided, f_allK at each threshold."""
    K = Pn.shape[1]
    pmax = Pn.max(axis=1)
    unc = pmax < thr_dec
    H = -np.where(Pn > 0, Pn * np.log(np.where(Pn > 0, Pn, 1.0)), 0.0).sum(axis=1)
    out = dict(n=int(Pn.shape[0]), n_unc=int(unc.sum()), f_unc=float(unc.mean()), H_lnK=float(H.mean() / np.log(K)),
               minP_unc=float((K * Pn.min(axis=1)[unc]).mean()) if unc.any() else float("nan"))
    for thr in thr_list:
        allK = (Pn > thr).all(axis=1)
        out[f"f_allK@{thr:g}"] = float(allK[unc].mean()) if unc.any() else float("nan")
    return out


def bootstrap(blocks, thr_dec, thr_list, B, rng):
    if len(blocks) < 2:
        return {}
    acc = {}
    for _ in range(B):
        idx = rng.integers(0, len(blocks), len(blocks))
        m = metrics_all(np.concatenate([blocks[i] for i in idx]), thr_dec, thr_list)
        for k, v in m.items():
            acc.setdefault(k, []).append(v)
    return {k: float(np.nanstd(v)) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--T-ramp", type=float, nargs="+", default=[5.0, 10.0, 15.0, 20.0, 30.0, 50.0])
    ap.add_argument("--hbar", type=float, nargs="+",
                    default=[0.02, 0.01, 0.005, 0.0025, 0.001, 0.0005, 0.00025, 0.0001])
    ap.add_argument("--phi", type=float, nargs="+", default=[0.05, 0.12, 0.19, 0.26, 0.3, 0.33, 0.40, 0.47])
    ap.add_argument("--n-twa", type=int, default=2000)
    ap.add_argument("--n-line", type=int, default=41)
    ap.add_argument("--L", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--P", type=float, default=4.0)
    ap.add_argument("--mu0", type=float, default=-1.0)
    ap.add_argument("--mu1", type=float, default=0.5)
    ap.add_argument("--ramp-shape", choices=("linear", "smooth"), default="linear")
    ap.add_argument("--T-hold", type=float, default=100.0)
    ap.add_argument("--hole-frac", type=float, default=0.3)
    ap.add_argument("--hx", type=float, default=0.0)
    ap.add_argument("--dt-cl", type=float, default=4e-3)
    ap.add_argument("--chunk", type=int, default=1_000_000)
    ap.add_argument("--thr-dec", type=float, default=0.9)
    ap.add_argument("--thr-present", type=float, nargs="+", default=[0.02, 0.05, 0.1])
    ap.add_argument("--s-min", type=float, default=0.1,
                    help="also report the metrics for packets with |s| >= s_min, i.e. away from the p = 0 junction "
                         "where the three sector basins of a fast ramp meet (not a Wada feature)")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="twa_map")
    args = ap.parse_args()
    # fields that qsb_wave.build_model / line_points read from the namespace
    args.static = False
    args.family = "origin_p"
    args.center = [0.0, 0.0]
    args.dE = 0.3
    os.makedirs(args.out, exist_ok=True)
    ar = Q.Arr(args.device)
    be = W.Backend("torch", str(ar.dev)) if ar.torch is not None else W.Backend("numpy")
    W.log(f"qsb_twa_map.py {VERSION}  backend {ar.name}  out={args.out}")
    rng = np.random.default_rng(args.seed)

    lines = []
    store = {}
    store_far = {}
    store_s = {}
    t_all = time.time()
    for Tr in args.T_ramp:
        model, mu_of, land, centers, radii, exitf, deepest = Q.build_model(args, Tr, args.hx)
        T = Tr + args.T_hold
        for phi in args.phi:
            ns = argparse.Namespace(**vars(args))
            ns.phi = phi
            s, q, p, ok = Q.line_points(ns, model, land, float(mu_of(0.0)))
            labc, _, _ = W.integrate_chunked(be, model, exitf, q[:, 0].copy(), q[:, 1].copy(),
                                             p[:, 0].copy(), p[:, 1].copy(), T, args.dt_cl, args.chunk)
            labc = np.asarray(labc)
            ncross = int((np.diff(labc[labc >= 0]) != 0).sum())
            for hbar in args.hbar:
                t0 = time.time()
                lab, tes = Q.twa(be, model, exitf, q, p, hbar, args.n_twa, T, args.dt_cl, args.seed, args.chunk)
                P, far, unres = Q.label_probs(lab, args.K)
                ssum = P.sum(axis=1)
                good = ssum > 1e-9
                Pn = P[good] / ssum[good, None]
                m = metrics_all(Pn, args.thr_dec, args.thr_present)
                s_good = s[good]
                far_sel = np.abs(s_good) >= args.s_min
                m_far = metrics_all(Pn[far_sel], args.thr_dec, args.thr_present) if far_sel.any() else {}
                row = dict(T_ramp=Tr, hbar=hbar, phi=phi, sigma=float(np.sqrt(hbar / 2)), n_pts=int(good.sum()),
                           crossings_centre=ncross, far=float(far.mean()), unresolved=float(unres.mean()), **m,
                           **{k + "_far": v for k, v in m_far.items()}, seconds=round(time.time() - t0, 1))
                lines.append(row)
                store.setdefault((Tr, hbar), []).append(Pn)
                store_far.setdefault((Tr, hbar), []).append(Pn[far_sel])
                store_s.setdefault((Tr, hbar), []).append(s_good)
                W.log(f"  Tr={Tr:g} hbar={hbar:g} phi={phi:g}: f_unc {m['f_unc']:.3f} f_allK {m['f_allK@0.05']:.3f} "
                      f"H/lnK {m['H_lnK']:.3f} minP {m['minP_unc']:.3f} ({row['seconds']}s)")

    pooled = []
    for (Tr, hbar), blocks in sorted(store.items()):
        Pn = np.concatenate(blocks)
        m = metrics_all(Pn, args.thr_dec, args.thr_present)
        e = bootstrap(blocks, args.thr_dec, args.thr_present, args.boot, rng)
        row = dict(T_ramp=Tr, hbar=hbar, sigma=float(np.sqrt(hbar / 2)), n_lines=len(blocks))
        for k, v in m.items():
            row[k] = v
            row[k + "_err"] = e.get(k, float("nan"))
        blocks_far = [b for b in store_far[(Tr, hbar)] if b.shape[0] > 0]
        if blocks_far:
            m_far = metrics_all(np.concatenate(blocks_far), args.thr_dec, args.thr_present)
            e_far = bootstrap(blocks_far, args.thr_dec, args.thr_present, args.boot, rng)
            for k, v in m_far.items():
                row[k + "_far"] = v
                row[k + "_far_err"] = e_far.get(k, float("nan"))
        pooled.append(row)

    def write_csv(path, rows):
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    write_csv(os.path.join(args.out, "twa_map_lines.csv"), lines)
    write_csv(os.path.join(args.out, "twa_map_pooled.csv"), pooled)
    np.savez_compressed(os.path.join(args.out, "twa_map_P.npz"),
                        **{f"P_Tr{Tr:g}_h{hbar:g}": np.concatenate(b) for (Tr, hbar), b in store.items()},
                        **{f"s_Tr{Tr:g}_h{hbar:g}": np.concatenate(b) for (Tr, hbar), b in store_s.items()})

    thr0 = 0.05 if 0.05 in args.thr_present else args.thr_present[0]
    L = [f"qsb_twa_map.py {VERSION}", f"args: {vars(args)}", "",
         "POOLED over directions (errors: bootstrap over lines)",
         "  T_ramp  hbar     sigma   lines n_unc | f_unc        | f_allK@%g   | K*minP|unc  | H/lnK" % thr0]
    for r in pooled:
        L.append(f"  {r['T_ramp']:<6g}  {r['hbar']:<7g}  {r['sigma']:.4f}  {r['n_lines']:3d} {r['n_unc']:4d} | "
                 f"{r['f_unc']:.3f}±{r['f_unc_err']:.3f} | {r[f'f_allK@{thr0:g}']:.3f}±{r[f'f_allK@{thr0:g}_err']:.3f} | "
                 f"{r['minP_unc']:.3f}±{r['minP_unc_err']:.3f} | {r['H_lnK']:.3f}±{r['H_lnK_err']:.3f}")
    L.append("")
    L.append(f"POOLED, packets with |s| >= {args.s_min:g} only (away from the p = 0 junction)")
    L.append("  T_ramp  hbar     n_unc | f_unc        | f_allK@%g   | K*minP|unc  | H/lnK" % thr0)
    for r in pooled:
        if "f_unc_far" not in r:
            continue
        L.append(f"  {r['T_ramp']:<6g}  {r['hbar']:<7g}  {r['n_unc_far']:4d} | "
                 f"{r['f_unc_far']:.3f}±{r['f_unc_far_err']:.3f} | "
                 f"{r[f'f_allK@{thr0:g}_far']:.3f}±{r[f'f_allK@{thr0:g}_far_err']:.3f} | "
                 f"{r['minP_unc_far']:.3f}±{r['minP_unc_far_err']:.3f} | {r['H_lnK_far']:.3f}±{r['H_lnK_far_err']:.3f}")
    L.append("")
    L.append("f_allK at matched entropy: for each T_ramp, f_allK@%g interpolated (in ln hbar) at H/lnK = 0.5, 0.6, 0.7" % thr0)
    for Tr in args.T_ramp:
        rows = sorted([r for r in pooled if r["T_ramp"] == Tr], key=lambda r: r["H_lnK"])
        Hs = np.array([r["H_lnK"] for r in rows])
        fs = np.array([r[f"f_allK@{thr0:g}"] for r in rows])
        hs = np.log(np.array([r["hbar"] for r in rows]))
        vals = []
        for Ht in (0.5, 0.6, 0.7):
            if np.all(np.isfinite(fs)) and Hs.min() <= Ht <= Hs.max() and np.all(np.diff(Hs) > 0):
                vals.append(f"{np.interp(Ht, Hs, fs):.3f} (hbar {np.exp(np.interp(Ht, Hs, hs)):.2e})")
            else:
                vals.append("  -  ")
        L.append(f"  Tr={Tr:<5g}: " + " | ".join(vals))
    L.append("")
    L.append("classical W_verified (runs_v3, hole_frac 0.3): Tr10 0.28, Tr30 0.686, Tr50 0.961, Tr100 0.987;"
             " Tr5/15/20 from runs_v3b (wada_sb v3_m2 runs) if available.")
    L.append(f"total {time.time() - t_all:.0f}s")
    txt = "\n".join(L)
    with open(os.path.join(args.out, "twa_map_report.txt"), "w") as fh:
        fh.write(txt + "\n")
    print(txt)

    try:
        plt = Q._plt()
        fig, axs = plt.subplots(1, 4, figsize=(20, 4.5))
        for Tr in args.T_ramp:
            rows = sorted([r for r in pooled if r["T_ramp"] == Tr], key=lambda r: r["hbar"])
            h = [r["hbar"] for r in rows]
            axs[0].errorbar(h, [r["H_lnK"] for r in rows], [r["H_lnK_err"] for r in rows], marker="o", label=f"Tr={Tr:g}")
            axs[1].errorbar(h, [r[f"f_allK@{thr0:g}"] for r in rows], [r[f"f_allK@{thr0:g}_err"] for r in rows], marker="o")
            axs[2].errorbar([r["H_lnK"] for r in rows], [r[f"f_allK@{thr0:g}"] for r in rows],
                            [r[f"f_allK@{thr0:g}_err"] for r in rows], marker="o", label=f"Tr={Tr:g}")
            if all("f_allK@%g_far" % thr0 in r for r in rows):
                axs[3].errorbar(h, [r[f"f_allK@{thr0:g}_far"] for r in rows], [r[f"f_allK@{thr0:g}_far_err"] for r in rows], marker="o")
        axs[3].set_xscale("log"); axs[3].set_xlabel("hbar"); axs[3].set_ylabel(f"f_allK (thr {thr0:g}), |s| >= {args.s_min:g}")
        axs[3].set_title("junction excluded")
        axs[0].set_xscale("log"); axs[1].set_xscale("log")
        axs[0].set_xlabel("hbar"); axs[0].set_ylabel("H / ln K (TWA)"); axs[0].legend(fontsize=8)
        axs[1].set_xlabel("hbar"); axs[1].set_ylabel(f"f_allK (thr {thr0:g})")
        axs[2].set_xlabel("H / ln K"); axs[2].set_ylabel(f"f_allK (thr {thr0:g})"); axs[2].legend(fontsize=8)
        axs[2].set_title("same entropy, different Wada measure?")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "twa_map.png"), dpi=130)
    except Exception as e:  # plotting is optional
        W.log(f"plot skipped: {e}")


if __name__ == "__main__":
    main()
