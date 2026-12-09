#!/usr/bin/env python
"""
qsb_pool.py  v0.1 (2026-10-30)
Post-hoc pooling of qsb_wave.py line runs (reads only the qsb_line_*.npz files; no re-run needed).

Why: one line of 41 packets at L = 0.3 contains only ~2 L / sqrt(hbar/2) independent packets (6 at hbar = 0.01,
17 at hbar = 0.0025) and crosses the basin boundary only a few times, so f_unc and f_allK from a single line carry
an error of ~0.1.  Several lines (different --phi, --tag) are pooled here by (family, static, hbar, T_ramp, dE, hf),
with a bootstrap over LINES (not over the correlated packets) for the error bars, a threshold-sensitivity check of
f_allK, and a continuous Wada measure (mean of K * min_k P_k among undecided packets) that has no threshold.

Usage (folder that holds the run directories):
  python qsb_pool.py "overnight/qsb_line_*" "overnight/qsb_dir_*" --out overnight/qsb_pool
  python qsb_pool.py "overnight/qsb_static_*" --out overnight/qsb_pool_static
Arguments are directories (searched recursively for qsb_line_*.npz), glob patterns, or .npz files.
Outputs: <out>/pool_report.txt, <out>/pool_pooled.csv, <out>/pool_lines.csv
"""
import argparse
import csv
import glob
import os
import re

import numpy as np

VERSION = "0.1.0 (2026-10-30)"
RE_TAG = re.compile(r"qsb_line_(?P<family>[a-z_]+?)(?P<static>_static)?_h(?P<hbar>[0-9.eE+-]+)_Tr(?P<Tr>[0-9.]+)"
                    r"(?:_dE(?P<dE>[0-9.]+))?(?:_hf(?P<hf>[0-9.]+))?(?P<tag>.*)\.npz$")


def find_files(items):
    files = []
    for it in items:
        if os.path.isdir(it):
            files += glob.glob(os.path.join(it, "**", "qsb_line_*.npz"), recursive=True)
        elif it.endswith(".npz"):
            files += glob.glob(it)
        else:
            for d in glob.glob(it):
                if os.path.isdir(d):
                    files += glob.glob(os.path.join(d, "**", "qsb_line_*.npz"), recursive=True)
                elif d.endswith(".npz"):
                    files.append(d)
    return sorted(set(files))


def parse_key(path):
    m = RE_TAG.search(os.path.basename(path))
    if m is None:
        return None, None
    g = m.groupdict()
    key = (g["family"], int(g["static"] is not None), float(g["hbar"]), float(g["Tr"]),
           g["dE"] or "", g["hf"] or "0.3")
    return key, g["tag"] or ""


def normalise(P, ok):
    s = P.sum(axis=1)
    good = ok & np.isfinite(s) & (s > 1e-9)
    Pn = np.full_like(P, np.nan)
    Pn[good] = P[good] / s[good, None]
    return Pn, good


def metrics(Pn, good, thr_dec, thr_present_list):
    Pn = Pn[good]
    if Pn.shape[0] == 0:
        return None
    K = Pn.shape[1]
    pmax = Pn.max(axis=1)
    unc = pmax < thr_dec
    H = -np.where(Pn > 0, Pn * np.log(np.where(Pn > 0, Pn, 1.0)), 0.0).sum(axis=1)
    out = dict(n=int(Pn.shape[0]), n_unc=int(unc.sum()), f_unc=float(unc.mean()), H_lnK=float(H.mean() / np.log(K)))
    pmin = Pn.min(axis=1)
    out["minP_unc"] = float((K * pmin[unc]).mean()) if unc.any() else float("nan")  # 1 = all equal, 0 = one colour absent
    for thr in thr_present_list:
        allK = (Pn > thr).all(axis=1)
        out[f"f_allK@{thr:g}"] = float(allK[unc].mean()) if unc.any() else float("nan")
    return out


def crossings(label_centre, ok):
    lab = label_centre[ok]
    lab = lab[lab >= 0]
    return int((np.diff(lab) != 0).sum()) if lab.size > 1 else 0


def bootstrap_lines(blocks, thr_dec, thr_present_list, B, rng):
    """blocks: list of (Pn, good) per line.  Resample lines with replacement; return std of each metric."""
    if len(blocks) < 2:
        return {}
    vals = {}
    for _ in range(B):
        idx = rng.integers(0, len(blocks), len(blocks))
        Pn = np.concatenate([blocks[i][0] for i in idx])
        good = np.concatenate([blocks[i][1] for i in idx])
        m = metrics(Pn, good, thr_dec, thr_present_list)
        if m is None:
            continue
        for k, v in m.items():
            vals.setdefault(k, []).append(v)
    return {k: float(np.nanstd(v)) for k, v in vals.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--thr-dec", type=float, default=0.9)
    ap.add_argument("--thr-present", type=float, nargs="+", default=[0.02, 0.05, 0.1])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--s-min", type=float, default=0.1,
                    help="also pool the packets with |s| >= s_min (away from the p = 0 junction of fast ramps)")
    ap.add_argument("--exclude-tag", nargs="*", default=["_dthalf", "_bigN"],
                    help="runs whose tag contains one of these are listed per line but NOT pooled (convergence checks)")
    ap.add_argument("--out", default="qsb_pool")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    files = find_files(args.inputs)
    if not files:
        raise SystemExit("no qsb_line_*.npz found")
    groups = {}
    line_rows = []
    for f in files:
        key, tag = parse_key(f)
        if key is None:
            print("skip (name not understood):", f)
            continue
        d = np.load(f)
        ok = np.asarray(d["ok"], dtype=bool)
        Pq, gq = normalise(np.nan_to_num(np.asarray(d["P_quantum"], dtype=float)), ok)
        Pt, gt = normalise(np.nan_to_num(np.asarray(d["P_twa"], dtype=float)), ok)
        mq = metrics(Pq, gq, args.thr_dec, args.thr_present)
        mt = metrics(Pt, gt, args.thr_dec, args.thr_present)
        both = gq & gt
        L1 = float(np.abs(Pq[both] - Pt[both]).sum(axis=1).mean()) if both.any() else float("nan")
        sig = float(np.sqrt(key[2] / 2.0))
        s = np.asarray(d["s"], dtype=float)
        n_indep = float((s[ok].max() - s[ok].min()) / sig) if ok.sum() > 1 else float("nan")
        row = dict(file=f, family=key[0], static=key[1], hbar=key[2], T_ramp=key[3], dE=key[4], hf=key[5], tag=tag,
                   n_pts=int(ok.sum()), n_indep_est=round(n_indep, 1),
                   crossings_centre=crossings(np.asarray(d["label_centre"]), ok), L1_q_twa=round(L1, 4))
        if mq:
            row.update({f"{k}_q": v for k, v in mq.items()})
        if mt:
            row.update({f"{k}_twa": v for k, v in mt.items()})
        line_rows.append(row)
        if any(x and x in tag for x in args.exclude_tag):
            continue
        far = np.abs(s) >= args.s_min
        groups.setdefault(key, []).append((Pq, gq, Pt, gt, both, f, gq & far, gt & far))

    pooled = []
    for key in sorted(groups):
        blk = groups[key]
        Pq = np.concatenate([b[0] for b in blk]); gq = np.concatenate([b[1] for b in blk])
        Pt = np.concatenate([b[2] for b in blk]); gt = np.concatenate([b[3] for b in blk])
        both = np.concatenate([b[4] for b in blk])
        mq = metrics(Pq, gq, args.thr_dec, args.thr_present)
        mt = metrics(Pt, gt, args.thr_dec, args.thr_present)
        eq = bootstrap_lines([(b[0], b[1]) for b in blk], args.thr_dec, args.thr_present, args.boot, rng)
        et = bootstrap_lines([(b[2], b[3]) for b in blk], args.thr_dec, args.thr_present, args.boot, rng)
        L1 = float(np.abs(Pq[both] - Pt[both]).sum(axis=1).mean()) if both.any() else float("nan")
        row = dict(family=key[0], static=key[1], hbar=key[2], T_ramp=key[3], dE=key[4], hf=key[5],
                   n_lines=len(blk), n_pts=int(gq.sum()), L1_q_twa=round(L1, 4))
        for k, v in (mq or {}).items():
            row[f"{k}_q"] = v
            row[f"{k}_q_err"] = eq.get(k, float("nan"))
        for k, v in (mt or {}).items():
            row[f"{k}_twa"] = v
            row[f"{k}_twa_err"] = et.get(k, float("nan"))
        gqf = np.concatenate([b[6] for b in blk]); gtf = np.concatenate([b[7] for b in blk])
        mqf = metrics(Pq, gqf, args.thr_dec, args.thr_present)
        mtf = metrics(Pt, gtf, args.thr_dec, args.thr_present)
        eqf = bootstrap_lines([(b[0], b[6]) for b in blk], args.thr_dec, args.thr_present, args.boot, rng)
        etf = bootstrap_lines([(b[2], b[7]) for b in blk], args.thr_dec, args.thr_present, args.boot, rng)
        for k, v in (mqf or {}).items():
            row[f"{k}_q_far"] = v
            row[f"{k}_q_far_err"] = eqf.get(k, float("nan"))
        for k, v in (mtf or {}).items():
            row[f"{k}_twa_far"] = v
            row[f"{k}_twa_far_err"] = etf.get(k, float("nan"))
        pooled.append(row)

    # ---- write csv
    def write_csv(path, rows):
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r)

    write_csv(os.path.join(args.out, "pool_lines.csv"), line_rows)
    write_csv(os.path.join(args.out, "pool_pooled.csv"), pooled)

    # ---- report
    L = [f"qsb_pool.py {VERSION}", f"files: {len(files)}   thr_dec = {args.thr_dec}   thr_present = {args.thr_present}",
         "errors: bootstrap over lines (needs >= 2 lines; '-' otherwise)", ""]
    thr0 = args.thr_present[min(1, len(args.thr_present) - 1)]

    def pe(v, e):
        if v is None or not np.isfinite(v):
            return "   nan    "
        return f"{v:.3f}" + (f"±{e:.3f}" if np.isfinite(e) else "     ")

    L.append("POOLED  series | hbar | lines pts n_unc | f_unc q / TWA | f_allK(thr) q / TWA | K*minP|unc q / TWA | H/lnK q / TWA | L1")
    for r in pooled:
        ser = (f"{r['family']}{' static' if r['static'] else ''} Tr={r['T_ramp']:g}"
               + (f" dE={r['dE']}" if r['dE'] else "") + (f" hf={r['hf']}" if r['hf'] != '0.3' else ""))
        L.append(f"  {ser:34s} | {r['hbar']:<7g} | {r['n_lines']:3d} {r['n_pts']:4d} {r.get('n_unc_q', 0):4d} | "
                 f"{pe(r.get('f_unc_q'), r.get('f_unc_q_err', np.nan))} / {pe(r.get('f_unc_twa'), r.get('f_unc_twa_err', np.nan))} | "
                 f"{pe(r.get(f'f_allK@{thr0:g}_q'), r.get(f'f_allK@{thr0:g}_q_err', np.nan))} / "
                 f"{pe(r.get(f'f_allK@{thr0:g}_twa'), r.get(f'f_allK@{thr0:g}_twa_err', np.nan))} | "
                 f"{pe(r.get('minP_unc_q'), r.get('minP_unc_q_err', np.nan))} / {pe(r.get('minP_unc_twa'), r.get('minP_unc_twa_err', np.nan))} | "
                 f"{pe(r.get('H_lnK_q'), r.get('H_lnK_q_err', np.nan))} / {pe(r.get('H_lnK_twa'), r.get('H_lnK_twa_err', np.nan))} | "
                 f"{r['L1_q_twa']:.3f}")
    L.append("")
    L.append(f"POOLED, packets with |s| >= {args.s_min:g} only (junction at p = 0 excluded)  | n_unc q | f_unc q / TWA | f_allK({thr0:g}) q / TWA | K*minP q / TWA | H/lnK q / TWA")
    for r in pooled:
        if f"f_unc_q_far" not in r:
            continue
        ser = (f"{r['family']}{' static' if r['static'] else ''} Tr={r['T_ramp']:g}"
               + (f" dE={r['dE']}" if r['dE'] else "") + (f" hf={r['hf']}" if r['hf'] != '0.3' else ""))
        L.append(f"  {ser:34s} | {r['hbar']:<7g} | {r.get('n_unc_q_far', 0):4d} | "
                 f"{pe(r.get('f_unc_q_far'), r.get('f_unc_q_far_err', np.nan))} / {pe(r.get('f_unc_twa_far'), r.get('f_unc_twa_far_err', np.nan))} | "
                 f"{pe(r.get(f'f_allK@{thr0:g}_q_far'), r.get(f'f_allK@{thr0:g}_q_far_err', np.nan))} / "
                 f"{pe(r.get(f'f_allK@{thr0:g}_twa_far'), r.get(f'f_allK@{thr0:g}_twa_far_err', np.nan))} | "
                 f"{pe(r.get('minP_unc_q_far'), r.get('minP_unc_q_far_err', np.nan))} / {pe(r.get('minP_unc_twa_far'), r.get('minP_unc_twa_far_err', np.nan))} | "
                 f"{pe(r.get('H_lnK_q_far'), r.get('H_lnK_q_far_err', np.nan))} / {pe(r.get('H_lnK_twa_far'), r.get('H_lnK_twa_far_err', np.nan))}")
    L.append("")
    L.append("THRESHOLD SENSITIVITY of f_allK (quantum, pooled): thr_present = " + ", ".join(f"{t:g}" for t in args.thr_present))
    for r in pooled:
        ser = f"{r['family']}{' static' if r['static'] else ''} Tr={r['T_ramp']:g}" + (f" dE={r['dE']}" if r['dE'] else "")
        vals = " / ".join(f"{r.get(f'f_allK@{t:g}_q', np.nan):.3f}" for t in args.thr_present)
        L.append(f"  {ser:34s} | hbar {r['hbar']:<7g} | {vals}")
    L.append("")
    L.append("hbar scaling of pooled f_unc (points with 0 < f_unc < 1 only): ln f_unc = c + slope ln hbar")
    series = {}
    for r in pooled:
        series.setdefault((r['family'], r['static'], r['T_ramp'], r['dE'], r['hf']), []).append(r)
    for sk, rows in sorted(series.items()):
        for which in ("q", "twa"):
            pts = [(r['hbar'], r.get(f'f_unc_{which}', np.nan)) for r in rows]
            pts = [(h, f) for h, f in pts if np.isfinite(f) and 0.0 < f < 1.0]
            if len(pts) >= 2:
                h = np.log([p[0] for p in pts]); f = np.log([p[1] for p in pts])
                slope = float(np.polyfit(h, f, 1)[0])
                L.append(f"  {sk[0]}{' static' if sk[1] else ''} Tr={sk[2]:g} {('dE=' + sk[3]) if sk[3] else ''} "
                         f"f_unc_{which:3s} slope = {slope:.3f}  (n = {len(pts)})")
    L.append("")
    L.append("PER LINE  file | hbar Tr tag | pts indep_est crossings | f_unc q/TWA | f_allK q/TWA | H/lnK q | L1")
    for r in line_rows:
        L.append(f"  {os.path.basename(r['file']):58s} | {r['hbar']:<7g} {r['T_ramp']:<5g} {r['tag'] or '-':10s} | "
                 f"{r['n_pts']:3d} {r['n_indep_est']:5.1f} {r['crossings_centre']:2d} | "
                 f"{r.get('f_unc_q', np.nan):.3f}/{r.get('f_unc_twa', np.nan):.3f} | "
                 f"{r.get(f'f_allK@{thr0:g}_q', np.nan):.3f}/{r.get(f'f_allK@{thr0:g}_twa', np.nan):.3f} | "
                 f"{r.get('H_lnK_q', np.nan):.3f} | {r['L1_q_twa']:.3f}")
    L.append("")
    L.append("indep_est = (line length) / sqrt(hbar/2): rough number of independent packets on the line;")
    L.append("crossings = changes of the classical centre label along the line (independent boundary events).")
    txt = "\n".join(L)
    with open(os.path.join(args.out, "pool_report.txt"), "w") as fh:
        fh.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
