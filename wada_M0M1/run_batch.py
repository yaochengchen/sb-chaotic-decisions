#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_batch.py -- presets for the M0 / M1 runs of wada_sb.py, plus a summary table.

    python run_batch.py --preset smoke                         # pipeline check (minutes, CPU ok)
    python run_batch.py --preset m0  --backend torch --device cuda:0
    python run_batch.py --preset m1  --backend torch --device cuda:1
    python run_batch.py --preset all --dry-run                 # print the commands only
    python run_batch.py --summarize-only --out runs_wada       # rebuild SUMMARY.csv
  v0.2:
    python run_batch.py --preset v2 --backend torch --device cuda:0 --out runs_v2   # qconv, res, dEscan, holes, origin
    python run_batch.py --preset m2 --backend torch --device cuda:1 --out runs_v2   # pump ramp
    (sub-presets: v2_qconv, v2_res, v2_dEscan, v2_holes, v2_origin)
  v0.3:
    python run_batch.py --preset v3_gpu0 --backend torch --device cuda:0 --out runs_v3   # holes, verify, m3
    python run_batch.py --preset v3_gpu1 --backend torch --device cuda:1 --out runs_v3   # m2 eps*(T_ramp)
    (sub-presets: v3_holes, v3_verify, v3_m2, v3_m3)

Every run writes <tag>_metrics.json, <tag>_grid.npz and PNGs into --out.
SUMMARY.csv collects the key numbers of every *_metrics.json in --out.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "wada_sb.py")

SMALL_DIAG = ["--wada-samples", "200", "--wada-qmax", "5", "--feps-samples", "500", "--feps-n", "7",
              "--verify-n", "2000", "--dop-n", "30"]


def presets():
    P = {}
    P["smoke"] = [
        ["--model", "m0", "--K", "3", "--family", "pplane", "--res", "200", "--T", "30",
         "--tag", "smoke_m0_K3"] + SMALL_DIAG,
        ["--model", "m1", "--K", "3", "--kappa", "1", "--mu", "0.5", "--dE", "0.5", "--family", "qplane",
         "--res", "200", "--T", "200", "--tag", "smoke_m1_K3"] + SMALL_DIAG,
    ]
    # ---- M0: reproduce Rossetto et al. (E = 1, escape radius 5)
    m0 = []
    for K in (3, 4, 5):
        m0.append(["--model", "m0", "--K", str(K), "--family", "pplane", "--res", "1000",
                   "--tag", f"m0_K{K}_pplane_r1000"])
    for K in (3, 4, 5, 6):
        m0.append(["--model", "m0", "--K", str(K), "--family", "circle1d", "--res1d", "20000",
                   "--tag", f"m0_K{K}_circle1d"])
    m0.append(["--model", "m0", "--K", "5", "--family", "pplane", "--res", "1000",
               "--zoom-center", "0.7478", "0.2854", "--zoom-levels", "3", "--zoom-factor", "10",
               "--wada-samples", "0", "--feps-samples", "0", "--verify-n", "0", "--dop-n", "0",
               "--tag", "m0_K5_pplane_zoom"])
    P["m0"] = m0
    P["m0_hires"] = [["--model", "m0", "--K", str(K), "--family", "pplane", "--res", "2000",
                      "--wada-samples", "2000", "--tag", f"m0_K{K}_pplane_r2000"] for K in (3, 4, 5)]
    # ---- M1
    m1 = []
    # (a) continuation from M0: same family and E = 1, mu = 0, confinement kappa switched on
    for k in ("1", "0.3", "0.1", "0.03"):
        m1.append(["--model", "m1", "--K", "3", "--kappa", k, "--mu", "0", "--E", "1", "--family", "pplane",
                   "--res", "1000", "--tag", f"m1a_K3_kappa{k}_E1_pplane"])
    # (b) energy scan above the saddle, SB-like pump mu > 0
    for dE in ("0.02", "0.1", "0.3", "1", "3"):
        m1.append(["--model", "m1", "--K", "3", "--kappa", "1", "--mu", "0.5", "--dE", dE, "--family", "qplane",
                   "--res", "800", "--tag", f"m1b_K3_k1_mu0.5_dE{dE}_qplane"])
    # (c) robustness to the hole size
    for hf in ("0.15", "0.45"):
        m1.append(["--model", "m1", "--K", "3", "--kappa", "1", "--mu", "0.5", "--dE", "0.3", "--family", "qplane",
                   "--res", "800", "--hole-frac", hf, "--tag", f"m1c_K3_k1_mu0.5_dE0.3_hf{hf}"])
    # (d) controls: K = 2 (two exits, no Wada possible) and K = 4
    m1.append(["--model", "m1", "--K", "2", "--kappa", "1", "--mu", "0.5", "--dE", "0.3", "--family", "qplane",
               "--res", "800", "--tag", "m1d_K2_k1_mu0.5_dE0.3_qplane"])
    m1.append(["--model", "m1", "--K", "4", "--kappa", "3", "--mu", "0.5", "--dE", "0.3", "--family", "qplane",
               "--res", "800", "--tag", "m1d_K4_k3_mu0.5_dE0.3_qplane"])
    # (e) SB-natural start: z = 0, momentum plane
    m1.append(["--model", "m1", "--K", "3", "--kappa", "1", "--mu", "0.5", "--family", "origin_p",
               "--res", "800", "--tag", "m1e_K3_k1_mu0.5_origin_p"])
    P["m1"] = m1
    P["all"] = P["m0"] + P["m1"]

    # ======================= v0.2 presets (Wada qmax = 11 by default, start-in-hole ICs excluded)
    # Wada refinement convergence: M0 again with qmax 11
    P["v2_qconv"] = [["--model", "m0", "--K", str(K), "--family", "pplane", "--res", "1000",
                      "--tag", f"v2_m0_K{K}_pplane_r1000"] for K in (3, 4, 5)]
    # resolution test: Wada => worst p99 boundary distance (pixels) stays constant when res doubles
    P["v2_res"] = [
        ["--model", "m0", "--K", "3", "--family", "pplane", "--res", "2000", "--tag", "v2_m0_K3_pplane_r2000"],
        ["--model", "m0", "--K", "5", "--family", "pplane", "--res", "2000", "--tag", "v2_m0_K5_pplane_r2000"],
        ["--model", "m1", "--K", "3", "--kappa", "1", "--mu", "0.5", "--dE", "0.3", "--family", "qplane",
         "--res", "1600", "--tag", "v2_m1b_dE0.3_qplane_r1600"],
        ["--model", "m1", "--K", "3", "--kappa", "1", "--mu", "0.5", "--dE", "0.3", "--family", "qplane",
         "--res", "800", "--tag", "v2_m1b_dE0.3_qplane_r800"],
        ["--model", "m1", "--K", "3", "--kappa", "1", "--mu", "0.5", "--dE", "3", "--family", "qplane",
         "--res", "1600", "--tag", "v2_m1b_dE3_qplane_r1600"],
        ["--model", "m1", "--K", "3", "--kappa", "1", "--mu", "0.5", "--dE", "3", "--family", "qplane",
         "--res", "800", "--tag", "v2_m1b_dE3_qplane_r800"],
    ]
    # dense energy scan (curve of W, merging, alpha vs dE)
    P["v2_dEscan"] = [["--model", "m1", "--K", "3", "--kappa", "1", "--mu", "0.5", "--dE", dE, "--family", "qplane",
                       "--res", "600", "--tag", f"v2_m1_dE{dE}_qplane_r600"]
                      for dE in ("0.01", "0.02", "0.05", "0.1", "0.2", "0.3", "0.5", "1", "2", "3")]
    # readout-hole dependence (leaky -> closed limit)
    P["v2_holes"] = [["--model", "m1", "--K", "3", "--kappa", "1", "--mu", "0.5", "--dE", "0.3", "--family", "qplane",
                      "--res", "600", "--hole-frac", hf, "--T", "1000", "--tag", f"v2_m1_dE0.3_hf{hf}_r600"]
                     for hf in ("0.1", "0.15", "0.2", "0.3", "0.45")]
    # SB-natural start, frozen pump: wide and close-up momentum planes (use analyze_rings.py afterwards)
    P["v2_origin"] = [
        ["--model", "m1", "--K", "3", "--kappa", "1", "--mu", "0.5", "--family", "origin_p", "--L", "3",
         "--res", "1000", "--tag", "v2_m1_origin_p_L3_r1000"],
        ["--model", "m1", "--K", "3", "--kappa", "1", "--mu", "0.5", "--family", "origin_p", "--L", "0.5",
         "--res", "1000", "--tag", "v2_m1_origin_p_L0.5_r1000"],
    ]
    P["v2"] = P["v2_qconv"] + P["v2_res"] + P["v2_dEscan"] + P["v2_holes"] + P["v2_origin"]

    # ======================= M2: pump ramp mu0 = -1 -> mu1 = 0.5 (single well -> 3 wells -> origin unstable)
    m2 = []
    for Tr in ("10", "30", "100", "300"):
        for fam in ("origin_p", "qplane_p0"):
            m2.append(["--model", "m2", "--K", "3", "--kappa", "1", "--mu0", "-1", "--mu1", "0.5",
                       "--T-ramp", Tr, "--family", fam, "--L", "0.3", "--res", "600",
                       "--tag", f"m2_K3_Tr{Tr}_{fam}_L0.3"])
    m2.append(["--model", "m2", "--K", "3", "--kappa", "1", "--mu0", "-1", "--mu1", "0.5", "--T-ramp", "100",
               "--ramp-shape", "smooth", "--family", "origin_p", "--L", "0.3", "--res", "600",
               "--tag", "m2_K3_Tr100_smooth_origin_p_L0.3"])
    m2.append(["--model", "m2", "--K", "3", "--kappa", "1", "--mu0", "-1", "--mu1", "0.5", "--T-ramp", "100",
               "--hole-start-time", "100", "--family", "origin_p", "--L", "0.3", "--res", "600",
               "--tag", "m2_K3_Tr100_holesAfterRamp_origin_p_L0.3"])
    P["m2"] = m2

    # ======================= v0.3 presets
    M1B = ["--model", "m1", "--K", "3", "--kappa", "1", "--mu", "0.5"]
    M2B = ["--model", "m2", "--K", "3", "--kappa", "1", "--mu0", "-1", "--mu1", "0.5"]
    BIGF = ["--feps-samples", "100000"]
    # (1) hole size on a common analysis region and a common window (L = 2.7 covers the dE = 0.3 region)
    v3h = []
    for hf in ("0.1", "0.15", "0.2", "0.3", "0.45"):
        v3h.append(M1B + ["--dE", "0.3", "--family", "qplane", "--L", "2.7", "--res", "600", "--hole-frac", hf,
                          "--T", "1000", "--analysis-hole-frac", "0.45", "--tag", f"v3_m1_dE0.3_hf{hf}_mask0.45"]
                   + BIGF)
    for hf in ("0.1", "0.45"):
        v3h.append(M1B + ["--dE", "0.3", "--family", "qplane", "--L", "2.7", "--res", "600", "--hole-frac", hf,
                          "--T", "1000", "--tag", f"v3_m1_dE0.3_hf{hf}_nomask"] + BIGF)
    P["v3_holes"] = v3h
    # (2) refinement-point verification + large f(eps) sample on the key static runs
    P["v3_verify"] = [
        ["--model", "m0", "--K", "3", "--family", "pplane", "--res", "1000", "--tag", "v3_m0_K3_pplane_r1000"] + BIGF,
        ["--model", "m0", "--K", "5", "--family", "pplane", "--res", "1000", "--tag", "v3_m0_K5_pplane_r1000"] + BIGF,
        M1B + ["--dE", "0.01", "--family", "qplane", "--res", "600", "--tag", "v3_m1_dE0.01_qplane_r600"] + BIGF,
        M1B + ["--dE", "0.3", "--family", "qplane", "--res", "600", "--tag", "v3_m1_dE0.3_qplane_r600"] + BIGF,
        M1B + ["--dE", "1", "--family", "qplane", "--res", "600", "--tag", "v3_m1_dE1_qplane_r600"] + BIGF,
        M1B + ["--dE", "3", "--family", "qplane", "--res", "600", "--tag", "v3_m1_dE3_qplane_r600"] + BIGF,
        M1B + ["--family", "origin_p", "--L", "0.5", "--res", "1000", "--tag", "v3_m1_origin_p_L0.5_r1000"] + BIGF,
    ]
    # (3) M2: sensitivity scale eps*(T_ramp); f(eps) down to 1e-12; dt halving at the slow end
    FEPS_M2 = ["--feps-samples", "50000", "--feps-min", "1e-12", "--feps-max", "1e-1", "--feps-n", "23"]
    v3m2 = []
    for Tr in ("10", "30", "50", "100", "150", "200", "300"):
        v3m2.append(M2B + ["--T-ramp", Tr, "--family", "origin_p", "--L", "0.3", "--res", "600",
                           "--tag", f"v3_m2_Tr{Tr}_origin_p_dt4e-3"] + FEPS_M2)
    for Tr, dt in (("100", "2e-3"), ("300", "2e-3"), ("300", "1e-3")):
        v3m2.append(M2B + ["--T-ramp", Tr, "--family", "origin_p", "--L", "0.3", "--res", "600", "--dt", dt,
                           "--tag", f"v3_m2_Tr{Tr}_origin_p_dt{dt}"] + FEPS_M2)
    P["v3_m2"] = v3m2
    # (4) M3 pilot: field hx < 0 makes the well at theta = pi the unique lowest one.
    #     Question for SB as an optimizer: does a slower pump raise the share of the lowest well,
    #     or does the growing sensitivity wash the bias out?
    v3m3 = []
    for hx in ("-0.02", "-0.05"):
        for Tr in ("10", "30", "100", "300"):
            v3m3.append(M2B + ["--hx", hx, "--T-ramp", Tr, "--family", "origin_p", "--L", "0.3", "--res", "400",
                               "--wada-samples", "0", "--feps-samples", "20000", "--feps-min", "1e-12",
                               "--feps-n", "12", "--dop-n", "50", "--tag", f"v3_m3_hx{hx}_Tr{Tr}_origin_p"])
    P["v3_m3"] = v3m3
    P["v3_gpu0"] = P["v3_holes"] + P["v3_verify"] + P["v3_m3"]
    P["v3_gpu1"] = P["v3_m2"]
    return P


def summarize(out):
    rows = []
    for f in sorted(glob.glob(os.path.join(out, "*_metrics.json"))):
        with open(f, encoding="utf-8") as fh:
            m = json.load(fh)
        be = m.get("basin_entropy") or {}
        rows_be = be.get("rows") or []
        mg = m.get("merging") or {}
        wg = m.get("wada_grid") or {}
        un = m.get("uncertainty") or {}
        sv = m.get("survival") or {}
        vd = m.get("verify_dt_half") or {}
        vo = m.get("verify_dop853") or {}
        ve = m.get("verify_energy") or {}
        fr = m.get("fractions") or {}
        md = m.get("model") or {}
        rows.append(dict(
            tag=m.get("tag"), K=md.get("K"), kappa=md.get("kappa"), mu=md.get("mu"),
            hx=md.get("hx"), hy=md.get("hy"), family=(m.get("family") or {}).get("kind"), E=m.get("E"),
            T_ramp=(md.get("schedule") or {}).get("T_ramp"), ramp_shape=(md.get("schedule") or {}).get("shape"),
            hole_t_on=(m.get("exit") or {}).get("t_on"),
            res=m.get("res"), n_channels_present=len(fr.get("present_channels") or []),
            unresolved=fr.get("unresolved"), far=fr.get("far"), start_in_hole=fr.get("start_in_hole"),
            W_grid=wg.get("W"), W_converged=wg.get("converged"), W_last_q=wg.get("last_promotion_q"),
            W_ci_lo=(wg.get("W_ci95") or [None, None])[0],
            W_ci_hi=(wg.get("W_ci95") or [None, None])[1], W_at_grid_level=wg.get("W_at_grid_level"),
            merging_worst_p99_px=mg.get("worst_p99_px"), merging_worst_frac_gt10px=mg.get("worst_frac_gt_10px"),
            Sbb_smallest_box=rows_be[0]["S_bb"] if rows_be else None,
            Sb_smallest_box=rows_be[0]["S_b"] if rows_be else None,
            Sbb_gt_ln2_all=be.get("Sbb_gt_ln2_all_boxes"),
            alpha_boxes=be.get("alpha_from_boundary_fraction"), alpha_Sb=be.get("alpha_from_Sb"),
            alpha_feps=un.get("alpha"),
            escape_rate=sv.get("exp_rate"), escape_rate_r2=sv.get("exp_fit_r2"),
            power_exponent=sv.get("power_exponent"), power_r2=sv.get("power_fit_r2"),
            median_exit_time=sv.get("median_exit_time"),
            dt_half_agree=vd.get("label_agreement"), dop853_agree=vo.get("label_agreement"),
            energy_max_abs_drift=ve.get("max_abs"), seconds=m.get("total_seconds"),
            # ---- v0.3 columns (empty for older runs)
            dt=m.get("dt"), analysis_hole_frac=(m.get("analysis_mask") or {}).get("analysis_hole_frac"),
            W_verified=wg.get("W_verified"),
            promo_n=(wg.get("promotion_verification") or {}).get("n_promotion_points"),
            promo_dt_half_confirmed=(wg.get("promotion_verification") or {}).get("dt_half_confirmed"),
            promo_dop853_confirmed=(wg.get("promotion_verification") or {}).get("dop853_confirmed"),
            feps_pairs=((un.get("rows") or [{}])[0]).get("n_pairs"),
            eps_f0p1=(un.get("eps_f0p1") or {}).get("value"),
            eps_f0p1_status=(un.get("eps_f0p1") or {}).get("status"),
            eps_f0p01=(un.get("eps_f0p01") or {}).get("value"),
            eps_f0p01_status=(un.get("eps_f0p01") or {}).get("status"),
            lowest_well_channel=(m.get("lowest_well") or {}).get("channel"),
            lowest_well_U_gap=(m.get("lowest_well") or {}).get("U_gap"),
            p_lowest_well=(m.get("lowest_well") or {}).get("fraction"),
            notes=" | ".join(m.get("notes") or [])))
    if not rows:
        print("no *_metrics.json found in", out)
        return
    path = os.path.join(out, "SUMMARY.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} runs)")


def main():
    P = presets()
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(P.keys()), default="smoke")
    ap.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs_wada")
    ap.add_argument("--only", default=None, help="run only presets whose tag contains this substring")
    ap.add_argument("--skip-existing", action="store_true", help="skip runs whose metrics.json exists")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()
    if a.summarize_only:
        summarize(a.out)
        return
    os.makedirs(a.out, exist_ok=True)
    jobs = P[a.preset]
    if a.only:
        jobs = [j for j in jobs if a.only in j[j.index("--tag") + 1]]
    logf = os.path.join(a.out, f"batch_{a.preset}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    failed = []
    for j in jobs:
        tag = j[j.index("--tag") + 1]
        if a.skip_existing and os.path.exists(os.path.join(a.out, f"{tag}_metrics.json")):
            print("skip", tag)
            continue
        cmd = [sys.executable, ENGINE] + j + ["--backend", a.backend, "--device", a.device, "--out", a.out]
        print(" ".join(cmd), flush=True)
        if a.dry_run:
            continue
        with open(logf, "a", encoding="utf-8") as lf:
            lf.write("\n### " + " ".join(cmd) + "\n")
            lf.flush()
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
            rc = proc.wait()
            if rc != 0:
                failed.append(tag)
                print(f"!!! {tag} failed (return code {rc}); see {logf}", flush=True)
    if not a.dry_run:
        summarize(a.out)
        if failed:
            print("FAILED:", ", ".join(failed))


if __name__ == "__main__":
    main()
