#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_figures.py  v1.2 (2026-10-31; layout fixes after the first two runs) -- publication figures of the geodesic / SB paper (paper/main.tex).

Run in wada_M0M1 (no simulation is re-run; everything is read from existing outputs):
    python make_figures.py                     # Figs. 1, 2, 3, 5, 6, 7 -> ../paper/figs/*.pdf
    python make_figures.py --only 2 3          # selected figures, numbered as printed in the paper
    python make_figures.py --png               # additionally write PNG previews
Fig. 4 (fig4_matched_delay) is made by ../paper/build_submission_figures.py.

2026-11-03 (Paper1_clean package): output files renamed and --only renumbered so that figN_* = printed Fig. N
(previously fig3_ramp, fig4_jacobi, fig2_static).
2026-12-07: drawing functions renamed to the printed numbers as well (figN draws printed Fig. N: fig2 = fig2_ramp,
fig3 = fig3_jacobi, fig7 = fig7_static); fit line of Fig. 2(d) updated to Eq. (law) of main.tex refitted to the
Table (ramp) values, ln eps*(0.1) = -4.67 - 0.0352 T_r.
2026-12-07 (follow-up runs): Fig. 2(d) gains the K = 4, P = 4 point at T_r = 1000; in Fig. 3 the open symbols are
the T_r = 1000 runs of the two four-state units (jacobi_K4_P6_Tr1000_n1e4, jacobi_K4_P4_Tr1000), predicted with the
ln(ell) fitted on the T_r <= 300 runs of the same unit (they replace the n = 4000 run jacobi_K4_P6_Tr1000).
2026-12-08: axis symbols made unique. The momentum coordinate along a packet line is u (Figs. 5(b), 6(b); it was s,
which is the Weyl eigenvalue in Fig. 1) and the ratio sqrt(hbar/2)/eps* is zeta (Fig. 6(c); it was x, which is
Lambda + ln eps in Fig. 3). Only axis labels changed; the npz key "s" of the line files is unchanged.
2026-12-09: Fig. 1 legends no longer overlap the curves (wider y ranges in panels (b) and (c); the saddle marker
line of panel (c) stops below the legend). The plotted curves are unchanged.

Printed / file                 data read from disk                                values transcribed from main.tex tables
 Fig. 1 fig1_schematic.pdf     -- (analytic potential and curvature)              --
 Fig. 2 fig2_ramp.pdf          runs_v3/v3_m2_Tr{10,100,300}_..._grid.npz          ln eps*(T_r) (Tables ramp, jacobi, landau)
 Fig. 3 fig3_jacobi.pdf        jacobi_n1e4/, jacobi_K4_P6_n1e4/, jacobi_K4_P4_n1e4/, --
                               jacobi_K4_P6_Tr1000_n1e4/, jacobi_K4_P4_Tr1000/
                               (jacobi_collapse.csv, jacobi_summary.csv)
 Fig. 5 fig5_ladder.pdf        overnight/twa_map2a, twa_map2b/twa_map_pooled.csv  W_v, wave-equation column (Table qladder)
 Fig. 6 fig6_quantum.pdf       overnight/qsb_vac_h0.01_Tr300/ (snapshots),        H/ln3 vs zeta (Sec. crossover),
                               overnight/qsb_line_h0.0025_Tr10/ (P_k on a line)   delta mu (Sec. quantum decision point)
 Fig. 7 fig7_static.pdf        runs_v3/v3_m0_K3_pplane_r1000_grid.npz,            W_v(dE) and p99 (Table static)
                               runs_v3/v3_m1_dE{0.3,3}_qplane_r600_grid.npz
Colours: Okabe-Ito (colour-blind safe); exits 0/1/2 = blue/orange/green in every figure.
"""
import argparse
import csv
import math
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

VERSION = "1.2"
COL1, COL2 = 3.37, 7.0          # AIP reprint column / page width (inches)
EXIT = ["#0072B2", "#E69F00", "#009E73"]
OI = dict(black="#000000", vermilion="#D55E00", purple="#CC79A7", sky="#56B4E9", blue="#0072B2",
          orange="#E69F00", green="#009E73", grey="#7F7F7F")
GAMMA, KAPPA, P_, K_ = 0.5, 1.0, 4.0, 3

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "lines.markersize": 4, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "savefig.dpi": 300, "mathtext.fontset": "cm", "font.family": "serif",
    "axes.spines.top": False, "axes.spines.right": False,
})


def panel_label(ax, s, x=-0.16, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, ha="right", va="bottom", fontweight="bold", fontsize=9)


def save(fig, out, name, png):
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, name + ".pdf")
    fig.savefig(p, bbox_inches="tight")
    if png:
        fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", p)


def need(path):
    if not os.path.isfile(path):
        raise SystemExit(f"missing input: {path}  (run make_figures.py inside wada_M0M1)")
    return path


def read_csv(path):
    with open(need(path), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------- basins
def basin_cmap(K=3):
    # -4 start in hole, -3 far, -2 invalid / masked, -1 unresolved, 0..K-1 exits
    cols = ["#DDDDDD", "#000000", "#FFFFFF", "#888888"] + EXIT[:K]
    return ListedColormap(cols), BoundaryNorm(np.arange(-4.5, K, 1.0), len(cols))


def show_basin(ax, path, names):
    d = np.load(need(path))
    lab = d["labels"]
    u, v = d["u"], d["v"]
    ext = [float(u[0]), float(u[-1]), float(v[0]), float(v[-1])]
    cmap, norm = basin_cmap()
    ax.imshow(lab, origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest", aspect="equal",
              rasterized=True)
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1], labelpad=1)
    return ext


# ----------------------------------------------------------------------------- figure 1
def U_xy(x, y, mu):
    z = x + 1j * y
    return GAMMA * np.real(z ** K_) + KAPPA * np.abs(z) ** P_ / P_ - 0.5 * mu * np.abs(z) ** 2


def fig1(out, png):
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.25), gridspec_kw=dict(width_ratios=[1.0, 1.15, 1.15]))
    # (a) landscape in the decision window
    mu = -0.45
    g = np.linspace(-1.6, 1.6, 401)
    X, Y = np.meshgrid(g, g)
    Uv = U_xy(X, Y, mu)
    ax = axs[0]
    lv = np.linspace(-0.12, 0.25, 19)
    ax.contourf(X, Y, np.clip(Uv, lv[0], lv[-1]), levels=lv, cmap="Greys_r", alpha=0.9)
    ax.contour(X, Y, Uv, levels=lv, colors="k", linewidths=0.25)
    # saddles (x) and outer wells (o) on the rays cos(3 theta) = -1:  U'(r)/r = -mu - 3 gamma r + kappa r^2 = 0
    rr = np.sort(np.roots([KAPPA, -3 * GAMMA, -mu]).real)
    for th in (np.pi, np.pi / 3, -np.pi / 3):
        ax.plot(rr[0] * np.cos(th), rr[0] * np.sin(th), "x", color=OI["vermilion"], ms=5, mew=1.2)
        ax.plot(rr[1] * np.cos(th), rr[1] * np.sin(th), "o", color="w", mec="k", ms=4.5, mew=0.7)
    ax.plot(0, 0, "o", color="w", mec="k", ms=4, mew=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$", labelpad=1)
    ax.set_title(r"$U(x,y)$ at $\mu=-0.45$", pad=3)
    panel_label(ax, "(a)")
    # (b) radial cut along the escape ray (cos 3 theta = -1): Landau free energy
    ax = axs[1]
    r = np.linspace(0, 2.0, 400)
    mus = [-1.0, -0.5625, -0.45, -0.2, 0.0, 0.5]
    cm = plt.cm.Blues(np.linspace(0.35, 1.0, len(mus)))
    for m, cc in zip(mus, cm):
        Ur = -0.5 * m * r ** 2 - GAMMA * r ** K_ + KAPPA * r ** P_ / P_
        ax.plot(r, Ur, color=cc, label=rf"$\mu={m:g}$")
    ax.set_ylim(-1.8, 0.45)          # room below the deepest curve for the legend
    ax.set_xlim(0, 2)
    ax.axhline(0, color=OI["grey"], lw=0.4)
    ax.set_xlabel(r"$r$ (along $\cos3\theta=-1$)")
    ax.set_ylabel(r"$U$", labelpad=1)
    ax.legend(loc="lower left", ncol=2, handlelength=1.4, columnspacing=0.8)
    ax.set_title("radial cut: Landau ($K<P$)", pad=3)
    panel_label(ax, "(b)")
    # (c) tidal tensor along the same ray: Ricci (trace) and Weyl (traceless) parts
    ax = axs[2]
    r = np.linspace(0, 1.2, 400)
    weyl = np.abs(0.5 * (P_ - 2) * KAPPA * r ** (P_ - 2) - GAMMA * K_ * (K_ - 1) * r ** (K_ - 2))
    for m, ls, lab in [(-1.0, ":", r"$\mu=-1$"), (-0.45, "-", r"$\mu=-0.45$"), (0.5, "--", r"$\mu=0.5$")]:
        hR = 0.5 * P_ * KAPPA * r ** (P_ - 2) - m
        ax.plot(r, hR, ls=ls, color=OI["blue"], label=r"Ricci $h_R$, " + lab)
    ax.plot(r, weyl, color=OI["vermilion"], label=r"Weyl $s$ (any $\mu$)")
    hR45 = 0.5 * P_ * KAPPA * r ** (P_ - 2) + 0.45
    ax.fill_between(r, hR45, weyl, where=weyl > hR45, color=OI["vermilion"], alpha=0.18, lw=0)
    ax.axvline(rr[0], ymax=0.42, color=OI["grey"], lw=0.5, ls="-")   # stops below the legend
    ax.text(rr[0] + 0.02, -0.55, "saddle", fontsize=6.5, va="bottom", color=OI["grey"])
    ax.set_xlim(0, 1.2)
    ax.set_ylim(-0.6, 4.7)           # room above the curves for the legend
    ax.axhline(0, color=OI["grey"], lw=0.4)
    ax.set_xlabel(r"$r$ (along $\cos3\theta=-1$)")
    ax.set_ylabel("curvature", labelpad=1)
    ax.legend(loc="upper left", handlelength=1.6, fontsize=6.3)
    ax.set_title(r"tidal tensor: $s>h_R$ shaded", pad=3)
    panel_label(ax, "(c)")
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "fig1_schematic", png)


# ----------------------------------------------------------------------------- figure 7 (static basins)
def fig7(out, png):
    fig = plt.figure(figsize=(COL2, 2.0))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.15], wspace=0.42)
    specs = [("runs_v3/v3_m0_K3_pplane_r1000_grid.npz", ("$p_x$", "$p_y$"), r"M0 ($\kappa=\mu=0$)"),
             ("runs_v3/v3_m1_dE0.3_qplane_r600_grid.npz", ("$x$", "$y$"), r"M1, $\Delta E=0.3$"),
             ("runs_v3/v3_m1_dE3_qplane_r600_grid.npz", ("$x$", "$y$"), r"M1, $\Delta E=3$")]
    for i, (p, nm, t) in enumerate(specs):
        ax = fig.add_subplot(gs[0, i])
        show_basin(ax, p, nm)
        ax.set_title(t, pad=3)
        panel_label(ax, "(" + "abc"[i] + ")")
    # (d) energy window: W_v vs dE (Table static), inset p99 vs resolution
    ax = fig.add_subplot(gs[0, 3])
    ax.set_box_aspect(1)
    dE = np.array([0.01, 0.3, 1.0, 3.0])
    Wv = np.array([0.913, 0.995, 0.927, 0.578])
    ax.semilogx(dE, Wv, "o-", color=OI["black"], ms=4)
    ax.axhline(1.0, color=OI["grey"], lw=0.4)
    ax.set_xlabel(r"$\Delta E$ (units of the barrier)")
    ax.set_ylabel(r"$W_{\mathrm{v}}$", labelpad=1)
    ax.set_ylim(0.5, 1.03)
    panel_label(ax, "(d)")
    ins = ax.inset_axes([0.30, 0.22, 0.40, 0.36])
    res = np.array([600, 800, 1600])
    ins.loglog(res, [3.1, 3.0, 3.1], "o-", color=OI["blue"], ms=3, lw=0.9)
    ins.loglog(res, [77, 100, 190], "s-", color=OI["vermilion"], ms=3, lw=0.9)
    ins.text(1000, 4.5, r"$\Delta E=0.3$", fontsize=5.5, ha="center")
    ins.text(1000, 22, r"$\Delta E=3$", fontsize=5.5, ha="center")
    ins.set_ylim(2, 400)
    ins.set_title(r"$p_{99}$ (px) vs grid", fontsize=5.5, pad=1.5)
    ins.tick_params(labelsize=5, length=2, pad=1)
    ins.minorticks_off()
    ins.set_xticks([600, 1600])
    ins.set_xticklabels(["600", "1600"])
    save(fig, out, "fig7_static", png)


# ----------------------------------------------------------------------------- figure 2 (rising pump)
def fig2(out, png):
    fig = plt.figure(figsize=(COL2, 2.1))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.0], wspace=0.45, right=0.82)
    specs = [("runs_v3/v3_m2_Tr10_origin_p_dt4e-3_grid.npz", 10),
             ("runs_v3/v3_m2_Tr100_origin_p_dt2e-3_grid.npz", 100),
             ("runs_v3/v3_m2_Tr300_origin_p_dt1e-3_grid.npz", 300)]
    for i, (p, tr) in enumerate(specs):
        ax = fig.add_subplot(gs[0, i])
        show_basin(ax, p, ("$p_x$", "$p_y$" if i == 0 else ""))
        if i > 0:
            ax.set_yticklabels([])
        ax.set_title(rf"$T_{{\mathrm{{r}}}}={tr}$", pad=3)
        panel_label(ax, "(" + "abc"[i] + ")")
    ax = fig.add_subplot(gs[0, 3])
    Tr = np.array([10, 30, 50, 100, 150, 200, 300])
    e1 = np.array([-3.98, -5.03, -6.19, -8.29, -10.09, -11.92, -15.03])
    e01 = np.array([-6.45, -7.95, -9.61, -12.62, -15.12, -17.68, -22.8])
    ax.plot(Tr, e1, "o", color=OI["blue"], label=r"$K=3$, $f=0.1$")
    ax.plot(Tr, e01, "s", color=OI["blue"], mfc="none", label=r"$K=3$, $f=0.01$")
    tt = np.linspace(40, 320, 10)
    ax.plot(tt, -4.67 - 0.0352 * tt, "-", color=OI["blue"], lw=0.8)
    ax.plot([10, 30, 100, 300], [-3.90, -4.97, -8.25, -15.06], "+", color=OI["black"], ms=6, mew=0.9,
            label=r"$K=3$, $n=10^4$")
    ax.plot([10, 30, 100, 300, 1000], [-3.1, -4.7, -6.7, -10.0, -16.2], "^-", color=OI["vermilion"], lw=0.7,
            ms=3.5, label=r"$K=4$, $P=6$")
    ax.plot([10, 30, 100, 300, 1000], [-3.2, -4.3, -5.6, -9.0, -19.9], "v-", color=OI["green"], lw=0.7, ms=3.5,
            label=r"$K=4$, $P=4$")
    ax.set_xscale("log")
    ax.set_xlabel(r"$T_{\mathrm{r}}$")
    ax.set_title(r"$\ln\varepsilon_*$", pad=3)
    ax.set_box_aspect(1)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.3, fontsize=6.3, borderaxespad=0.0)
    panel_label(ax, "(d)")
    save(fig, out, "fig2_ramp", png)


# ----------------------------------------------------------------------------- figure 3 (Jacobi collapse and prediction)
# held-out T_r = 1000 runs -> the run of the same unit whose fitted ln(ell) is used for their prediction
HOLDOUT = {"jacobi_K4_P6_Tr1000_n1e4": "jacobi_K4_P6_n1e4",
           "jacobi_K4_P4_Tr1000": "jacobi_K4_P4_n1e4"}


def jacobi_sets():
    sets = [("jacobi_n1e4", 3, "o", OI["blue"], r"$K=3$"),
            ("jacobi_K4_P6_n1e4", 4, "^", OI["vermilion"], r"$K=4$, $P=6$"),
            ("jacobi_K4_P6_Tr1000_n1e4", 4, "^", OI["vermilion"], None),
            ("jacobi_K4_P4_n1e4", 4, "v", OI["green"], r"$K=4$, $P=4$"),
            ("jacobi_K4_P4_Tr1000", 4, "v", OI["green"], None)]
    return [s for s in sets if os.path.isfile(os.path.join(s[0], "jacobi_summary.csv"))]


def fig3(out, png):
    sets = jacobi_sets()
    if not sets or sets[0][0] != "jacobi_n1e4":
        raise SystemExit("missing jacobi_n1e4/jacobi_summary.csv")
    fig, axs = plt.subplots(2, 1, figsize=(COL1, 4.4))
    ax = axs[0]
    for d, K, mk, col, lab in sets:
        cpath = os.path.join(d, "jacobi_collapse.csv")
        if not os.path.isfile(cpath):
            continue
        rows = read_csv(cpath)
        if d in HOLDOUT:
            rows = [r for r in rows if float(r["T_ramp"]) >= 1000]
        keys = sorted({(float(r["gamma"]), float(r["T_ramp"]), float(r["dt"])) for r in rows})
        for i, kk in enumerate(keys):
            sel = [r for r in rows if (float(r["gamma"]), float(r["T_ramp"]), float(r["dt"])) == kk
                   and int(float(r["n"])) >= 30]
            if not sel:
                continue
            x = np.array([float(r["x"]) for r in sel])
            f = np.array([float(r["flip_frac"]) for r in sel])
            o = np.argsort(x)
            ax.plot(x[o], f[o], "-", color=col, lw=0.7, alpha=0.75,
                    label=lab if (i == 0 and lab) else None)
        ax.axhline(1 - 1 / K, color=col, lw=0.5, ls=":")
    ax.set_xlabel(r"$x=\Lambda+\ln\varepsilon$")
    ax.set_ylabel("flip probability", labelpad=1)
    ax.set_xlim(-6, 6)
    ax.set_ylim(-0.02, 0.82)
    ax.plot([], [], ":", color=OI["grey"], lw=0.8, label=r"$1-1/K$")
    ax.legend(loc="lower right", handlelength=1.4)
    panel_label(ax, "(a)")
    ax = axs[1]
    allv = []
    for d, K, mk, col, lab in sets:
        rows = read_csv(os.path.join(d, "jacobi_summary.csv"))
        ln_ell = None
        if d in HOLDOUT:
            rows = [r for r in rows if float(r["T_ramp"]) >= 1000]
            ln_ell = float(read_csv(os.path.join(HOLDOUT[d], "jacobi_summary.csv"))[0]["ln_ell_fit"])
        m, p = [], []
        for r in rows:
            try:
                em = float(r["eps_star_meas"])
                ep = float(r["eps_star_pred"]) if ln_ell is None else math.exp(ln_ell - float(r["lam_p90"]))
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(em) and np.isfinite(ep) and em > 0 and ep > 0:
                m.append(math.log(em))
                p.append(math.log(ep))
        if not m:
            continue
        m, p = np.array(m), np.array(p)
        ax.plot(p, m, mk, color=col, mfc="none" if d in HOLDOUT else col, label=lab)
        allv += list(m) + list(p)
    lo, hi = min(allv) - 1, max(allv) + 1
    ax.plot([lo, hi], [lo, hi], "-", color=OI["grey"], lw=0.6)
    ax.fill_between([lo, hi], [lo - 0.7, hi - 0.7], [lo + 0.7, hi + 0.7], color=OI["grey"], alpha=0.12, lw=0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(r"predicted $\ln\ell-\Lambda_{90}$")
    ax.set_ylabel(r"measured $\ln\varepsilon_*(0.1)$", labelpad=1)
    ax.legend(loc="upper left", handlelength=1.0)
    ax.text(0.97, 0.04, r"band: $\pm0.7$", transform=ax.transAxes, ha="right", fontsize=6.5)
    panel_label(ax, "(b)")
    fig.tight_layout(h_pad=1.0)
    save(fig, out, "fig3_jacobi", png)


# ----------------------------------------------------------------------------- figure 5
def fig5(out, png):
    rows = read_csv("overnight/twa_map2a/twa_map_pooled.csv") + read_csv("overnight/twa_map2b/twa_map_pooled.csv")
    Trs = [5, 10, 15, 20, 30, 50]
    Wv = {5: 0.22, 10: 0.28, 15: 0.22, 20: 0.51, 30: 0.69, 50: 0.96}
    cm = dict(zip(Trs, plt.cm.Blues(np.linspace(0.35, 1.0, len(Trs)))))
    fig, axs = plt.subplots(2, 1, figsize=(COL1, 4.4))
    ax = axs[0]
    for tr in Trs:
        sel = sorted([r for r in rows if abs(float(r["T_ramp"]) - tr) < 1e-9], key=lambda r: float(r["hbar"]))
        h = np.array([float(r["hbar"]) for r in sel])
        f = np.array([float(r["f_allK@0.05_far"]) for r in sel])
        e = np.array([float(r["f_allK@0.05_far_err"]) for r in sel])
        ax.errorbar(h, f, yerr=e, fmt="o-", color=cm[tr], ms=3, lw=0.9, capsize=1.5, elinewidth=0.6,
                    label=rf"$T_{{\mathrm{{r}}}}={tr}$")
        if tr in (5, 10):
            fj = np.array([float(r["f_allK@0.05"]) for r in sel])
            ax.plot(h, fj, "--", color=cm[tr], lw=0.7)
    ax.set_xscale("log")
    ax.set_xlabel(r"$\hbar$")
    ax.set_ylabel(r"$f_{\mathrm{all}K}$ (TWA)", labelpad=1)
    ax.set_ylim(-0.03, 1.05)
    ax.plot([], [], "--", color=OI["grey"], lw=0.7, label="junction incl.")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, handlelength=1.3, columnspacing=0.7,
              fontsize=6.2, borderaxespad=0.0)
    panel_label(ax, "(a)")
    ax = axs[1]
    for tr in Trs:
        r = [x for x in rows if abs(float(x["T_ramp"]) - tr) < 1e-9 and abs(float(x["hbar"]) - 1e-4) < 1e-12][0]
        ax.errorbar(Wv[tr], float(r["f_allK@0.05_far"]), yerr=float(r["f_allK@0.05_far_err"]), fmt="o",
                    color=cm[tr], ms=4, capsize=1.5, elinewidth=0.6)
        ax.annotate(rf"{tr}", (Wv[tr], float(r["f_allK@0.05_far"])), xytext=(4, -3),
                    textcoords="offset points", fontsize=6.5)
    wave = {5: 0.34, 10: 0.18, 15: 0.25, 20: 0.62, 30: 0.79}       # Table qladder, last column (quantum)
    ax.plot([Wv[t] for t in wave], [wave[t] for t in wave], "D", color=OI["vermilion"], mfc="none", ms=4,
            label=r"wave equation")
    ax.plot([0, 1], [0, 1], "-", color=OI["grey"], lw=0.6)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.03, 1.02)
    ax.set_aspect("equal")
    ax.set_xlabel(r"classical Wada measure $W_{\mathrm{v}}$")
    ax.set_ylabel(r"$f_{\mathrm{all}K}$, $|u|\geq0.1$", labelpad=1)
    ax.plot([], [], "o", color=cm[50], label=r"TWA, $\hbar=10^{-4}$")
    ax.legend(loc="upper left", handlelength=1.0, fontsize=6.3)
    panel_label(ax, "(b)")
    fig.tight_layout(h_pad=1.0)
    save(fig, out, "fig5_ladder", png)


# ----------------------------------------------------------------------------- figure 6
def vac_grid(folder, hx):
    rows = read_csv(os.path.join(folder, "qsb_summary.csv"))
    r = [x for x in rows if x.get("mode") == "vacuum" and abs(float(x["hx"]) - hx) < 1e-12][0]
    N, Lb = int(r["N"]), float(r["Lbox"])
    dx = 2.0 * Lb / N
    x = (np.arange(N) - N // 2) * dx
    st = max(1, N // 512)
    return x[::st]


def fig6(out, png):
    fig = plt.figure(figsize=(COL2, 4.0))
    gs0 = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.75], hspace=0.30)
    # (a) vacuum packet, hbar = 0.01, T_r = 300, no bias
    folder = "overnight/qsb_vac_h0.01_Tr300"
    d = np.load(need(os.path.join(folder, "qsb_vac_h0.01_Tr300_hx0.npz")))
    xs = vac_grid(folder, 0.0)
    ext = [xs[0], xs[-1], xs[0], xs[-1]]
    smu, srho = d["snap_mu"], d["snap_rho"]
    cen, rad = d["centers"], d["radii"]
    nsn = min(6, len(smu))
    gtop = gs0[0].subgridspec(1, nsn, wspace=0.08)
    gbot = gs0[1].subgridspec(1, 3, wspace=0.42)
    for j in range(nsn):
        ax = fig.add_subplot(gtop[0, j])
        ax.set_aspect("equal")
        ax.imshow(np.sqrt(srho[j]), origin="lower", extent=ext, cmap="magma", interpolation="bilinear",
                  rasterized=True)
        for k, ((cx, cy), R) in enumerate(zip(cen, rad)):
            ax.add_patch(Circle((cx, cy), R, fill=False, ec=EXIT[k % 3], lw=0.8))
        ax.set_xlim(-2.3, 2.3)
        ax.set_ylim(-2.3, 2.3)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
        ax.set_title(rf"$\mu={smu[j]:+.2f}$", pad=2)
        if j == 0:
            panel_label(ax, "(a)", x=-0.08)
    # (b) P_k along a line of packets, T_r = 10, hbar = 2.5e-3
    lp = need("overnight/qsb_line_h0.0025_Tr10/qsb_line_origin_p_h0.0025_Tr10.npz")
    dl = np.load(lp)
    s, ok = dl["s"], dl["ok"].astype(bool)
    Pq, Pt = np.nan_to_num(dl["P_quantum"]), np.nan_to_num(dl["P_twa"])
    Pq = Pq / np.maximum(Pq.sum(1, keepdims=True), 1e-12)
    Pt = Pt / np.maximum(Pt.sum(1, keepdims=True), 1e-12)
    ax = fig.add_subplot(gbot[0, 0])
    for k in range(Pq.shape[1]):
        ax.plot(s[ok], Pq[ok, k], "-", color=EXIT[k], lw=1.1)
        ax.plot(s[ok], Pt[ok, k], "o", color=EXIT[k], ms=2.5, mfc="none", mew=0.6)
    ax.plot([], [], "-", color=OI["black"], label="wave")
    ax.plot([], [], "o", color=OI["black"], mfc="none", ms=2.5, label="TWA")
    ax.legend(loc="upper left", handlelength=1.2)
    ax.set_xlabel(r"$u$ (initial momentum on the line)")
    ax.set_ylabel(r"$P_k$", labelpad=1)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(r"$T_{\mathrm{r}}=10$, $\hbar=2.5\times10^{-3}$", pad=3)
    panel_label(ax, "(b)")
    # (c) outcome entropy as a function of sqrt(hbar/2)/eps* alone
    ax = fig.add_subplot(gbot[0, 1])
    x10 = [0.83, 1.2, 1.9, 2.6, 3.7, 5.3]
    H10 = [0.29, 0.38, 0.53, 0.65, 0.77, 0.87]
    x30 = [2.4, 3.4, 5.4, 7.7, 11, 15]
    H30 = [0.66, 0.78, 0.89, 0.94, 0.95, 0.97]
    ax.semilogx(x10, H10, "o-", color=OI["blue"], lw=0.9, label=r"$T_{\mathrm{r}}=10$")
    ax.semilogx(x30, H30, "s-", color=OI["vermilion"], lw=0.9, label=r"$T_{\mathrm{r}}=30$")
    ax.axhline(1.0, color=OI["grey"], lw=0.4)
    ax.set_xlabel(r"$\zeta=\sqrt{\hbar/2}\,/\,\varepsilon_*(T_{\mathrm{r}})$")
    ax.set_ylabel(r"$H/\ln3$ (wave)", labelpad=1)
    ax.set_ylim(0.2, 1.03)
    ax.legend(loc="lower right", handlelength=1.4)
    ax.set_title("vacuum-noise crossover", pad=3)
    panel_label(ax, "(c)")
    # (d) quantum decision shift: 2-D (later) and 1-D control (earlier)
    ax = fig.add_subplot(gbot[0, 2])
    h2 = np.array([1e-3, 2.5e-3, 5e-3, 1e-2, 2e-2])
    d2 = np.array([0.020, 0.031, 0.043, 0.060, 0.083])  # hard-entry delta_mu, mean over Tr = 30, 100, 300 (Tr = 100 only at hbar = 1e-3)
    h1 = np.array([2e-2, 1e-2, 5e-3, 2.5e-3, 1e-3, 5e-4])
    d1 = np.array([0.062, 0.051, 0.037, 0.026, 0.015, 0.0095])
    e1 = np.array([0.061, 0.046, 0.035, 0.027, 0.018, 0.014])
    hh = np.logspace(np.log10(4e-4), np.log10(2.5e-2), 50)
    e2 = 0.099 * (54 * GAMMA ** 2 * hh) ** 0.4
    ax.loglog(h2, d2, "o", color=OI["blue"], label=r"2-D: $\delta\mu>0$")
    ax.loglog(hh, e2, "-", color=OI["blue"], lw=0.8)
    ax.loglog(h1, d1, "s", color=OI["vermilion"], mfc="none", label=r"1-D: $\delta\mu<0$")
    ax.loglog(h1, e1, "--", color=OI["vermilion"], lw=0.8)
    ax.loglog(hh, 0.61 * np.sqrt(hh), ":", color=OI["grey"], lw=0.8)
    ax.text(1.3e-3, 0.034, r"$0.61\sqrt{\hbar}$", fontsize=6.5, color=OI["grey"], rotation=22)
    ax.set_xlabel(r"$\hbar$")
    ax.set_ylabel(r"$|\delta\mu_{\mathrm{dec}}|$", labelpad=1)
    ax.yaxis.set_label_coords(-0.16, 0.5)
    ax.legend(loc="upper left", handlelength=1.2)
    ax.text(0.97, 0.04, "lines: channel estimate", transform=ax.transAxes, ha="right", fontsize=6.5)
    ax.set_title("decision shift, wave $-$ TWA", pad=3)
    panel_label(ax, "(d)")
    save(fig, out, "fig6_quantum", png)


def main():
    ap = argparse.ArgumentParser(description="publication figures (no simulation re-run)")
    ap.add_argument("--only", type=int, nargs="*", default=None,
                    help="printed figure numbers: 1 2 3 5 6 7 (Fig. 4 is made by ../paper/build_submission_figures.py)")
    ap.add_argument("--out", default=os.path.join("..", "paper", "figs"))
    ap.add_argument("--png", action="store_true")
    a = ap.parse_args()
    # keys = printed figure numbers; values = drawing functions of the same number
    figs = {1: fig1, 2: fig2, 3: fig3, 5: fig5, 6: fig6, 7: fig7}
    for k in (a.only or sorted(figs)):
        figs[k](a.out, a.png)


if __name__ == "__main__":
    main()
