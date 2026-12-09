# frozen_vs_ramp.py -- put in wada_M0M1/ and run:  python frozen_vs_ramp.py [folder]
# Frozen-landscape prediction Tr*S(mu_up) of Eq. (linear) of main.tex against the measured Lambda quantiles,
# with the upper limit mu_up taken at each ramp's own decision point (three criteria).
# Reads existing outputs of decision_geometry.py only (dg_frozen.json, dg_ramp_summary.csv); nothing is re-run.
# Optional argument: the folder that holds these two files (default overnight/decision_geometry).
import csv
import json
import os
import sys

import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join("overnight", "decision_geometry")
DMU = 1.5                                   # mu1 - mu0
trapz = getattr(np, "trapezoid", None) or np.trapz

with open(os.path.join(D, "dg_frozen.json"), encoding="utf-8") as fh:
    fro = json.load(fh)["cases"]
with open(os.path.join(D, "dg_ramp_summary.csv"), encoding="utf-8") as fh:
    ramp = list(csv.DictReader(fh))


def slope(mu, lam, mu_up, interpolate):
    """(1/DMU) * integral of lam d(mu) from mu[0] to mu_up.
    interpolate=False reproduces decision_geometry.py (stops at the last grid point <= mu_up)."""
    ok = np.isfinite(lam)
    m, l = mu[ok], lam[ok]
    mu_up = min(mu_up, m[-1])               # lam is not defined beyond the last finite grid point
    sel = m <= mu_up + 1e-12
    mm, ll = m[sel], l[sel]
    if interpolate and mm[-1] < mu_up:
        mm = np.append(mm, mu_up)
        ll = np.append(ll, np.interp(mu_up, m, l))
    return trapz(ll, mm) / DMU


for case in ("K3", "K4P6", "K4P4"):
    if case not in fro:
        continue
    mu = np.array(fro[case]["mu"], dtype=float)
    lam = np.array(fro[case]["lam"], dtype=float)      # (10 energy classes, n_mu pump values); null -> nan
    print(f"\n{case}:  Tr  criterion  mu_up | frozen Tr*S, grid-truncated: median 90th | interpolated: median 90th"
          f" | measured Lambda50 Lambda90")
    for r in ramp:
        if r["case"] != case:
            continue
        Tr = float(r["T_ramp"])
        for crit in ("cell", "sector", "exit"):
            mu_up = float(r[f"mu_{crit}_q50"])
            out = []
            for interp in (False, True):
                S = np.array([slope(mu, lam[j], mu_up, interp) for j in range(lam.shape[0])])
                out += [Tr * np.median(S), Tr * np.percentile(S, 90)]
            print(f"  {Tr:6g}  {crit:6s}  {mu_up:+.3f} | {out[0]:6.2f} {out[1]:6.2f} | {out[2]:6.2f} {out[3]:6.2f}"
                  f" | {float(r[f'lam_{crit}_q50']):6.2f} {float(r[f'lam_{crit}_q90']):6.2f}")
