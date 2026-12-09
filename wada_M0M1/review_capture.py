"""Nonabsorbing origin-family audit. Samples support statements about the sampled ensemble only.

At the end of the ramp a sampled trajectory in a well component with E below the
lowest final saddle is confined to that component by exact energy conservation.
The numerical implementation reports energy errors and margins separately.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
import csv
import json
import math
import time
from pathlib import Path
import numpy as np
from numba import njit, prange, set_num_threads
import wada_sb as W


@njit(cache=True)
def force(x, y, mu, g, k):
    r2 = x*x + y*y
    return -3*g*(x*x-y*y) - k*r2*x + mu*x, 6*g*x*y - k*r2*y + mu*y


@njit(cache=True)
def energy(x, y, px, py, mu, g, k):
    r2 = x*x + y*y
    return .5*(px*px+py*py) + g*(x*x*x-3*x*y*y) + k*r2*r2/4 - mu*r2/2


@njit(cache=True)
def sector(x, y, centers):
    best, index = -1e300, -1
    for j in range(len(centers)):
        dot = x*centers[j, 0]+y*centers[j, 1]
        if dot > best:
            best, index = dot, j
    return index


@njit(cache=True, parallel=True)
def evolve(p0, Tr, hold, dt_requested, mu0, mu1, g, k, centers, radii, check_stride):
    # Land exactly on the end of the ramp, then keep the same step in the hold.
    nramp = int(math.ceil(Tr/dt_requested))
    dt = Tr/nramp
    nsteps = nramp + int(math.ceil(hold/dt))
    n = len(p0)
    states = np.zeros((n, 4))
    ramp_states = np.zeros((n, 4))
    first = np.full(n, -1, np.int64)
    first_time = np.full(n, np.nan)
    final = np.full(n, -1, np.int64)
    ramp_sector = np.full(n, -1, np.int64)
    energy_end_ramp = np.zeros(n)
    max_hold_drift = np.zeros(n)
    switched_sector = np.zeros(n, np.int64)
    other_hole = np.zeros(n, np.int64)
    for i in prange(n):
        x, y, px, py = 0., 0., p0[i, 0], p0[i, 1]
        fx, fy = force(x, y, mu0, g, k)
        er = 0.
        for s in range(1, nsteps+1):
            px += .5*dt*fx
            py += .5*dt*fy
            x += dt*px
            y += dt*py
            mu = mu0+(mu1-mu0)*min(s/nramp, 1.)
            fx, fy = force(x, y, mu, g, k)
            px += .5*dt*fx
            py += .5*dt*fy
            for j in range(len(centers)):
                if (x-centers[j, 0])**2+(y-centers[j, 1])**2 < radii[j]**2:
                    if first[i] < 0:
                        first[i], first_time[i] = j, s*dt
                    elif j != first[i]:
                        other_hole[i] = 1
            if s == nramp:
                er = energy(x, y, px, py, mu1, g, k)
                energy_end_ramp[i] = er
                ramp_sector[i] = sector(x, y, centers)
                ramp_states[i] = x, y, px, py
            if s >= nramp:
                if sector(x, y, centers) != ramp_sector[i]:
                    switched_sector[i] = 1
                if s % check_stride == 0 or s == nsteps:
                    de = abs(energy(x, y, px, py, mu1, g, k)-er)
                    max_hold_drift[i] = max(max_hold_drift[i], de)
        states[i] = x, y, px, py
        final[i] = sector(x, y, centers)
    return (states, ramp_states, first, first_time, final, ramp_sector,
            energy_end_ramp, max_hold_drift, switched_sector, other_hole, dt)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--T-ramp", type=float, nargs="+", default=[10,30,50,100,150,200,300])
    ap.add_argument("--T-hold", type=float, default=2000)
    ap.add_argument("--dt", type=float, default=.004)
    ap.add_argument("--L", type=float, default=.3)
    ap.add_argument("--gamma", type=float, default=.5)
    ap.add_argument("--kappa", type=float, default=1)
    ap.add_argument("--mu0", type=float, default=-1)
    ap.add_argument("--mu1", type=float, default=.5)
    ap.add_argument("--hole-frac", type=float, default=.3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="review_validation/B_capture")
    a = ap.parse_args()
    set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = W.Model(3,a.gamma,a.kappa,4,a.mu1)
    land = W.analyze_landscape(model,a.hole_frac)
    centers = np.array([[c["x"],c["y"]] for c in land["minima"]])
    radii = np.array(land["hole_radii"])
    saddles = [c for c in land["critical_points"] if c["kind"] == "saddle"]
    if len(centers) != 3 or len(saddles) != 3 or a.mu1 <= 0:
        raise ValueError("this component certificate is implemented for the unbiased K=3 P=4 final landscape at mu1>0")
    us = min(c["U"] for c in saddles)
    p0 = np.random.default_rng(a.seed).uniform(-a.L,a.L,(a.n,2))
    rows=[]
    for tr in a.T_ramp:
        start=time.perf_counter()
        res=evolve(p0,tr,a.T_hold,a.dt,a.mu0,a.mu1,a.gamma,a.kappa,centers,radii,25)
        (states,ramp_states,first,first_time,final,ramp_sector,E,drift,switched,other,dt)=res
        gap=E-us
        # Sector boundary rays have minimum potential Us in this symmetric final landscape.
        # E<Us makes angular sectors disconnected; r=0 is also inaccessible since U(0)=0>Us.
        certified=(gap < -10*drift-1e-10)
        hit=first>=0
        row=dict(T_ramp=tr,T_hold=a.T_hold,n=a.n,dt=dt,U_saddle=us,
                 first_hit_fraction=float(hit.mean()),
                 first_final_disagreements=int(np.sum(hit & (first!=final))),
                 first_ramp_disagreements=int(np.sum(hit & (first!=ramp_sector))),
                 post_ramp_sector_switches=int(switched.sum()),other_hole_visits=int(other.sum()),
                 energy_gap_min=float(gap.min()),energy_gap_median=float(np.median(gap)),
                 energy_gap_max=float(gap.max()),energy_gap_q99=float(np.quantile(gap,.99)),
                 below_saddle_count=int(np.sum(gap<0)),margin_certified_count=int(certified.sum()),
                 max_sampled_hold_energy_error=float(drift.max()),
                 seconds=round(time.perf_counter()-start,3))
        rows.append(row)
        np.savez_compressed(out/f"capture_Tr{tr:g}_dt{dt:g}.npz",p0=p0,first_label=first,
                            first_time=first_time,final_label=final,ramp_label=ramp_sector,
                            energy_end_ramp=E,energy_gap=gap,hold_energy_error=drift,
                            states=states,ramp_states=ramp_states,post_ramp_sector_switch=switched,
                            other_hole_visit=other,certified_with_numerical_margin=certified)
        (out/"capture.json").write_text(json.dumps(dict(args=vars(a),landscape=land,rows=rows),indent=2),encoding="utf-8")
        with (out/"capture.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
        print(json.dumps(row),flush=True)


if __name__ == "__main__":
    main()
