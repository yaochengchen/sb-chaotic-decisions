"""Full-quartic continuation of the paper's phenomenological channel recipe.

This replaces HH saddle energies and frequencies with exact frozen-landscape
values; it does not turn the channel recipe into a quantum transport theorem.
Both harmonic energy transport and full central phase volume are reported.
No observed delay is fitted when calculating a predicted delay.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2


def saddle(mu, gamma=.5, kappa=1.):
    m=-mu
    if kappa == 0:
        r=m/(3*gamma)
    else:
        r=2*m/(3*gamma+math.sqrt(max(0.,9*gamma*gamma-4*kappa*m)))
    barrier=.5*gamma*r**3-.25*kappa*r**4
    return r,barrier,math.sqrt(m),math.sqrt(9*gamma*r)


def phase_volume_at_saddle(mu, gamma=.5, kappa=1., ntheta=1024):
    """Exact radial primitive and convergent periodic quadrature in the central component."""
    rs,E,_,_=saddle(mu,gamma,kappa)
    cs=np.cos(3*(np.arange(ntheta)+.5)*2*math.pi/ntheta)
    lo=np.zeros(ntheta);hi=np.full(ntheta,rs)
    for _ in range(56):
        r=(lo+hi)/2
        U=-mu*r*r/2+gamma*cs*r**3+kappa*r**4/4
        inside=U<E
        lo=np.where(inside,r,lo);hi=np.where(inside,hi,r)
    r=(lo+hi)/2
    primitive=E*r*r/2+mu*r**4/8-gamma*cs*r**5/5-kappa*r**6/24
    return float(4*math.pi**2*primitive.mean())


def crossing(hbar, e, gamma, kappa, transport, ntheta):
    low=-(9*gamma*gamma/(4*kappa))*(1-1e-10) if kappa else -4.
    high=-1e-9
    def residual(mu):
        _,barrier,omega,nu=saddle(mu,gamma,kappa)
        budget=e(omega,nu)
        if transport == "harmonic":
            return barrier-hbar*omega*budget
        return phase_volume_at_saddle(mu,gamma,kappa,ntheta)-(2*math.pi*hbar*budget)**2/2
    if residual(low)*residual(high) >= 0:
        return float("nan")
    return brentq(residual,low,high,xtol=2e-13)


def exponent(h,y):
    h=np.array(h); y=np.array(y)
    good=np.isfinite(y)&(y>0)
    slope,intercept=np.polyfit(np.log(h[good]),np.log(y[good]),1)
    return dict(exponent=float(slope),prefactor=float(np.exp(intercept)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hbar",type=float,nargs="+",default=[.001,.0025,.005,.01,.02])
    ap.add_argument("--gamma",type=float,default=.5)
    ap.add_argument("--kappa",type=float,default=1.)
    ap.add_argument("--ntheta",type=int,default=1024)
    ap.add_argument("--out",default="review_validation/C_channel")
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    ecl=float(chi2.ppf(.5,4)/4)
    eq_hh=1-(math.sqrt(3)-1)/2
    ecl1=float(chi2.ppf(.5,2)/4)
    # Published measurements, not used for predictions. Full precision vacuum values
    # are read from the existing wave summary when available.
    measured={.001:.020,.0025:.031,.005:.043,.01:.060,.02:.083}  # hard-entry 2-D delays: mean over Tr = 30, 100, 300 (Tr = 100 only at hbar = 1e-3)
    root=Path(__file__).resolve().parent
    measured1={}
    with (root/"qsb_1d/qsb_1d_summary.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if float(r["T_ramp"]) == 300:
                measured1[float(r["hbar"])]=float(r["delta_mu"])
    recipes=[("HH_harmonic",0.,"harmonic",False),
             ("quartic_barrier_only",a.kappa,"harmonic",False),
             ("quartic_barrier_and_frequency",a.kappa,"harmonic",True),
             ("quartic_phase_volume",a.kappa,"phase_volume",True)]
    rows=[]
    for name,k,transport,exact_nu in recipes:
        for h in a.hbar:
            mc=crossing(h,lambda w,n:ecl,a.gamma,k,transport,a.ntheta)
            mq=crossing(h,lambda w,n:1.5-.5*n/w if exact_nu else eq_hh,
                        a.gamma,k,transport,a.ntheta)
            delta=mq-mc
            rows.append(dict(recipe=name,hbar=h,mu_classical=mc,mu_quantum=mq,
                             delta_mu=delta,observed_2d=measured.get(h),
                             relative_error=(delta/measured[h]-1) if h in measured else None))
    # One-dimensional control: preserve the same harmonic-energy recipe while
    # using the full radial barrier. No transverse zero-point correction exists.
    for h in a.hbar:
        mc=crossing(h,lambda w,n:ecl1,a.gamma,a.kappa,"harmonic",a.ntheta)
        mq=crossing(h,lambda w,n:.5,a.gamma,a.kappa,"harmonic",a.ntheta)
        rows.append(dict(recipe="quartic_1d_harmonic",hbar=h,mu_classical=mc,mu_quantum=mq,
                         delta_mu=mq-mc,observed_2d=None,relative_error=None))
    fits={}
    for name in sorted(set(r["recipe"] for r in rows)):
        sel=[r for r in rows if r["recipe"]==name]
        fits[name]=exponent([r["hbar"] for r in sel],[abs(r["delta_mu"]) for r in sel])
    fits["observed_2d"]=exponent(a.hbar,[measured.get(h,np.nan) for h in a.hbar])
    fits["observed_1d_Tr300"]=exponent(a.hbar,[abs(measured1.get(h,np.nan)) for h in a.hbar])
    # Asymptotic HH identity and radial quadrature convergence are independent checks.
    checks=[]
    for mu in [-.5,-.3,-.1,-.01]:
        v=phase_volume_at_saddle(mu,a.gamma,a.kappa,a.ntheta)
        vf=phase_volume_at_saddle(mu,a.gamma,a.kappa,2*a.ntheta)
        checks.append(dict(mu=mu,Omega=v,relative_quadrature_change=abs(vf/v-1)))
    convergence=[]
    for h in a.hbar:
        mc=crossing(h,lambda w,n:ecl,a.gamma,a.kappa,"phase_volume",2*a.ntheta)
        mq=crossing(h,lambda w,n:1.5-.5*n/w,a.gamma,a.kappa,"phase_volume",2*a.ntheta)
        coarse=next(r["delta_mu"] for r in rows if r["recipe"]=="quartic_phase_volume" and r["hbar"]==h)
        convergence.append(dict(hbar=h,delta_mu_fine=mq-mc,absolute_change=abs(mq-mc-coarse)))
    result=dict(args=vars(a),eclassical=ecl,equantum_HH=eq_hh,
                assumptions="The phenomenological energy-budget recipe is unchanged. Exact frozen saddle geometry is substituted; phase-volume variant uses Omega_s=(2*pi*hbar*budget)^2/2. Observed data never set a model parameter.",
                rows=rows,fits=fits,quadrature_checks=checks,delta_convergence=convergence)
    (out/"channel.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    with (out/"channel.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(dict(fits=fits,delta_convergence=convergence),indent=2),flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.5))
    ax.loglog(a.hbar,[measured[h] for h in a.hbar],"ko",label="observed 2D (rounded manuscript values)")
    for name,_,_,_ in recipes:
        rr=[r for r in rows if r["recipe"]==name]
        ax.loglog([r["hbar"] for r in rr],[r["delta_mu"] for r in rr],".-",label=f"{name}: exponent {fits[name]['exponent']:.3f}")
    ax.set_xlabel("effective hbar");ax.set_ylabel("quantum minus TWA decision pump")
    ax.legend(fontsize=7);ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(out/"channel_comparison.png",dpi=180);fig.savefig(out/"channel_comparison.pdf")


if __name__=="__main__":
    main()
