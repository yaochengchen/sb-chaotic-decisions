"""Checks for training isolation, lossless caches, dynamics, and full-landscape quadrature."""
import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import chi2
import jacobi_quick as J
import review_capture as B
import review_channel as C
import adiabatic_decision as AD
import wada_sb as W


def main():
    rng=np.random.default_rng(123)
    lam=rng.normal(3,1,400)
    eps=np.geomspace(.001,1,10)
    rows=[dict(eps=float(e),f=float(np.mean(lam>1-math.log(e))),n_diff=int(np.sum(lam>1-math.log(e)))) for e in eps]
    train=(dict(K=3,P=4,gamma=.5,T_ramp=30,dt=.004),dict(lam=lam,eps=eps,flips=np.zeros((10,400)),rows_f=rows,traces={}))
    held=(dict(K=3,P=4,gamma=.7,T_ramp=30,dt=.004),dict(train[1]))
    held[1]["rows_f"]=[dict(r,f=.55,n_diff=220) for r in rows]
    assert J.fit_ell([train], [".5:30"]) == J.fit_ell([train,held],["3:4:.5:30"])
    assert J.config_matches(train[0],["3:4:.5:*:.004"])
    assert not J.config_matches(held[0],[".5:30"])
    try:
        J.fit_ell([train],[".35:30"])
    except ValueError:
        pass
    else:
        raise AssertionError("unmatched training selector accepted")
    with tempfile.TemporaryDirectory() as td:
        J.save_config(Path(td)/"jacobi_config_000.npz",*train)
        reloaded=J.load_configs([td])[0]
        for key in ("lam","eps","flips"):
            np.testing.assert_array_equal(train[1][key],reloaded[1][key])
        assert J.fit_ell([train]) == J.fit_ell([reloaded])

    m=W.Model(3,.5,1,4,.5)
    states=rng.normal(0,.3,(4,30))
    f=B.force(states[0],states[1],.5,.5,1.)
    fref=m.force(states[0],states[1])
    np.testing.assert_allclose(f,fref,rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(B.energy(*states,.5,.5,1.),m.energy(*states),rtol=1e-14,atol=1e-14)
    land=W.analyze_landscape(m,.3)
    centers=np.array([[c["x"],c["y"]] for c in land["minima"]])
    radii=np.array(land["hole_radii"])
    p0=rng.normal(0,.1,(3,2))
    res=B.evolve(p0,.4,.3,.0004,-1.,.5,.5,1.,centers,radii,10)
    for i in range(3):
        def fun(t,s):
            fx,fy=B.force(s[0],s[1],-1+1.5*min(t/.4,1),.5,1.)
            return [s[2],s[3],fx,fy]
        q=solve_ivp(fun,[0,.4],[0,0,*p0[i]],method="DOP853",rtol=1e-12,atol=1e-14)
        q=solve_ivp(fun,[.4,.7],q.y[:,-1],method="DOP853",rtol=1e-12,atol=1e-14)
        np.testing.assert_allclose(res[0][i],q.y[:,-1],rtol=0,atol=5e-8)

    mu=-.3
    rs,us,omega,nu=C.saddle(mu)
    model=W.Model(3,.5,1,4,mu)
    theta=math.pi/3
    h=J.hess_U(model,np.array([rs*math.cos(theta)]),np.array([rs*math.sin(theta)]),mu)
    ev=np.linalg.eigvalsh([[h[0][0],h[1][0]],[h[1][0],h[2][0]]])
    np.testing.assert_allclose(ev[1],nu*nu,rtol=1e-13)
    info=AD.landscape_info(model,3)
    cart,_=AD.omega_of_E(model,info["cen"],[us-1e-12],1.15*rs,801)
    polar=C.phase_volume_at_saddle(mu)
    rel=abs(cart[0]/polar-1)
    assert rel<.001,rel
    ecl=chi2.ppf(.5,4)/4;eq=1.5-math.sqrt(3)/2
    for hb in [.001,.01,.02]:
        mc=C.crossing(hb,lambda w,n:ecl,.5,0.,"harmonic",256)
        mq=C.crossing(hb,lambda w,n:eq,.5,0.,"harmonic",256)
        exact=(54*.5**2*hb)**.4*(ecl**.4-eq**.4)
        np.testing.assert_allclose(mq-mc,exact,rtol=1e-10)
    print(json.dumps(dict(training_isolation="pass",cache_round_trip="pass",capture_force_energy="pass",
                          capture_vs_adaptive="pass",saddle_frequency="pass",HH_closed_form="pass",
                          phase_volume_cartesian_relative_error=rel),indent=2))


if __name__=="__main__":
    main()
