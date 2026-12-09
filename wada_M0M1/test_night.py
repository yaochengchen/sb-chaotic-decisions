"""Small numerical/contract checks. No CUDA performance or large-grid accuracy claim."""
import json
import math
import tempfile
from pathlib import Path
import numpy as np
import qsb_wave as Q
import jacobi_quick as J
from night_common import ControlledModel,defaults,saddle,geometry,atomic_json
from night_plan import make_plan
import night_classical as C
import night_quantum as F
from night_statistics import fast_fit as production_fit


def fast_fit(results,selectors):
    grid=np.linspace(-15,10,501);loss=np.zeros(len(grid));count=0
    for o,d in results:
        if not J.config_matches(o,selectors):continue
        lam=np.sort(d["lam"][np.isfinite(d["lam"])])
        rs=[r for r in d["rows_f"] if .01<=r["f"]<=.6 and r["n_diff"]>=5]
        if not rs:continue
        thresholds=grid[:,None]-np.log([r["eps"] for r in rs])[None,:]
        fp=(len(lam)-np.searchsorted(lam,thresholds,side="right"))/len(lam)
        fp=np.maximum(fp,.5/len(lam))
        loss+=np.sum((np.log(fp)-np.log([r["f"] for r in rs])[None,:])**2,axis=1)
        count+=len(rs)
    if not count:raise ValueError("no usable training observations")
    i=int(np.argmin(loss));return float(grid[i]),float(loss[i]/count)


def run_checks():
    c=defaults(eta=.1)
    m=ControlledModel(-.3,.1);m0=ControlledModel(-.3,0.)
    x=np.linspace(-1.8,1.8,51)
    for angle in [math.pi/3,math.pi,5*math.pi/3]:
        np.testing.assert_allclose(m.U(x*math.cos(angle),x*math.sin(angle)),m0.U(x*math.cos(angle),x*math.sin(angle)),atol=1e-12)
    rng=np.random.default_rng(77)
    for x,y in rng.normal(0,.4,(8,2)):
        fx,fy=m.force(x,y);eps=1e-6
        fd=[-(m.U(x+eps,y)-m.U(x-eps,y))/(2*eps),-(m.U(x,y+eps)-m.U(x,y-eps))/(2*eps)]
        np.testing.assert_allclose([fx,fy],fd,rtol=1e-8,atol=1e-9)
        np.testing.assert_allclose(C.force(x,y,-.3,.5,1.,.1,.25),[fx,fy],rtol=1e-13,atol=1e-13)
    rs,us,nu=saddle(c,-.3);p=np.array([rs*math.cos(math.pi/3),rs*math.sin(math.pi/3)])
    e=np.array([-math.sin(math.pi/3),math.cos(math.pi/3)]);dh=1e-5
    curvature=(m.U(*(p+dh*e))-2*m.U(*p)+m.U(*(p-dh*e)))/dh**2
    np.testing.assert_allclose(curvature,nu*nu,rtol=2e-6)
    plan=make_plan("smoke",2,8)
    assert len({j['id'] for j in plan['jobs']})==len(plan['jobs'])
    full=make_plan("night",2,8)
    base=next(j for j in full['jobs'] if j['kind']=='quantum' and j['config']['hbar']==.005 and j['config']['Tr']==300 and j['labels']==['baseline'])
    refined=next(j for j in full['jobs'] if j['kind']=='quantum' and 'momentum_grid' in j['labels'] and j['config']['hbar']==.005)
    assert base['twa_group']==refined['twa_group']
    # Fast calibration must be mathematically identical to the original objective.
    lam=rng.normal(4,1,500)
    rows=[dict(eps=float(eps),f=float((lam>1-np.log(eps)).mean()),n_diff=int((lam>1-np.log(eps)).sum())) for eps in np.geomspace(.001,1,12)]
    data=[(dict(K=3,P=4,gamma=.5,T_ramp=30,dt=.004),dict(lam=lam,rows_f=rows))]
    np.testing.assert_allclose(fast_fit(data,[".5:30"]),J.fit_ell(data,[".5:30"]),atol=1e-13)
    np.testing.assert_allclose(production_fit(data,[".5:30"]),J.fit_ell(data,[".5:30"]),atol=1e-13)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        qc=defaults(hbar=.08,Tr=2.,hold=.4,N=96,dt=.02,dt_cl=.01,rec_dt=.1,diag_dt=.3)
        job=dict(id="qtest",kind="quantum",config=qc)
        r=F.run(job,root/"uninterrupted","numpy")
        try:F.run(job,root/"resumed","numpy",interrupt_after=13)
        except F.Paused:pass
        else:raise AssertionError("checkpoint interruption was not honoured")
        F.run(job,root/"resumed","numpy")
        with np.load(root/"uninterrupted/trace.npz") as za,np.load(root/"resumed/trace.npz") as zb:
            for key in za.files:np.testing.assert_allclose(za[key],zb[key],rtol=0,atol=1e-13,equal_nan=True)
            ournorm=za['norm'].copy();ourabs=za['absorbed'].copy()
        # Compare the new eta=0 implementation to the original split operator.
        grid=Q.Grid(96,3.);_,centers,radii=geometry(qc)
        Wh,We,sl=Q.cap_setup(grid,centers,radii,.5,.5,.85)
        U0=ControlledModel(0.).U(grid.X,grid.Y)
        old,_=Q.propagate(Q.Arr("numpy"),grid,U0,Wh,We,sl,Q.coherent(grid,(0,0),(0,0),.08)[None],
                          .08,.02,2.4,lambda t:-1+1.5*min(t/2,1),False,.1,1e-7)
        np.testing.assert_allclose(ournorm,old['norm'][:,0],rtol=0,atol=2e-13)
        np.testing.assert_allclose(ourabs[:,:3],old['absorbed'][:,0,:],rtol=0,atol=2e-13)
        cj=dict(config=qc,n=32,seed=8,twa_group="test",shard=0)
        (root/"classical").mkdir();cr=C.run(cj,root/"classical")
        assert cr['probability_error']<1e-9
        # In the zero-rate limit matched soft absorption tends to zero, while
        # geometrical hard-hit tracking remains available and well-defined.
        qc0=dict(qc,W0=0.,Wedge=0.)
        (root/"zero_sink").mkdir();C.run(dict(cj,config=qc0),root/"zero_sink")
        with np.load(root/"zero_sink/trace.npz") as z:
            np.testing.assert_allclose(z['norm'],1.);np.testing.assert_array_equal(z['absorbed'],0.)
        # Infinite-rate classical sink recovers the geometrical first-hit CDF.
        from night_common import time_grid
        hc=defaults(hbar=.08,Tr=.2,hold=0.,mu0=.5,mu1=.5,dt_cl=.001,rec_dt=.001)
        _,centers,radii=geometry(hc);u=centers[0]/np.linalg.norm(centers[0])
        initial=np.array([[*(centers[0]-(radii[0]+.02)*u),*u]])
        dt,nr,ns,stride,steps=time_grid(hc,True)
        rr=C.kernel(initial,dt,nr,ns,stride,steps,.5,.5,.5,1.,0.,.25,centers,radii,1e12,0.,2.55,3.,.08,
                    np.array(hc['radii']),np.zeros((len(steps),2)))
        inc=rr[1];hardtime=rr[5][0]
        assert np.isfinite(hardtime)
        np.testing.assert_allclose(np.cumsum(inc,axis=0)[:,:3].sum(1),(steps*dt>=hardtime).astype(float),atol=1e-12)
    return dict(control_force="pass",radial_barrier_invariance="pass",saddle_frequency="pass",
                training_objective="pass",checkpoint_resume="pass",original_solver_equivalence="pass",
                classical_probability="pass",zero_sink_limit="pass",infinite_rate_classical_limit="pass",plan_deduplication="pass")


if __name__=="__main__":print(json.dumps(run_checks(),indent=2))
