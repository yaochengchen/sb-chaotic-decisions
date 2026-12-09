"""Predeclared estimators; sampling intervals and deterministic contrasts stay separate."""
import math
import numpy as np
import jacobi_quick as J
from night_common import first_level,mu_of


def fast_fit(results,selectors):
    grid=np.linspace(-15,10,501);loss=np.zeros(len(grid));count=0
    for o,d in results:
        if not J.config_matches(o,selectors):continue
        lam=np.sort(d['lam'][np.isfinite(d['lam'])])
        rs=[r for r in d['rows_f'] if .01<=r['f']<=.6 and r['n_diff']>=5]
        if not rs:continue
        thresholds=grid[:,None]-np.log([r['eps'] for r in rs])[None,:]
        fp=(len(lam)-np.searchsorted(lam,thresholds,side='right'))/len(lam)
        fp=np.maximum(fp,.5/len(lam))
        loss+=np.sum((np.log(fp)-np.log([r['f'] for r in rs])[None,:])**2,axis=1)
        count+=len(rs)
    if not count:raise ValueError('no usable training observations')
    i=int(np.argmin(loss));return float(grid[i]),float(loss[i]/count)


def interval(values):
    values=np.asarray(values,dtype=float);good=np.isfinite(values)
    if not good.any():return None
    return [float(x) for x in np.quantile(values[good],[.025,.975])]


def level_batch(t,curves,levels,increasing=True):
    curves=np.asarray(curves);levels=np.broadcast_to(np.asarray(levels),(len(curves),))
    v=curves if increasing else -curves;l=levels if increasing else -levels
    hit=v>=l[:,None];exists=hit.any(1);i=hit.argmax(1);j=np.maximum(0,i-1)
    rows=np.arange(len(curves));lo=v[rows,j];hi=v[rows,i]
    w=np.divide(l-lo,hi-lo,out=np.zeros_like(l,dtype=float),where=hi!=lo)
    ret=np.asarray(t)[j]+w*(np.asarray(t)[i]-np.asarray(t)[j])
    return np.where(exists,ret,np.nan)


def q_estimates(c,z):
    t=z['t'];holes=z['absorbed'][:,:3].sum(1);inside=z['inside']
    tq=first_level(t,holes,.5)
    conditional=first_level(t,holes,.5*holes[-1]) if holes[-1]>1e-10 else None
    dep=[first_level(t,inside[:,j],inside[0,j]/2,False) for j in range(inside.shape[1])]
    return dict(abs_time=tq,conditional_time=conditional,
                abs_mu=float(mu_of(c,tq)) if tq is not None else None,
                conditional_mu=float(mu_of(c,conditional)) if conditional is not None else None,
                depletion_time=dep,depletion_mu=[float(mu_of(c,v)) if v is not None else None for v in dep])


def twa_estimates(c,traces,weights):
    t=traces[0]['t']
    for z in traces[1:]:np.testing.assert_allclose(z['t'],t,rtol=0,atol=1e-10)
    soft=np.stack([z['absorbed'][:,:3].sum(1) for z in traces])
    inside=np.stack([z['inside'] for z in traces])
    mean=soft.mean(0);mi=inside.mean(0)
    tm=first_level(t,mean,.5)
    tc=first_level(t,mean,.5*mean[-1]) if mean[-1]>1e-10 else None
    d=[first_level(t,mi[:,j],mi[0,j]/2,False) for j in range(mi.shape[1])]
    hard=np.concatenate([z['hard_times'][z['hard_labels']>=0] for z in traces])
    ht=float(np.median(hard)) if len(hard) else None
    bc=weights@soft
    bt=level_batch(t,bc,np.full(len(weights),.5))
    bd=[]
    for j in range(mi.shape[1]):
        b=weights@inside[:,:,j]
        bd.append(level_batch(t,b,b[:,0]/2,False))
    return dict(abs_time=tm,conditional_time=tc,hard_time=ht,
                abs_mu=float(mu_of(c,tm)) if tm is not None else None,
                conditional_mu=float(mu_of(c,tc)) if tc is not None else None,
                hard_mu=float(mu_of(c,ht)) if ht is not None else None,
                resolved=float(mean[-1]),hard_resolved=len(hard)/sum(len(z['hard_labels']) for z in traces),
                depletion_time=d,
                depletion_mu=[float(mu_of(c,v)) if v is not None else None for v in d],
                boot_mu=np.asarray(mu_of(c,bt)),boot_depletion_mu=np.asarray([mu_of(c,x) for x in bd]).T)


def bootstrap_jacobi(results,selectors,nboot,seed=71031):
    """Shared resampling index preserves common initial conditions across configurations."""
    rng=np.random.default_rng(seed);n=len(results[0][1]['lam']);pred=[];lengths=[]
    for _ in range(nboot):
        idx=rng.integers(0,n,n);sample=[]
        for o,d in results:
            fl=d['flips'][:,idx];rows=[]
            for eps,f in zip(d['eps'],fl):
                valid=np.isfinite(f);nd=int(np.nansum(f))
                rows.append(dict(eps=float(eps),f=nd/max(1,int(valid.sum())),n_diff=nd))
            sample.append((o,dict(lam=d['lam'][idx],rows_f=rows)))
        try:le,_=fast_fit(sample,selectors)
        except ValueError:continue
        lengths.append(le)
        values=[]
        for o,d in sample:
            eps=J.W.eps_at_f(d['rows_f'],.1).get('value')
            values.append(le-np.quantile(d['lam'],.9)-math.log(eps) if eps else np.nan)
        pred.append(values)
    return dict(ln_ell_ci95=interval(lengths),error_ci95=[interval(v) for v in np.asarray(pred).T] if pred else [])
