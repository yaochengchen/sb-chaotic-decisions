"""Shared, versioned physics and file contracts for the overnight experiment."""
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
import wada_sb as W

VERSION = "night-validation-1.0"
RADII = (.15, .25, .4, .6)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,path)


def atomic_npz(path, **arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez(f,**arrays)
    os.replace(tmp,path)


def defaults(**kw):
    d=dict(hbar=.005,Tr=100.,hold=100.,dt=.004,dt_cl=.002,
           gamma=.5,kappa=1.,mu0=-1.,mu1=.5,W0=.5,hole_frac=.3,
           Lbox=3.,pmax=3.,N=0,Wedge=.5,edge_frac=.85,
           eta=0.,angular_a=.25,readout="holes",rec_dt=.04,diag_dt=1.,
           stop_norm=1e-7,radii=list(RADII))
    d.update(kw)
    if d['eta']<0 or d['eta']>=4*d['gamma']*d['angular_a']/3**.75:
        raise ValueError('angular intervention exceeds the bound preserving the angular critical rays')
    return d


class ControlledModel(W.Model):
    """Positive C3-symmetric angular control; zero on escape/ridge rays.

    dU=eta/2 * Im(z^3)^2/(r^4+a^4). It leaves radial saddle positions,
    barrier energies, and origin harmonic frequencies unchanged, while adding
    9 eta r_s^4/(r_s^4+a^4) to the stable saddle curvature. Only eta>=0 is used.
    """
    def __init__(self,mu,eta=0.,a=.25,gamma=.5,kappa=1.,schedule=None):
        super().__init__(3,gamma,kappa,4.,mu,0.,0.,schedule=schedule)
        self.eta=float(eta);self.a=float(a)

    def frozen_copy(self,mu):
        return ControlledModel(mu,self.eta,self.a,self.gamma,self.kappa)

    def U(self,x,y,t=None):
        u=super().U(x,y,t)
        if self.eta:
            b=3*x*x*y-y*y*y;d=(x*x+y*y)**2+self.a**4
            u=u+.5*self.eta*b*b/d
        return u

    def force(self,x,y,t=None):
        fx,fy=super().force(x,y,t)
        if self.eta:
            r2=x*x+y*y;b=3*x*x*y-y*y*y;d=r2*r2+self.a**4
            fx=fx-self.eta*(b*6*x*y/d-2*b*b*r2*x/(d*d))
            fy=fy-self.eta*(b*3*(x*x-y*y)/d-2*b*b*r2*y/(d*d))
        return fx,fy


def geometry(c):
    # Keep identical holes for all eta controls: base radial minima do not move.
    m=W.Model(3,c["gamma"],c["kappa"],4,c["mu1"])
    land=W.analyze_landscape(m,c["hole_frac"])
    centers=np.array([[p["x"],p["y"]] for p in land["minima"]])
    radii=np.array(land["hole_radii"])
    if len(centers)!=3 or land["warnings"]:
        raise ValueError(f"invalid readout geometry: {land['warnings']}")
    if any(np.linalg.norm(p)+r>=c["edge_frac"]*c["Lbox"] for p,r in zip(centers,radii)):
        raise ValueError("hole overlaps edge absorber; enlarge Lbox")
    return land,centers,radii


def saddle(c,mu):
    if not -9*c["gamma"]**2/(4*c["kappa"]) < mu < 0:
        return None
    r=2*abs(mu)/(3*c["gamma"]+math.sqrt(9*c["gamma"]**2-4*c["kappa"]*abs(mu)))
    nu2=9*c["gamma"]*r+9*c["eta"]*r**4/(r**4+c["angular_a"]**4)
    return r,.5*c["gamma"]*r**3-.25*c["kappa"]*r**4,math.sqrt(nu2)


def time_grid(c, classical=False):
    requested=c["dt_cl"] if classical else c["dt"]
    nr=int(math.ceil(c["Tr"]/requested));dt=c["Tr"]/nr
    ns=nr+int(math.ceil(c["hold"]/dt))
    stride=max(1,int(round(c["rec_dt"]/dt)))
    if not math.isclose(stride*dt,c['rec_dt'],rel_tol=1e-10,abs_tol=1e-12):
        raise ValueError('record interval must be an integer multiple of the actual integration step')
    steps=list(range(0,ns+1,stride))
    if steps[-1]!=ns:steps.append(ns)
    return dt,nr,ns,stride,np.asarray(steps,dtype=np.int64)


def first_level(t,y,level,increasing=True):
    t=np.asarray(t);y=np.asarray(y)
    valid=np.isfinite(t)&np.isfinite(y);t=t[valid];y=y[valid]
    if not len(t):return None
    v=y if increasing else -y;lev=level if increasing else -level
    hit=np.flatnonzero(v>=lev)
    if not len(hit):return None
    i=int(hit[0])
    if i==0:return float(t[0])
    return float(np.interp(lev,[v[i-1],v[i]],[t[i-1],t[i]]))


def mu_of(c,t):
    return c["mu0"]+(c["mu1"]-c["mu0"])*np.minimum(np.asarray(t)/c["Tr"],1.)
