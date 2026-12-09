"""CPU-only Wigner reference with both hard first hits and matched continuous sinks.

One process = one CPU. Independent shards use common random numbers across
settings; deterministic survival weights remove stochastic detector noise.
"""
import math
import numpy as np
from numba import njit
from night_common import geometry,time_grid,atomic_npz,saddle,mu_of


@njit(cache=True)
def force(x,y,mu,g,k,eta,a):
    r2=x*x+y*y
    fx=-3*g*(x*x-y*y)-k*r2*x+mu*x
    fy=6*g*x*y-k*r2*y+mu*y
    if eta:
        b=3*x*x*y-y*y*y;d=r2*r2+a**4
        fx-=eta*(b*6*x*y/d-2*b*b*r2*x/(d*d))
        fy-=eta*(b*3*(x*x-y*y)/d-2*b*b*r2*y/(d*d))
    return fx,fy


@njit(cache=True)
def potential(x,y,mu,g,k,eta,a):
    r2=x*x+y*y;b=3*x*x*y-y*y*y
    return g*(x*x*x-3*x*y*y)+k*r2*r2/4-mu*r2/2+.5*eta*b*b/(r2*r2+a**4)


@njit(cache=True)
def rates(x,y,centers,radii,W0,Wedge,Re,Lb):
    out=np.zeros(4)
    if W0:
        for j in range(3):
            d2=(x-centers[j,0])**2+(y-centers[j,1])**2
            if d2<radii[j]**2:out[j]=W0*(1-d2/radii[j]**2)**2
    rr=x*x+y*y
    if rr>Re*Re:out[3]=Wedge*((math.sqrt(rr)-Re)/(Lb-Re))**2
    return out


@njit(cache=True)
def add_channels(target,x,y,px,py,w,rs,nu):
    if rs<=0:return
    ell=min(.04,.3*rs);width=min(.3,1.5*rs)
    for j in range(3):
        angle=(2*j+1)*math.pi/3;co=math.cos(angle);si=math.sin(angle)
        par=co*x+si*y;perp=-si*x+co*y
        if abs(perp)<width:
            win=math.exp(-((par-rs)/ell)**2)
            pp=-si*px+co*py;pn=co*px+si*py
            target[j,0]+=w*win
            target[j,1]+=.5*w*win*pp*pp
            target[j,2]+=.5*w*win*nu*nu*perp*perp
            target[j,3]+=w*win*pn/(math.sqrt(math.pi)*ell)


@njit(cache=True)
def kernel(initial,dt,nramp,nsteps,stride,record_steps,mu0,mu1,g,k,eta,a,
           centers,radii,W0,Wedge,Re,Lb,hbar,probe_radii,saddle_data):
    n=len(initial);nt=len(record_steps);nR=len(probe_radii)
    norm=np.zeros(nt);inc=np.zeros((nt,4));inside=np.zeros((nt,nR));energy=np.zeros((nt,nR))
    channels=np.zeros((nt,3,4))
    hits=np.full(n,-1,np.int64);times=np.full(n,np.nan)
    for i in range(n):
        x,y,px,py=initial[i];w=1.
        fx,fy=force(x,y,mu0,g,k,eta,a)
        # Check t=0, even though the intended centred packet has negligible hole tails.
        for j in range(3):
            if (x-centers[j,0])**2+(y-centers[j,1])**2<radii[j]**2:
                hits[i]=j;times[i]=0.;break
        norm[0]+=w
        E=.5*(px*px+py*py)+potential(x,y,mu0,g,k,eta,a)
        for j in range(nR):
            if x*x+y*y<probe_radii[j]**2:inside[0,j]+=w;energy[0,j]+=w*E
        add_channels(channels[0],x,y,px,py,w,saddle_data[0,0],saddle_data[0,1])
        for s in range(1,nsteps+1):
            b=min((s+stride-1)//stride,nt-1)
            r=rates(x,y,centers,radii,W0,Wedge,Re,Lb);tot=r.sum()
            if tot>0:
                lost=w*(-math.expm1(-tot*dt/hbar));w-=lost
                inc[b]+=lost*r/tot
            px+=.5*dt*fx;py+=.5*dt*fy
            x+=dt*px;y+=dt*py
            mu=mu0+(mu1-mu0)*min(s/nramp,1.)
            fx,fy=force(x,y,mu,g,k,eta,a)
            px+=.5*dt*fx;py+=.5*dt*fy
            if hits[i]<0:
                for j in range(3):
                    if (x-centers[j,0])**2+(y-centers[j,1])**2<radii[j]**2:
                        hits[i]=j;times[i]=s*dt;break
            r=rates(x,y,centers,radii,W0,Wedge,Re,Lb);tot=r.sum()
            if tot>0:
                lost=w*(-math.expm1(-tot*dt/hbar));w-=lost
                inc[b]+=lost*r/tot
            if s%stride==0 or s==nsteps:
                ri=s//stride if s%stride==0 else nt-1
                norm[ri]+=w
                E=.5*(px*px+py*py)+potential(x,y,mu,g,k,eta,a)
                for j in range(nR):
                    if x*x+y*y<probe_radii[j]**2:inside[ri,j]+=w;energy[ri,j]+=w*E
                add_channels(channels[ri],x,y,px,py,w,saddle_data[ri,0],saddle_data[ri,1])
            if w<1e-14 and hits[i]>=0:
                break
    return norm/n,inc/n,inside/n,energy/n,hits,times,channels/n


def run(job,out):
    c=job["config"];_,centers,radii=geometry(c)
    dt,nr,ns,stride,steps=time_grid(c,True)
    sd=np.zeros((len(steps),2));diag_stride=max(1,round(1./c['rec_dt']))
    for i in range(0,len(steps),diag_stride):
        s=saddle(c,float(mu_of(c,steps[i]*dt)))
        if s:sd[i]=s[0],s[2]
    initial=np.random.default_rng(job["seed"]).normal(0,math.sqrt(c["hbar"]/2),(job["n"],4))
    norm,increments,inside,E,hits,times,channels=kernel(initial,dt,nr,ns,stride,steps,c["mu0"],c["mu1"],
        c["gamma"],c["kappa"],c["eta"],c["angular_a"],centers,radii,
        c["W0"] if c["readout"]=="holes" else 0.,c["Wedge"],c["edge_frac"]*c["Lbox"],
        c["Lbox"],c["hbar"],np.array(c["radii"]),sd)
    absorbed=np.cumsum(increments,axis=0)
    balance=norm+absorbed.sum(1)
    error=float(np.max(np.abs(balance-1)))
    if not np.isfinite(balance).all() or error>1e-8:
        raise RuntimeError(f"classical probability budget failed: {error}")
    atomic_npz(out/"trace.npz",t=steps*dt,norm=norm,absorbed=absorbed,inside=inside,
               inside_energy_numerator=E,hard_labels=hits,hard_times=times,
               diag_t=steps[sd[:,0]>0]*dt,diag_channels=channels[sd[:,0]>0],
               radii=np.array(c["radii"]))
    return dict(n=job["n"],dt_actual=dt,probability_error=error,
                hard_resolved=float(np.mean(hits>=0)),twa_group=job["twa_group"],shard=job["shard"])
