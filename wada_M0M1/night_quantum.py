"""Double-precision wave propagation, matched readouts, saddle diagnostics, and real checkpoints."""
import json
import math
import signal
import time
from pathlib import Path
import numpy as np
import qsb_wave as Q
from night_common import (ControlledModel,geometry,time_grid,mu_of,saddle,digest,atomic_npz)

STOP=False


def request_stop(*_):
    global STOP
    STOP=True


class Paused(Exception):
    pass


def diagnostics(ar,grid,psi,U,rho,c,mu):
    """Positive kinetic density, plus descriptive windowed saddle transverse energies.

    The window is a finite-width flux diagnostic, not a quantum first-passage
    observable or an exact transition-state channel projection.
    """
    k=2*math.pi*np.fft.fftfreq(grid.N,d=grid.dx)
    kx=ar.real(k[None,:]);ky=ar.real(k[:,None])
    ft=ar.fft2(psi)
    spectral=ar.abs2(ft)
    edge_mask=ar.real(((np.abs(k)[None,:]>.8*np.max(abs(k))) | (np.abs(k)[:,None]>.8*np.max(abs(k)))).astype(float))
    spectral_edge=float(ar.np(ar.sum2(spectral*edge_mask)))/max(float(ar.np(ar.sum2(spectral))),1e-300)
    gx=ar.ifft2(ft*(1j*kx));gy=ar.ifft2(ft*(1j*ky))
    kinetic=.5*c["hbar"]**2*(ar.abs2(gx)+ar.abs2(gy))
    total=float(ar.np(ar.sum2(kinetic+rho*U))*grid.dA)
    insideE=[]
    for R in c["radii"]:
        mask=ar.real((grid.X**2+grid.Y**2<R*R).astype(float))
        insideE.append(float(ar.np(ar.sum2((kinetic+rho*U)*mask))*grid.dA))
    s=saddle(c,mu)
    channels=np.full((3,4),np.nan)
    if s:
        rs,_,nu=s
        ell=min(.04,.3*rs);width=min(.3,1.5*rs)
        X=ar.real(grid.X);Y=ar.real(grid.Y)
        for j in range(3):
            angle=(2*j+1)*math.pi/3;co=math.cos(angle);si=math.sin(angle)
            par=co*X+si*Y;perp=-si*X+co*Y
            window=ar.exp(-((par-rs)/ell)**2)*(abs(perp)<width)
            gp=-si*gx+co*gy;gn=co*gx+si*gy
            mass=float(ar.np(ar.sum2(rho*window))*grid.dA)
            tp=float(ar.np(ar.sum2(.5*c["hbar"]**2*ar.abs2(gp)*window))*grid.dA)
            vp=float(ar.np(ar.sum2(.5*nu*nu*perp*perp*rho*window))*grid.dA)
            # Im(conj(psi)*grad psi) without backend-specific complex conjugation.
            current=c["hbar"]*(psi.real*gn.imag-psi.imag*gn.real)
            flux=float(ar.np(ar.sum2(current*window))*grid.dA/(math.sqrt(math.pi)*ell))
            channels[j]=mass,tp,vp,flux
    return total,insideE,channels,spectral_edge


def run(job,out,device,checkpoint_seconds=300.,memory_fraction=.8,interrupt_after=None):
    global STOP
    STOP=False
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,request_stop)
    c=job["config"];out=Path(out);out.mkdir(parents=True,exist_ok=True)
    N=int(c["N"] or Q.auto_N(c["Lbox"],c["pmax"],c["hbar"]))
    ar=Q.Arr(device)
    if device.startswith("cuda"):
        if ar.torch is None or ar.dev.type!="cuda" or not ar.torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch did not initialise a CUDA backend")
        ar.torch.cuda.set_device(ar.dev)
        free,total=ar.torch.cuda.mem_get_info(ar.dev)
        estimated=512*N*N
        if estimated>free*memory_fraction:
            raise MemoryError(f"conservative memory estimate {estimated/2**30:.1f} GiB exceeds allowed free memory")
    grid=Q.Grid(N,c["Lbox"])
    _,centers,radii=geometry(c)
    Wh,We,slices=Q.cap_setup(grid,centers,radii,c["W0"] if c["readout"]=="holes" else 0.,c["Wedge"],c["edge_frac"])
    model=ControlledModel(0.,c["eta"],c["angular_a"],c["gamma"],c["kappa"])
    U0=np.asarray(model.U(grid.X,grid.Y))
    dt,nramp,nsteps,stride,steps=time_grid(c)
    kin=ar.cplx(np.exp(-.5j*c["hbar"]*grid.K2*dt))
    U0d=ar.real(U0);R2=ar.real(grid.X**2+grid.Y**2)
    Atotal=np.exp(-(Wh+We)*dt/(2*c["hbar"]))
    A=ar.real(Atotal)
    edge_loss=ar.real((-np.expm1(-(Wh+We)*dt/c["hbar"]))* (We>0))
    losses=[]
    for j,sl in enumerate(slices):
        own=((grid.X[sl]-centers[j,0])**2+(grid.Y[sl]-centers[j,1])**2<radii[j]**2)
        lk=-np.expm1(-(Wh[sl]+We[sl])*dt/c["hbar"])*own
        losses.append((sl,ar.real(lk)))
    masks=[ar.real((grid.X**2+grid.Y**2<R*R).astype(float)) for R in c["radii"]]
    absorbed=ar.zeros(4)
    psi=ar.cplx(Q.coherent(grid,(0.,0.),(0.,0.),c["hbar"]))
    records={k:[] for k in ("t","norm","absorbed","inside")}
    diag={k:[] for k in ("t","energy","inside_energy_numerator","channels","spectral_edge_fraction")}
    start_step=0;last_diag=-1e100
    checkpoint=out/"checkpoint.npz";identity=digest(job)
    if checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as z:
            meta=json.loads(str(z["metadata"]))
            if meta["job_hash"]!=identity:raise ValueError("checkpoint job mismatch")
            start_step=int(meta["step"]);last_diag=float(meta["last_diag"])
            psi=ar.cplx(z["psi"]);absorbed=ar.real(z["absorbed_state"])
            for k in records:records[k]=list(z["rec_"+k])
            for k in diag:diag[k]=list(z["diag_"+k])
        print(f"resumed step {start_step}/{nsteps}",flush=True)

    def save(step):
        arrays={"rec_"+k:np.asarray(v) for k,v in records.items()}
        arrays.update({"diag_"+k:np.asarray(v) for k,v in diag.items()})
        atomic_npz(checkpoint,metadata=json.dumps(dict(job_hash=identity,step=step,last_diag=last_diag)),
                   psi=ar.np(psi),absorbed_state=ar.np(absorbed),**arrays)

    def record(t):
        nonlocal last_diag
        rho=ar.abs2(psi);norm=float(ar.np(ar.sum2(rho))*grid.dA)
        records["t"].append(t);records["norm"].append(norm)
        records["absorbed"].append(ar.np(absorbed).copy())
        records["inside"].append([float(ar.np(ar.sum2(rho*m))*grid.dA) for m in masks])
        if t-last_diag>=c["diag_dt"]-1e-12 or t==0:
            mu=float(mu_of(c,t));U=U0d-.5*mu*R2
            E,inner,ch,se=diagnostics(ar,grid,psi,U,rho,c,mu)
            diag["t"].append(t);diag["energy"].append(E)
            diag["inside_energy_numerator"].append(inner);diag["channels"].append(ch)
            diag["spectral_edge_fraction"].append(se)
            last_diag=t
        return norm

    def half(p,t):
        rho=ar.abs2(p)
        for j,(sl,lk) in enumerate(losses):absorbed[j]+=ar.sum2(rho[sl]*lk)*grid.dA
        absorbed[3]+=ar.sum2(rho*edge_loss)*grid.dA
        phase=ar.exp((U0d-.5*float(mu_of(c,t))*R2)*(-.5j*dt/c["hbar"]))
        return p*phase*A

    if not records["t"]:record(0.)
    last_save=time.monotonic();start=time.monotonic();last_print=start
    last_step=start_step
    for s in range(start_step,nsteps):
        psi=half(psi,s*dt);psi=ar.ifft2(ar.fft2(psi)*kin);psi=half(psi,(s+1)*dt)
        last_step=s+1
        if (s+1)%stride==0 or s+1==nsteps:
            norm=record((s+1)*dt)
            if norm<c["stop_norm"]:break
        if STOP or (interrupt_after is not None and s+1>=interrupt_after):
            save(s+1);raise Paused("checkpoint saved after interruption")
        if time.monotonic()-last_save>=checkpoint_seconds:
            save(s+1);last_save=time.monotonic()
        if time.monotonic()-last_print>60:
            print(f"step {s+1}/{nsteps}; elapsed {time.monotonic()-start:.1f}s",flush=True)
            last_print=time.monotonic()
    if records["t"][-1]<last_step*dt-1e-12:record(last_step*dt)
    arrays={k:np.asarray(v) for k,v in records.items()}
    arrays.update({"diag_"+k:np.asarray(v) for k,v in diag.items()})
    balance=arrays["norm"]+arrays["absorbed"].sum(1)
    error=float(np.max(np.abs(balance-1)))
    if not np.isfinite(balance).all() or error>1e-6:
        save(last_step);raise RuntimeError(f"quantum probability conservation failed: {error}")
    atomic_npz(out/"trace.npz",**arrays,radii=np.array(c["radii"]))
    if checkpoint.exists():checkpoint.unlink()
    usable=np.interp(arrays['diag_t'],arrays['t'],arrays['norm'])>1e-4
    spectral_max=float(np.max(arrays['diag_spectral_edge_fraction'][usable])) if usable.any() else None
    return dict(N=N,dx=grid.dx,pmax_grid=grid.pmax(c["hbar"]),dt_actual=dt,
                probability_error=error,final_norm=float(arrays["norm"][-1]),
                absorbed_holes=float(arrays["absorbed"][-1,:3].sum()),
                absorbed_edge=float(arrays["absorbed"][-1,3]),
                time_end=float(arrays["t"][-1]),seconds=time.monotonic()-start,
                backend=ar.name,complete_time_window=bool(last_step==nsteps),max_spectral_edge_fraction=spectral_max)
