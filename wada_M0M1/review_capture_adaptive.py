"""Independent adaptive verification of apparent first-hole recrossings during the ramp."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
import wada_sb as W


def main():
    root=Path(__file__).resolve().parent
    out=root/"review_validation/B_adaptive";out.mkdir(parents=True,exist_ok=True)
    m=W.Model(3,.5,1.,4.,.5)
    land=W.analyze_landscape(m,.3)
    centers=np.array([[c["x"],c["y"]] for c in land["minima"]])
    radii=np.array(land["hole_radii"])
    us=land["U_saddle"]
    rows=[]
    for Tr in [200,300]:
        z=np.load(root/f"review_validation/B_capture_quarter/capture_Tr{Tr}_dt0.001.npz")
        ids=np.flatnonzero(z["first_label"]!=z["final_label"])
        for i in ids:
            for tol in [1e-10,1e-12]:
                def fun(t,state):
                    x,y,px,py=state
                    mu=-1+1.5*min(t/Tr,1.)
                    r2=x*x+y*y
                    return [px,py,-1.5*(x*x-y*y)-r2*x+mu*x,3*x*y-r2*y+mu*y]
                events=[]
                for center,radius in zip(centers,radii):
                    def event(t,s,c=center,r=radius):
                        return (s[0]-c[0])**2+(s[1]-c[1])**2-r*r
                    event.direction=-1
                    events.append(event)
                sol=solve_ivp(fun,[0,Tr],[0,0,*z["p0"][i]],method="DOP853",rtol=tol,atol=tol*.01,
                              max_step=.1,events=events,dense_output=True)
                hits=sorted((float(t),j) for j,ts in enumerate(sol.t_events) for t in ts)
                first=hits[0][1] if hits else -1
                final=int(np.argmax(centers@sol.y[:2,-1]))
                E=float(m.energy(*sol.y[:,-1]))
                row=dict(T_ramp=Tr,index=int(i),rtol=tol,success=bool(sol.success),
                         first_label=first,final_label=final,switched=bool(first!=final),
                         energy_gap=E-us,hole_entries=hits,nfev=sol.nfev)
                rows.append(row)
                print(json.dumps(row),flush=True)
                if first != final and tol == 1e-12:
                    t=np.linspace(0,Tr,3001)
                    np.savez_compressed(out/f"counterexample_Tr{Tr}_i{i}.npz",t=t,state=sol.sol(t),
                                        p0=z["p0"][i],hole_entries=np.array(hits))
    (out/"adaptive.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
