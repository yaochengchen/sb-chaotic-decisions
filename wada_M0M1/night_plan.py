"""Scientific contrasts and priority ordering; cost is a relative weight, not a runtime promise."""
import math
from night_common import defaults,digest


def make_plan(profile="night",shards=16,n_shard=4096):
    jobs=[];configs={}
    def add_wave(tier,label,**kw):
        c=defaults(**kw)
        key=digest(c)[:16]
        if key in configs:
            job=configs[key];job["labels"].append(label);job["tier"]=min(job["tier"],tier)
            return
        N=c["N"] or 32*math.ceil((2*c["Lbox"]*c["pmax"]/(math.pi*c["hbar"]))/32)
        cost=N*N*(c["Tr"]+c["hold"])/c["dt"]
        job=dict(id="q_"+key,kind="quantum",tier=tier,labels=[label],config=c,cost=cost)
        configs[key]=job;jobs.append(job)

    if profile=="smoke":
        for eta in [0.,.1]:
            add_wave(0,"smoke",hbar=.02,Tr=2.,hold=2.,dt=.02,dt_cl=.01,
                     N=64,Lbox=3.,eta=eta,rec_dt=.1,diag_dt=.4)
    else:
        # Complete paired contrasts before an expensive extension of the hbar range.
        for h in [.0025,.005,.01,.02]:
            for tr in [100.,300.]:add_wave(0,"baseline",hbar=h,Tr=tr)
        # Each convergence contrast has an exact baseline with every other setting fixed.
        for h in [.0025,.005,.01]:
            for variant,kw in [
                ("dt_half",dict(dt=.002)),("dt_quarter",dict(dt=.001)),
                ("momentum_grid",dict(pmax=4.5)),("box",dict(Lbox=3.75)),
                ("weak_cap",dict(W0=.25)),("strong_cap",dict(W0=1.)),
                ("small_hole",dict(hole_frac=.2)),("large_hole",dict(hole_frac=.45)),
                ("no_hole_cap",dict(readout="none")),
                ("record_dense",dict(rec_dt=.008))]:
                add_wave(0 if h==.005 else 1,variant,hbar=h,Tr=300.,**kw)
        # Geometric intervention, with identical radial barrier and initial harmonic width.
        for eta in [.05,.1]:
            for h in [.0025,.005,.01]:
                for tr in [100.,300.]:add_wave(1,"transverse_control",hbar=h,Tr=tr,eta=eta)
            # Intervention must survive changing the readout and integrator.
            for label,kw in [("control_no_cap",dict(readout="none")),
                             ("control_dt_half",dict(dt=.002)),
                             ("control_strong_cap",dict(W0=1.))]:
                add_wave(1,label,hbar=.005,Tr=300.,eta=eta,**kw)
        # Cross terms detect cancellation between spatial and temporal discretisation.
        add_wave(1,"joint_refinement",hbar=.005,Tr=300.,dt=.002,pmax=4.5)
        # Full hbar series for both standard and absorber-free depletion readouts.
        for h in [.001,.0016,.004,.0063,.016]:
            for tr in [100.,300.]:add_wave(2,"hbar_extension",hbar=h,Tr=tr)
        for h in [.0016,.0025,.004,.0063,.01,.016,.02]:
            add_wave(2,"no_cap_hbar_series",hbar=h,Tr=300.,readout="none")
        for h in [.001,.0016,.0025,.005,.01,.02]:add_wave(2,"ramp_dependence",hbar=h,Tr=30.)
        for h in [.0016,.004,.0063,.016,.02]:
            add_wave(3,"control_hbar_extension",hbar=h,Tr=300.,eta=.1)
        add_wave(3,"small_hbar",hbar=.0008,Tr=100.)

    # Quantum dt/grid/recording changes share a classical calculation when the
    # physical model, sink, and classical integration settings are identical.
    twas={}
    for q in list(jobs):
        cc={k:v for k,v in q["config"].items() if k not in ("dt","N","pmax","diag_dt","rec_dt","stop_norm")}
        cc["rec_dt"]=.04 if profile!="smoke" else .1
        key=digest(cc)[:16];q["twa_group"]=key
        if key not in twas:twas[key]=dict(config=cc,tier=q["tier"],quantum_ids=[])
        twas[key]["tier"]=min(twas[key]["tier"],q["tier"])
        twas[key]["quantum_ids"].append(q["id"])
    reference_pairs=[]
    if profile!="smoke":
        for q in list(jobs):
            c=q["config"]
            if (q["labels"]==["baseline"] and c["hbar"] in [.0025,.005,.01] and c["Tr"]==300.):
                cc=dict(twas[q["twa_group"]]["config"],dt_cl=.001)
                key=digest(cc)[:16]
                twas[key]=dict(config=cc,tier=0,quantum_ids=[q["id"]])
                reference_pairs.append(dict(quantum_id=q["id"],baseline_group=q["twa_group"],refined_group=key))
    for key,group in twas.items():
        for s in range(shards):
            jobs.append(dict(id=f"c_{key}_{s:03d}",kind="classical",tier=group["tier"],
                             config=group["config"],twa_group=key,shard=s,n=n_shard,
                             seed=20261031+100003*s,quantum_ids=group["quantum_ids"],cost=1.))
    if profile!="smoke":
        cfgs=[(3,4.,.5,tr) for tr in [10,30,50,100,150,200,300]]
        cfgs += [(3,4.,g,tr) for g in [.35,.7] for tr in [30,100]]
        cfgs += [(4,6.,.375,tr) for tr in [100,300,1000]]
        for rep in range(3):
            for K,P,g,tr in cfgs:
                dt=.002 if tr>=100 else .004
                jobs.append(dict(id=f"a_r{rep}_K{K}_g{g:g}_T{tr}",kind="jacobi",tier=1,
                                 K=K,P=P,gamma=g,Tr=tr,dt=dt,n=10000,
                                 rep=rep,seed=20261031+rep, cost=1.))
    else:
        jobs.append(dict(id="a_smoke",kind="jacobi",tier=0,K=3,P=4.,gamma=.5,
                         Tr=10.,dt=.02,n=64,rep=0,seed=20261031,cost=1.))
    return dict(schema=1,profile=profile,shards=shards,n_shard=n_shard,jobs=jobs,
                classical_refinement_pairs=reference_pairs)
