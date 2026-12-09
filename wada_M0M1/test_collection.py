"""Synthetic fixtures exercise positive-data analysis paths. They are not research results."""
import json
import math
import tempfile
from pathlib import Path
import numpy as np
from night_plan import make_plan
from night_common import digest,atomic_json,atomic_npz
from night_collect import collect
import jacobi_quick as J


def run_fixture():
    p=make_plan('night',2,16)
    qs=[]
    for j in p['jobs']:
        if j['kind']!='quantum':continue
        c=j['config']
        base=j['labels']==['baseline'] and c['Tr']==300 and c['hbar'] in [.0025,.005,.01]
        extra=c['Tr']==300 and c['hbar']==.005 and any(x in j['labels'] for x in ['dt_half','no_hole_cap','transverse_control','control_no_cap'])
        if base or extra:qs.append(j)
    ids={j['id'] for j in qs};groups={j['twa_group'] for j in qs}
    pairs=[r for r in p['classical_refinement_pairs'] if r['quantum_id'] in ids]
    groups.update(r['refined_group'] for r in pairs)
    cs=[j for j in p['jobs'] if j['kind']=='classical' and j['twa_group'] in groups]
    aa=[dict(j,n=256) for j in p['jobs'] if j['kind']=='jacobi' and j['rep']==0]
    p['jobs']=qs+cs+aa;p['classical_refinement_pairs']=pairs
    with tempfile.TemporaryDirectory() as td:
        out=Path(td);atomic_json(out/'manifest.json',dict(source_identity='synthetic-fixture',plan=p))
        for j in p['jobs']:
            where=out/'jobs'/j['id'];where.mkdir(parents=True)
            metrics={}
            if j['kind'] in ['quantum','classical']:
                c=j['config'];t=np.linspace(0,400,801)
                shift=(20*math.sqrt(c['hbar']/.005)+100*c['eta']) if j['kind']=='quantum' else 30*c['eta']
                def cdf(center):return np.clip((t-center+20)/40,0,1)
                a=cdf(170+shift) if c['readout']=='holes' else np.zeros(len(t))
                absorbed=np.column_stack([a/3,a/3,a/3,np.zeros(len(t))])
                inside=np.column_stack([(1-math.exp(-R*R/c['hbar']))*(1-cdf(140+shift)) for R in c['radii']])
                arrays=dict(t=t,norm=1-a,absorbed=absorbed,inside=inside,
                            diag_t=np.zeros(0),diag_channels=np.zeros((0,3,4)))
                if j['kind']=='classical':
                    arrays.update(hard_labels=np.zeros(16,dtype=int),hard_times=np.full(16,170+shift))
                atomic_npz(where/'trace.npz',**arrays)
                metrics=dict(N=128,dx=.005,probability_error=0.,final_norm=float(1-a[-1]),
                             absorbed_holes=float(a[-1]),absorbed_edge=0.,max_spectral_edge_fraction=0.)
            else:
                rng=np.random.default_rng(77);lam=rng.normal(3+.02*j['Tr'],1,256)
                eps=np.geomspace(1e-10,.1,19);flips=(lam[None,:]>1-np.log(eps)[:,None]).astype(float)
                rows=[dict(eps=float(e),f=float(f.mean()),n_diff=int(f.sum())) for e,f in zip(eps,flips)]
                o=dict(K=j['K'],P=j['P'],gamma=j['gamma'],T_ramp=j['Tr'],dt=j['dt'],n=256,seed=77)
                J.save_config(where/'jacobi_config_000.npz',o,dict(lam=lam,eps=eps,flips=flips,rows_f=rows,traces={}))
            atomic_json(where/'result.json',dict(state='ok',job_hash=digest(j),source_identity='synthetic-fixture',metrics=metrics))
        r=collect(out,5)
        assert r['completed']==len(p['jobs'])
        assert len(r['contrasts'])>0 and len(r['mechanism'])>0 and len(r['jacobi'])>0
        assert any(x.get('exponent') is not None for x in r['exponents'])
        assert all(abs(x['ln_ell']-1)<.051 for x in r['jacobi_calibrations'] if x['state']=='computed')
        assert (out/'REPORT.md').exists() and (out/'analysis.json').exists()
    return dict(positive_delay_fits='pass',paired_interventions='pass',classical_refinement='pass',
                full_curve_holdouts='pass',sampling_intervals='pass',report_serialization='pass')


if __name__=='__main__':print(json.dumps(run_fixture(),indent=2))
