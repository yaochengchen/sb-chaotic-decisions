"""Collect only completed, version-matched jobs. Never treat a missing contrast as a pass."""
import argparse
import collections
import csv
import json
import math
from pathlib import Path
import numpy as np
from night_common import atomic_json,digest,defaults,saddle,mu_of
from night_statistics import fast_fit,interval,q_estimates,twa_estimates,bootstrap_jacobi
import jacobi_quick as J


def difference(a,b):return a-b if a is not None and b is not None else None


def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    if isinstance(x,np.integer):return int(x)
    return x


def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(clean(rows))


def collect(out,nboot=200):
    out=Path(out);m=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    plan=m['plan'];jobs=plan['jobs'];done={};bad=[]
    for j in jobs:
        p=out/'jobs'/j['id']/'result.json'
        if not p.exists():continue
        r=json.loads(p.read_text(encoding='utf-8'))
        if r.get('state')!='ok' or r.get('job_hash')!=digest(j) or r.get('source_identity')!=m['source_identity']:
            bad.append(j['id']);continue
        done[j['id']]=(j,r)
    expected=plan['shards'];rng=np.random.default_rng(7312026)
    nb=max(nboot,1)
    weights=np.stack([np.bincount(rng.integers(0,expected,expected),minlength=expected)/expected for _ in range(nb)])
    group_jobs=collections.defaultdict(list)
    for j in jobs:
        if j['kind']=='classical':group_jobs[j['twa_group']].append(j)
    twas={};trace_cache={};missing={}

    def group(key):
        if key in twas:return twas[key]
        js=sorted(group_jobs[key],key=lambda j:j['shard'])
        if any(j['id'] not in done for j in js):
            missing[key]=[j['id'] for j in js if j['id'] not in done];return None
        zs=[]
        for j in js:
            with np.load(out/'jobs'/j['id']/'trace.npz',allow_pickle=False) as z:
                zs.append({k:z[k].copy() for k in z.files})
        estimates=twa_estimates(js[0]['config'],zs,weights)
        twas[key]=estimates;trace_cache[key]=zs
        return estimates

    summary=[];boot={};qtraces={};by_config={};transverse=[]
    for jid,(job,result) in done.items():
        if job['kind']!='quantum':continue
        c=job['config'];twa=group(job['twa_group'])
        with np.load(out/'jobs'/jid/'trace.npz',allow_pickle=False) as z:
            z={k:z[k].copy() for k in z.files}
        qtraces[jid]=z;qe=q_estimates(c,z)
        row=dict(job=jid,hbar=c['hbar'],Tr=c['Tr'],eta=c['eta'],labels=';'.join(job['labels']),
                 readout=c['readout'],W0=c['W0'],hole_frac=c['hole_frac'],dt=c['dt'],N=result['metrics']['N'],
                 Lbox=c['Lbox'],pmax=c['pmax'],q_probability_error=result['metrics']['probability_error'],
                 q_final_norm=result['metrics']['final_norm'],q_edge=result['metrics']['absorbed_edge'],
                 q_resolved=result['metrics']['absorbed_holes'],mu_q=qe['abs_mu'],
                 q_conditional_mu=qe['conditional_mu'],matched_twa_complete=twa is not None)
        row['spectral_edge_fraction']=result['metrics'].get('max_spectral_edge_fraction')
        row['spectral_ok']=row['spectral_edge_fraction'] is not None and row['spectral_edge_fraction']<1e-6
        holeP=z['absorbed'][-1,:3]
        row['q_symmetry_error']=float(np.max(abs(holeP/holeP.sum()-1/3))) if holeP.sum()>1e-10 else None
        row['q_symmetry_ok']=c['readout']=='none' or (row['q_symmetry_error'] is not None and row['q_symmetry_error']<1e-3)
        row['probability_ok']=row['q_probability_error']<=1e-6 and row['q_edge']<1e-3
        row['basic_quality_ok']=bool(row['probability_ok'] and row['spectral_ok'] and row['q_symmetry_ok'])
        if twa is not None:
            ds=difference(qe['abs_mu'],twa['abs_mu']);dc=difference(qe['conditional_mu'],twa['conditional_mu'])
            dh=difference(qe['conditional_mu'],twa['hard_mu'])
            row.update(mu_twa_soft=twa['abs_mu'],mu_twa_hard=twa['hard_mu'],delta_soft=ds,
                       delta_conditional=dc,delta_hard=dh,twa_resolved=twa['resolved'],
                       hard_resolved=twa['hard_resolved'],n_twa=expected*plan['n_shard'])
            bs=qe['abs_mu']-twa['boot_mu'] if qe['abs_mu'] is not None else np.full(nb,np.nan)
            depboot=np.full_like(twa['boot_depletion_mu'],np.nan)
            for i,R in enumerate(c['radii']):
                row[f'depletion_delta_R{R:g}']=difference(qe['depletion_mu'][i],twa['depletion_mu'][i])
                qt=qe['depletion_time'][i];ct=twa['depletion_time'][i]
                row[f'depletion_unclipped_R{R:g}']=qt is not None and ct is not None and max(qt,ct)<c['Tr']
                if qe['depletion_mu'][i] is not None:depboot[:,i]=qe['depletion_mu'][i]-twa['boot_depletion_mu'][:,i]
            row['soft_ci95']=interval(bs);row['soft_bootstrap_valid_fraction']=float(np.isfinite(bs).mean())
            row['timing_unclipped']=qe['abs_time'] is not None and twa['abs_time'] is not None and max(qe['abs_time'],twa['abs_time'])<c['Tr']
            row['soft_readout_complete']=row['q_resolved']>.99 and twa['resolved']>.99
            boot[jid]=dict(soft=bs,depletion=depboot)
            # Spatially windowed diagnostics: descriptive, not channel eigenstate occupations.
            if 'diag_channels' in z:
                qmu=mu_of(c,z['diag_t']);qch=z['diag_channels']
                js=trace_cache[job['twa_group']]
                if js and all(len(x['diag_t'])==len(js[0]['diag_t']) for x in js):
                    tmu=mu_of(c,js[0]['diag_t']);tch=np.mean([x['diag_channels'] for x in js],axis=0)
                    for target in [-.45,-.3,-.2,-.1]:
                        if not len(tmu) or target<min(tmu) or target>max(tmu):continue
                        valid=np.isfinite(qch).all(axis=(1,2))
                        if not valid.any() or target<min(qmu[valid]) or target>max(qmu[valid]):continue
                        qa=np.array([np.interp(target,qmu[valid],qch[valid,:,k].sum(1)) for k in range(4)])
                        ta=np.array([np.interp(target,tmu,tch[:,:,k].sum(1)) for k in range(4)])
                        ss=saddle(c,target)
                        transverse.append(dict(job=jid,hbar=c['hbar'],Tr=c['Tr'],eta=c['eta'],mu=target,
                            q_window_mass=qa[0],twa_window_mass=ta[0],
                            q_transverse_energy=(qa[1]+qa[2])/qa[0] if qa[0]>1e-10 else None,
                            twa_transverse_energy=(ta[1]+ta[2])/ta[0] if ta[0]>1e-10 else None,
                            half_hbar_nu=.5*c['hbar']*ss[2],q_net_outward_flux=qa[3],twa_net_outward_flux=ta[3],
                            longitudinal_window_cells=min(.04,.3*ss[0])/result['metrics']['dx']))
        summary.append(row);by_config[digest(c)]=(job,row)

    comparisons=[];mechanism=[]
    for job,row in list(by_config.values()):
        c=job['config'];basec=defaults(hbar=c['hbar'],Tr=c['Tr'])
        b=by_config.get(digest(basec))
        if b and job['id']!=b[0]['id'] and c['eta']==0:
            baserow=b[1]
            metric='depletion_delta_R0.4' if c['readout']=='none' else 'delta_soft'
            d=difference(row.get(metric),baserow.get(metric));basevalue=baserow.get(metric)
            tol=max(.002,.05*abs(basevalue)) if basevalue is not None else None
            numerical=any(k in job['labels'] for k in ['dt_half','dt_quarter','momentum_grid','box','record_dense','joint_refinement'])
            comparisons.append(dict(job=job['id'],baseline=b[0]['id'],labels=';'.join(job['labels']),
                contrast='numerical' if numerical else 'readout',metric=metric,change=d,tolerance=tol,
                probability_checks_ok=bool(row['basic_quality_ok'] and baserow['basic_quality_ok']),
                within_tolerance=abs(d)<=tol if d is not None and tol is not None and row['basic_quality_ok'] and baserow['basic_quality_ok'] else None))
        if c['eta']>0:
            basec=dict(c,eta=0.);pair=by_config.get(digest(basec))
            if pair:
                metric='depletion_delta_R0.4' if c['readout']=='none' else 'delta_soft'
                d=difference(row.get(metric),pair[1].get(metric))
                bd=None
                if job['id'] in boot and pair[0]['id'] in boot:
                    key='depletion' if c['readout']=='none' else 'soft'
                    v=boot[job['id']][key]-boot[pair[0]['id']][key]
                    bd=interval(v[:,2] if key=='depletion' else v)
                mechanism.append(dict(job=job['id'],baseline=pair[0]['id'],hbar=c['hbar'],Tr=c['Tr'],eta=c['eta'],
                                      readout=c['readout'],metric=metric,delta_delta=d,ci95_twa_sampling=bd,
                                      probability_checks_ok=bool(row['basic_quality_ok'] and pair[1]['basic_quality_ok'])))
    refinements=[]
    row_by_id={r['job']:r for r in summary}
    for pair in plan.get('classical_refinement_pairs',[]):
        if pair['quantum_id'] not in row_by_id:continue
        a=group(pair['baseline_group']);b=group(pair['refined_group'])
        refinements.append(dict(**pair,mu_shift=difference(b['abs_mu'],a['abs_mu']) if a and b else None,
                                complete=bool(a and b)))

    richardson=[]
    for h in [.0025,.005,.01]:
        series=[by_config.get(digest(defaults(hbar=h,Tr=300.,dt=dt))) for dt in [.004,.002,.001]]
        if all(x and x[1].get('delta_soft') is not None for x in series):
            values=[x[1]['delta_soft'] for x in series];d1=values[0]-values[1];d2=values[1]-values[2]
            order=math.log(abs(d1/d2),2) if abs(d1)>1e-14 and abs(d2)>1e-14 else None
            richardson.append(dict(hbar=h,Tr=300.,delta_dt=values[0],delta_half=values[1],delta_quarter=values[2],
                                   observed_order=order,sign_consistent=d1*d2>0,
                                   note='Empirical ratio of deterministic delay differences; small differences may be dominated by quantile interpolation.'))
    fits=[]
    for Tr in sorted({r['Tr'] for r in summary}):
        for readout in ['holes','none']:
            pts=[]
            for job,row in by_config.values():
                c=job['config'];reference=defaults(hbar=c['hbar'],Tr=Tr,readout=readout)
                if c==reference and row.get('matched_twa_complete'):pts.append((job,row))
            pts.sort(key=lambda x:x[1]['hbar'])
            metric='delta_soft' if readout=='holes' else 'depletion_delta_R0.4'
            usable=len(pts)>=3 and all(p[1].get(metric) is not None and p[1][metric]>0 for p in pts)
            fit=dict(Tr=Tr,readout=readout,metric=metric,n_points=len(pts),hbar=[p[1]['hbar'] for p in pts],
                     state='positive_subset_available' if usable else 'insufficient_or_nonpositive',
                     note='Available preplanned subset; missing expensive hbar points are explicit in STATUS. Sampling CI excludes discretisation/readout/model error.')
            if usable:
                x=np.log(fit['hbar']);ys=np.array([p[1][metric] for p in pts]);coef=np.polyfit(x,np.log(ys),1)
                samples=[]
                for k in range(nb):
                    y=np.array([boot[j['id']]['soft'][k] if readout=='holes' else boot[j['id']]['depletion'][k,2] for j,r in pts])
                    if np.isfinite(y).all() and (y>0).all():samples.append(float(np.polyfit(x,np.log(y),1)[0]))
                fit.update(exponent=float(coef[0]),prefactor=float(np.exp(coef[1])),
                           exponent_ci95_twa_sampling=interval(samples),bootstrap_positive_fraction=len(samples)/nb,
                           all_probability_checks=all(p[1]['basic_quality_ok'] for p in pts))
                if readout=='holes':
                    fit['all_readouts_complete_and_unclipped']=all(p[1].get('soft_readout_complete') and p[1].get('timing_unclipped') for p in pts)
                    if not fit['all_readouts_complete_and_unclipped']:fit['state']='exploratory_failed_readout_quality'
                else:
                    fit['all_depletion_times_unclipped']=all(p[1].get('depletion_unclipped_R0.4') for p in pts)
                    if not fit['all_depletion_times_unclipped']:fit['state']='exploratory_failed_readout_quality'
                if not fit['all_probability_checks']:fit['state']='exploratory_failed_probability_checks'
            fits.append(fit)

    jacobi=[];cv=[]
    for rep in range(3):
        data=[];used=[]
        for jid,(j,r) in done.items():
            if j['kind']=='jacobi' and j['rep']==rep:
                loaded=J.load_configs([out/'jobs'/jid]);data.extend(loaded);used.append(jid)
        if not data:continue
        for name,selectors in [('cross_gamma',['3:4:.5:10','3:4:.5:30','3:4:.5:100','3:4:.5:300']),
                               ('time_extrapolation',['3:4:.5:10','3:4:.5:30','3:4:.5:50','3:4:.5:100'])]:
            complete=all(any(J.config_matches(o,[s]) for o,d in data) for s in selectors)
            if not complete:
                cv.append(dict(rep=rep,test=name,state='missing_training_configuration'));continue
            le,loss=fast_fit(data,selectors)
            bs=bootstrap_jacobi(data,selectors,nboot,seed=71031+rep) if nboot else {}
            cv.append(dict(rep=rep,test=name,state='computed',ln_ell=le,training_loss=loss,
                           ln_ell_ci95=bs.get('ln_ell_ci95')))
            for i,(o,d) in enumerate(data):
                eps=J.W.eps_at_f(d['rows_f'],.1).get('value')
                error=le-np.quantile(d['lam'],.9)-math.log(eps) if eps else None
                jacobi.append(dict(rep=rep,test=name,K=o['K'],P=o['P'],gamma=o['gamma'],Tr=o['T_ramp'],n=o['n'],
                    role='train' if J.config_matches(o,selectors) else 'held_out',ln_ell=le,log_error=error,
                    multiplicative_error=math.exp(abs(error)) if error is not None else None,
                    error_ci95=bs.get('error_ci95',[None]*len(data))[i]))
    write_csv(out/'quantum_summary.csv',summary);write_csv(out/'convergence.csv',comparisons)
    write_csv(out/'transverse_interventions.csv',mechanism);write_csv(out/'transverse_diagnostics.csv',transverse)
    write_csv(out/'classical_dt_refinement.csv',refinements);write_csv(out/'jacobi_holdouts.csv',jacobi)
    write_csv(out/'richardson.csv',richardson)
    results=dict(source_identity=m['source_identity'],bootstrap_replicates=nboot,bootstrap_seed=7312026,
                 interval_scope='pointwise sampling intervals only; no simultaneous-coverage correction or systematic-error coverage',
                 completed=len(done),planned=len(jobs),mismatched=bad,missing_classical_groups=missing,
                 quantum=summary,contrasts=comparisons,mechanism=mechanism,classical_dt=refinements,
                 richardson=richardson,exponents=fits,jacobi_calibrations=cv,jacobi=jacobi)
    atomic_json(out/'analysis.json',clean(results))
    lines=['# 夜间验证结果','',f"完成 {len(done)}/{len(jobs)} 个任务。缺失对照不计为通过。",'',
           '## 先读这些限制','',
           '- 本报告中的区间仅来自经典 TWA 独立分片或 Jacobi 初值重采样，不包含量子离散化、吸收读出或模型误差；区间是逐项区间，没有多重比较同时覆盖保证。',
           '- 中心区半衰读出是瞬时概率第一次降到初值一半的时刻，允许之后回流；不等于量子首次穿越概率。',
           '- hard TWA 与 soft TWA 是不同检测模型；soft 使用与波方程同一个 W(x)，不是把它当成严格量子测量等价。',
           '- 横向控制保持径向势垒不变，但会改变经典角向输运；必须看 quantum-minus-matched-TWA 的差中差。',
           '- 有限窗口横向能量/净流是描述性诊断，不是严格通道本征态占据或单独的因果证明。','',
           '## 波包结果','',f"完成的量子任务：{len(summary)}；其中缺少全部经典分片的任务：{sum(not r['matched_twa_complete'] for r in summary)}。",'',
           '| hbar | Tr | eta | readout | labels | delta soft | delta hard |',
           '|---|---:|---:|---|---|---:|---:|']
    for r in summary:
        lines.append(f"| {r['hbar']:g} | {r['Tr']:g} | {r['eta']:g} | {r['readout']} | {r['labels']} | {r.get('delta_soft')} | {r.get('delta_hard')} |")
    lines += ['', '## 数值与读出对照','',
              '预先设定的诊断容差为 max(0.002, 5% × 基准延迟绝对值)。这是实用诊断门槛，不是普适误差定理。',
              f"完成 {len(comparisons)} 个对照；超出容差：{sum(r['within_tolerance'] is False for r in comparisons)}；尚不可判定：{sum(r['within_tolerance'] is None for r in comparisons)}。",'',
              '完整值见 convergence.csv 和 classical_dt_refinement.csv。吸收参数变化属于读出敏感性，不应全部叫作积分误差。','',
              '## 横向干预','',f"完成匹配差中差 {len(mechanism)} 组。正号代表增加横向曲率后，量子相对经典参考的延迟增加；必须同时检查采样区间和不同读出/步长的结果。",'',
              '| eta | hbar | Tr | readout | delta delta | 95% TWA sampling interval |',
              '|---:|---:|---:|---|---:|---|']
    for r in mechanism:lines.append(f"| {r['eta']:g} | {r['hbar']:g} | {r['Tr']:g} | {r['readout']} | {r['delta_delta']} | {r['ci95_twa_sampling']} |")
    lines += ['', '## 指数拟合（可用的预定子集）','']
    lines += [f"- Tr={r['Tr']:g}, {r['readout']}: {r}" for r in clean(fits)]
    lines += ['', '## 经典留出检验','']
    lines += [f"- {r}" for r in clean(cv)]
    lines += ['', '原始逐轨迹缓存和波包记录均在 jobs/；STATUS.json 列出失败、未开始和断点暂停任务。',
              '若任务不齐，使用原命令加 --resume。不要用完成较快的配置替代缺失的关键对照来宣布机制成立。','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    plot_results(out,summary,comparisons,mechanism,jacobi)
    print(f"collected {len(done)}/{len(jobs)} jobs; wrote {out/'REPORT.md'}",flush=True)
    return results


def plot_results(out,summary,contrasts,mechanism,jacobi):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    ax=axes[0,0]
    for tr in sorted({r['Tr'] for r in summary}):
        pts=[r for r in summary if r['Tr']==tr and r['eta']==0 and r['labels'] in ['baseline','hbar_extension','ramp_dependence'] and r.get('delta_soft') is not None]
        pts.sort(key=lambda r:r['hbar'])
        if pts:
            ax.semilogx([r['hbar'] for r in pts],[r['delta_soft'] for r in pts],'o-',label=f'matched soft T={tr:g}')
            ax.semilogx([r['hbar'] for r in pts],[r['delta_hard'] for r in pts],'x--',label=f'hard T={tr:g}')
    ax.axhline(0,color='k',lw=.5);ax.set_xlabel('effective hbar');ax.set_ylabel('quantum minus TWA pump')
    ax.set_title('Readout-matched delay');
    if ax.lines:ax.legend(fontsize=7)
    ax=axes[0,1];valid=[r for r in contrasts if r['change'] is not None]
    ax.bar(range(len(valid)),[r['change'] for r in valid],color=['#4477aa' if r['contrast']=='numerical' else '#cc8844' for r in valid])
    ax.axhline(0,color='k',lw=.5);ax.set_xlabel('contrast index (see convergence.csv)');ax.set_ylabel('change of delay')
    ax.set_title('Numerical and readout contrasts')
    ax=axes[1,0]
    for i,r in enumerate(mechanism):
        if r['delta_delta'] is None:continue
        ax.scatter(i,r['delta_delta'],color='#4477aa' if r['readout']=='holes' else '#cc8844')
        if r['ci95_twa_sampling']:ax.vlines(i,*r['ci95_twa_sampling'],color='gray')
    ax.axhline(0,color='k',lw=.5);ax.set_xlabel('intervention index (see transverse_interventions.csv)')
    ax.set_ylabel('difference in quantum-minus-TWA delay');ax.set_title('Angular stiffness intervention; sampling CI only')
    ax=axes[1,1]
    for rep in sorted({r['rep'] for r in jacobi}):
        pts=[r for r in jacobi if r['rep']==rep and r['test']=='cross_gamma' and r['role']=='held_out' and r['log_error'] is not None]
        ax.plot(range(len(pts)),[r['log_error'] for r in pts],'o-',label=f'seed replicate {rep}')
    ax.axhline(0,color='k',lw=.5);ax.set_xlabel('held-out configuration');ax.set_ylabel('predicted - measured log epsilon*')
    ax.set_title('Independent-seed calibration checks')
    if jacobi:ax.legend(fontsize=7)
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'overview.png',dpi=180);fig.savefig(out/'overview.pdf');plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--bootstrap',type=int,default=200)
    a=ap.parse_args();collect(a.out,a.bootstrap)
