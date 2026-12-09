"""120-CPU / two-GH200 bounded overnight runner. No remote submission is performed."""
import argparse
import atexit
import collections
import concurrent.futures
import datetime
import hashlib
import json
import os
import platform
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUN_LOCK=None


def acquire_lock(out):
    global RUN_LOCK
    RUN_LOCK=(out/'RUNNER.lock').open('a+b')
    RUN_LOCK.seek(0)
    if RUN_LOCK.read(1)==b'':RUN_LOCK.write(b'0');RUN_LOCK.flush()
    RUN_LOCK.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(RUN_LOCK.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(RUN_LOCK.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError as e:
        RUN_LOCK.close();raise RuntimeError('another runner already owns this output directory') from e
    atexit.register(RUN_LOCK.close)


def expand_cpus(text):
    result=[]
    for part in text.strip().split(','):
        if '-' in part:
            a,b=map(int,part.split('-'));result.extend(range(a,b+1))
        elif part:result.append(int(part))
    return result


def allocate_affinity(allowed,gpu_ids,gpu_threads,ncpu):
    """Best-effort NUMA locality; logical GPU IDs respect numeric CUDA visibility maps."""
    nodes=[]
    for p in sorted(Path('/sys/devices/system/node').glob('node*/cpulist')):
        nodes.append([c for c in expand_cpus(p.read_text()) if c in allowed])
    nodes=[n for n in nodes if n] or [allowed]
    hints={}
    try:
        topo=subprocess.run(['nvidia-smi','topo','-m'],capture_output=True,text=True,timeout=10)
        for line in topo.stdout.splitlines():
            words=line.split()
            if words and re.fullmatch(r'GPU\d+',words[0]):
                ranges=[w for w in words[1:] if re.fullmatch(r'\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*',w) and ('-' in w or ',' in w)]
                if ranges:hints[int(words[0][3:])]=expand_cpus(ranges[0])
    except (OSError,subprocess.TimeoutExpired):pass
    visibility=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    used=set();ga=[]
    for i,g in enumerate(gpu_ids):
        physical=int(visibility[g]) if len(visibility)>g and visibility[g].isdigit() else g
        preferred=hints.get(physical,nodes[i%len(nodes)])
        choices=list(dict.fromkeys(preferred+allowed))
        cpus=[v for v in choices if v in allowed and v not in used][:gpu_threads]
        if len(cpus)!=gpu_threads:raise RuntimeError('insufficient GPU helper CPU slots')
        ga.append(cpus);used.update(cpus)
    remaining=[[v for v in node if v not in used] for node in nodes]
    balanced=[]
    while any(remaining):
        for ns in remaining:
            if ns:balanced.append(ns.pop(0))
    ca=balanced[:ncpu];coordinator=balanced[ncpu:ncpu+2]
    if len(ca)!=ncpu:raise RuntimeError('insufficient CPU worker slots')
    return ga,ca,coordinator


def thread_env(n,affinity=None):
    env=os.environ.copy()
    env.pop('NIGHT_CPU_AFFINITY',None)
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        env[key]=str(n)
    env["NUMBA_NUM_THREADS"]="1";env["PYTHONUNBUFFERED"]="1"
    if affinity:env["NIGHT_CPU_AFFINITY"]=",".join(map(str,affinity))
    return env


def preflight(gpus,local=False):
    import numpy as np
    import scipy,numba
    info=dict(python=sys.version,platform=platform.platform(),machine=platform.machine(),
              numpy=np.__version__,scipy=scipy.__version__,numba=numba.__version__,gpus=[])
    if not local:
        import torch
        if not torch.cuda.is_available():raise RuntimeError("PyTorch CUDA unavailable; GPU run refused")
        if len(set(gpus))!=len(gpus) or any(g<0 or g>=torch.cuda.device_count() for g in gpus):
            raise ValueError("invalid or repeated logical CUDA device IDs")
        info.update(torch=torch.__version__,cuda=torch.version.cuda)
        for g in gpus:
            with torch.cuda.device(g):
                a=torch.randn((32,32),dtype=torch.complex128,device=f"cuda:{g}")
                error=float((torch.fft.ifft2(torch.fft.fft2(a))-a).abs().max().cpu())
                if error>1e-12:raise RuntimeError(f"CUDA complex128 FFT check failed: {error}")
                p=torch.cuda.get_device_properties(g)
                info["gpus"].append(dict(id=g,name=p.name,memory_bytes=p.total_memory,fft_error=error))
                del a
                torch.cuda.empty_cache()
    # Numerical warmup once, serially, to avoid a JIT compilation stampede.
    from test_night import run_checks
    info["numerical_checks"]=run_checks()
    from test_collection import run_fixture
    info['collection_checks']=run_fixture()
    if not local:
        # Test the complete CUDA propagator on each requested GPU, not just
        # device discovery. The physics grid here is only a numerical smoke test.
        import tempfile
        from night_common import defaults
        import night_quantum as F
        with tempfile.TemporaryDirectory() as td:
            c=defaults(hbar=.08,Tr=2.,hold=.4,N=96,dt=.02,rec_dt=.1,diag_dt=.3)
            job=dict(id='backend_preflight',kind='quantum',config=c)
            F.run(job,Path(td)/'numpy','numpy')
            with np.load(Path(td)/'numpy/trace.npz') as z:reference={k:z[k].copy() for k in ('norm','absorbed','inside')}
            for g in gpus:
                F.run(job,Path(td)/f'cuda{g}',f'cuda:{g}')
                errors=[]
                with np.load(Path(td)/f'cuda{g}/trace.npz') as z:
                    for k,v in reference.items():
                        errors.append(float(np.max(np.abs(z[k]-v))))
                        np.testing.assert_allclose(z[k],v,rtol=0,atol=1e-9)
                next(x for x in info['gpus'] if x['id']==g)['full_propagator_numpy_max_error']=max(errors)
    return info


def terminate_tree(p,hard=False):
    if p.poll() is not None:return
    try:
        if os.name=="nt":
            if hard:subprocess.run(["taskkill","/PID",str(p.pid),"/T","/F"],capture_output=True)
            else:p.terminate()
        else:os.killpg(p.pid,signal.SIGKILL if hard else signal.SIGTERM)
    except ProcessLookupError:pass


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpus",type=int,default=120)
    ap.add_argument("--gpus",type=int,nargs="+",default=[0,1])
    ap.add_argument("--gpu-threads",type=int,default=4)
    ap.add_argument("--hours",type=float,default=8.)
    ap.add_argument("--collect-reserve-minutes",type=float,default=10.)
    ap.add_argument("--checkpoint-seconds",type=float,default=300.)
    ap.add_argument("--grace-seconds",type=float,default=120.)
    ap.add_argument("--shards",type=int,default=16)
    ap.add_argument("--n-shard",type=int,default=4096)
    ap.add_argument("--bootstrap",type=int,default=200)
    ap.add_argument("--out",default="night_results")
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--plan-only",action="store_true")
    ap.add_argument("--local-smoke",action="store_true",help="tiny NumPy-only end-to-end test; not a GPU run")
    ap.add_argument("--no-affinity",action="store_true")
    a=ap.parse_args()
    if a.cpus<1 or a.hours<=0 or a.shards<2 or a.n_shard<1:ap.error("invalid resource/sample budget")
    if a.local_smoke:
        a.cpus=min(a.cpus,4);a.gpu_threads=1;a.shards=2;a.n_shard=16
        a.collect_reserve_minutes=0.;a.bootstrap=min(a.bootstrap,10)
    ngpu=1 if a.local_smoke else len(a.gpus)
    reserved=ngpu*a.gpu_threads+2
    ncpu=a.cpus-reserved
    if ncpu<1:ap.error(f"--cpus must exceed {reserved} reserved CPU slots")
    allowed=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else list(range(os.cpu_count() or 1))
    if a.cpus>len(allowed) and not a.plan_only:ap.error(f"requested {a.cpus} CPUs, but allocation exposes {len(allowed)}")
    for k,v in thread_env(1).items():
        if k.endswith("NUM_THREADS") or k=="PYTHONUNBUFFERED":os.environ[k]=v
    from night_common import atomic_json,digest,VERSION
    from night_plan import make_plan
    plan=make_plan("smoke" if a.local_smoke else "night",a.shards,a.n_shard)
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    if a.plan_only:
        atomic_json(out/"PLAN_ONLY.json",plan)
        counts=collections.Counter(j["kind"] for j in plan["jobs"])
        print(json.dumps(dict(counts=counts,cpu_processes=ncpu,gpu_threads=a.gpu_threads,
                              note="relative costs are not measured runtimes"),indent=2));return
    acquire_lock(out)
    started=time.monotonic()
    limit=started+a.hours*3600
    compute_deadline=max(started,limit-a.collect_reserve_minutes*60)
    info=preflight(a.gpus,a.local_smoke)
    required_sources=('night_run.py','night_worker.py','night_common.py','night_plan.py',
                      'night_classical.py','night_quantum.py','night_statistics.py','night_collect.py',
                      'test_night.py','test_collection.py','jacobi_quick.py','qsb_wave.py','wada_sb.py')
    files={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in required_sources}
    runtime={k:info.get(k) for k in ("python","numpy","scipy","numba","torch","cuda")}
    identity=digest(dict(files=files,runtime=runtime))
    manifest=out/"manifest.json"
    if manifest.exists():
        if not a.resume:raise RuntimeError("output already has a manifest; use --resume or choose a fresh --out")
        old=json.loads(manifest.read_text(encoding="utf-8"))
        if old['source_identity']!=identity or old['plan']!=plan:
            raise RuntimeError("source/runtime/plan changed; use a fresh output directory")
    else:
        atomic_json(manifest,dict(version=VERSION,source_identity=identity,source_files=files,
                    created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    plan=plan,args=vars(a),preflight=info))
    atomic_json(out/"last_preflight.json",info)
    for name in ("jobs","logs","specs"):(out/name).mkdir(exist_ok=True)
    lock=threading.RLock();stopping=threading.Event();running={};status={};rates=[]
    devices=["numpy"] if a.local_smoke else [f"cuda:{g}" for g in a.gpus]
    gqueue=[];cqueue=[]
    for j in plan['jobs']:
        atomic_json(out/"specs"/(j['id']+".json"),j)
        rp=out/"jobs"/j['id']/"result.json"
        state="queued"
        if rp.exists():
            rr=json.loads(rp.read_text(encoding="utf-8"))
            if rr.get('state')=="ok" and rr.get('source_identity')==identity and rr.get('job_hash')==digest(j):
                state="ok"
        status[j['id']]=dict(state=state,kind=j['kind'],tier=j['tier'])
        if state!="ok":(gqueue if j['kind']=='quantum' else cqueue).append(j)
    gqueue.sort(key=lambda j:(j['tier'],j['cost']))
    cqueue.sort(key=lambda j:(j['tier'],0 if j['kind']=='classical' else 1,j.get('shard',0)))

    def write_status():
        with lock:
            counts=dict(collections.Counter(s['state'] for s in status.values()))
            atomic_json(out/"STATUS.json",dict(elapsed_hours=(time.monotonic()-started)/3600,
                        counts=counts,running=list(running),jobs=status))
            text=[f"elapsed {(time.monotonic()-started)/3600:.3f} h; {counts}",
                  f"CPU worker processes {ncpu}; GPU workers {len(devices)} x {a.gpu_threads} CPU threads",""]
            text += [f"{jid} {s['state']} {s.get('reason','')}" for jid,s in status.items() if s['state']!='ok']
            (out/"STATUS.txt").write_text("\n".join(text)+"\n",encoding="utf-8")

    gpu_aff,cpu_aff,coordinator=allocate_affinity(allowed,[0] if a.local_smoke else a.gpus,a.gpu_threads,ncpu)
    atomic_json(out/'cpu_allocation.json',dict(gpu_helper_cpus=gpu_aff,cpu_worker_cpus=cpu_aff,
                coordinator_cpus=coordinator,enabled=not a.no_affinity,
                note='NUMA locality is best effort; --no-affinity disables pinning.'))
    if not a.no_affinity and hasattr(os,'sched_setaffinity') and coordinator:
        os.sched_setaffinity(0,set(coordinator))

    def worker(device,index):
        quantum=device is not None
        queue=gqueue if quantum else cqueue
        while not stopping.is_set():
            with lock:
                if not queue:return
                job=queue.pop(0);jid=job['id']
                left=compute_deadline-time.monotonic()
                if left<=0:
                    status[jid].update(state="deferred",reason="compute budget exhausted");continue
                # Runtime learned from completed real GPU jobs. A checkpoint makes
                # deadline interruptions recoverable even if this estimate is wrong.
                if quantum and rates and job['tier']>0:
                    estimate=job['cost']*sorted(rates)[len(rates)//2]
                    if estimate>left*.9 and not (out/"jobs"/jid/"checkpoint.npz").exists():
                        status[jid].update(state="deferred",reason=f"estimated {estimate/60:.1f} min, {left/60:.1f} min remain");continue
                status[jid].update(state="running",device=device,start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            threads=a.gpu_threads if quantum else 1
            affinity=None if a.no_affinity else (gpu_aff[index] if quantum else [cpu_aff[index]])
            cmd=[sys.executable,"-u",str(HERE/"night_worker.py"),"--job",str(out/"specs"/(jid+".json")),
                 "--out",str(out/"jobs"/jid),"--device",device or "numpy","--identity",identity,
                 "--checkpoint-seconds",str(a.checkpoint_seconds)]
            begin=time.monotonic()
            with (out/"logs"/(jid+".log")).open("a",encoding="utf-8") as log:
                kwargs=dict(cwd=HERE,env=thread_env(threads,affinity),stdout=log,stderr=subprocess.STDOUT)
                if os.name!="nt":kwargs['start_new_session']=True
                p=subprocess.Popen(cmd,**kwargs)
                with lock:running[jid]=p;write_status()
                rc=p.wait()
            duration=time.monotonic()-begin
            with lock:
                running.pop(jid,None)
                result=out/"jobs"/jid/"result.json"
                if rc==0 and result.exists():
                    status[jid].update(state="ok",seconds=duration)
                    if quantum:rates.append(duration/job['cost'])
                elif rc==75 or (stopping.is_set() and (out/"jobs"/jid/"checkpoint.npz").exists()):
                    status[jid].update(state="paused",reason="checkpoint available")
                else:status[jid].update(state="failed",return_code=rc,reason=f"see logs/{jid}.log")
                write_status()

    def stop(*_):stopping.set()
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    print(f"{ncpu} CPU workers; GPUs {devices}; {len(gqueue)} wave jobs; {len(cqueue)} CPU jobs",flush=True)
    write_status()
    with concurrent.futures.ThreadPoolExecutor(max_workers=ncpu+len(devices)) as pool:
        futures=[pool.submit(worker,d,i) for i,d in enumerate(devices)]
        futures += [pool.submit(worker,None,i) for i in range(ncpu)]
        requested=None
        while not all(f.done() for f in futures):
            if time.monotonic()>=compute_deadline:stopping.set()
            if stopping.is_set():
                if requested is None:
                    requested=time.monotonic()
                    with lock:
                        for p in running.values():terminate_tree(p)
                elif time.monotonic()-requested>a.grace_seconds:
                    with lock:
                        for p in running.values():terminate_tree(p,hard=True)
            time.sleep(2.)
        for f in futures:f.result()
    with lock:
        for s in status.values():
            if s['state']=='queued':s.update(state="deferred",reason="deadline or interruption")
    write_status()
    cmd=[sys.executable,str(HERE/"night_collect.py"),"--out",str(out),"--bootstrap",str(a.bootstrap)]
    with (out/"collect.log").open("a",encoding="utf-8") as log:
        subprocess.run(cmd,cwd=HERE,env=thread_env(1),stdout=log,stderr=subprocess.STDOUT,check=True)
    failed=[j for j,s in status.items() if s['state']=='failed']
    incomplete=[j for j,s in status.items() if s['tier']==0 and s['state']!='ok']
    print(f"Finished. Failed={len(failed)}; incomplete priority-0={len(incomplete)}. Read {out/'REPORT.md'}",flush=True)
    return 2 if failed else (3 if incomplete else 0)


if __name__=="__main__":sys.exit(main() or 0)
