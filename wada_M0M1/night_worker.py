"""A single resumable job. Expensive numerical imports occur after CPU affinity setup."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--job",required=True);ap.add_argument("--out",required=True)
    ap.add_argument("--device",default="numpy");ap.add_argument("--checkpoint-seconds",type=float,default=300)
    ap.add_argument("--identity",required=True)
    a=ap.parse_args()
    affinity=os.environ.get("NIGHT_CPU_AFFINITY","")
    if affinity and hasattr(os,"sched_setaffinity"):
        os.sched_setaffinity(0,{int(x) for x in affinity.split(",")})
    from night_common import atomic_json,digest,VERSION
    job=json.loads(Path(a.job).read_text(encoding="utf-8"))
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    meta=dict(version=VERSION,job_hash=digest(job),source_identity=a.identity)
    result=out/"result.json"
    if result.exists():
        previous=json.loads(result.read_text(encoding="utf-8"))
        if all(previous.get(k)==v for k,v in meta.items()) and previous.get("state")=="ok":
            print("already complete",flush=True);return
        raise RuntimeError("existing result belongs to a different job/source version")
    start=time.monotonic()
    if job["kind"]=="quantum":
        import night_quantum
        if a.device.startswith("cuda"):
            import torch
            torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS","4")))
            torch.set_num_interop_threads(1)
        try:
            metrics=night_quantum.run(job,out,a.device,a.checkpoint_seconds)
        except night_quantum.Paused:
            atomic_json(out/"paused.json",dict(**meta,state="paused"))
            sys.exit(75)
    elif job["kind"]=="classical":
        from night_classical import run
        metrics=run(job,out)
    elif job["kind"]=="jacobi":
        cmd=[sys.executable,str(Path(__file__).with_name("jacobi_quick.py")),"--K",str(job["K"]),
             "--P",str(job["P"]),"--n",str(job["n"]),"--configs",f"{job['gamma']}:{job['Tr']}:{job['dt']}",
             "--seed",str(job["seed"]),"--workers","1","--eps-min","1e-10","--eps-max","0.1",
             "--eps-n","19","--cache-only","--no-plot","--out",str(out)]
        # Calibration is deliberately deferred until all training configurations
        # have completed. No placeholder fitted length is reported here.
        subprocess.run(cmd,check=True)
        if not list(out.glob('jacobi_config_*.npz')):raise RuntimeError('Jacobi cache not written')
        metrics=dict(cache_only=True,n=job["n"],rep=job["rep"])
    else:raise ValueError(job["kind"])
    atomic_json(result,dict(**meta,state="ok",seconds=time.monotonic()-start,metrics=metrics))
    print(json.dumps(dict(job=job["id"],state="ok",seconds=time.monotonic()-start)),flush=True)


if __name__=="__main__":main()
