"""Package lightweight summaries; keep wavefunction checkpoints on the server."""
import argparse
from pathlib import Path
import zipfile


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True);ap.add_argument('--dest')
    ap.add_argument('--include-traces',action='store_true')
    a=ap.parse_args();out=Path(a.out).resolve()
    if not (out/'manifest.json').exists():raise SystemExit('result manifest not found')
    dest=Path(a.dest).resolve() if a.dest else out.parent/(out.name+'_summary.zip')
    files=[p for p in out.iterdir() if p.is_file() and p.suffix in ('.json','.csv','.md','.png','.pdf')]
    files += list((out/'logs').glob('*.log'))
    if a.include_traces:
        files+=list((out/'jobs').glob('*/trace.npz'))+list((out/'jobs').glob('*/jacobi_config_*.npz'))
    dest.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(set(files)):z.write(p,out.name+'/'+p.relative_to(out).as_posix())
    print(f'{dest} ({dest.stat().st_size/2**20:.2f} MiB); checkpoints excluded')


if __name__=='__main__':main()
