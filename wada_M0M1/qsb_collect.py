#!/usr/bin/env python
"""
qsb_collect.py  v0.1 (2026-10-30)
Merge the qsb_summary.csv files of several qsb_wave.py output folders (one process per GPU / hbar) and redo the
hbar-scaling fits and summary plots over all of them.

Usage (folder with qsb_wave.py and wada_sb.py):
  python qsb_collect.py overnight/qsb_* --out overnight/qsb_all
Outputs: <out>/qsb_summary.csv, qsb_fits.json, qsb_report.txt, qsb_line_summary.png, qsb_vacuum_summary.png
"""
import argparse
import csv
import glob
import os

import qsb_wave as Q


def to_num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def main(argv=None):
    ap = argparse.ArgumentParser(description="merge qsb_wave.py outputs")
    ap.add_argument("dirs", nargs="+", help="qsb_wave output folders (globs allowed)")
    ap.add_argument("--out", default="qsb_all")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    folders = []
    for d in args.dirs:
        folders += [f for f in glob.glob(d) if os.path.isdir(f)]
    folders = sorted(set(os.path.abspath(f) for f in folders) - {os.path.abspath(args.out)})
    rows = []
    for f in folders:
        p = os.path.join(f, "qsb_summary.csv")
        if not os.path.exists(p):
            print(f"skip {f}: no qsb_summary.csv")
            continue
        with open(p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                r = {k: to_num(v) for k, v in r.items()}
                for k in ("family", "tag", "P_q", "P_twa", "mode"):     # keep these as text
                    if k in r and not isinstance(r[k], str):
                        r[k] = "" if r[k] != r[k] else str(r[k])
                r["source"] = os.path.basename(f)
                rows.append(r)
        print(f"read {f}")
    if not rows:
        raise SystemExit("no rows found")
    for r in rows:                     # empty strings (e.g. dE of origin_p rows) stay comparable as text
        for k in ("dE", "hole_frac", "static"):
            if k in r and r[k] == "":
                r[k] = ""
    fits = Q.hbar_fits(rows)
    ns = argparse.Namespace(collect_from=folders, static=False)
    Q.write_outputs(rows, fits, args.out, ns)
    Q.plot_summary(rows, args.out, ns)


if __name__ == "__main__":
    main()
