#!/usr/bin/env python
"""
overnight.py  v0.1 (2026-10-30) -- one command for the overnight run of the paper TBDs.

    python overnight.py                       # all GPUs torch sees, stop starting new jobs after 7.5 h
    python overnight.py --gpus 0 1            # explicit GPU ids (checked against what torch sees)
    python overnight.py --skip-smoke          # smoke tests already passed
    python overnight.py --smoke-only          # only the smoke tests (about 5-15 min)
Job order: with <= 4 GPUs 'breadth' (cheap jobs needed for the paper first, then the expensive ones, longest first);
with more GPUs 'priority' (heaviest first).  The chosen queue is written to overnight/GPU_QUEUE.txt.

Phase 0  smoke tests of every script with tiny settings, sequentially.  A family whose smoke test fails is not
         scheduled (see overnight/OVERNIGHT_STATUS.txt and the logs); the others still run.
Phase 1  GPU jobs from one shared priority queue (each GPU takes the next job when it is free) and, in parallel,
         the CPU jobs (adiabatic_decision.py, decision_geometry.py).  A job is started only while the time
         budget (--hours) allows it; heavy jobs also need --heavy-margin hours left.  Every job writes its own
         folder and log, so a failed or unfinished job does not affect the others.
Phase 2  qsb_collect.py over all quantum folders -> overnight/qsb_all.

Everything goes to ./overnight/ (folder of this script).  Progress: overnight/OVERNIGHT_STATUS.txt (rewritten
after every job) and overnight/logs/*.log.
"""
import argparse
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
LOCK = threading.Lock()
STATUS = []          # dicts: name, family, device, state, start, end, rc, log


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def gpu_count():
    """Number of CUDA GPUs torch sees (-1 if torch cannot be imported)."""
    try:
        import torch
        return int(torch.cuda.device_count())
    except Exception:                                  # noqa: BLE001
        return -1


def write_status(out, t0, note=""):
    with LOCK:
        lines = [f"overnight.py status  {now()}  (elapsed {(time.time() - t0) / 3600:.2f} h)", note, ""]
        for s in STATUS:
            dur = ""
            if s.get("start"):
                dur = f"{((s.get('end') or time.time()) - s['start']) / 60:.1f} min"
            lines.append(f"{s['state']:<9} {s['name']:<44} {s.get('device', ''):<7} rc={s.get('rc', '')!s:<5} "
                         f"{dur:<10} {s.get('log', '')}")
        with open(os.path.join(out, "OVERNIGHT_STATUS.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


def run_job(job, device, out, t0, timeout_h):
    log = os.path.join(out, "logs", job["name"] + ".log")
    cmd = [PY, "-u"] + job["cmd"](device)
    rec = dict(name=job["name"], family=job["family"], device=device or "cpu", state="running",
               start=time.time(), log=os.path.relpath(log, out))
    with LOCK:
        STATUS.append(rec)
    write_status(out, t0)
    with open(log, "w", encoding="utf-8") as fh:
        fh.write(f"# {now()}  {' '.join(cmd)}\n")
        fh.flush()
        try:
            p = subprocess.run(cmd, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout_h * 3600)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = "TIMEOUT"
        except Exception as exc:                      # noqa: BLE001
            fh.write(f"\nlauncher error: {exc}\n")
            rc = "ERR"
    rec.update(state="ok" if rc == 0 else "FAILED", end=time.time(), rc=rc)
    write_status(out, t0)
    return rc == 0


# ============================================================================= job definitions
def q(out, name):
    return os.path.join(out, name)


def qsb_line(out, name, hbar, Tr, extra=()):
    return dict(name=name, family="qsb", cmd=lambda dev: ["qsb_wave.py", "--mode", "line", "--hbar", str(hbar),
                                                          "--T-ramp", str(Tr), "--device", dev,
                                                          "--out", q(out, name)] + list(extra))


def qsb_static(out, name, hbar, dE, extra=()):
    return dict(name=name, family="qsb",
                cmd=lambda dev: ["qsb_wave.py", "--mode", "line", "--family", "qline", "--static", "--dE", str(dE),
                                 "--L", "1.0", "--phi", "0.3", "--hbar", str(hbar), "--device", dev,
                                 "--out", q(out, name)] + list(extra))


def qsb_vac(out, name, hbar, Tr, hx_list=("0", "-0.005", "-0.01", "-0.02"), extra=()):
    return dict(name=name, family="qsb",
                cmd=lambda dev: ["qsb_wave.py", "--mode", "vacuum", "--hbar", str(hbar), "--T-ramp", str(Tr),
                                 "--hx", *hx_list, "--n-twa", "8000", "--device", dev,
                                 "--out", q(out, name)] + list(extra))


def _cost(hbar, steps, states, Lb=3.1, pmax=3.0):
    """Relative GPU cost: grid points x steps x states (arbitrary units)."""
    N = 2.0 * Lb * pmax / (3.141592653589793 * hbar)
    return N * N * steps * states * 1e-12


def annotate(J):
    """Tier (1 = needed for the paper and cheap, 2 = needed but expensive, 3 = only with time left) and cost."""
    for j in J:
        n = j["name"]
        hb = float(n.rsplit("_h", 1)[1].split("_")[0])        # last '_h<hbar>' (names may contain '_hf0.1')
        if n.startswith("qsb_line") or n.startswith("qsb_conv_line"):
            Tr = float(n.split("_Tr")[1].split("_")[0])
            j["cost"] = _cost(hb, (Tr + 100) / (0.002 if "dthalf" in n else 0.004), 41,
                              pmax=4.5 if "bigN" in n else 3.0)
            j["tier"] = 3 if j.get("heavy") else (1 if (hb >= 0.005 and Tr <= 100) else 2)
        elif "_vac_" in n:
            Tr = float(n.split("_Tr")[1].split("_")[0])
            j["cost"] = _cost(hb, (Tr + 100) / (0.002 if "dthalf" in n else 0.004), 2 if "conv" in n else 4)
            j["tier"] = 1 if hb >= 0.005 else 2
        else:                                                 # static
            big = "dE3" in n
            j["cost"] = _cost(hb, 300 / 0.004, 41, Lb=3.65 if big else 3.3, pmax=3.95 if big else 3.0)
            j["tier"] = 1 if hb >= 0.01 else 2
        if n.startswith("qsb_conv"):
            j["tier"] = 1
    return J


def order_jobs(J, mode):
    """priority: the listed order (heaviest first, good with many GPUs).
    breadth: tier 1 cheapest first (complete hbar series early), then tier 2 most expensive first (no long tail),
    then tier 3 -- better when only a few GPUs are available."""
    if mode == "priority":
        return J
    t1 = sorted([j for j in J if j["tier"] == 1], key=lambda j: j["cost"])
    t2 = sorted([j for j in J if j["tier"] == 2], key=lambda j: -j["cost"])
    t3 = [j for j in J if j["tier"] == 3]
    return t1 + t2 + t3


def gpu_jobs(out):
    J = []
    # --- start immediately: the heaviest jobs of the main tests
    J.append(qsb_line(out, "qsb_line_h0.0025_Tr100", 0.0025, 100))
    J.append(qsb_line(out, "qsb_line_h0.0025_Tr30", 0.0025, 30))
    J.append(qsb_line(out, "qsb_line_h0.0025_Tr10", 0.0025, 10))
    J.append(qsb_line(out, "qsb_line_h0.005_Tr300", 0.005, 300))
    J.append(qsb_line(out, "qsb_line_h0.005_Tr100", 0.005, 100))
    J.append(qsb_static(out, "qsb_static_dE0.3_h0.005", 0.005, 0.3))
    J.append(qsb_static(out, "qsb_static_dE3_h0.005", 0.005, 3.0))
    J.append(qsb_vac(out, "qsb_vac_h0.0025_Tr300", 0.0025, 300))
    # --- next: the rest of the hbar series, vacuum, static
    J.append(qsb_line(out, "qsb_line_h0.005_Tr30", 0.005, 30))
    J.append(qsb_line(out, "qsb_line_h0.005_Tr10", 0.005, 10))
    for Tr in (10, 30, 100, 300):
        J.append(qsb_line(out, f"qsb_line_h0.01_Tr{Tr}", 0.01, Tr))
    for Tr in (10, 30, 100):
        J.append(qsb_line(out, f"qsb_line_h0.02_Tr{Tr}", 0.02, Tr))
    for Tr in (10, 30, 100):
        J.append(qsb_vac(out, f"qsb_vac_h0.0025_Tr{Tr}", 0.0025, Tr))
    for hb in (0.005, 0.01):
        for Tr in (10, 30, 100, 300):
            J.append(qsb_vac(out, f"qsb_vac_h{hb:g}_Tr{Tr}", hb, Tr))
    J.append(qsb_static(out, "qsb_static_dE0.3_hf0.1_h0.005", 0.005, 0.3, ("--hole-frac", "0.1")))
    for dE in (0.3, 3.0):
        J.append(qsb_static(out, f"qsb_static_dE{dE:g}_h0.01", 0.01, dE))
    J.append(qsb_static(out, "qsb_static_dE0.3_hf0.1_h0.01", 0.01, 0.3, ("--hole-frac", "0.1")))
    # --- convergence checks (dt / 2, larger grid)
    J.append(qsb_line(out, "qsb_conv_line_h0.005_Tr30_dthalf", 0.005, 30, ("--dt", "0.002", "--tag", "_dthalf")))
    J.append(qsb_line(out, "qsb_conv_line_h0.005_Tr30_bigN", 0.005, 30, ("--pmax", "4.5", "--tag", "_bigN")))
    J.append(qsb_vac(out, "qsb_conv_vac_h0.005_Tr100_dthalf", 0.005, 100, ("0", "-0.01"),
                     ("--dt", "0.002", "--tag", "_dthalf")))
    # --- only if plenty of time is left
    heavy = qsb_line(out, "qsb_line_h0.0025_Tr300", 0.0025, 300)
    heavy["heavy"] = True
    J.append(heavy)
    return annotate(J)


def cpu_jobs(out, workers):
    J = []
    for name, extra in (("adiabatic_K3", []),
                        ("adiabatic_K4P6", ["--K", "4", "--P", "6", "--gamma", "0.375"]),
                        ("adiabatic_K4P4", ["--K", "4", "--P", "4", "--gamma", "0.15"]),
                        ("adiabatic_K3_hx-0.01", ["--hx", "-0.01"])):
        J.append(dict(name=name, family="adiabatic",
                      cmd=lambda dev, n=name, e=extra: ["adiabatic_decision.py", "--out", q(out, n)] + e))
    J.append(dict(name="decision_geometry", family="dg",
                  cmd=lambda dev: ["decision_geometry.py", "--mode", "both", "--workers", str(workers),
                                   "--out", q(out, "decision_geometry")]))
    return J


def smoke_jobs(out, dev):
    s = os.path.join(out, "smoke")
    return [
        dict(name="smoke_adiabatic", family="adiabatic",
             cmd=lambda d: ["adiabatic_decision.py", "--n-mu", "41", "--n-sample", "2000", "--grid", "201",
                            "--out", os.path.join(s, "adiabatic")]),
        dict(name="smoke_decision_geometry", family="dg",
             cmd=lambda d: ["decision_geometry.py", "--mode", "both", "--cases", "K3", "K4P4", "--T-ramp", "10", "30",
                            "--n", "300", "--n-tab", "61", "--n-mu", "7", "--n-mc", "40", "--T-frozen", "10",
                            "--out", os.path.join(s, "dg")]),
        dict(name="smoke_qsb_line", family="qsb",
             cmd=lambda d: ["qsb_wave.py", "--mode", "line", "--hbar", "0.02", "--T-ramp", "10", "--n-line", "3",
                            "--n-twa", "100", "--T-hold", "10", "--device", dev, "--out", os.path.join(s, "qsb_line")]),
        dict(name="smoke_qsb_static", family="qsb",
             cmd=lambda d: ["qsb_wave.py", "--mode", "line", "--family", "qline", "--static", "--dE", "3",
                            "--L", "1.0", "--hbar", "0.02", "--n-line", "3", "--n-twa", "100", "--T-static", "10",
                            "--device", dev, "--out", os.path.join(s, "qsb_static")]),
        dict(name="smoke_qsb_vacuum", family="qsb",
             cmd=lambda d: ["qsb_wave.py", "--mode", "vacuum", "--hbar", "0.02", "--T-ramp", "10", "--hx", "0",
                            "-0.01", "--n-twa", "200", "--T-hold", "10", "--device", dev,
                            "--out", os.path.join(s, "qsb_vac")]),
        dict(name="smoke_qsb_collect", family="qsb",
             cmd=lambda d: ["qsb_collect.py", os.path.join(s, "qsb_*"), "--out", os.path.join(s, "qsb_all")]),
    ]


# ============================================================================= main
def main():
    ap = argparse.ArgumentParser(description="overnight launcher")
    ap.add_argument("--gpus", nargs="+", default=["auto"], help="'auto' (all GPUs torch sees) or ids, e.g. 0 1")
    ap.add_argument("--order", choices=("auto", "priority", "breadth"), default="auto",
                    help="auto: breadth with <= 4 GPUs, priority otherwise (see order_jobs)")
    ap.add_argument("--hours", type=float, default=7.5, help="no new job is started after this many hours")
    ap.add_argument("--heavy-margin", type=float, default=4.0,
                    help="a job marked heavy starts only if at least this many hours are left")
    ap.add_argument("--job-timeout", type=float, default=9.0, help="hours; a job running longer is killed")
    ap.add_argument("--cpu-workers", type=int, default=None)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "overnight"))
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    t0 = time.time()
    n_avail = gpu_count()
    if a.gpus == ["auto"]:
        if n_avail <= 0:
            raise SystemExit("no CUDA GPU found by torch; give --gpus explicitly or check the environment")
        ids = list(range(n_avail))
    else:
        ids = [int(g) for g in a.gpus]
        if n_avail >= 0:
            bad = [g for g in ids if g >= n_avail or g < 0]
            if bad:
                raise SystemExit(f"GPU ids {bad} do not exist: torch sees {n_avail} GPU(s) (ids 0..{n_avail - 1})")
    devs = [f"cuda:{g}" for g in ids]
    order = a.order if a.order != "auto" else ("breadth" if len(devs) <= 4 else "priority")
    ncpu = os.cpu_count() or 4
    workers = a.cpu_workers or max(1, ncpu - len(devs) - 2)
    if os.name == "nt":
        workers = min(workers, 60)       # Windows limit of ProcessPoolExecutor
    print(f"[{now()}] overnight.py: GPUs {devs} (torch sees {n_avail}), job order {order}, "
          f"CPU workers for decision_geometry {workers}, out {out}")

    ok_family = {"qsb": True, "adiabatic": True, "dg": True}
    if not a.skip_smoke:
        print(f"[{now()}] phase 0: smoke tests")
        for job in smoke_jobs(out, devs[0]):
            good = run_job(job, devs[0], out, t0, 1.0)
            print(f"[{now()}]   {job['name']}: {'ok' if good else 'FAILED (see logs/' + job['name'] + '.log)'}")
            if not good:
                ok_family[job["family"]] = False
        note = "smoke: " + ", ".join(f"{k}={'ok' if v else 'FAILED'}" for k, v in ok_family.items())
        write_status(out, t0, note)
        print(f"[{now()}] {note}")
        if a.smoke_only:
            return
        if not any(ok_family.values()):
            print("all smoke tests failed - nothing scheduled")
            return

    gq = [j for j in order_jobs(gpu_jobs(out), order) if ok_family["qsb"]]
    with open(os.path.join(out, "GPU_QUEUE.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"order = {order}\n")
        for j in gq:
            fh.write(f"tier {j['tier']}  cost {j['cost']:8.2f}  {j['name']}\n")
    cq = [j for j in cpu_jobs(out, workers) if ok_family[j["family"]]]
    for j in gq + cq:
        with LOCK:
            STATUS.append(dict(name=j["name"], family=j["family"], state="queued"))
    queued = {j["name"] for j in gq + cq}

    def drop_queued(name):
        with LOCK:
            for i, s in enumerate(STATUS):
                if s["name"] == name and s["state"] in ("queued", "skipped"):
                    del STATUS[i]
                    break

    def mark_skipped(name, why):
        with LOCK:
            for s in STATUS:
                if s["name"] == name and s["state"] == "queued":
                    s["state"] = "skipped"
                    s["log"] = why

    qlock = threading.Lock()

    def gpu_worker(dev):
        while True:
            with qlock:
                if not gq:
                    return
                job = gq.pop(0)
            left = a.hours - (time.time() - t0) / 3600
            if left <= 0 or (job.get("heavy") and left < a.heavy_margin):
                mark_skipped(job["name"], f"not started: {left:.2f} h left")
                write_status(out, t0)
                continue
            drop_queued(job["name"])
            run_job(job, dev, out, t0, a.job_timeout)

    def cpu_worker():
        for job in cq:
            left = a.hours - (time.time() - t0) / 3600
            if left <= 0:
                mark_skipped(job["name"], "not started: time budget used")
                continue
            drop_queued(job["name"])
            run_job(job, None, out, t0, a.job_timeout)

    print(f"[{now()}] phase 1: {len(gq)} GPU jobs on {len(devs)} GPUs, {len(cq)} CPU jobs")
    threads = [threading.Thread(target=gpu_worker, args=(d,), daemon=True) for d in devs]
    threads.append(threading.Thread(target=cpu_worker, daemon=True))
    for th in threads:
        th.start()
        time.sleep(2.0)              # stagger start-up (CUDA initialisation, file creation)
    while any(th.is_alive() for th in threads):
        time.sleep(60)
        write_status(out, t0, f"phase 1 running; queued GPU jobs left: {len(gq)}")
    if ok_family["qsb"]:
        print(f"[{now()}] phase 2: collecting quantum results")
        run_job(dict(name="qsb_collect_all", family="qsb",
                     cmd=lambda d: ["qsb_collect.py", os.path.join(out, "qsb_line_*"), os.path.join(out, "qsb_vac_*"),
                                    os.path.join(out, "qsb_static_*"), os.path.join(out, "qsb_conv_*"),
                                    "--out", os.path.join(out, "qsb_all")]),
                None, out, t0, 1.0)
    failed = [s["name"] for s in STATUS if s["state"] == "FAILED"]
    write_status(out, t0, f"finished; failed: {failed if failed else 'none'}")
    print(f"[{now()}] done in {(time.time() - t0) / 3600:.2f} h; failed: {failed if failed else 'none'}")
    _ = queued


if __name__ == "__main__":
    main()
