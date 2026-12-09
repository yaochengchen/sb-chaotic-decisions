#!/usr/bin/env bash
# next_runs.sh  (2026-10-30)  second GPU batch for qsb_wave.py on the 2x GH200 server
#
# Files needed in the run folder (~/software/garbage_papers/geodesic/wada_M0M1):
#   wada_sb.py, qsb_wave.py, qsb_collect.py   (unchanged, already there from the overnight run)
#   qsb_pool.py, next_runs.sh                 (new; copy from D:\software\garbage_papers\geodesic\wada_M0M1)
#   overnight/                                (existing results; new runs are added next to them)
#
# Run from that folder:
#     bash next_runs.sh            # launches both GPU queues in the background, logs in overnight/logs2/
#     bash next_runs.sh gpu0       # only queue 0        bash next_runs.sh gpu1   # only queue 1
#     bash next_runs.sh status     # which runs have finished (qsb_summary.csv present)
#     bash next_runs.sh collect    # after both queues finished: merged report + pooled tables
#
# Queue 0 (~4.5 h): Tr=10 statistics (7 extra line directions x 4 hbar), hbar 1e-3 Tr10 (3 directions),
#                   then hbar 5e-4 Tr10 (waits for the dt/2 check of queue 1 and picks dt from it).
# Queue 1 (~2.5 h, + 3.5 h optional): dt/2 checks at Tr10 (hbar 2.5e-3 and 1e-3), static lines (4 directions x 2 dE),
#                   vacuum hbar 0.02 and 1e-3 (sqrt(hbar) delay law), hbar 1e-3 Tr30 (x = 3.4 collapse test),
#                   optional hbar 5e-4 Tr30 (x = 2.4).
# dt for hbar 5e-4: 0.004 if the hbar 1e-3 dt/2 check moves the mean entropy H by <= 0.01, else 0.002 (time x2).
# Memory: hbar 5e-4 uses N = 12288 (2.4 GB per state); --batch 4 needs ~50 GB; on an out-of-memory error the
# run is repeated automatically with --batch 2.
set -u
mkdir -p overnight/logs2
PHIS="0.05 0.12 0.19 0.26 0.33 0.40 0.47"      # distinct line directions in [0, pi/6); 0.3 already exists
N1=6144      # hbar 1e-3  (auto would give 5856 = 32*3*61; 6144 = 2^11*3 is FFT-friendly, ~5% larger)
N2=12288     # hbar 5e-4  (auto 11712 = 2^6*3*61; 12288 = 2^12*3)
REF=overnight/qsb_line_h0.001_Tr10_phi0.3/qsb_summary.csv
CHK=overnight/qsb_conv_line_h0.001_Tr10_dthalf/qsb_summary.csv

pick_dt() {   # prints 0.004 or 0.002 from the hbar 1e-3 Tr10 dt/2 comparison (default 0.004 if files missing)
  python - "$REF" "$CHK" <<'EOF'
import csv, sys
def H(f):
    r = list(csv.DictReader(open(f)))[0]
    return float(r["H_q"]), float(r["f_unc_q"]), float(r["f_allK_q"])
try:
    a, b = H(sys.argv[1]), H(sys.argv[2])
    bad = abs(a[0] - b[0]) > 0.01
    sys.stderr.write(f"dt check: H {a[0]:.4f} vs {b[0]:.4f}  f_unc {a[1]:.3f} vs {b[1]:.3f}  "
                     f"f_allK {a[2]:.3f} vs {b[2]:.3f} -> dt {'0.002' if bad else '0.004'}\n")
    print("0.002" if bad else "0.004")
except Exception as e:
    sys.stderr.write(f"dt check: files missing or unreadable ({e}); using dt 0.004\n")
    print("0.004")
EOF
}

wait_for_check() {   # wait (at most 3 h) for both hbar 1e-3 Tr10 runs, then choose dt
  for _ in $(seq 180); do
    [ -f "$REF" ] && [ -f "$CHK" ] && break
    sleep 60
  done
  pick_dt
}

run_big() {   # $1 = device, $2 = T_ramp, $3 = dt, $4 = out ; retries with --batch 2 on failure (out of memory)
  python qsb_wave.py --mode line --hbar 0.0005 --T-ramp "$2" --N $N2 --batch 4 --dt "$3" --tag _phi0.3 --device "$1" --out "$4" \
  || { echo "run_big: first attempt failed (rc=$?), retrying with --batch 2"; rm -rf "$4";
       python qsb_wave.py --mode line --hbar 0.0005 --T-ramp "$2" --N $N2 --batch 2 --dt "$3" --tag _phi0.3 --device "$1" --out "$4"; }
}

gpu0() {
  for phi in $PHIS; do
    python qsb_wave.py --mode line --hbar 0.02 0.01 0.005 0.0025 --T-ramp 10 --phi $phi --tag _phi$phi \
      --device cuda:0 --out overnight/qsb_dir_Tr10_phi$phi
  done
  python qsb_wave.py --mode line --hbar 0.001 --T-ramp 10 --N $N1 --tag _phi0.3 --device cuda:0 --out overnight/qsb_line_h0.001_Tr10_phi0.3
  for phi in 0.12 0.40; do
    python qsb_wave.py --mode line --hbar 0.001 --T-ramp 10 --N $N1 --phi $phi --tag _phi$phi \
      --device cuda:0 --out overnight/qsb_line_h0.001_Tr10_phi$phi
  done
  DT=$(wait_for_check)
  echo "hbar 5e-4 Tr10 with dt=$DT"
  run_big cuda:0 10 "$DT" overnight/qsb_line_h0.0005_Tr10
}

gpu1() {
  python qsb_wave.py --mode line --hbar 0.0025 --T-ramp 10 --dt 0.002 --tag _dthalf --device cuda:1 --out overnight/qsb_conv_line_h0.0025_Tr10_dthalf
  for phi in 0.15 0.45 0.75 1.0; do for dE in 0.3 3; do
    python qsb_wave.py --mode line --family qline --static --dE $dE --L 1.0 --phi $phi --hbar 0.005 \
      --tag _phi$phi --device cuda:1 --out overnight/qsb_static_dE${dE}_phi${phi}
  done; done
  python qsb_wave.py --mode vacuum --hbar 0.02 --T-ramp 30 100 300 --hx 0 -0.005 -0.01 -0.02 --device cuda:1 --out overnight/qsb_vac_h0.02
  python qsb_wave.py --mode line --hbar 0.001 --T-ramp 10 --N $N1 --dt 0.002 --tag _dthalf --device cuda:1 --out overnight/qsb_conv_line_h0.001_Tr10_dthalf
  python qsb_wave.py --mode vacuum --hbar 0.001 --T-ramp 100 --hx 0 -0.005 -0.01 -0.02 --N $N1 --device cuda:1 --out overnight/qsb_vac_h0.001_Tr100
  python qsb_wave.py --mode line --hbar 0.001 --T-ramp 30 --N $N1 --tag _phi0.3 --device cuda:1 --out overnight/qsb_line_h0.001_Tr30
  # optional (3.5 h, or 7 h with dt 0.002); delete the next three lines to skip it
  DT=$(wait_for_check)
  echo "hbar 5e-4 Tr30 with dt=$DT"
  run_big cuda:1 30 "$DT" overnight/qsb_line_h0.0005_Tr30
}

status() {
  for d in overnight/qsb_dir_* overnight/qsb_line_h0.001_* overnight/qsb_line_h0.0005_* overnight/qsb_conv_line_h0.0025_* \
           overnight/qsb_conv_line_h0.001_* overnight/qsb_static_*_phi* overnight/qsb_vac_h0.02 overnight/qsb_vac_h0.001_*; do
    [ -d "$d" ] || continue
    if [ -f "$d/qsb_summary.csv" ]; then echo "done     $d"; else echo "running  $d"; fi
  done
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv 2>/dev/null
}

collect() {
  python qsb_collect.py "overnight/qsb_line_*" "overnight/qsb_dir_*" "overnight/qsb_vac_*" "overnight/qsb_static_*" "overnight/qsb_conv_*" --out overnight/qsb_all2
  python qsb_pool.py "overnight/qsb_line_*" "overnight/qsb_dir_*" "overnight/qsb_conv_*" --out overnight/qsb_pool_ramp
  python qsb_pool.py "overnight/qsb_static_*" --out overnight/qsb_pool_static
  echo "reports: overnight/qsb_all2/qsb_report.txt  overnight/qsb_pool_ramp/pool_report.txt  overnight/qsb_pool_static/pool_report.txt"
}

case "${1:-both}" in
  gpu0) gpu0 ;;
  gpu1) gpu1 ;;
  status) status ;;
  collect) collect ;;
  both)
    nohup bash "$0" gpu0 > overnight/logs2/gpu0.log 2>&1 &
    nohup bash "$0" gpu1 > overnight/logs2/gpu1.log 2>&1 &
    echo "queues started; follow with:  tail -f overnight/logs2/gpu0.log overnight/logs2/gpu1.log   or   bash next_runs.sh status" ;;
  *) echo "usage: bash next_runs.sh [gpu0|gpu1|status|collect|both]" ;;
esac
