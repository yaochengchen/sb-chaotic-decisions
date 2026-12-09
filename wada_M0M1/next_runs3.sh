#!/usr/bin/env bash
# next_runs3.sh  (2026-10-31)  third batch: "Wada ladder" -- same resolution, different classical Wada measure
#
# Files needed in ~/software/garbage_papers/geodesic/wada_M0M1:
#   wada_sb.py, qsb_wave.py, qsb_collect.py, run_batch.py   (unchanged, already there)
#   qsb_pool.py                                             (from batch 2, already there)
#   qsb_twa_map.py, next_runs3.sh                           (new; copy from D:\software\garbage_papers\geodesic\wada_M0M1)
#
#     bash next_runs3.sh          # both queues in the background, logs in overnight/logs3/
#     bash next_runs3.sh status   # progress
#     bash next_runs3.sh collect  # when both queues are done
#
# Queue 0 (~5 h, cuda:0): quantum lines at x ~ 1.5 for T_ramp = 5, 10, 15, 20 (hbar 2.5e-3, 1.6e-3, 1e-3, 5e-4), 3 directions each.
# Queue 1 (~4 h, cuda:1): classical eps*(0.1) and W_verified at T_ramp = 5, 15, 20 (wada_sb, as runs_v3 v3_m2) -> runs_v3b;
#                         static dE=3 CAP-strength check (W0 0.25 / 1.0); TWA map over T_ramp x hbar x 8 directions;
#                         two more hbar 5e-4 Tr10 lines (phi 0.12, 0.40).
set -u
mkdir -p overnight/logs3 runs_v3b
M2B="--model m2 --K 3 --kappa 1 --mu0 -1 --mu1 0.5 --family origin_p --L 0.3 --res 600"
FEPS="--feps-samples 50000 --feps-min 1e-12 --feps-max 1e-1 --feps-n 23"

gpu0() {
  for phi in 0.3 0.12 0.40; do
    python qsb_wave.py --mode line --hbar 0.0025 --T-ramp 5  --phi $phi --tag _phi$phi --device cuda:0 --out overnight/qsb_lad_Tr5_h0.0025_phi$phi
  done
  for phi in 0.3 0.12 0.40; do
    python qsb_wave.py --mode line --hbar 0.0016 --T-ramp 10 --N 3840 --phi $phi --tag _phi$phi --device cuda:0 --out overnight/qsb_lad_Tr10_h0.0016_phi$phi
  done
  for phi in 0.3 0.12 0.40; do
    python qsb_wave.py --mode line --hbar 0.001 --T-ramp 15 --N 6144 --phi $phi --tag _phi$phi --device cuda:0 --out overnight/qsb_lad_Tr15_h0.001_phi$phi
  done
  for phi in 0.3 0.12 0.40; do
    python qsb_wave.py --mode line --hbar 0.0005 --T-ramp 20 --N 12288 --batch 4 --phi $phi --tag _phi$phi --device cuda:0 --out overnight/qsb_lad_Tr20_h0.0005_phi$phi \
    || python qsb_wave.py --mode line --hbar 0.0005 --T-ramp 20 --N 12288 --batch 2 --phi $phi --tag _phi$phi --device cuda:0 --out overnight/qsb_lad_Tr20_h0.0005_phi$phi
  done
}

gpu1() {
  for Tr in 5 15 20; do
    python wada_sb.py $M2B --T-ramp $Tr --tag v3_m2_Tr${Tr}_origin_p_dt4e-3 $FEPS --backend torch --device cuda:1 --out runs_v3b
  done
  python run_batch.py --summarize-only --out runs_v3b
  for W0 in 0.25 1.0; do
    python qsb_wave.py --mode line --family qline --static --dE 3   --L 1.0 --hbar 0.005 --W0 $W0 --tag _W0$W0 --device cuda:1 --out overnight/qsb_static_dE3_W0$W0
  done
  python qsb_wave.py --mode line --family qline --static --dE 0.3 --L 1.0 --hbar 0.005 --W0 0.25 --tag _W00.25 --device cuda:1 --out overnight/qsb_static_dE0.3_W00.25
  python qsb_twa_map.py --T-ramp 5 10 15 20 30 50 --hbar 0.02 0.01 0.005 0.0025 0.001 0.0005 0.00025 0.0001 \
      --phi 0.05 0.12 0.19 0.26 0.3 0.33 0.40 0.47 --device cuda:1 --out overnight/twa_map
  for phi in 0.12 0.40; do
    python qsb_wave.py --mode line --hbar 0.0005 --T-ramp 10 --N 12288 --batch 4 --phi $phi --tag _phi$phi --device cuda:1 --out overnight/qsb_line_h0.0005_Tr10_phi$phi \
    || python qsb_wave.py --mode line --hbar 0.0005 --T-ramp 10 --N 12288 --batch 2 --phi $phi --tag _phi$phi --device cuda:1 --out overnight/qsb_line_h0.0005_Tr10_phi$phi
  done
}

status() {
  for d in overnight/qsb_lad_* overnight/qsb_static_dE*_W0* overnight/twa_map overnight/qsb_line_h0.0005_Tr10_phi*; do
    [ -d "$d" ] || continue
    if [ -f "$d/qsb_summary.csv" ] || [ -f "$d/twa_map_report.txt" ]; then echo "done     $d"; else echo "running  $d"; fi
  done
  ls runs_v3b/*_metrics.json 2>/dev/null | sed 's/^/classical done  /'
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv 2>/dev/null
}

collect() {
  python qsb_collect.py "overnight/qsb_line_*" "overnight/qsb_dir_*" "overnight/qsb_lad_*" "overnight/qsb_vac_*" "overnight/qsb_static_*" "overnight/qsb_conv_*" --out overnight/qsb_all3
  python qsb_pool.py "overnight/qsb_line_*" "overnight/qsb_dir_*" "overnight/qsb_lad_*" "overnight/qsb_conv_*" --out overnight/qsb_pool_ramp3
  python qsb_pool.py "overnight/qsb_static_*" --exclude-tag _dthalf _bigN _W0 --out overnight/qsb_pool_static3
  echo "reports: runs_v3b/SUMMARY.csv  overnight/twa_map/twa_map_report.txt  overnight/qsb_pool_ramp3/pool_report.txt  overnight/qsb_pool_static3/pool_report.txt  overnight/qsb_all3/qsb_report.txt"
}

case "${1:-both}" in
  gpu0) gpu0 ;;
  gpu1) gpu1 ;;
  status) status ;;
  collect) collect ;;
  both)
    nohup bash "$0" gpu0 > overnight/logs3/gpu0.log 2>&1 &
    nohup bash "$0" gpu1 > overnight/logs3/gpu1.log 2>&1 &
    echo "queues started; follow with:  tail -f overnight/logs3/gpu0.log overnight/logs3/gpu1.log   or   bash next_runs3.sh status" ;;
  *) echo "usage: bash next_runs3.sh [gpu0|gpu1|status|collect|both]" ;;
esac
