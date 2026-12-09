# Paper 1 code index (`wada_M0M1\` and `paper\`)

Scripts are copied unchanged, **except three files edited inside this package only** (3 Nov 2026) so that figure files are named by printed number (`figN_*` = Fig. N): `paper\main.tex` (four `\figfile` paths + header comment), `wada_M0M1\make_figures.py` (three output names, `--only` numbering, docstring) and `paper\build_submission_figures.py` (output name). The versions in the original project folder are unchanged.
Run scripts inside `wada_M0M1\` (they use relative paths). Letters in the "Analysis" column refer to `01_analysis_guide.md`.
Some original run notes inside `wada_M0M1\` (`README_*.txt`, `README_night_validation.md`, `*_results.md`) are in Chinese; their content is covered in English by the docs in this folder.

## 1. Core simulation libraries

| File | Version | Purpose | Input → output | Analysis |
|---|---|---|---|---|
| `wada_sb.py` | 0.3.0 | All classical integration and basin diagnostics: models M0/M1/M2, initial families (pplane/qplane/origin_p/qplane_p0/circle1d), Verlet (NumPy or PyTorch GPU float64), readout holes, Daza grid Wada method (qmax 11; refined points checked at Δt/2 and with DOP853 → W_verified), merging p99, basin entropy, uncertainty exponent, ε\*(f), survival curves, landscape tracking, `lowest_well` | CLI options → `<tag>_metrics.json`, `_grid.npz`, `_basin/_time/_landscape/_track.png` | A, B |
| `run_batch.py` | — | Batch presets for `wada_sb.py` (smoke, m0, m1, m1a–e, v2, v2_*, m2, v3_holes, v3_verify, v3_m2, v3_m3, v3_gpu0/1) and `SUMMARY.csv` (`--summarize-only`, `--dry-run`, `--only`, `--skip-existing`) | preset → `runs_*\` | A, B |
| `jacobi_quick.py` | overnight-update version | Trajectories + exact linearisation of the Verlet map (Jacobi fields): Λ, I_tot, Weyl share, f(ε) flip experiments, collapse and one-parameter prediction; `--fit-configs` (training subset for holdouts), `--load-results` (refit from lossless caches), `--ln-ell`, `--no-plot` | → `jacobi_summary.csv`, `jacobi_collapse.csv`, `jacobi_fe.json`, `jacobi_fit.json`, `jacobi_report.txt`, `jacobi_config_*.npz` | E, G |
| `qsb_wave.py` | 0.1.x | Quantised unit: split-operator FFT wave equation (PyTorch GPU complex128), complex-absorbing-potential readout and edge absorber; runs a TWA ensemble (hard-entry readout) and the packet-centre trajectory alongside; `--mode line/vacuum`, `--family origin_p/qline`, `--static`, `--hx`, `--dt`, `--pmax`, `--W0`, `--hole-frac`; `--collect-from` merges | → `qsb_summary.csv`, `qsb_report.txt`, `qsb_fits.json`, `*.npz` (P_k, snapshots, P(t)), `*.png` | K, L, J |

## 2. Classical analysis scripts

| File | Version | Purpose | Output folder | Analysis |
|---|---|---|---|---|
| `adiabatic_decision.py` | 0.1.0 | Frozen landscapes: saddle energies, central phase volume, adiabatic crossing μ_cross (classical square/disk ensembles and quantum vacuum), HH scaling check | `overnight\adiabatic_*` | D |
| `decision_geometry.py` | 0.2 | ramp mode: three decision times (exit / last sector change / last exit from central cell) and Λ at each; frozen mode: λ(μ) and predicted slopes; `--frozen-L0`, `--energy-checkpoints`, `--n-mu`, `--T-frozen`. Needs `wada_sb.py`, `jacobi_quick.py`, `adiabatic_decision.py` in the same folder | `overnight\decision_geometry`, `dg_L0`, `dg_fine`, `dg_K4P4_Tf400` | C, F, G |
| `frozen_vs_ramp.py` | — | Re-summarises a `decision_geometry.py` output folder: frozen prediction T_r·S (grid-truncated and interpolated to the decision point) against the measured Λ₅₀, Λ₉₀ for every ramp and decision criterion; nothing is re-run | `dg_fine\frozen_vs_ramp.txt`, `frozen_vs_ramp.txt` (41-point grid) | F, G |
| `m3_quick.py` | — | Bias field h_x: p_lowest, crossed/drained classification, saddle table and transition-state flux | `m3_quick` | H |
| `qtst_eval.py` | 1.0 | Part A: per-trajectory classical TST (low/high-Λ halves); Part B: quantised TST (Kemble) vs classical limit at the first saddle crossing of the Wigner ensemble, compared with `overnight\qsb_vac_*` | `qtst_eval` | H, L |
| `ms_quick.py` | — | Multi-spin adiabatic SB (SK, N = 4/8/16): sensitivity, collapse, success probability | `ms_quick` | M |
| `common_mask.py` | — | Recomputes grid-level W, merging, S_b, α of hole-size runs on a common mask (read-only) | `runs_v2\common_mask_hf0.45.*` | A |
| `analyze_rings.py` | — | Boundary spacing and S_b in rings of initial-condition radius (read-only) | `runs_v2\*_rings.*` | A |
| `review_capture.py` | — | Non-absorbing long hold (T_hold = 2000): first hole vs final sector, E(T_r) vs U_s | `review_validation\B_capture*` | C |
| `review_capture_adaptive.py` | — | Adaptive DOP853 (rtol 10⁻¹⁰, 10⁻¹²) check of Verlet counterexamples | `review_validation\B_adaptive` | C |
| `review_channel.py` | — | Full-landscape continuation of the channel energy budget (exact saddle, transverse frequency, central phase volume) | `review_validation\C_channel` | J |
| `review_summarize.py` | — | Regenerates the review-validation record, plots and page contact sheets | `review_validation\figures`, `render` | — |
| `test_review_validation.py` | — | Unit checks for A/B/C (training isolation, cache round-trip, forces/energy, saddle frequency, phase volume) | — | — |
| `check_appendixA.py` | 2026-12-08 | The two checks quoted in App. A: Jacobi tangent (exact Verlet linearisation, analytic Hessian) against central differences in the initial momentum; labels of `wada_sb.integrate` with numpy (CPU) against torch (GPU). `--skip-gpu`, `--device`, `--n`, `--m`, `--eps` | `check_appendixA.txt` | O |

## 3. Quantum and TWA batches

| File | Purpose | Analysis |
|---|---|---|
| `qsb_1d.py` (0.2) | Wave equation + TWA on the 1-D radial cut, with the hard-entry and the matched reference (CPU multiprocessing) | J |
| `qsb_twa_map.py` (0.1.0) | TWA map over (T_r, ħ, direction), bootstrap over lines, junction exclusion | K |
| `qsb_pool.py` | Pools several direction lines with bootstrap errors (Tables VII/IX) | K |
| `qsb_collect.py` | Merges `qsb_summary.csv` of several `qsb_*` folders → `qsb_all*` | K, L |
| `overnight.py` | Batch 1 GPU/CPU scheduler (30 Oct; smoke tests, priority queue, timeouts), ends with `qsb_collect` | K, L, C, D |
| `next_runs.sh` | Batch 2 (direction statistics, Δt/2, static lines, vacuum ħ = 0.02/0.001) + `collect` | K, L |
| `next_runs3.sh` | Batch 3 (Wada ladder, runs_v3b, W₀ controls, twa_map, ħ = 5×10⁻⁴ lines) + merges | K, B |

## 4. Overnight large-sample audit (31 Oct, `night_results`)

| File | Purpose |
|---|---|
| `night_run.py` | Scheduler: resource allocation (110 compute processes + one quantum process per GPU), preflight checks, checkpoint resume (`--resume`), `--plan-only`, `--local-smoke` |
| `night_plan.py` | Plan of the 1278 jobs (priorities 0–3) |
| `night_quantum.py` | Wave-equation jobs (incl. transverse potential ΔU_η, no-hole readout, central-region probability, saddle-window diagnostics) |
| `night_classical.py` | Classical TWA shards (hard first-hit and soft-sink readouts, Numba) |
| `night_worker.py`, `night_common.py` | Job execution and shared functions |
| `night_statistics.py` | Paired bootstrap, difference-in-differences, exponent fits |
| `night_collect.py` | Summary → `REPORT.md`, csv files, `analysis.json`, `overview.png` |
| `pack_results.py` | Packs a summary archive for transfer (`night_results_summary.zip`) |
| `test_night.py`, `test_collection.py` | Preflight / collection tests |
| `start_night.sh`, `run_slurm.sh` | Background launcher, Slurm template |
| `requirements-cpu.txt` | CPU dependencies (PyTorch excluded) |

## 5. Plotting

| File | Purpose |
|---|---|
| `wada_M0M1\make_figures.py` (v1.2, package version: output names and `--only` use printed numbers) | Figs. 1/2/3/5/6/7 → `fig1_schematic`, `fig2_ramp`, `fig3_jacobi`, `fig5_ladder`, `fig6_quantum`, `fig7_static`; reads existing results only; `--only 1 2 3 5 6 7`, `--png`, `--out` (default `..\paper\figs`) |
| `paper\build_submission_figures.py` (package version: output name changed) | `fig4_matched_delay` (printed Fig. 4); reads `..\wada_M0M1\night_results` only; writes `fig4_matched_delay.provenance.json` |

## 6. Notes and records (`wada_M0M1\`)

- `README_运行说明.txt` (Chinese): models, presets, run order and output fields of wada_sb / jacobi_quick / m3_quick / ms_quick (v0.1–v0.3 notes kept).
- `README_overnight.txt`, `README_quantum.txt` (Chinese): batch 1 GPU runs and quantum scripts.
- `README_night_validation.md` (Chinese): design of the overnight audit (soft sink, no-hole readout, transverse control, tolerances, checkpoints).
- `dg_L0_results.md`, `k4p6_Tr1000_and_1d_results.md` (Chinese): records written at the time (some interpretations later revised, see `04_conclusions_and_limits.md`).
- `review_validation\REPRODUCE.md` (English): commands for review A/B/C.
- `review_validation\console_logs\`: terminal output of review A/B/C (originally in the `wada_M0M1` root).
- `review_validation\main_before_ABC.tex`, `main_before_night_results.tex`: byte-exact backups of manuscript v0.5/v0.6.
- `night_results\README_TWA_reference.md`, `overnight\README_TWA_reference.md`: which TWA readout each folder uses.

## 7. Package scripts (`tools\`)

| File | Purpose |
|---|---|
| `assemble_Paper1.ps1` | Step 1: copies code, data, manuscripts and history from the original project, verifies every file; refuses to re-run on this package after finalisation (unless `-Force` with an empty `-Dest`) |
| `finalize_Paper1.ps1` | Step 2: renames figure files to printed numbers, moves `SB_related_papers.pdf` to `references\`, moves the Chinese notes to `archive\notes_zh\`, rebuilds `runs_v3\SUMMARY.csv` (old file kept as `SUMMARY_overwritten_by_runs_v3b.csv`), checks everything, writes `PACKAGE_FINALIZED.txt` |

## 8. Environment

- Python 3.13; `review_requirements.txt`: numpy 2.2.4, scipy 1.15.2, numba 0.68.1, matplotlib 3.11.2.
- GPU parts need CUDA PyTorch (float64, TF32 disabled); the original runs used a 2×NVIDIA GH200 (ARM) server. CPU parts ran on 120–144 cores.
- LaTeX: REVTeX 4.2 (`revtex4-2`, aip/cha options), pdflatex + bibtex.
