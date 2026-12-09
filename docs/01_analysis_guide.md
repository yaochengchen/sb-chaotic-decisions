# Paper 1 analysis guide: data → how to run → figures/tables → conclusions

Manuscript: `paper/main.tex` v0.9 (31 Oct 2026). Figure files are named by their printed number (`figN_*` = Fig. N) and `make_figures.py --only` uses printed numbers. The two classical TWA references (first-entry "hard" vs matched "soft") are explained in `05_TWA_references.md`.
All paths are relative to the package root `Paper1_clean_20261103\`; commands are run inside `wada_M0M1\` (`cd wada_M0M1`) unless stated otherwise.
"Re-run" commands repeat simulations (time and hardware are given); "re-plot / re-summarise" commands only read existing results.
All numbers are taken from files in this package or from the manuscript; nothing was recomputed for this guide.

**Revision of 2026-12-07.** Secs. I–VII and App. E of `paper/main.tex` were revised after a number-by-number check against the files of this package. Where a conclusion below differs from the manuscript, the manuscript is authoritative. The statements that changed:
- B: Eq. (11) refitted to the Table I values, ln ε\*(0.1) = −4.67 − 0.0352 T_r (R² = 0.996). p99 = 1.4–2 px holds for T_r ≥ 100 (5.1 px at T_r = 50). At T_r = 300 the 6% of changed pixel labels is between Δt = 10⁻³ and 5×10⁻⁴ (8% between 2×10⁻³ and 10⁻³).
- C: the exit times 0.90/0.56/0.46/0.41 T_r are first hole entries (μ_exit = +0.35, −0.16, −0.31, −0.39), not the time of leaving the central region.
- E: the flip-probability plateaus are 0.65 (K3), 0.70 (K4P6), 0.77 (K4P4); ℓ grows from 1.3 to 4.1 between γ = 0.35 and 0.7; the f = 0.1-only holdout errors of K4P6 are 0.01 (T_r = 300) and 0.54 (T_r = 1000; 0.05 and 0.50 with Δt/2; n = 10⁴), not "within 0.33"; I_tot agrees with Λ₅₀ within 17% (Spearman 0.74–0.82) and the Table II column is the ensemble mean; the open symbols of Fig. 3(b) are the T_r = 1000 runs of the two K = 4 units (`jacobi_K4_P6_Tr1000_n1e4`, `jacobi_K4_P4_Tr1000`), predicted with the ln ℓ fitted for T_r ≤ 300 (0.95 and −0.15).
- F: `decision_geometry.py` integrates λ(μ) up to the last grid point below the upper limit (grid step 0.025: −0.475 for the limit −0.457). The manuscript now uses the finer grid of `dg_fine` (step 0.0094) interpolated to each ramp's decision point: for K3 the median and 90th percentile of the decile slopes are 0.022 and 0.043 at T_r = 1000, and T_r·S agrees with Λ₅₀ and Λ₉₀ within 21% for T_r = 100, 300, 1000.
- G: see the rewritten conclusions in section G below.
- H: Table IV now lists all five ramp times; p_lowest is not monotonic in T_r for h_x = −0.002 (0.46 at T_r = 100, 0.42 at 300); the collapse on |h|/E_excess holds for T_r ≥ 100 (T_r = 10 lies 0.07–0.22 lower); the transition-state estimate is compared with the trajectories that cross a saddle (26–99% of all; deviation −0.10 at h_x = −0.02, T_r = 10); trajectories still in the central well when it disappears ("drained" in `m3_report.txt`) are 1–15% for |h_x| ≤ 0.01, T_r ≥ 100 and 18–78% for h_x = −0.05.
- New script `wada_M0M1\frozen_vs_ramp.py`: reads `dg_frozen.json` and `dg_ramp_summary.csv` and prints the frozen prediction T_r·S (grid-truncated and interpolated) against the measured Λ₅₀, Λ₉₀ for each ramp and decision criterion.
- `make_figures.py`: drawing functions renamed to the printed figure numbers; Fig. 2(d) has the K4P4 point at T_r = 1000; the open symbols of Fig. 3(b) are the T_r = 1000 runs of the two K = 4 units.
- 2026-12-08 (Sec. VIII, Sec. IX, Apps. A, C, D, F checked number by number): I — four diagnostic maxima are 7.7×10⁻¹² (edge), 3.0×10⁻⁹ (spectral edge), 6.22×10⁻⁵ (classical step), 0.00145 (readout). J — Eq. (D2) gives 0.018/0.026/0.034/0.044/0.059 (not …/0.035/0.046/0.061); the hard-entry "measured" values are the mean over T_r = 30, 100, 300 (T_r = 100 only at ħ = 10⁻³), 0.020/0.031/0.043/0.060/0.083 (0.084 was the T_r = 100 value at ħ = 0.02; Fig. 6(d) changed accordingly in `make_figures.py`). K — lines pooled: 8 (T_r = 10, ħ ≥ 2.5×10⁻³), 3 (T_r = 10 at smaller ħ, T_r = 5/15/20), 1 (T_r ≥ 30); L₁ = 0.01–0.03 holds only at T_r = 10 (0.05–0.18 for T_r ≥ 30 at ħ ≥ 2.5×10⁻³); f_unc slope 0.26 (TWA 0.29) from `qsb_pool_ramp3` (0.28/0.30 was the earlier `qsb_pool_ramp`); the junction-included plateau 0.55 is T_r = 5 only; the seven wave-equation ladder points are the five of Table VII plus T_r = 10, ħ = 1.6×10⁻³ (0.27/0.29) and T_r = 30, ħ = 10⁻³ (0.96/1.00); in the static unit f_allK does not follow W_v for the shallow readout (f_h = 0.1 gives 0.75, as high as ΔE = 0.3). L — the quantum excess grows with T_r until p_lowest saturates (ħ = 2.5×10⁻³, h_x = −0.01: 0.03/0.06/0.06/0.03); the vacuum packet starts at z = 0 also with a bias (minimum displaced by |h_x|/|μ₀| ≤ 0.01). M — for T_r ≥ 100 the last sign change lies 0.06–0.7 above p_c; α ≈ 0.2 at T_r = 1000 (fit of `ms_fe.json`). Repeated limitation sentences were removed from Sec. VIII, App. A, App. D and the conclusions. Later the same day: the edge absorber of the overnight wave runs collects at most 2×10⁻¹¹ (1 − resolved − left over the 150 rows of `qsb_all3\qsb_summary.csv`; the manuscript now says < 10⁻⁹); no wave or quantum study of Wada basins turned up in Crossref (1000 records from five queries, 40 with "Wada" in the title), arXiv (title/abstract) or OpenAlex (550 records with abstracts); the IX C references were checked against Crossref metadata (all volumes/pages agree; Kanao 2022 article number 153 added). `check_appendixA.py` repeats the two App. A checks; its output `check_appendixA.txt` replaces the earlier "~10⁻¹⁰" in App. A (see section O). Reruns of `review_channel.py` and `qsb_1d.py` reproduce `channel.csv` exactly and the 1-D delays to machine precision.
- 2026-12-08, later: sections renumbered (frozen pump → III A; old IV–VII → III–VI; quantum part → Sec. VII delay/transverse/bias and Sec. VIII wave packets; diagnostics → App. A), tables VI–IX permuted (qvac VI, qline VII, qladder VIII, qstatic IX), Eqs. (18) quantised TST and (19) T_c. Section and table references below use the new numbering; the dated notes above keep the numbering of their day.
- Follow-up runs of the same day (results in `wada_M0M1\`, log `paper1_followup_20261207.log`): `dg_fine` (frozen λ(μ) of K3 and K4P6 on 161 pump values, with `frozen_vs_ramp.txt`), `dg_K4P4_Tf400` (frozen K4P4 with integration time 400), `jacobi_K4_P6_Tr1000_n1e4` (K4P6, T_r = 1000 at Δt and Δt/2, n = 10⁴), `jacobi_K4_P4_Tr1000` (K4P4, T_r = 300, 1000 and 1000 at Δt/2, n = 4000). Their results are in sections E–G below.

Common model:
U = γ Re zᴷ + κ|z|ᴾ/P − μ(t)|z|²/2 − h·x, with μ(t) rising linearly from μ₀ = −1 to μ₁ = 0.5 over T_r, then held for T_hold = 200.
Defaults K = 3, γ = 0.5, κ = 1, P = 4. Readout "holes" are absorbing disks of radius f_h·d_k around the final minima (f_h = 0.3); a trajectory is assigned to the first hole it enters.
Initial families: origin (z = 0, momenta in a square [−L, L]² or a disk; the SB start), q-plane (position slices at fixed energy for a frozen pump), pplane (Rossetto's momentum plane for M0).

---

## A. Frozen-pump reference basins (Sec. III A, App. B; Tables X, XI; Fig. 7 = `fig7_static`)

**Question.** Without a changing pump, are the basins of M0 (κ = μ = 0, Rossetto's pp-wave scattering) and M1 (κ = 1, μ = 0.5, confined unit with readout holes) Wada, and what does this depend on?

**Data**
- `wada_M0M1\runs_v3\` (v0.3, **used in the paper**):
  - `v3_m0_K3_pplane_r1000_*`, `v3_m0_K5_pplane_r1000_*`: M0 reproduction;
  - `v3_m1_dE{0.01,0.3,1,3}_qplane_r600_*`: M1 energy slices;
  - `v3_m1_dE0.3_hf{0.1,0.15,0.2,0.3,0.45}_mask0.45_*`, `*_hf{0.1,0.45}_nomask_*`: readout depth on a common mask of 0.45 d_k;
  - `v3_m1_origin_p_L0.5_r1000_*`: SB start with a frozen pump;
  - per run: `*_metrics.json` (all numbers: W, W_verified, merging p99, α, ε\*, Δt/2 and DOP853 checks), `*_grid.npz` (labels and exit times), `*_basin.png`, `*_time.png`, `*_landscape.png`; `batch_v3_*.log`.
- `wada_M0M1\runs_v2\` (v0.2): resolution test `v2_m1b_dE{0.3,3}_qplane_r{800,1600}` (p99 vs resolution), energy scan `v2_m1_dE{0.01…3}_qplane_r600` (window), hole sizes `v2_m1_dE0.3_hf*`, `common_mask_hf0.45.csv/png`, `v2_m0_K{3,4,5}_pplane_r{1000,2000}`, `v2_m1_origin_p_L{0.5,3}` (with `*_rings.csv`).
- `wada_M0M1\runs_wada\` (v0.1, first batch; qmax = 7 underestimates W; superseded by v0.2/v0.3, kept for history).

**Run**
```
python run_batch.py --preset v3_gpu0 --backend torch --device cuda:0 --out runs_v3   # v3_holes + v3_verify (the preset also lists v3_m3, which left no results; bias was done with m3_quick, see H)
python run_batch.py --preset v2 --backend torch --device cuda:0 --out runs_v2        # v0.2 sub-presets v2_qconv / v2_res / v2_dEscan / v2_holes / v2_origin
python common_mask.py runs_v2 --pattern "v2_m1_dE0.3_hf*_metrics.json" --mask-frac 0.45   # read-only, seconds
python analyze_rings.py runs_v2 --pattern "*origin_p*_metrics.json"                       # read-only
python run_batch.py --summarize-only --out runs_v3        # rebuild SUMMARY.csv (already done by finalize_Paper1.ps1)
python make_figures.py --only 7 --png                     # re-plot fig7_static only
```
Single run: `python wada_sb.py --model m1 --K 3 --kappa 1 --mu 0.5 --dE 0.3 --family qplane --res 800 --backend torch --device cuda:0`.
A 600² grid with refinement takes a few minutes on a GPU.

**Figure.** Fig. 7 (`fig7_static.pdf`): (a) M0 K = 3 basins; (b)(c) M1 q-plane slices at ΔE = 0.3 and 3; (d) W_v vs ΔE and p99 vs resolution (values in (d) transcribed from Table X / text).

**Conclusions**
- M0, K = 3: W = 0.996, W_v = 0.995, Δt/2 agreement 0.998, DOP853 1.00, p99 = 4.0 px — reproduces Rossetto's Wada scattering; K = 5: W_v = 0.95.
- M1 is Wada only inside the energy window ΔE ≈ 0.02–0.5: at ΔE = 0.3, W_v = 0.995 and p99 = 3.1/3.0/3.1 px (600²/800²/1600², not growing with resolution); at ΔE = 3, W_v = 0.578 and p99 = 77/100/190 px (growing, not Wada); ΔE = 0.01 and 1 give W_v = 0.913 and 0.927.
- Readout depth: f_h = 0.1 gives more fractal boundaries (α_b = 0.63) but a smaller W_v (0.758); f_h = 0.3 and 0.45 give identical labels, 0.2 changes them → the operational "commitment radius" lies between 0.2 and 0.3 d_k (Table XI).
- With a frozen pump the SB start gives three smooth sectors for |p| ≲ 0.2: the intricate basins of the SB start are **created by the ramp**, not by the final landscape.

**Notes.** W_v is a lower bound that only accepts grid colours and colours confirmed at Δt/2; refined points are additionally spot-checked with DOP853. The readout holes are part of the problem definition, so results must be reported together with f_h.

---

## B. Rising pump: Wada basins and the exponential law (Sec. III.B–C; Table I; Fig. 2 = `fig2_ramp`)

**Question.** For the SB start (z = 0, L = 0.3, 600² momentum grid), how do the basins and the outcome-changing perturbation ε\*(f) vary with T_r?

**Data**
- `wada_M0M1\runs_v3\v3_m2_Tr{10,30,50,100,150,200,300}_origin_p_dt4e-3_*`, plus `Tr100_dt2e-3`, `Tr300_dt2e-3`, `Tr300_dt1e-3` (step-size checks; the T_r = 300 row of Table I uses Δt = 10⁻³).
  In `*_metrics.json`: `uncertainty.eps_f0p1 / eps_f0p01` (f(ε) at 23 points from 10⁻¹² to 0.1, 5×10⁴ pairs), `wada_grid.W_verified`, `alpha`; `*_track.png` tracks the landscape during the ramp.
- `wada_M0M1\runs_v3b\v3_m2_Tr{5,15,20}_*`: three extra ramp times for the Wada ladder (K).
- Independent 10⁴-trajectory ε\*: `jacobi_n1e4\jacobi_summary.csv` (see E).

**Run**
```
python run_batch.py --preset v3_gpu1 --backend torch --device cuda:1 --out runs_v3   # v3_m2; slowest is Tr300 at dt=1e-3, several hours in total
bash next_runs3.sh   # its wada_sb.py ... --out runs_v3b block makes Tr=5/15/20, then run_batch.py --summarize-only --out runs_v3b
python make_figures.py --only 2 --png                  # re-plot fig2_ramp only
```

**Figure.** Fig. 2 (`fig2_ramp.pdf`): (a)–(c) initial-momentum basins for T_r = 10, 100, 300; (d) ε\*(f) vs T_r (K = 3 at f = 0.1/0.01, the fit, the independent n = 10⁴ ensemble, and the two K = 4 cases; values transcribed from Tables I–III).

**Conclusions**
- W_v: 0.28 (T_r = 10) → 0.686 (30) → 0.96–0.99 (≥ 50); p99 = 1.4–2 px.
- **ln ε\*(0.1) = −4.67 − 0.0352 T_r (T_r ≥ 50, R² = 0.996)**; ln ε\*(0.01) has slope −0.052 (R² = 0.999); the independent 10⁴ ensemble gives −3.90, −4.97, −8.25, −15.06 (T_r = 10/30/100/300).
- Slower pumping makes each outcome exponentially more sensitive (against the intuition "adiabatic = deterministic"); the uncertainty exponent α_ε falls from 0.96 to 0.31.
- At T_r = 300, ε\* ~ 3×10⁻⁷ approaches the integration error: about 6% of individual pixel labels change between Δt = 2×10⁻³ and 10⁻³, but the statistics converge (W_v = 0.972/0.985/0.993; ε\* changes < 5%).

---

## C. When and where the decision is taken; first entry vs final capture (Sec. III.D, App. A)

**Data**
- `wada_M0M1\overnight\decision_geometry\`: `dg_ramp_summary.csv` (per case × T_r: quantiles of μ at exit, at the last sector change and at the last exit from the central cell, and Λ at these times), `dg_ramp_slopes.csv` (slopes of Λ quantiles vs T_r), `dg_ramp_traj_*.npz` (per trajectory), `dg_report.txt`, `dg_ramp.png`.
- `wada_M0M1\runs_v2\m2_K3_Tr100_holesAfterRamp_*`: holes opened only after the ramp (same-label test).
- `wada_M0M1\review_validation\B_capture\` (Δt = 0.004), `B_capture_half\` (0.002), `B_capture_quarter\` (0.001, T_r = 200/300): non-absorbing long hold, T_hold = 2000 (`capture.csv/json`, `capture_Tr*.npz`); `B_adaptive\`: three counterexamples confirmed with adaptive DOP853 (`adaptive.json`, `counterexample_*.npz`); `figures\capture_counterexample.png`.

**Run**
```
python decision_geometry.py --mode both --workers 120 --out overnight/decision_geometry   # default cases K3 K4P6 K4P4, T_r 10 30 100 300 1000, n=10000; ~3-4 min on 144 CPU cores
python review_capture.py --n 2000 --threads 4 --dt 0.004 --out review_validation/B_capture
python review_capture.py --n 2000 --threads 4 --dt 0.002 --out review_validation/B_capture_half
python review_capture.py --n 2000 --threads 4 --dt 0.001 --T-ramp 200 300 --out review_validation/B_capture_quarter
python review_capture_adaptive.py
```

**Conclusions**
- Slow ramps leave the central region at μ ≈ −0.4, **before the pump crosses zero** (median exit times 0.90, 0.56, 0.46, 0.41 T_r for T_r = 10/30/100/300). The outer wells already exist and the barriers are only ~0.003–0.012: this is escape over shrinking barriers, not the bifurcation at μ = 0.
- The last sector change occurs at μ = −0.44, −0.44, −0.42, −0.45, −0.46 (T_r = 10/30/100/300/1000), almost independent of the ramp; the sector at readout always equals the absorbing label.
- Sensitivity is acquired before the decision: for T_r ≥ 100 the slope of Λ₉₀ at the decision (0.0359) equals that at the exit (0.0358) and that of −ln ε\* (0.034). At T_r = 10 most stretching (Λ₉₀ = 5.1 at exit vs 1.4 at the decision) happens afterwards inside a well and does not affect the outcome. Λ₉₀ at exit = 8.8, 16.0, 41.1 (T_r = 100/300/1000), so the law extrapolates to ln ε\*(0.1) ≈ −40 at T_r = 1000.
- Opening the holes only after the ramp gives the same labels at T_r = 100.
- Non-absorbing audit: for T_r ≥ 50 all 2000 sampled states end the ramp with E < U_s,final = −0.00708753 (smallest margin 0.1266, hold-energy error < 4.9×10⁻⁶), so energy conservation forbids later inter-well transfer; at T_r = 10 and 30, 188/2000 and 2/2000 are above the saddle and some switch during the hold. A few trajectories switch wells during the ramp after first hole entry; three counterexamples at T_r = 200 (index 125) and 300 (1112, 1722) are confirmed with DOP853 (rtol 10⁻¹⁰/10⁻¹²).
  → **First entry is a well-defined operational readout, not an unconditional certificate of capture.** Verlet counts of such events depend on the step size and are not a converged recrossing probability.

---

## D. Hénon–Heiles mapping and adiabatic crossing (Sec. II.E, App. D)

**Data.** `wada_M0M1\overnight\adiabatic_K3\` (`adiabatic_report.txt`, `adiabatic_table.csv`, `adiabatic.json`, `adiabatic.png`), plus `adiabatic_K4P6`, `adiabatic_K4P4`, `adiabatic_K3_hx-0.01`.

**Run** (CPU, ~1 min each, frozen landscapes only)
```
python adiabatic_decision.py --out overnight/adiabatic_K3
python adiabatic_decision.py --K 4 --P 6 --gamma 0.375 --out overnight/adiabatic_K4P6
python adiabatic_decision.py --K 4 --P 4 --gamma 0.15 --out overnight/adiabatic_K4P4
python adiabatic_decision.py --hx -0.01 --out overnight/adiabatic_K3_hx-0.01
```

**Conclusions**
- For small |z| and μ < 0 the K = 3 unit rescales to the (rotated) Hénon–Heiles potential plus a quartic correction that vanishes as μ → 0⁻; the scaled saddle energy E_HH = 0.1707, 0.1689, 0.1678 (μ = −0.035, −0.020, −0.010) → 1/6.
- The outer wells appear at μ ≈ −0.56. For the SB start (square, L = 0.3) the adiabatic crossing μ_cross has median −0.528 (10–90%: −0.56 to −0.32), with phase volume conserved to better than 1%; the HH closed form (−0.683) overestimates |μ_cross| because of the quartic term.
- Quantum-vacuum crossing points (App. D): for ħ = 0.01/0.005/0.0025/0.001/10⁻⁴ the full landscape gives −0.383/−0.301/−0.234/−0.166/−0.068, the HH closed form −0.449/−0.340/−0.258/−0.179/−0.071.

---

## E. Geodesic deviation (Jacobi fields) predicts the sensitivity (Sec. IV.A–C; Table II; Fig. 3 = `fig3_jacobi`)

**Question.** Integrating the Jacobi equation ξ'' = −Hess U ξ along each trajectory gives the stretching Λ = ln‖δ(t_exit)‖/‖δ(0)‖. Does the flip probability depend only on x = Λ + ln ε? Can one length ℓ predict ε\* via ln ε\*(f) ≃ ln ℓ − Λ₁₋f?

**Data**
- `wada_M0M1\jacobi_quick\`: first pass, n = 2000, 8 configurations (γ = 0.5 × T_r 10/30/100/300; γ = 0.35/0.7 × 30/100).
- `wada_M0M1\jacobi_n1e4\`: **source of Table II**, n = 10⁴, incl. T_r = 300 at Δt/2; `jacobi_summary.csv`, `jacobi_collapse.csv`, `jacobi_fe.json`, `jacobi_report.txt`, `jacobi_quick.png`.
- `wada_M0M1\jacobi_K4_P6\`, `jacobi_K4_P4\` (n = 2000), `jacobi_K4_P6_n1e4\`, `jacobi_K4_P4_n1e4\` (n = 10⁴), `jacobi_K4_P6_Tr1000\` (n = 4000; T_r = 300/1000 and 1000 at Δt/2; superseded by the next run), `jacobi_K4_P6_Tr1000_n1e4\` (n = 10⁴; T_r = 1000 at Δt and Δt/2), `jacobi_K4_P4_Tr1000\` (n = 4000; T_r = 300/1000 and 1000 at Δt/2).
- Full-curve holdouts (historical, n = 2000): `review_validation\A_cross_gamma\`, `A_K4_raw\` (with per-trajectory caches `jacobi_config_*.npz`), `A_complete_cross\`, `A_time_holdout\`.
- Full-curve holdouts (**used in the paper**; 3 independent seeds × n = 10⁴ × 14 configurations = 42 jobs): `night_results\jacobi_holdouts.csv` (per row: seed, configuration, training/held-out role, predicted and measured ln ε\*, resampling interval), `night_results\analysis.json`; raw per-trajectory caches in `night_results\jobs\`.

**Run**
```
python jacobi_quick.py --out jacobi_quick                                                   # 96 CPU tasks, minutes
python jacobi_quick.py --n 10000 --configs 0.5:10 0.5:30 0.5:100 0.5:300 0.5:300:0.002 0.35:30 0.35:100 0.7:30 0.7:100 --out jacobi_n1e4
# K=4 (n=1e4): --K 4 --P 6 with --configs 0.375:10 0.375:30 0.375:100 0.375:300 0.375:300:0.002;
#              --K 4 --P 4 with --configs 0.15:10 0.15:30 0.15:100 0.15:300 0.15:300:0.002 (γ is given in configs as gamma:Tr[:dt], matching each jacobi_report.txt)
python jacobi_quick.py --K 4 --P 6 --n 4000 --configs 0.375:300 0.375:1000 0.375:1000:0.002 --eps-min 1e-12 --eps-max 0.1 --eps-n 12 --out jacobi_K4_P6_Tr1000
# review A (n=2000, historical) and refit-only (no integration):
python jacobi_quick.py --load-results review_validation/A_cross_gamma review_validation/A_K4_raw --fit-configs 3:4:0.5:10 3:4:0.5:30 3:4:0.5:100 3:4:0.5:300 --out review_validation/A_complete_cross --no-plot
python jacobi_quick.py --load-results review_validation/A_cross_gamma --fit-configs 0.5:10 0.5:30 0.5:50 0.5:100 --out review_validation/A_time_holdout --no-plot
# overnight large-sample audit (same batch as I, CPU part):
python -u night_run.py --cpus 120 --gpus 0 1 --hours 8 --out night_results
python night_collect.py --out night_results --bootstrap 200    # re-summarise only (200 = resamples used in the paper)
python make_figures.py --only 3 --png                          # re-plot fig3_jacobi only
```
(The exact K = 4, n = 10⁴ command lines were not saved separately; the comment above reconstructs them from the report parameters. All review-A commands are in `review_validation\REPRODUCE.md`.)

**Figure.** Fig. 3 (`fig3_jacobi.pdf`): (a) collapse of the flip probability against x = Λ + ln ε (saturating at 1 − 1/K); (b) measured ln ε\*(0.1) vs the one-parameter prediction (open symbols: the two K = 4 units at T_r = 1000, Δt and Δt/2, predicted with the ln ℓ of the T_r ≤ 300 fit; band ±0.7).

**Conclusions**
- Collapse: the spread of x₅₀ across configurations is only 0.13–0.14 of the spread of ln ε\* (K = 3: 0.14; K4P6: 0.10; K4P4: 0.12).
- One-length prediction: fitting all configurations gives ln ℓ = 0.80 (n = 10⁴); over 11 e-folds the largest error is 0.61 (n = 2000) / 0.70 (n = 10⁴), i.e. about a factor of two.
- f = 0.1-only holdout: calibrating on the four γ = 0.5 ramps (ln ℓ = 0.97) predicts γ = 0.35, 0.7 with errors 0.33–0.83 and K4P6 (n = 10⁴) with errors 0.01 at T_r = 300 and 0.54 at T_r = 1000 (0.05 and 0.50 with Δt/2). Errors have a systematic sign: ℓ depends weakly on γ and is not universal.
- **Full-curve holdouts (main result, night_results)**: training on K = 3, γ = 0.5, T_r = 10/30/100/300 gives ln ℓ = 0.95/1.00/0.95 (three seeds). Without recalibration the largest absolute error is 0.761 (**factor 2.14**) for γ = 0.35/0.7 and 0.457 (**1.58**) for K4P6 at T_r = 100/300/1000; training only on T_r = 10/30/50/100 predicts 150/200/300 with largest error 0.492 (**1.64**).
- The curvature integral I_tot agrees with Λ₅₀ within 15% (per-trajectory Spearman 0.75–0.82); the Weyl share rises from 0.89 (T_r = 10, exit at μ = +0.34) to 1.00 (T_r = 300, μ = −0.39).
- The Λ₉₀ slope (16.18 − 8.85)/200 = 0.037 matches the 0.035 of the exponential law.
- At K = 3, T_r = 1000 the predicted ε\* is below double-precision resolution; **no** direct flip experiment is made there.

**Version note.** Review A (n = 2000) gave factors 2.31/1.72/1.49; these are superseded by the three-seed large-sample values 2.14/1.64/1.58 from night_results (both recorded in `archive\review_and_handover_notes\external_review_validation_2026-10-31.md`).

---

## F. Frozen landscapes explain the growth rate (Sec. IV.D)

**Data.** `wada_M0M1\overnight\decision_geometry\dg_frozen_K3.csv`, `dg_frozen_K4P6.csv`, `dg_frozen_K4P4.csv`, `dg_frozen.json` (λ(μ), predicted slopes per energy decile, phase-volume check), `dg_frozen.png`, `dg_rs_table_*.npz` (41 pump values, step 0.025). `wada_M0M1\dg_fine\`: the same for K3 and K4P6 on 161 pump values (step 0.0094), **source of the frozen-landscape numbers of the manuscript**; `dg_fine\frozen_vs_ramp.txt` lists T_r·S against Λ₅₀, Λ₉₀ for every ramp and decision criterion.

**Run.** Same `decision_geometry.py --mode both` as in C (frozen part: frozen dynamics with tangent vectors on microcanonical ensembles at each μ, energy carried by the adiabatic law dE/dμ = −⟨|z|²⟩/2, prediction dΛ/dT_r = (1/Δμ)∫λ(μ)dμ). Fine grid and comparison:
```
python decision_geometry.py --mode both --cases K3 K4P6 --n-mu 161 --out dg_fine    # 173 s on the 144-core server
python frozen_vs_ramp.py dg_fine                                                    # re-summarise only
```

**Conclusions**
- λ(μ) ≈ 0.01 while the central well is regular, rises to 0.2–0.3 as the energy approaches the saddle (the chaotic HH band), and falls after the crossing.
- Integrating up to the decision point measured in each slow ramp (last exit from the central cell: μ = −0.38, −0.43, −0.46 for T_r = 100, 300, 1000; `dg_fine`, interpolated), the ten energy deciles at T_r = 1000 give predicted slopes 0.002–0.052 with median 0.022 and 90th percentile 0.043, against Λ₅₀/T_r = 0.019 and Λ₉₀/T_r = 0.039. T_r·S is 3.5/7.8/21.9 (median) against Λ₅₀ = 2.9/7.1/18.5 and 5.8/14.3/43.1 (90th percentile) against Λ₉₀ = 6.6/14.1/39.2 → **given the decision point, the frozen landscape swept adiabatically gives the accumulated stretching within 21%.** (On the 41-point grid the truncated integral gave 0.019 and 0.040.)
- Using instead the crossing point predicted by the adiabatic invariant (no trajectory information) gives median 0.012 and 90th percentile 0.024 (`dg_fine`), **about 30% below** the measured slopes of Λ₅₀ and Λ₉₀ (0.017, 0.036) — an a-priori estimate within 30%, not a parameter-free prediction of the whole process.

---

## G. First- vs second-order decisions (K = 4) and the slowing of the K4P6 growth (Sec. V; Table III; App. E)

**Data.** `jacobi_n1e4` (K3), `jacobi_K4_P6_n1e4` (K = 4, P = 6, γ = 0.375, first order), `jacobi_K4_P4_n1e4` (K = 4, P = 4, γ = 0.15, second order), `jacobi_K4_P6_Tr1000_n1e4`, `jacobi_K4_P4_Tr1000` (T_r = 1000), `overnight\decision_geometry` (decision times and frozen predictions for all three cases), `dg_fine\` (fine pump grid, K3 and K4P6), `dg_K4P4_Tf400\` (frozen K4P4 with integration time 400), `dg_L0\` (L = 0 ensemble and energy-checkpoint diagnostics: `dg_report.txt`, `dg_frozen_*.csv`, `dg_ramp_*`); notes written at the time: `wada_M0M1\dg_L0_results.md`, `wada_M0M1\k4p6_Tr1000_and_1d_results.md` (in Chinese).

**Run**
```
python decision_geometry.py --mode both --cases K4P6 K3 --frozen-L0 --energy-checkpoints -0.8 -0.6 -0.45 -0.3 -0.2 --out dg_L0   # 141 s on 144 cores
python decision_geometry.py --mode frozen --cases K4P4 --T-frozen 400 --out dg_K4P4_Tf400                                      # 19 s
python jacobi_quick.py --K 4 --P 6 --n 10000 --configs 0.375:1000 0.375:1000:0.002 --eps-min 1e-12 --eps-max 0.1 --eps-n 12 --out jacobi_K4_P6_Tr1000_n1e4   # 141 s
python jacobi_quick.py --K 4 --P 4 --n 4000 --configs 0.15:300 0.15:1000 0.15:1000:0.002 --eps-min 1e-13 --eps-max 0.1 --eps-n 13 --out jacobi_K4_P4_Tr1000   # 100 s
```
(Others as in E and F.)

**Conclusions**
- Prediction confirmed: in the second-order case every ramp reaches its exit at μ > 0 (μ_exit → +0.25), and for T_r ≥ 100 the last sector change is also at μ > 0 (+0.04 to +0.11; at T_r = 10 and 30 it is the last passage through the origin, at μ = −0.44 and −0.14, with Λ₉₀ ≤ 1.8). The first-order K4P6 case decides at μ < 0 for slow ramps, like K = 3.
- **Exponential sensitivity appears in all three cases**, so it does not need a first-order transition. Between T_r = 100 and 300 the slopes of ln ε\* are −0.034 (K3), −0.016 (K4P6), −0.017 (K4P4); within one unit the slope changes with γ (K4P4, T_r = 30 → 100, n = 2000: −0.018/−0.020/−0.031 for γ = 0.1/0.15/0.2). The factor 2 between K3 and K4P6: the peak frozen rates are similar (0.31 vs 0.28), but the median energy class of K3 enters the chaotic band near μ = −0.6 and has reached the peak rate (0.24–0.27) when it decides at μ = −0.46, whereas that of K4P6 enters near μ = −0.28 and decides at μ = −0.19 with the rate at 0.11–0.15, half to two thirds of its peak (`dg_fine`).
- Table III (n = 10⁴): μ_exit and ln ε\* (T_r = 10/30/100/300) — K3: +0.35/−0.16/−0.31/−0.39 and −3.9/−5.0/−8.2/−15.1; K4P6: +0.34/+0.17/−0.05/−0.13 and −3.1/−4.7/−6.7/−10.0; K4P4: +0.50/+0.36/+0.28/+0.25 and −3.2/−4.3/−5.6/−9.0. Weyl share 0.89–1.00, 0.81–0.99, 0.66–0.87; it is lowest in the second-order case, where the origin destabilises through Hess U(0) = −μ𝟙 (pure Ricci).
- K4P4: the frozen integral stops at μ = 0 and depends on the integration time (median class 0.0085 with T_frozen = 200, 0.0063 with 400, `dg_K4P4_Tf400`): the stretching in the regular central well is not exponential. The stretching accumulated up to μ = 0 grows more slowly than linearly (median Λ at μ = 0: 1.7, 2.8, 4.2 for T_r = 100/300/1000; `lam_cell` in `dg_ramp_summary.csv`); the linear growth of Λ₉₀ (slope 0.017 between T_r = 100 and 1000) builds up after the bifurcation. The unit keeps its slope up to T_r = 1000: ln ε\* = −19.9 (−20.5 at Δt/2; n = 4000), slope 0.016 between T_r = 300 and 1000 against 0.017 between 100 and 300; Eq. (12) with ln ℓ = −0.15 predicts it with error 0.44 (0.15 at Δt/2).
- K4P6: the growth slows at long ramps: ln ε\*(0.1) = −10.0 (T_r = 300), −16.2 (1000; −16.3 at Δt/2; n = 10⁴), slope 0.009, matching Λ₉₀ (0.010); Eq. (12) with the ln ℓ = 0.95 of the T_r ≤ 300 fit predicts the T_r = 1000 value with error 0.56 (0.52 at Δt/2). The decision point (last exit from the central cell) moves from μ = −0.13 to −0.16 to −0.19 for T_r = 100/300/1000, but K3 moves as much (−0.38, −0.43, −0.46) with a constant slope. The frozen rate of the median class falls from 0.018 (to μ = −0.13) to 0.012 (to −0.19) (`dg_fine`); matched as for K3 (median class with Λ₅₀, 90th percentile with Λ₉₀), T_r·S is 1.8/3.7 at T_r = 100 (measured 2.0/4.2), 4.4/9.7 at 300 (3.5/7.7) and 11.8/27.9 at 1000 (6.5/14.6). **The frozen estimate agrees within 14% at T_r = 100 and exceeds the measured stretching by 25% at T_r = 300 and by a factor 1.8–1.9 at T_r = 1000 (K3: within 21% throughout); this is not explained.**
- dg_L0 excludes two alternative explanations: an L = 0 ensemble lowers the K4P6 prediction by only 13% (K3: 4%); for T_r ≥ 300 the median energy of the ramped trajectories follows the adiabatic law to 1% while nearly all are in the central cell (μ ≤ −0.45), and falls below it afterwards only because energetic trajectories leave first.
- Increasing n from 2000 to 10⁴ and halving Δt at T_r = 300 change ln ε\* of the two K = 4 units by at most 0.14 and 0.02.

---

## H. Bias: statistical but favourable selection (Sec. VI; Table IV)

**Data**
- `wada_M0M1\m3_quick\`: `m3_report.txt`, `m3_summary.csv`, `m3_saddle_table.json` (saddle energies and transverse frequencies on a μ grid), `m3_quick.png`. h_x = 0, −0.002, −0.005, −0.01, −0.02, −0.05 × T_r = 10/30/100/300/1000, 4000 trajectories each (momentum disk |p| < 0.3), Δt/2 for the two slowest ramps.
- `wada_M0M1\qtst_eval\qtst_partA.csv`, `qtst_report.txt` (Part A: per-trajectory transition-state flux at each trajectory's own crossing energy; low- vs high-Λ halves).

**Run**
```
python m3_quick.py --out m3_quick            # ~170 CPU tasks
python qtst_eval.py --out qtst_eval          # Parts A + B (B needs overnight\qsb_vac_*\qsb_summary.csv and m3_quick\m3_saddle_table.json)
```

**Conclusions**
- The probability of the deepest well rises with T_r even for fields three orders of magnitude smaller than the well depth: for h_x = −0.002/−0.005/−0.01/−0.02/−0.05, p_lowest = 0.35/0.39/0.45/0.62/0.87 at T_r = 10 and 0.465/0.61/0.77/0.93/1.00 at T_r = 1000; at h_x = 0 it is 0.324–0.340 (symmetry check). Individual sensitivity keeps growing (median Λ from 3 to 17.5). **Chaos turns a deterministic choice into a statistical one, and the statistics favour the deepest well more as the ramp slows.**
- The mechanism is local to the decision window: the bias competes with the excess energy E_excess above the lowest crossed saddle, not with the well depth; the data collapse on |h|/E_excess (0.5/1/1.6/2.5/>4 → 0.45/0.58/0.76/0.92/≈1).
- The parameter-free transition-state estimate p_k ∝ max(0, E − U_s,k)/ν_k reproduces trend and magnitude with a systematic overestimate of ≈ 0.03 (range −0.04 to +0.075). For T_r ≥ 100 the first crossed saddle leads to the final well in 97–99% of cases (90–94% at T_r = 10), so recrossing is not the cause.
- The less-stretched half selects the deepest well more often (h_x = −0.01: 0.79 vs 0.50 at T_r = 300; 0.93 vs 0.58 at T_r = 1000) but also crosses with less energy; the TST evaluated with each trajectory's own crossing energy reproduces the gap (0.85 vs 0.57; 0.95 vs 0.67), and over nine combinations the predicted gap is within 0.07 of the measured one → Λ and selection are correlated through the crossing energy, not through a regular/chaotic split.

---

## I. Matched quantum delay and transverse-curvature intervention (Sec. VII.C–E, App. A; Table V; Fig. 4 = `fig4_matched_delay`) — second main result

**Question.** The quantised unit (Schrödinger equation on the same pp-wave, split-operator FFT, holes replaced by a complex absorbing potential −iW₀(1 − d²/R_k²)², W₀ = 0.5): does the vacuum packet decide later than a classical Wigner ensemble? Is the difference a detector mismatch? Does it depend on the transverse saddle curvature?

**Key design.** The classical reference records two readouts on the same Wigner sample: hard (first hole entry) and **soft** (weight ẇ = −2W(x)w/ħ with the same W as the wave). Decision time = pump value at which cumulative hole absorption reaches 1/2 of the initial probability; δμ_dec = μ^Q − μ^{TWA,soft}.

**Data** (`wada_M0M1\night_results\`, 1278/1278 jobs: 84 wave functions, 1152 classical shards = 72 groups × 16 × 4096 trajectories, 42 Jacobi jobs; 120 CPUs + 2 GH200, about 1.14 h)
- `REPORT.md` (results report, in Chinese), `overview.png/pdf`;
- `quantum_summary.csv`: per quantum job δμ (soft/hard), 95% intervals, central-region depletion readout, quality flags;
- `transverse_interventions.csv`: difference-in-differences D_η for η = 0.05/0.1 with sampling intervals; `transverse_diagnostics.csv`: transverse energy and net flux in saddle windows (descriptive);
- `convergence.csv` (36 numerical/readout contrasts), `richardson.csv` (convergence orders), `classical_dt_refinement.csv`;
- `analysis.json` (all results and exponent fits, structured), `manifest.json` (job plan), `STATUS.json/txt`, `cpu_allocation.json`, `last_preflight.json`, `jobs\` (raw measurements and per-trajectory caches), `specs\`, `logs\`.

**Code.** `night_run.py` (scheduler), `night_plan.py` (job list), `night_quantum.py` (wave equation + transverse potential ΔU_η), `night_classical.py` (hard/soft TWA shards), `night_worker.py`, `night_common.py`, `night_statistics.py` (paired bootstrap), `night_collect.py` (summary), `pack_results.py`, `test_night.py`, `test_collection.py`, `start_night.sh`, `run_slurm.sh`, `requirements-cpu.txt`; reuses `qsb_wave.py`, `wada_sb.py`, `jacobi_quick.py`. Design notes: `wada_M0M1\README_night_validation.md` (in Chinese).

**Run**
```
python -m pip install -r requirements-cpu.txt          # does not replace an existing CUDA PyTorch
python night_run.py --plan-only --cpus 120 --gpus 0 1 --out plan_preview     # list the jobs only
python -u night_run.py --cpus 120 --gpus 0 1 --hours 8 --out night_results   # production (or nohup bash start_night.sh / sbatch run_slurm.sh)
python -u night_run.py --cpus 120 --gpus 0 1 --hours 8 --out night_results --resume
python night_collect.py --out night_results --bootstrap 200                  # re-summarise only (paper uses 200 paired resamples)
cd ..\paper ; python build_submission_figures.py                            # re-plot fig4_matched_delay (reads ..\wada_M0M1\night_results, writes provenance.json)
```

**Figure.** Fig. 4 (`fig4_matched_delay.pdf`): (a) δμ(ħ) on the six common ħ values for T_r = 30/100/300 (error bars: pointwise 95% TWA-sampling intervals); (b) D_η of the transverse intervention at T_r = 300 (η = 0.05, 0.1; open markers: hole absorption removed, central-probability half-depletion in r < 0.4). Job IDs and input SHA256 are in `paper\figs\fig4_matched_delay.provenance.json`.

**Conclusions**
- δμ_dec > 0 in every completed baseline run. Table V (65536 trajectories per reference), ħ = 0.001…0.02: T_r = 30: 0.01587–0.08299; T_r = 100: 0.02071–0.08148; T_r = 300: 0.02244–0.07034.
- Fitting δμ = Aħ^β on the six common points: **β = 0.549, 0.456, 0.385** (T_r = 30/100/300); on all available points 0.549/0.458/0.389 with TWA-bootstrap 95% intervals [0.530, 0.565], [0.452, 0.464], [0.386, 0.393]. → Neither a universal square-root law nor ramp-independent; finite-range effective exponents.
- Numerics: all 84 wave runs pass diagnostics (probability-budget error ≤ 1.3×10⁻¹⁰, edge absorption 7.7×10⁻¹², spectral-edge fraction 3.0×10⁻⁹, exit-symmetry deviation 4.8×10⁻⁷); convergence orders 1.999/1.999/2.002 for Δt = 0.004/0.002/0.001; all 36 contrasts below the predeclared tolerance max(0.002, 0.05|δμ₀|); largest change from numerical refinement 1.33×10⁻⁷, from halving the classical step 6.22×10⁻⁵; largest readout contrast 0.00145.
- Transverse intervention ΔU_η = (η/2)[Im z³]²/(r⁴ + a⁴), a = 0.25: keeps the potential on escape and ridge rays, saddle positions, barriers and the origin frequency, and only raises the saddle's stable curvature by 9ηr_s⁴/(r_s⁴ + a⁴). **23/23 matched comparisons give D_η > 0 with pointwise 95% intervals excluding 0.** ħ = 0.005, T_r = 300: baseline 0.04234 → 0.04713 (η = 0.05), 0.05233 (η = 0.1); increments 0.00479 [0.00431, 0.00529] and 0.00999 [0.00924, 0.01059]; unchanged under half time step and doubled absorber; the no-hole central-depletion readout gives 0.00492 and 0.01024.
- Interpretive limits: supports a **transverse-channel contribution** beyond a change of radial barrier; the intervention also changes classical angular transport, is not a pure Weyl intervention, and does not isolate zero-point energy as the unique mechanism; the 23 comparisons share configurations and are not 23 independent physical points; intervals include only TWA sampling error.

---

## J. Channel energy budget and 1-D control (Sec. VII.E, App. D; Fig. 6(d))

**Data**
- `wada_M0M1\review_validation\C_channel\`: `channel.json`, `channel.csv`, `channel_comparison.png/pdf` (four budgets: HH harmonic, quartic barrier only, quartic barrier + transverse frequency, full central phase volume).
- `wada_M0M1\qsb_1d\`: `qsb_1d_report.txt`, `qsb_1d_summary.csv`, `qsb_1d.png` (radial cut along the escape direction, ħ = 0.02…5×10⁻⁴ × T_r = 30/100/300, 2×10⁴ TWA trajectories).
- `wada_M0M1\qsb_1d_matched\`: the same 18 runs with `qsb_1d.py` v0.2 (2026-12-09), which adds the matched reference (the Wigner trajectories are absorbed by the same absorber as the wave; decision at an absorbed probability of one half). Its v0.1 columns are identical to those of `qsb_1d\`. Notes: `wada_M0M1\qsb_1d_matched_results.md`.
- 2-D delays with the older hard-entry reference (points of Fig. 6(d)): `overnight\qsb_all3\` (VACUUM block, `qsb_fits.json`).

**Run**
```
python review_channel.py --out review_validation/C_channel ; python test_review_validation.py
python qsb_1d.py --hbar 0.02 0.01 0.005 0.0025 0.001 0.0005 --out qsb_1d
python qsb_1d.py --hbar 0.02 0.01 0.005 0.0025 0.001 0.0005 --T-ramp 30 100 300 --out qsb_1d_matched   # v0.2: adds the matched reference
python make_figures.py --only 6     # the Fig. 6(d) values are written in make_figures.py (transcribed from the reports above)
```

**Conclusions**
- The parameter-free channel estimate δμ ≃ 0.099(54γ²ħ)^{2/5} gives the sign and size (0.018–0.059 vs the earlier hard-entry measurements 0.020–0.083, means over T_r = 30–300). Full-landscape continuations give effective exponents 0.4235 (barrier + transverse frequency) and 0.4225 (phase volume); replacing only the quartic barrier lowers it to 0.298. None explains the ramp dependence of β. Numerical errors (angular points doubled: < 1.2×10⁻¹²; Cartesian check 0.044%) are negligible; the discrepancy is in the energy budget itself.
- The 1-D control has no transverse channel and the delay **reverses sign**, as predicted: at T_r = 300, δμ = −0.062, −0.051, −0.037, −0.026, −0.015, −0.0095 (ħ = 0.02…5×10⁻⁴), against the 1-D estimate −0.061…−0.014. The T_r = 30/100 rows are unusable because the 1-D cut has an extra shallow well on the ridge side where part of the packet stays.
- With the matched reference the 1-D shift is negative in all 18 runs; at T_r = 300, δμ = −0.064, −0.052, −0.039, −0.028, −0.019, −0.015 (ħ = 0.02…5×10⁻⁴). The sign reversal does not depend on the readout.
- The 1-D cut is not an exact reduction of the 2-D dynamics; neither the sign reversal nor the budget is by itself a complete causal explanation.

**Version note.** `k4p6_Tr1000_and_1d_results.md` stated at the time that "δμ = 0.61√ħ comes from the transverse zero-point energy at the saddle"; this was downgraded by night_results (matched soft reference, ramp-dependent exponents) to a finite-range description. The paper now only claims a transverse-channel contribution.

---

## K. Finite resolution: from classical basins to wave packets (Sec. VIII; Tables VII, VIII, IX; Fig. 5 = `fig5_ladder`; Fig. 6(a–c))

**Question.** How does a coherent packet of width √(ħ/2) placed on a fractal/Wada boundary distribute over the K exits, and how does this relate to the classical ε\* and W_v?

**Observables.** f_unc (fraction of undecided packets, max_k P_k < 0.9), f_allK (among them, fraction with all three P_k > 0.05), H (outcome entropy), L₁ (distance between quantum and TWA distributions). 41 packets per line, |s| ≤ 0.3.

**Data** (`wada_M0M1\overnight\`; TWA here is the older hard-entry reference)
- Ramped unit, lines: `qsb_line_h{0.02,0.01,0.005,0.0025,0.001,0.0005}_Tr{10,30,100,300}*`; direction statistics `qsb_dir_Tr10_phi*`; ladder points `qsb_lad_Tr{5,10,15,20}_h*_phi*`; convergence `qsb_conv_*` (Δt/2, larger grid).
- Static unit: `qsb_static_dE{0.3,3}_h{0.005,0.01}`, `_hf0.1_` (shallow readout), `_phi*` (more lines), `_W0*` (absorber strength).
- Summaries: `qsb_all3\` (**final merge**: `qsb_report.txt`, `qsb_summary.csv`, `qsb_fits.json`, `qsb_line_summary.png`, `qsb_vacuum_summary.png`; `qsb_all`, `qsb_all2` are earlier merges); pooled over directions with bootstrap: `qsb_pool_ramp3\`, `qsb_pool_static3\` (`pool_report.txt`, `pool_pooled.csv`, `pool_lines.csv`; `qsb_pool_ramp`, `qsb_pool_static` earlier).
- TWA maps: `twa_map2a\` (T_r = 5/10/50), `twa_map2b\` (T_r = 15/20/30), each 8 ħ values (10⁻⁴…0.02) × 8 directions (`twa_map_pooled.csv` is the input of Fig. 5); `twa_map\` is an earlier map.
- Classical W_v, ε\*: `runs_v3`, `runs_v3b` (T_r = 5/15/20).
- Scheduling records: `OVERNIGHT_STATUS.txt`, `GPU_QUEUE.txt`, `logs\ logs2\ logs3\`, `smoke\`.

**Run**
```
python overnight.py                 # batch 1 (30 Oct): line/vac/static/conv + CPU adiabatic, decision_geometry; ends with qsb_collect -> overnight\qsb_all
bash next_runs.sh  ; bash next_runs.sh collect     # batch 2: direction statistics, dt/2, static lines, vac hbar=0.02/0.001 -> qsb_all2, qsb_pool_ramp/static
bash next_runs3.sh                                  # batch 3: Wada ladder qsb_lad_*, runs_v3b, W0 controls, twa_map, hbar=5e-4 lines -> qsb_all3, qsb_pool_ramp3/static3
python qsb_twa_map.py --T-ramp 5 10 50 --hbar 0.02 0.01 0.005 0.0025 0.001 0.0005 0.00025 0.0001 --phi 0.05 0.12 0.19 0.26 0.3 0.33 0.40 0.47 --device cuda:0 --out overnight/twa_map2a
python qsb_twa_map.py --T-ramp 15 20 30 (other options as above) --out overnight/twa_map2b
python qsb_collect.py "overnight/qsb_line_*" "overnight/qsb_dir_*" "overnight/qsb_lad_*" "overnight/qsb_vac_*" "overnight/qsb_static_*" "overnight/qsb_conv_*" --out overnight/qsb_all3   # read-only merge
python qsb_pool.py "overnight/qsb_line_*" "overnight/qsb_dir_*" "overnight/qsb_lad_*" "overnight/qsb_conv_*" --out overnight/qsb_pool_ramp3
python make_figures.py --only 5 6 --png
```
Single line example: `python qsb_wave.py --mode line --hbar 0.0025 --T-ramp 10 --device cuda:0 --out overnight/qsb_line_h0.0025_Tr10` (grid N ≈ 2L_box p_max/πħ; 2336² at ħ = 0.0025).

**Figures**
- Fig. 5 (`fig5_ladder.pdf`): (a) junction-excluded f_allK vs ħ for six ramps (dashed: junction included); (b) f_allK at ħ = 10⁻⁴ vs the classical W_v (open diamonds: full wave equation). Input `twa_map2a/2b\twa_map_pooled.csv`; W_v and wave column transcribed from Table VII.
- Fig. 6 (`fig6_quantum.pdf`): (a) vacuum-packet snapshots at ħ = 0.01, T_r = 300 (`qsb_vac_h0.01_Tr300\qsb_vac_h0.01_Tr300_hx0.npz`); (b) P_k along a line at T_r = 10, ħ = 2.5×10⁻³, wave vs TWA (`qsb_line_h0.0025_Tr10\qsb_line_origin_p_h0.0025_Tr10.npz`); (c) H/ln3 vs ζ = √(ħ/2)/ε\* (values transcribed from Table VII / pooled results); (d) see J.

**Conclusions**
- Vacuum-noise crossover: T_r ≳ T_c(ħ) = [½ln(2/ħ) − 4.67]/0.0352, which is negative for ħ ≳ 2×10⁻⁴ → slow ramps amplify vacuum fluctuations into the decision; classical random initial momenta of size L mimic √(ħ/2).
- The entropy approximately collapses on x: T_r = 10 gives H/ln3 = 0.29…0.87 (x = 0.83…5.3), T_r = 30 gives 0.66…0.97 (x = 2.4…15); interpolating the T_r = 10 curve to the T_r = 30 x values agrees within 0.04; for T_r ≥ 100 (x > 10²) it saturates at 0.97–0.99. → The classical sensitivity scale predicted by the curvature sets the quantum randomness of the decision.
- The wave is always less mixed than TWA (H^Q < H^TWA), with a difference ∝ ħ (T_r = 10: 0.036/0.018/0.009/0.004 for ħ = 5×10⁻³…5×10⁻⁴); at T_r = 10, L₁ = 0.01–0.03 (ħ ≤ 2.5×10⁻³) up to 0.11 (ħ = 0.02); for T_r ≥ 30 and ħ ≥ 2.5×10⁻³, L₁ = 0.05–0.18.
- At T_r = 10, f_unc falls from 1 to 0.43 (ħ = 0.02 → 5×10⁻⁴) with log slope 0.26 (TWA 0.29; `qsb_pool_ramp3`, points with f_unc < 1), steepening to 0.36 between the two smallest ħ (semiclassical α/2 = 0.48); f_allK at a fixed threshold falls monotonically and depends on the threshold, so by itself it is not an estimate of W_v.
- Wada ladder (junction |s| < 0.1 excluded, different ramps compared at equal packet width): at ħ = 10⁻⁴, f_allK = 0.00/0.02/0.55/0.54/0.70/0.89 vs W_v = 0.22/0.28/0.22/0.51/0.69/0.96 (T_r = 5/10/15/20/30/50); within 0.07 for T_r ≥ 20; for T_r ≤ 10 W_v comes from the sector vertices; T_r = 15 is irregular (thin Wada stripes along sector edges). With the junction included T_r = 5 shows a plateau ≈ 0.55 and T_r = 10 rises to 0.12–0.34 (ħ = 10⁻⁴…10⁻³). The full wave equation agrees with TWA at seven ladder points (five in Table VIII, plus T_r = 10, ħ = 1.6×10⁻³: 0.27/0.29 and T_r = 30, ħ = 10⁻³: 0.96/1.00). → **A packet's outcome distribution is the classical basin structure seen at resolution √(ħ/2); below ε\* the fraction of undecided packets reaching all exits tracks W_v; quantum corrections are O(ħ) and reduce mixing.**
- Static unit (ħ = 0.005): inside the Wada window, ΔE = 0.3 (W_v = 0.995), f_allK = 0.72 ± 0.05; outside, ΔE = 3 (W_v = 0.58), 0.43 ± 0.12; shallow readout f_h = 0.1 (W_v = 0.76), 0.75. f_allK is higher inside the window than outside at every threshold, but the shallow-readout slice is as high as ΔE = 0.3 (0.96/0.75/0.58 vs 0.95/0.72/0.44 at thresholds 0.02/0.05/0.1), so it does not resolve the readout depth. At ΔE = 3 the absorber adds a ~0.1 systematic uncertainty.

**Note.** The "quantum vs TWA" comparisons in this section use the hard-entry reference and a finite number of lines; they are supporting results and a different observable from the matched delay in I. TWA already contains the initial packet width, so the basin-resolution scale does not by itself predict the quantum excess over TWA (evidence ledger P108).

---

## L. Biased vacuum selection and quantised transition-state theory (Sec. VII.F; Table VI)

**Data.** `overnight\qsb_vac_h{0.01,0.005,0.0025}_Tr{10,30,100,300}\`, `qsb_vac_h0.02\`, `qsb_vac_h0.001_Tr100\` (h_x = 0, −0.005, −0.01, −0.02; 8000 TWA trajectories; each with `qsb_summary.csv`, `qsb_report.txt`, `qsb_vac_*.npz` snapshots and P(t), `*.png`); merged in `qsb_all3` (VACUUM block); `qtst_eval\qtst_partB.csv`, `qtst_report.txt`.

**Run.** `qsb_wave.py --mode vacuum --hbar … --T-ramp … --hx 0 -0.005 -0.01 -0.02 --n-twa 8000` (as scheduled by `overnight.py`); `python qtst_eval.py --out qtst_eval` (or `--skip-A`).

**Conclusions**
- The quantum probability of the deepest well is never below TWA and exceeds it by up to 0.13 (ħ = 0.01, T_r = 300, h_x = −0.01: 0.91 vs 0.78); the excess grows with T_r until the quantum value approaches 1 (ħ = 2.5×10⁻³, h_x = −0.01: 0.03/0.06/0.06/0.03); both start from the vacuum of the unbiased well at z = 0; at ħ = 10⁻³, T_r = 100, h_x = −0.005 it is 0.98 vs 0.92. Table VI lists ħ = 0.0025/0.01 × h_x = −0.005/−0.01 × four ramps.
- Evaluating the quantised TST (Kemble transmission + quantised transverse channels) and its classical limit at each Wigner trajectory's first saddle crossing: same sign in 14 of 16 entries (the other two are predicted zeros, |Δ| ≤ 0.002), rank correlation 0.59, but only 30–90% of the size at ħ = 0.01 and almost nothing at ħ = 2.5×10⁻³ (≤ 0.02 vs 0.02–0.12). → Discrete transverse channels explain the excess only where ħν_k is comparable with the excess energy; the remainder is not quantitatively explained.

---

## M. Multi-spin Ising SB: scope test (App. F)

**Data.** `wada_M0M1\ms_quick\` (`ms_report.txt`, `ms_summary.csv`, `ms_fe.json`, `ms_instances.json`, `ms_quick.png`). Adiabatic SB on SK instances, N = 4, 8, 16 (three each), T_r = 10–1000, 2000 trajectories per point, Δt = 0.02.

**Run.** `python ms_quick.py --out ms_quick` (630 tasks, minutes on 144 cores); optional step check `--dt 0.01 --out ms_dt001` (not in the package).

**Conclusions.** The single-unit laws were **not** observed: in 7 of 9 instances ε\* *increases* with T_r and the ground-state probability rises to 1; the decision occurs after the bifurcation (for T_r ≥ 100 the last sign change lies 0.06–0.7 above p_c); the collapse fails (ratio 0.43). The ground states are non-degenerate and slow ramps follow them adiabatically; only two instances (811, 1611) show power-law sensitivity at secondary bifurcations (α ≈ 0.2 at T_r = 1000 from a log fit of `ms_fe.json` over 0 < f < 0.5; f is nonzero down to ε = 10⁻¹¹). Nine small instances do not establish a necessary condition; networks with planted near-degeneracy are the next step. This is not the same set as the 36-graph screen of the separate network-exploration branch, and neither shows an algorithmic advantage.

---

## N. Analytic parts (Fig. 1 = `fig1_schematic`; Sec. II; App. C)

- Fig. 1: potential at μ = −0.45 (central well, three saddles, three outer wells); Landau profile along cos3θ = −1 (outer wells appear at μ = −9γ²/4κ = −0.5625, barrier vanishes at μ = 0; first order for K < P); Ricci (trace) h_R and Weyl (traceless) s along the same ray, shaded where s > h_R (neighbouring rays separate). `python make_figures.py --only 1`, no data input.
- Eisenhart–Duval lift: SB trajectories are null geodesics of the pp-wave ds² = dx² + 2dt ds − 2U dt²; R_titj = ∂ᵢ∂ⱼU; R_tt = ∇²U = Pκ|z|^{P−2} − 2μ (pump = pure Ricci); the harmonic K-fold coupling is pure Weyl.
- App. C: ∂x(t)/∂p(0) is the position part of the Jacobi field, the semiclassical counterpart of an OTOC; **no OTOC is computed**.

---

## O. Numerical methods (App. A)

- Classical: velocity Verlet, Δt = 4×10⁻³ (2×10⁻³ and 10⁻³ at T_r = 300); refined points checked with Δt/2 and DOP853; Jacobi fields use the exact linearisation of the Verlet map with the analytic Hessian; `check_appendixA.py` (output `check_appendixA.txt`): central differences with ε = 10⁻⁶, 10⁻⁷ agree with median relative differences 5×10⁻¹⁰ to 1.4×10⁻⁸ for Λ up to 13 (the largest differences fall with ε, nonlinear range once εe^Λ is not small), and 10⁴ trajectories at T_r = 10, 30, 100 give identical labels and exit times with numpy (CPU) and torch (GPU).
- Quantum: second-order split-operator FFT, N = 320 (ħ = 0.02) to 12288 (ħ = 5×10⁻⁴); Δt = 4×10⁻³; absorber W₀ = 0.5 plus weak edge absorber; T_hold = 100.
- Typical cost: 600² ramped grid with refinement 3–4 min (T_r ≤ 20, GH200); 608² vacuum packet (ħ = 0.01, T_r = 300) 40 s; overnight audit 1.14 h (120 CPUs + 2 GH200).
