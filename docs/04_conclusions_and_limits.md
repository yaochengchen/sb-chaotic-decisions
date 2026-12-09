# Paper 1: conclusions, evidence limits, superseded statements and version history

Based on `paper/main.tex` v0.9, all results in `wada_M0M1`, the project research records (`archive\research_records_snapshot\`, in Chinese: overview, material map, revision log entries R02/R03, gap list item D7) and evidence-ledger items P101–P109 (`docs\evidence_ledger_Paper1.csv`).

## 1. Conclusions supported by data

| # | Conclusion | Key numbers | Where | Evidence level / scope |
|---|---|---|---|---|
| 1 | Slow pumping makes the exit choice of the SB start exponentially sensitive | ln ε\*(0.1) = −4.67 − 0.0352 T_r (T_r ≥ 50, R² = 0.996); slope of ε\*(0.01) −0.052; W_v 0.28 → 0.99 | runs_v3, jacobi_n1e4 | P101: supported over the tested range; three-state unit with the stated initial family and absorbing readout; no direct flip test at K3, T_r = 1000 |
| 2 | Jacobi stretching plus one calibrated length predicts ε\* | collapse ratio 0.10–0.14; full-curve holdouts, largest error factors 2.14 (across γ) / 1.64 (across T_r) / 1.58 (K = 4) | night_results\jacobi_holdouts.csv | P102: conditional prediction holds; ℓ is not universal across initial states, readouts or norms |
| 3 | Given the decision point, frozen landscapes give the accumulated stretching of the three-state unit within 21%; a fully a-priori cutoff is about 30% low | T_r·S against Λ₅₀ and Λ₉₀ at T_r = 100/300/1000: 3.5/7.8/21.9 vs 2.9/7.1/18.5 and 5.8/14.3/43.1 vs 6.6/14.1/39.2; a-priori slopes 0.012 / 0.024 vs measured 0.017 / 0.036 | dg_fine, overnight\decision_geometry | P105: holds conditionally; not a parameter-free prediction of the whole process |
| 4 | The decision is taken before the pump crosses zero (μ ≈ −0.45, escape over shrinking barriers); sensitivity is acquired before it | last sector change at μ = −0.42…−0.46; Λ₉₀ slope 0.0359 ≈ 0.034 | overnight\decision_geometry | read from existing statistics |
| 5 | First hole entry is an operational readout, not necessarily the final well; slow-ramp end states satisfy a sufficient energy condition for capture | all states E < U_s for T_r ≥ 50 (margin ≥ 0.127); three DOP853-confirmed switching counterexamples | review_validation\B_* | P103: holds for the sampled states, not a proof for the whole set of initial conditions |
| 6 | Exponential sensitivity does not require a first-order transition; the slope is set by the length of the chaotic band before the decision; in K4P6 the growth slows at long ramps and the Jacobi prediction follows it, while the frozen estimate is 1.8–1.9 times too large at T_r = 1000; K4P4 keeps its slope up to T_r = 1000 | slopes 0.034 / 0.016 / 0.017 (T_r 100→300); T_r 300→1000: K4P6 0.009 (Λ₉₀ 0.010), K4P4 0.016 | jacobi_K4_*, dg_fine, dg_K4P4_Tf400, dg_L0 | P104: limited-range mechanistic explanation; the earlier "angular-momentum mixing" explanation was withdrawn |
| 7 | With a bias, slow pumping favours the deepest well statistically (not deterministically); a transition-state flux estimate reproduces the trend | h_x = −0.01: 0.45 → 0.77; TST overestimate ≈ 0.03 | m3_quick, qtst_eval | read from existing statistics |
| 8 | **The quantum vacuum decides later than a matched continuous-absorption TWA**; the effective ħ exponent depends on T_r | β = 0.549 / 0.456 / 0.385; all 84 wave runs pass diagnostics; all 36 contrasts below tolerance | night_results | P106: holds at h_x = 0 with the matched soft reference; not generalised to biased or arbitrary schedules or arbitrary quantiles |
| 9 | Raising the transverse saddle curvature at fixed radial barriers increases the relative delay | 23/23 D_η > 0, intervals exclude 0; ħ = 0.005, T_r = 300: +0.00479 / +0.00999 | night_results\transverse_interventions.csv | P107: supports a transverse-channel contribution; the 23 items are not independent physical points; not uniquely attributable to zero-point energy or to pure Weyl curvature |
| 10 | A packet's outcome distribution is the classical basin structure at resolution √(ħ/2); the entropy approximately collapses on √(ħ/2)/ε\*; the Wada ladder matches W_v within 0.07 for T_r ≥ 20 | collapse error ≤ 0.04; H^Q < H^TWA with difference ∝ ħ | overnight\qsb_*, twa_map2a/2b | supporting result; P108: finite-width basin sampling ≠ quantum excess over TWA |
| 11 | With a bias, the quantum probability of the deepest well is ≥ TWA; quantised TST explains only part | up to +0.13; 14/16 same sign, rank correlation 0.59 | overnight\qsb_vac_*, qtst_eval | read from existing statistics |
| 12 | The single-unit laws were not observed in small SK networks | 7/9 instances: ε\* increases with T_r; collapse ratio 0.43 | ms_quick | P109: scope limit; says nothing about algorithmic advantage either way |

## 2. Conclusions that cannot be drawn (avoid in writing)

- No universal law for arbitrary SB networks; the paper claims no improvement in SB network performance or solution quality (Appendix F did not observe the single-unit laws).
- The Eisenhart lift is an identity rewriting, not new physics; the Ricci/Weyl split is the trace/traceless split of the Hessian and adds predictive power only through the Jacobi field.
- Positive finite-time growth is not the same as chaos; TWA already contains the initial packet width.
- Quantum delay: no universal √ħ law and no ramp independence; β is a finite-range effective exponent, not an asymptotic one; intervals contain only TWA sampling error (no discretisation/readout/model systematics, no simultaneous coverage).
- The transverse intervention also changes classical angular transport; it is not a pure Weyl intervention and does not isolate zero-point energy as the unique mechanism.
- "First drop of the central probability to one half" allows return and is not a quantum first-passage probability.
- The 1-D control is not an exact reduction of the 2-D dynamics; the channel energy budget is phenomenological, not a solution of the quantum escape problem.
- In the static unit f_allK separates ΔE = 0.3 from ΔE = 3 but not the readout depth: the shallow readout (f_h = 0.1, W_v = 0.76) gives f_allK as high as ΔE = 0.3 (W_v = 0.995). The quantum–TWA L₁ of 0.01–0.03 holds at T_r = 10 only.
- Statements in the manuscript such as "quantum corrections make the decision more ordered and later" apply only to h_x = 0 and the tested subset; they must not be extended to the biased matrices of Paper 2 (research-record item D7).

## 3. Superseded or withdrawn statements (still visible in historical files)

| Earlier statement | Where | Status | Superseded by |
|---|---|---|---|
| Quantum delay follows a single δμ ≈ 0.61√ħ, independent of T_r | overnight\qsb_all3 (hard-entry TWA), `k4p6_Tr1000_and_1d_results.md` | downgraded to a finite-range historical description (Fig. 6(d) kept, with its readout stated) | night_results: matched soft reference, β depends on T_r |
| "δμ is caused by the transverse zero-point energy at the saddle" (causal) | `k4p6_Tr1000_and_1d_results.md` | changed to "supports a transverse-channel contribution", not unique | transverse intervention and readout controls (R03) |
| "The quartic term changes the exponent from 0.4 to 0.5" | manuscript v0.5 | removed | review C_channel: replacing only the quartic barrier lowers the exponent to 0.298 |
| First hole entry implies permanent capture | manuscript v0.5 | removed; replaced by the energy condition plus counterexamples | review B (R02) |
| Full-curve holdout errors 2.31 / 1.72 / 1.49 (n = 2000) | review_validation\A_*, first half of `external_review_validation` | superseded by 2.14 / 1.64 / 1.58 (three seeds, n = 10⁴) | night_results (R03) |
| K4P6 frozen prediction overestimates by 2–3×, attributed to "L = 0 pump ensemble, K4 mixes L too slowly" | drafts before dg_L0 | the L = 0 attribution is withdrawn (it lowers the estimate by only 13%); with the decision point of each ramp as upper limit the estimate agrees at T_r = 100 and is still 1.8–1.9 times too large at T_r = 1000, unexplained | dg_L0, dg_fine, jacobi_K4_P6_Tr1000_n1e4 |
| W values from runs_wada (v0.1) | runs_wada | qmax = 7 underestimates W; superseded by v0.2/v0.3 (qmax = 11, W_verified) | runs_v2, runs_v3 |

## 4. Data and verification status (Paper 1)

- Overnight audit 1278/1278 complete, 0 version mismatches, 0 missing classical references.
- In the project research records, the Paper 1 static basins, review A/B/C and overnight holdouts are classified as "read from existing statistics/validation"; they were not recomputed trajectory by trajectory in later joint audits.
- `runs_v3\SUMMARY.csv` had been overwritten by the runs_v3b summary; `finalize_Paper1.ps1` rebuilds it from the 24 `*_metrics.json` files and keeps the overwritten file as `SUMMARY_overwritten_by_runs_v3b.csv`.
- `ms_dt001` (multi-spin step check) and the `v3_m3` preset results do not exist in the project; the paper does not use them.

## 5. Version history

| Date (2026) | Version | Event | Files |
|---|---|---|---|
| 29 Oct | code v0.1 | M0 reproduction, M1 energy window, hole sizes, origin start | runs_wada |
| 30 Oct | code v0.2 | qmax 11, resolution tests, energy scan, M2 ramps | runs_v2, `archive\code_backups\v0.2_backup` |
| 30 Oct | code v0.3 | refined-point verification W_verified, ε\*, common mask, v3 presets; jacobi_quick, m3_quick, ms_quick | runs_v3, jacobi_*, m3_quick, ms_quick |
| 30 Oct | manuscript v0.1–v0.2 | LaTeX (AIP/REVTeX) first draft and quantum section | — |
| 30 Oct | GPU batch 1 | overnight.py: qsb_line/vac/static/conv, adiabatic, decision_geometry | overnight |
| 31 Oct | GPU batches 2–3 | next_runs.sh, next_runs3.sh: direction statistics, Wada ladder, twa_map, runs_v3b | overnight, runs_v3b |
| 31 Oct | manuscript ~v0.3–v0.5 | TBDs filled; Landau, K4P6, QTST, 1-D | dg_L0, jacobi_K4_P6_Tr1000, qsb_1d, qtst_eval |
| 31 Oct | manuscript v0.6 | post-review validation A/B/C | review_validation, `archive\exported_pdfs\geodesic_review_validated.pdf` |
| 31 Oct | manuscript v0.7 | overnight large-sample audit added (matched delay, transverse intervention, three-seed holdouts) | night_results, `geodesic_night_validated.pdf`, `archive\manuscript_versions\v0.7_submission_backup` |
| 31 Oct | manuscript v0.8 | submission polish: new title, two main threads, appendices reorganised, new Fig. 4 | `geodesic_submission_v08.pdf/zip`, `v0.8_collaborator_backup` |
| 31 Oct | manuscript v0.9 | collaborator version, narrative reorganisation (all results kept) | `paper\`, `geodesic_collaborator_v09.pdf/zip` |
| 1–2 Nov | research records | project-wide inventory and evidence ledger; no new Paper 1 computation | `archive\research_records_snapshot` |
| 3 Nov | this package | all code and data copied; figure files renamed to printed numbers (main.tex and plotting scripts synchronised); runs_v3 summary rebuilt; TWA readout notes; two explainers; English documentation | this package |
