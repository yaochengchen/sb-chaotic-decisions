# Two classical (TWA) references: hard-entry vs soft (matched continuous absorption)

The quantum part of Paper 1 uses the truncated Wigner approximation (TWA: classical trajectories sampled from the Wigner function of the packet) as the classical reference, with **two different readouts**. They must not be mixed in one comparison or fit.

## 1. Definitions

| Readout | How a classical trajectory is "read out" | Relation to the quantum readout | Code |
|---|---|---|---|
| **hard-entry** (older) | Stops at its first entry into a readout hole and is assigned to that exit | The wave is absorbed continuously by a complex potential −iW(x): the two detectors are **not matched** | TWA built into `qsb_wave.py`; the hard first-hit column of `night_classical.py` |
| **soft** (newer; main results of the paper) | Each trajectory carries a weight w with ẇ = −2W(x(t))w/ħ, using the **same** W(x), holes and W₀ as the wave, and accumulates absorbed probability | Matched semiclassical readout (leading order; not an exact equivalent of the quantum measurement) | soft sink in `night_classical.py` |

Decision time: pump value at which cumulative absorption in the three holes reaches 1/2 of the initial probability; δμ_dec = μ^Q − μ^TWA.

## 2. Which paper results use which readout

| Paper item | Readout | Data |
|---|---|---|
| Table V, Fig. 4 (`fig4_matched_delay`), β = 0.549/0.456/0.385, transverse intervention D_η (23/23), numerical/readout contrasts | **soft** | `wada_M0M1\night_results\quantum_summary.csv` (columns `delta_soft`, `soft_ci95`), `transverse_interventions.csv`, `analysis.json` |
| 2-D points of Fig. 6(d) (0.020/0.031/0.043/0.060/0.083 at ħ = 0.001…0.02; mean over T_r = 30, 100, 300, T_r = 100 only at ħ = 0.001), the "measured" values compared with the channel estimate in App. D, the earlier δμ ≈ 0.61√ħ description | **hard-entry** (older) | `wada_M0M1\overnight\qsb_vac_*`, merged in `overnight\qsb_all3\` (VACUUM block, `qsb_fits.json`) |
| TWA columns of Tables VI–IX (f_unc, f_allK, H, L₁, p_lowest), Fig. 5, Fig. 6(b)(c) | hard-entry (outcome labels/probabilities) | `overnight\qsb_line_* / qsb_lad_* / qsb_static_* / qsb_vac_*`, `twa_map2a/2b` |
| 1-D control (App. D, squares in Fig. 6(d)) | built into `qsb_1d.py` (same type as the older 2-D readout) | `wada_M0M1\qsb_1d\` |

The manuscript already states in the Fig. 6 caption and in Sec. VII.D that 6(d) is the older hard-entry comparison and that the new results are in Table V.

## 3. Difference between the two readouts on the same Wigner sample (night_results, 65536 trajectories per reference)

| T_r | ħ | δμ soft | δμ hard | hard vs soft |
|---|---|---|---|---|
| 30 | 0.001 | 0.01587 | 0.01825 | +15% |
| 30 | 0.0025 | 0.02532 | 0.02875 | +14% |
| 30 | 0.005 | 0.03644 | 0.04090 | +12% |
| 30 | 0.01 | 0.05569 | 0.06171 | +11% |
| 30 | 0.02 | 0.08299 | 0.09149 | +10% |
| 100 | 0.0025 | 0.03228 | 0.03346 | +4% |
| 100 | 0.005 | 0.04454 | 0.04610 | +4% |
| 100 | 0.01 | 0.06025 | 0.06240 | +4% |
| 100 | 0.02 | 0.08148 | 0.08476 | +4% |
| 300 | 0.0025 | 0.03199 | 0.03241 | +1% |
| 300 | 0.005 | 0.04234 | 0.04290 | +1% |
| 300 | 0.01 | 0.05516 | 0.05600 | +2% |
| 300 | 0.02 | 0.07034 | 0.07363 | +5% |

(Values from `night_results\REPORT.md` / `quantum_summary.csv`; not recomputed.)

Reading:
- The delay is positive under both readouts: **"the quantum decision is later" does not depend on the readout.**
- The hard readout is systematically larger: by 1–5% for slow ramps and 10–15% for the fast ramp (T_r = 30). Hence **the value of the effective exponent β depends on the readout**; the paper's β uses only the soft readout.
- The hard column in night_results uses the same detector model as the older overnight hard-entry runs, but a different sample size (65536 vs 8000) and different runs; the older values are kept only as a historical description.

## 4. Rules for using the data

1. Quoting or recomputing the quantum delay, its exponents, or the transverse intervention: use only `delta_soft` and its intervals from `night_results`.
2. Quoting Fig. 6(d) or 0.61√ħ: state "older hard-entry TWA reference" and never fit it together with Table V.
3. Outcome-probability statistics (Tables VI–IX) remain hard-entry TWA comparisons; they are supporting results on finite resolution and biased selection, not matched delays.
4. Central-region half-depletion (`readout = none`) is a third readout that allows return; it is only a detector-independent cross-check.
