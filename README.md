# Chaotic decisions in a multistate simulated-bifurcation unit

Code and results of

> Yaocheng Chen, *Chaotic decisions in a multistate simulated-bifurcation unit: geodesic sensitivity and quantum delay*.

A rising pump turns one potential minimum into several wells, and the well finally occupied is the answer. For a
single unit with three or four wells the paper shows that slowing the pump makes this choice exponentially more
sensitive to the initial state, ln ε\*(0.1) = −4.67 − 0.0352 T_r, that the trajectories are null geodesics of a
pp-wave whose Jacobi field predicts the sensitivity, and that the quantised unit is read out later than a matched
ensemble of classical trajectories.

Start with `00_explainer_plain_language.md` (intuitive version) and `00_explainer_detailed.md` (equations, numbers,
limits).

## Layout

```
├─ README.md
├─ 00_explainer_plain_language.md, 00_explainer_detailed.md
├─ docs/
│  ├─ 01_analysis_guide.md          for each analysis: data, command, figure or table, conclusion
│  ├─ 02_figure_table_sources.csv   every figure, table and key number → data files → script
│  ├─ 03_code_index.md              purpose, inputs and outputs of every script
│  ├─ 04_conclusions_and_limits.md  conclusions and what cannot be concluded
│  └─ 05_TWA_references.md          the two classical (truncated-Wigner) readouts
├─ paper/                           figs/ (the figures of the paper) and build_submission_figures.py
├─ wada_M0M1/                       all code and results; scripts run in place
│  ├─ *.py                          simulation and analysis codes, make_figures.py
│  ├─ runs_wada/ runs_v2/ runs_v3/ runs_v3b/    classical basins, Wada tests, uncertainty exponents
│  ├─ jacobi_*/ dg_*/ m3_quick/ qtst_eval/ ms_quick/   Jacobi fields, four-state units, bias, multi-spin test
│  ├─ overnight/                    wave packets and truncated-Wigner ensembles (hard-entry readout)
│  ├─ qsb_1d/ qsb_1d_matched/       one-dimensional control (hard-entry reference; with the matched reference)
│  ├─ review_validation/            holdout, capture and channel checks
│  └─ night_results/                matched quantum delay, transverse-curvature test, holdouts
└─ references/SB_related_papers.pdf annotated reading guide on simulated bifurcation
```

`paper/` and `wada_M0M1/` sit side by side so that `make_figures.py` (writes to `../paper/figs`) and
`paper/build_submission_figures.py` (reads `../wada_M0M1/night_results`) run unchanged.

## Paper result ← data ← code

SM = Supplementary Material of the paper.

| Where in the paper | Result | Data (under `wada_M0M1/`) | Code |
|---|---|---|---|
| Sec. 3.1, SM S2, Tables S1–S2, Fig. S1 | Frozen-pump basins: Wada only in an energy window; the readout depth changes the Wada property | `runs_v3`, `runs_v2`, `runs_wada` | `wada_sb.py`, `run_batch.py`, `common_mask.py`, `make_figures.py --only 7` |
| Sec. 3, Table 1, Fig. 2 | Slow ramps make the basins Wada; ln ε\*(0.1) = −4.67 − 0.0352 T_r | `runs_v3`, `runs_v3b`, `jacobi_n1e4` | `wada_sb.py`, `run_batch.py`, `make_figures.py --only 2` |
| Sec. 3.4 | The decision is taken at μ ≈ −0.45, before the pump crosses zero; first hole entry and final capture | `overnight/decision_geometry`, `review_validation/B_*`, `runs_v2` | `decision_geometry.py`, `review_capture.py`, `review_capture_adaptive.py` |
| Sec. 2.5, SM S6 | The K = 3 unit as a Hénon–Heiles system with a swept energy; adiabatic crossing | `overnight/adiabatic_*` | `adiabatic_decision.py` |
| Sec. 4, Table 2, Fig. 3 | Jacobi stretching and one calibrated scale predict ε\*; holdouts over couplings, ramp times and a four-state unit | `jacobi_n1e4`, `jacobi_K4_*`, `night_results/jacobi_holdouts.csv`, `review_validation/A_*` | `jacobi_quick.py`, `night_run.py`, `make_figures.py --only 3` |
| Sec. 4.4 | Frozen landscapes give the accumulated stretching once the decision point is known | `dg_fine`, `overnight/decision_geometry` | `decision_geometry.py`, `frozen_vs_ramp.py` |
| Sec. 5, Table 3, SM S3 | Four-state units of first and second order | `jacobi_K4_P6*`, `jacobi_K4_P4*`, `dg_fine`, `dg_K4P4_Tf400`, `dg_L0` | `jacobi_quick.py`, `decision_geometry.py` |
| Sec. 6, Table 4 | Bias: slow ramps raise the probability of the deepest well; flux estimate at the saddles | `m3_quick`, `qtst_eval` | `m3_quick.py`, `qtst_eval.py` |
| Secs. 7.5–7.6, SM S1, Table 5, Fig. 4 | Quantum readout delayed relative to a matched truncated-Wigner reference; transverse-curvature test | `night_results` | `night_*.py`, `qsb_wave.py`, `paper/build_submission_figures.py` |
| SM S6, Fig. 5(d) | Channel estimate of the delay; one-dimensional control | `review_validation/C_channel`, `qsb_1d`, `qsb_1d_matched`, `overnight/qsb_all3` | `review_channel.py`, `qsb_1d.py` |
| Sec. 7.4, SM S8, Tables S4–S6, Fig. 5(a–c), Fig. S2 | Vacuum-noise crossover and entropy collapse; wave packets on Wada basins | `overnight/qsb_line_*`, `qsb_dir_*`, `qsb_lad_*`, `qsb_static_*`, `qsb_all3`, `qsb_pool_*3`, `twa_map2a`, `twa_map2b`, `runs_v3b` | `qsb_wave.py`, `qsb_collect.py`, `qsb_pool.py`, `qsb_twa_map.py`, `make_figures.py --only 5 6` |
| SM S7, Table S3 | Biased vacuum: probability of the deepest well, quantum against truncated Wigner | `overnight/qsb_vac_*`, `qtst_eval` | `qsb_wave.py`, `qtst_eval.py` |
| SM S4 | Small Ising instances do not show the single-unit law | `ms_quick` | `ms_quick.py` |
| Fig. 1, SM S5 | Potential, Landau profile, Ricci and Weyl parts of the tidal tensor (analytic) | — | `make_figures.py --only 1` |

Details for each row are in `docs/01_analysis_guide.md`.

## Figure files and numbering

The files in `docs/` were written for an earlier layout of the manuscript and use its numbering; the content is the
same. The figure files keep the names of that layout, and `make_figures.py --only N` takes the number in the file
name.

| File | Printed as | Earlier number |
|---|---|---|
| `fig1_schematic` | Fig. 1 | Fig. 1 |
| `fig2_ramp` | Fig. 2 | Fig. 2 |
| `fig3_jacobi` | Fig. 3 | Fig. 3 |
| `fig4_matched_delay` | Fig. 4 | Fig. 4 |
| `fig6_quantum` | Fig. 5 | Fig. 6 |
| `fig7_static` | Fig. S1 | Fig. 7 |
| `fig5_ladder` | Fig. S2 | Fig. 5 |

Sections I–VI of the earlier layout are Secs. 1–6. Section VII.A–E is Sec. 7; VII.F is SM S7; VIII is SM S8 except
the crossover, which is Sec. 7.4. Appendices A, B, C, D, E, F are SM S1, S2, S5, S6, S3, S4. Tables I–V are
Tables 1–5; Tables VI, VII, VIII, IX, X, XI are Tables S3, S4, S5, S6, S1, S2.

## Raw arrays

The repository holds the codes, the summary files (csv, json) from which every table and figure is made, the basin
grids and the two arrays that `make_figures.py` reads for Fig. 5. The raw per-run arrays (about 2.8 GB unpacked)
are on Zenodo:

- `Paper1_raw_overnight_part01.zip` to `Paper1_raw_overnight_part20.zip` (1.75 GB together): the folder
  `wada_M0M1/overnight` with all wave-packet and truncated-Wigner arrays. Every part is a complete zip file with
  whole run folders; `Paper1_raw_overnight_parts.txt` lists the folders of each part. Unpack the parts into
  `wada_M0M1/`.
- `Paper1_raw_night_results_jobs.zip` (0.28 GB, about 1 GB unpacked): the per-job traces of the matched-delay runs and holdouts;
  unpack it into `wada_M0M1/night_results/`.

Zenodo record: https://doi.org/10.5281/zenodo.24991679

## Environment

- Python 3.13; `wada_M0M1/review_requirements.txt` (numpy 2.2.4, scipy 1.15.2, numba 0.68.1, matplotlib 3.11.2).
- Wave packets and large grids: CUDA PyTorch (float64/complex128); the runs were made on two NVIDIA GH200 nodes,
  CPU jobs on 120–144 cores.
- To redraw the figures without any simulation: `cd wada_M0M1; python make_figures.py --png` and
  `cd paper; python build_submission_figures.py`.
- Some run notes inside `wada_M0M1/` are in Chinese; `docs/` covers their content in English.

## License

MIT, see `LICENSE`.
