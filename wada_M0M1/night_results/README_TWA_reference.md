# Classical reference used in this folder: soft (matched continuous absorption) — main results of the paper

- `quantum_summary.csv` gives both `delta_soft` (**used for Table V, Fig. 4, the β fits and the transverse intervention**) and `delta_hard` (first-hole-entry readout on the same Wigner sample, for comparison only).
- soft: classical trajectory weight ẇ = −2W(x)w/ħ with the same absorbing potential W(x), holes and W₀ as the wave equation; decision time = cumulative hole absorption reaching 1/2 of the initial probability.
- The two readouts differ by about 10–15% at T_r = 30 and 1–5% at T_r ≥ 100; see `..\..\docs\05_TWA_references.md`.
- TWA results in `..\overnight\` use the older hard-entry readout; do not fit them together with the soft results here.
