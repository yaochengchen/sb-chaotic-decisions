# Reproduce the review validation

Run from `wada_M0M1` with Python 3.13 and the packages pinned in `../wada_M0M1/review_requirements.txt`.
The original output directories are retained. Use fresh output directories when experimenting.

## A: trajectories and lossless caches

```powershell
python jacobi_quick.py --n 2000 --configs 0.5:10 0.5:30 0.5:50 0.5:100 0.5:150 0.5:200 0.5:300 0.35:30 0.35:100 0.7:30 0.7:100 --fit-configs 0.5:10 0.5:30 0.5:100 0.5:300 --eps-min 1e-9 --eps-max 0.1 --eps-n 17 --workers 10 --out review_validation/A_cross_gamma --no-plot

python jacobi_quick.py --K 4 --P 6 --n 2000 --configs 0.375:100 0.375:300 0.375:1000 --ln-ell 1.05 --eps-min 1e-10 --eps-max 0.1 --eps-n 19 --workers 6 --out review_validation/A_K4_raw --no-plot
```

Refit only, without simulating trajectories:

```powershell
python jacobi_quick.py --load-results review_validation/A_cross_gamma review_validation/A_K4_raw --fit-configs 3:4:0.5:10 3:4:0.5:30 3:4:0.5:100 3:4:0.5:300 --out review_validation/A_complete_cross --no-plot

python jacobi_quick.py --load-results review_validation/A_cross_gamma --fit-configs 0.5:10 0.5:30 0.5:50 0.5:100 --out review_validation/A_time_holdout --no-plot
```

Use the K=3, gamma=0.5 rows at Tr=150/200/300 for the time extrapolation result.
Other rows in that report remain separately labelled as held out.
The objective is the existing full-curve log-probability loss, not a fit of just epsilon*(0.1).
K=4 Tr=1000 has a measurable scale; no K=3 Tr=1000 flip experiment is performed.

## B: nonabsorbing dynamics and adaptive counterexamples

```powershell
python review_capture.py --n 2000 --threads 4 --dt 0.004 --out review_validation/B_capture
python review_capture.py --n 2000 --threads 4 --dt 0.002 --out review_validation/B_capture_half
python review_capture.py --n 2000 --threads 4 --dt 0.001 --T-ramp 200 300 --out review_validation/B_capture_quarter
python review_capture_adaptive.py
```

All hold times are 2000. The same 2000 initial momenta are reused across ramp times.
The adaptive check selects first/final mismatches in the quarter-step run and follows
each through the entire ramp at two tolerances. It establishes counterexamples, not
a converged population recrossing probability. It does not repeat the entire hold;
the long hold is checked separately by the three Verlet runs.

## C: full-landscape channel continuation

```powershell
python review_channel.py --out review_validation/C_channel
python test_review_validation.py
```

The exact saddle barrier and transverse frequency, then the central phase volume,
replace their HH approximations in the original phenomenological energy budget.
This is not an exact solution of quantum transport. Measured 2D delays are the
rounded manuscript values and are never used to set prediction parameters.

## Records and rendering

`review_summarize.py` regenerates the Chinese validation record, scientific plots,
and hashes. It also makes contact sheets from existing page PNGs in `render/`.
It preserves an existing `claude/external_review_response_2026-10-31.md`.

The paper uses the real REVTeX class. From `paper`, run `pdflatex main`, `bibtex main`,
and `pdflatex main` twice. The latest generated PDF is also copied into
`output/pdf/geodesic_review_validated.pdf`. Rendering uses Poppler.
