# One-dimensional control with the matched reference (2026-12-09)

Folder: `qsb_1d_matched/` (`qsb_1d_summary.csv`, `qsb_1d_report.txt`, `qsb_1d.png`, `console_log.txt`).
Code: `qsb_1d.py` v0.2. Command:

```
python qsb_1d.py --hbar 0.02 0.01 0.005 0.0025 0.001 0.0005 --T-ramp 30 100 300 --out qsb_1d_matched
```

## What was added

`qsb_1d.py` v0.1 compared the wave, read out by a complex absorbing potential in the hole, with truncated-Wigner
trajectories read out at their first entry into the hole (hard-entry reference). v0.2 adds the matched reference of
the two-dimensional runs (`night_classical.py`): each trajectory carries a weight w with dw/dt = -2 W(x) w / hbar,
W being the absorber of the wave, and the decision is taken when the probability absorbed in the hole reaches one
half, for the wave and for the ensemble. The shift is delta_mu = mu(wave) - mu(ensemble).

With the same arguments and seed the v0.1 columns (`mu_dec_q`, `mu_dec_twa`, `delta_mu`, ...) are identical, digit
for digit, to those of the earlier run in `qsb_1d/`.

## Results

| T_ramp | hbar | mu wave | mu ensemble, matched | delta_mu matched | delta_mu hard entry | delta_mu, level = half of the final absorption | absorbed: wave / ensemble | 1-D channel estimate |
|---|---|---|---|---|---|---|---|---|
| 30 | 0.02 | +0.0210 | +0.0832 | -0.0622 | -0.0263 | -0.0349 | 0.9999 / 0.9114 | -0.0610 |
| 30 | 0.01 | +0.1428 | +0.1853 | -0.0425 | -0.0022 | -0.0087 | 0.9773 / 0.8582 | -0.0462 |
| 30 | 0.005 | +0.2383 | +0.2736 | -0.0353 | +0.0036 | -0.0013 | 0.9036 / 0.7976 | -0.0350 |
| 30 | 0.0025 | +0.3174 | +0.3480 | -0.0305 | +0.0034 | -0.0007 | 0.8200 / 0.7330 | -0.0266 |
| 30 | 0.001 | +0.4079 | +0.4354 | -0.0275 | +0.0040 | +0.0016 | 0.7274 / 0.6565 | -0.0184 |
| 30 | 0.0005 | +0.4703 | +0.4950 | -0.0247 | +0.0044 | +0.0026 | 0.6677 / 0.6130 | -0.0140 |
| 100 | 0.02 | -0.2189 | -0.1692 | -0.0497 | -0.0435 | -0.0465 | 0.9999 / 0.9845 | -0.0610 |
| 100 | 0.01 | -0.1287 | -0.0858 | -0.0429 | -0.0356 | -0.0379 | 0.9999 / 0.9712 | -0.0462 |
| 100 | 0.005 | -0.0480 | -0.0163 | -0.0317 | -0.0231 | -0.0247 | 0.9972 / 0.9508 | -0.0350 |
| 100 | 0.0025 | +0.0143 | +0.0413 | -0.0271 | -0.0152 | -0.0165 | 0.9818 / 0.9103 | -0.0266 |
| 100 | 0.001 | +0.0861 | +0.1051 | -0.0190 | -0.0063 | -0.0071 | 0.9183 / 0.8393 | -0.0184 |
| 100 | 0.0005 | +0.1290 | +0.1450 | -0.0160 | -0.0021 | -0.0027 | 0.8438 / 0.7724 | -0.0140 |
| 300 | 0.02 | -0.3259 | -0.2622 | -0.0636 | -0.0619 | -0.0630 | 0.9999 / 0.9972 | -0.0610 |
| 300 | 0.01 | -0.2384 | -0.1863 | -0.0521 | -0.0505 | -0.0514 | 0.9999 / 0.9948 | -0.0462 |
| 300 | 0.005 | -0.1628 | -0.1237 | -0.0391 | -0.0372 | -0.0378 | 0.9999 / 0.9897 | -0.0350 |
| 300 | 0.0025 | -0.1010 | -0.0726 | -0.0284 | -0.0262 | -0.0266 | 0.9999 / 0.9817 | -0.0266 |
| 300 | 0.001 | -0.0380 | -0.0187 | -0.0193 | -0.0153 | -0.0156 | 0.9986 / 0.9557 | -0.0184 |
| 300 | 0.0005 | -0.0021 | +0.0125 | -0.0147 | -0.0095 | -0.0097 | 0.9885 / 0.9243 | -0.0140 |

- The matched shift is negative in all 18 runs: the wave is read out earlier than its ensemble, the opposite of the
  two-dimensional unit.
- At T_ramp = 300, the row used in the paper, delta_mu matched = -0.0636, -0.0521, -0.0391, -0.0284, -0.0193, -0.0147 for hbar = 0.02, 0.01, 0.005, 0.0025, 0.001, 0.0005;
  with the hard-entry reference -0.0619, -0.0505, -0.0372, -0.0262, -0.0153, -0.0095; one-dimensional channel estimate -0.0610, -0.0462, -0.0350, -0.0266, -0.0184, -0.0140.
- At T_ramp = 300 the wave loses 0.9885 to 0.9999 of its norm to the hole and the ensemble 0.9243 to 0.9972 of its weight. At T_ramp = 30 and 100 a larger part stays in the
  shallow well that the cut has on the ridge side, which is why the paper uses T_ramp = 300 only.
- `delta_mu, level = half of the final absorption` uses, for wave and ensemble, the time at which half of the
  finally absorbed probability is reached (the level that defines `mu_dec_q` in v0.1).
