# T3b: multi-layer DoF bias (results/multilayer)

1 configurations; reference = lens average (2048 Sobol samples) of the analytic front-to-back composite of GPS pinhole layer coverages. v1/per-point converged values are closed form; interleaved values are Monte Carlo (frames and standard error in table.csv).

## Pass criteria

- A_interleaved_R124_decrease_and_below_2e-3: **PASS** (interleaved R=1/2/4: RMSE at 16 >= 256 >= [4096, if final >= 8192] >= final frames (2% slack), final < 0.5x the 16-frame value, and final MC RMSE < 2e-3, in every configuration)
- B_moment_too_opaque_and_rmse_floor: **PASS** (moment: mass ratio > 1.05, MC RMSE >= 0.9x closed-form floor, floor > 2x the R=1 MC RMSE, in every configuration)
- C_per_point_offset_biased: **PASS** (per_point_offset: mass ratio > 1.05 and closed-form RMSE > the R=1 MC RMSE, in every configuration)
- D_R2_R4_same_converged_rmse_as_R1: **PASS** (pooled bias estimate sqrt(mean(rmse_mc^2 - se^2)) of R=2/4 <= that of R=1 + 5e-4, and R=2/4 MC RMSE < 2e-3 in every configuration)

Stricter first-draft variants (see summary.json `criteria_definitions.strict_variants`):

- B_strict_floor_above_2e-3: pass; failing: []
- C_strict_rmse_above_2e-3_and_3x_R1: pass; failing: []
- D_strict_per_config_debiased_within_5e-4: pass; failing: []

Pooled noise analysis of the interleaved estimators (rmse_mc^2 / se^2 is 1 for an unbiased estimator up to noise):

| method | pooled bias RMSE | 2-sigma upper bound | rmse^2/se^2 mean (min-max) |
|---|---|---|---|
| shared sample (R=1) | 1.5e-04 | nan | 1.086 (1.09-1.09) |
| interleaved R=2 | 1.0e-04 | nan | 1.041 (1.04-1.04) |
| interleaved R=4 | 0.0e+00 | nan | 0.977 (0.98-0.98) |

## Aggregate over all configurations

| method | RMSE median | RMSE max | debiased RMSE max | mass ratio min / median / max | PSNR 4 / 16 / 64 frames (dB, output res.) | frames (median) |
|---|---|---|---|---|---|---|
| v1 moment matching | 0.0317 | 0.0317 | 0.0318 | 1.763 / 1.763 / 1.763 | 26.6 / 28.8 / 29.7 | 1024 |
| per-point offset | 0.0363 | 0.0363 | 0.0363 | 2.037 / 2.037 / 2.037 | 25.7 / 27.8 / 28.5 | 1024 |
| shared sample (R=1) | 0.0005 | 0.0005 | 0.0001 | 1.001 / 1.001 / 1.001 | 27.3 / 33.4 / 39.4 | 48128 |
| interleaved R=2 | 0.0005 | 0.0005 | 0.0001 | 1.000 / 1.000 / 1.000 | 31.7 / 37.8 / 43.9 | 48128 |
| interleaved R=4 | 0.0005 | 0.0005 | 0.0000 | 1.001 / 1.001 / 1.001 | 31.0 / 37.0 / 43.1 | 48128 |

## Converged RMSE vs reference

| N | alpha | geometry | c | sigma | v1 moment | per-point | R=1 | R=2 | R=4 |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 0.5 | coincident | 16 | 3.0 | 0.0317 | 0.0363 | 0.0005 | 0.0005 | 0.0005 |

## Opacity mass ratio over the foreground crop

| N | alpha | geometry | c | sigma | v1 moment | per-point | R=1 | R=2 | R=4 |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 0.5 | coincident | 16 | 3.0 | 1.763 | 2.037 | 1.001 | 1.000 | 1.001 |

## PSNR of a 4-frame average (dB, output resolution)

| N | alpha | geometry | c | sigma | v1 moment | per-point | R=1 | R=2 | R=4 |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 0.5 | coincident | 16 | 3.0 | 26.6 | 25.7 | 27.3 | 31.7 | 31.0 |
