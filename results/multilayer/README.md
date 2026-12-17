# T3b: multi-layer depth-of-field bias

Produced by `prototype/test_multilayer.py` (plan v2, `docs/plan_v2_interleaved.md` Sec. 4.1 item B).

## Rerun

```bash
python prototype/test_multilayer.py                    # full grid, about 13 min on 2 CPU cores
python prototype/test_multilayer.py --quick --out /tmp/ml   # 2 configurations, under 1 min
python tests/test_interleave_proto.py                  # unit tests of the sampler (2 s)
```

Options: `--max-frames` (MC frame cap for the interleaved methods, default 20000),
`--min-frames` (4096), `--se-target` (stop early once the RMS standard error of the
mean image is below this, default 1e-3), `--baseline-frames` (MC frames for v1 / per-point,
default 4096; their converged value is closed form), `--n-lens` (reference lens samples,
default 2048), `--sub` (pixel quadrature, 8 for sigma 1.1; sigma >= 2 uses half of it),
`--jobs` (processes, default 2). Needs numpy, scipy and matplotlib only.

## Setup

- 72 configurations: N in {2, 4, 8} stacked Gaussians x alpha in {0.5, 0.9, 1.0} x geometry
  {coincident, offset (each layer 0.5 sigma right of the previous one)} x CoC c in {8, 16} px x
  isotropic sigma in {1.1, 3.0} px (render-buffer px).
- Thin lens with f = 1000 px, z_f = 1, A = 0.01. The stack is in front of focus at
  z0 = 1 / (c / (f A) + 1 / z_f), and layer k is at z0 (1 + 1e-3 k), so the layers differ in depth
  but have nearly the same CoC. Layer colours are distinct (red, blue, green, orange, ...)
  front to back on a white background, so the layer order is visible.
- Reference: for each of 2048 scrambled-Sobol lens samples, each layer is moved by
  f a (1/z_f - 1/z_k) and its analytic pinhole-GPS coverage P_k = 1 - exp(-Lambda_k) is computed.
  This is what pinhole GPS converges to: -ln(1 - alpha G) integrated over the pixel, the 3-sigma
  tile rectangle and the 1/255 corner cutoff. The layers are then alpha-composited analytically,
  and the result is averaged over the lens samples. No splatting is involved. `ref_vs_ref_3dgs_rmse`
  in `summary.json` gives the difference to the same composite with 3DGS per-pixel alpha.
- Methods: v1 moment matching (`moment`, prototype "ours"), `per_point_offset`, shared sample
  (`interleaved_R1`), and interleaved R=2 and R=4 (`prototype/gps_proto.py`, mode `interleaved`).
  - v1 and per-point treat every Gaussian as an independent Poisson process, so their expected
    image has a closed form. That closed form is their "converged" value (`conv_source`). Their
    MC runs are used for PSNR and for the convergence plot.
  - The interleaved estimators are measured by MC only.

## Files

- `table.csv`: one row per configuration and method. RMSE metrics:
  - `rmse_conv`: the converged RMSE.
  - `rmse_mc`: RMSE of the MC running mean, together with its standard error `se` and
    `rmse_debiased` = sqrt(rmse_mc^2 - se^2).
  - `rmse_mc_{16,256,4096}`: RMSE at those frame counts.

  It also has:
  - `mass_ratio`: opacity mass over the foreground crop divided by the reference's.
  - `psnr{4,16,64}`: expected PSNR of a 4/16/64-frame average after the 2x2 box filter
    (GPS ss=2). The `_buf` variants are at buffer resolution.
- `table.md`: pass criteria, an aggregate table and per-configuration RMSE, mass ratio and
  4-frame PSNR.
- `summary.json`: criteria, the configurations that failed each criterion, aggregates, settings
  and per-configuration extras.
- `profiles_*.png`: row through the stack showing opacity, mean RGB and the difference to the
  reference, for the five methods and the reference.
- `convergence.png`: RMSE vs frames for six representative configurations. Dotted lines mark the
  closed-form floors of v1 and per-point.
- `run.log`: console output of the run that produced these files.

## Pass criteria (computed in the script)

- A: for interleaved R=1/2/4, RMSE decreases from 16 to 256 to 4096 to the final frame count
  (2% slack), the final value is below half of the 16-frame value, and the final MC RMSE is
  below 2e-3, in every configuration.
- B: v1 moment matching has mass ratio > 1.05, its MC RMSE stays at or above 0.9x its
  closed-form floor, and that floor is more than 2x the R=1 MC RMSE, in every configuration.
- C: per-point offset has mass ratio > 1.05, and its closed-form RMSE is above the R=1 MC RMSE,
  in every configuration.
- D: the pooled bias estimate sqrt(mean over configurations of (rmse_mc^2 - se^2)) for R=2 and
  for R=4 is at most the R=1 value + 5e-4, and R=2/4 stay below 2e-3 everywhere.

The first-draft (strict) variants are also recorded in `summary.json` (`strict_variants`):

- B and C additionally required an absolute RMSE > 2e-3, which fails for faint low-alpha stacks
  where most of the image is background.
- D compared per-configuration debiased RMSEs. At se ~ 1e-3 that comparison is dominated by MC noise.
- A also used the 4096-frame checkpoint when a run stopped just after it. This failed once, for R=1
  at N8 alpha 1 coincident c8 sigma 1.1: going from 4096 to 4352 frames the RMSE moved from
  9.02e-4 to 9.25e-4, which is noise.

`python prototype/test_multilayer.py --from-csv` recomputes the criteria, `table.md` and
`summary.json` from an existing `table.csv` without rendering.

## Recheck of the one strict-D outlier

`recheck_D/` reruns the configuration where the strict per-configuration D check failed: N=8,
alpha 0.5, coincident, c 16, sigma 3 (main run: R=4 RMSE 1.14e-3 at se 1.0e-3). The rerun uses
independent seeds and a smaller standard-error target:

    python prototype/test_multilayer.py --only N8_alpha0.5_coincident_c16_sigma3.0 --se-target 5e-4 \
        --max-frames 50000 --baseline-frames 1024 --jobs 1 --out results/multilayer/recheck_D

At 48128 frames the RMSE is 5.21e-4 for R=1, 5.10e-4 for R=2 and 4.94e-4 for R=4, with se = 5.0e-4
in each case, so the original excess was MC noise. The run takes 74 s.
