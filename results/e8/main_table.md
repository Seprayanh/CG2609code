# E8 main table

| method | dof16 PSNR | dof16 SSIM | dof16 LPIPS | dof16 FLIP | mbcam48 PSNR | mbcam48 SSIM | mbcam48 LPIPS | mbcam48 FLIP | dof16 crop bias (bike_frame / backrest / white_object) | mbcam48 crop bias (bike_frame / backrest / white_object) | x1 (6.1M) ms dof16 / mbcam48 | x4 (24.5M) ms dof16 / mbcam48 | x9 (55.2M) ms dof16 / mbcam48 | x16 (98.1M) ms dof16 / mbcam48 | truck (2.5M) ms dof16 / mbcam48 | x1 VRAM GB | x4 VRAM GB | x9 VRAM GB | x16 VRAM GB | truck VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3DGS pinhole (gsplat) | 21.57 | 0.5197 | 0.5359 | 0.2054 | 18.26 | 0.4084 | 0.5576 | 0.2878 | +0.0001 / +0.0009 / -0.0156 | +0.0021 / +0.0027 / +0.0263 | 10.51 / 10.51 | 17.68 / 17.67 | 23.87 / 23.88 | 30.20 / 30.24 | 8.88 / 8.88 | 1.2 | 3.7 | 6.3 | 12.3 | 1.3 |
| GPS pinhole | 21.70 | 0.5053 | 0.5671 | 0.2081 | 18.32 | 0.3949 | 0.5870 | 0.2886 | -0.0025 / -0.0039 / -0.0226 | -0.0005 / -0.0021 / +0.0192 | 4.46 / 4.46 | 6.56 / 6.57 | 8.99 / 8.99 | 12.37 / 12.37 | 7.55 / 7.55 | 2.2 | 3.8 | 6.4 | 10.1 | 1.8 |
| 3DGS accumulation buffer N=16 | = ref | = ref | = ref | = ref | = ref | = ref | = ref | = ref | = ref | = ref | 162.35 / 162.28 | 280.87 / 280.65 | 366.76 / 354.86 | 502.35 / 481.86 | 137.17 / 137.72 | 1.2 | 3.7 | 6.4 | 12.3 | 1.3 |
| 3DGS accumulation buffer N=64 | 45.30† | 0.9812† | 0.1655† | 0.0199† | 54.61† | 0.9978† | 0.0324† | 0.0046† | +0.0000 / +0.0000 / +0.0008 | +0.0000 / -0.0000 / +0.0000 | 647.63 / 647.87 | 1124.52 / 1121.03 | 1457.25 / 1414.97 | 2052.10 / 1912.23 | 547.86 / 549.85 | 1.2 | 3.8 | 6.4 | 12.4 | 1.3 |
| 3DGS + DOF-GS-style CoC | 26.41 | 0.9331 | 0.2202 | 0.1362 | 23.02 | 0.8538 | 0.2329 | 0.1662 | +0.0260 / -0.0000 / +0.1178 | +0.1020 / +0.0119 / +0.0521 | 26.30 / 28.27 | 74.51 / 90.76 | 153.10 / 175.44 | 275.46 / 299.84 | 16.40 / 17.62 | 1.8 | 7.1 | 16.0 | 28.5 | 1.5 |
| GPS + post-process DoF | 32.39 | 0.9399 | 0.2182 | 0.0869 | n.a. (DoF only) | n.a. (DoF only) | n.a. (DoF only) | n.a. (DoF only) | +0.0102 / +0.0005 / +0.0214 | n.a. (DoF only) | n.a. (CPU filter) | n.a. (CPU filter) | n.a. (CPU filter) | n.a. (CPU filter) | n.a. (CPU filter) | n.a. | n.a. | n.a. | n.a. | n.a. |
| GPS + v1 moment matching | 26.84 | 0.8314 | 0.4782 | 0.1190 | 22.76 | 0.7696 | 0.4558 | 0.1574 | +0.0450 / +0.0077 / +0.2522 | +0.1284 / +0.0205 / +0.0735 | 4.44 / 4.36 | 9.28 / 6.93 | 15.44 / 9.43 | 27.19 / 13.35 | 7.11 / 6.92 | 2.2 | 3.8 | 6.4 | 10.1 | 1.8 |
| GPS + interleaved R=2 (ours) | 36.29 | 0.8934 | 0.4254 | 0.0506 | 36.45 | 0.9035 | 0.3692 | 0.0496 | -0.0028 / -0.0050 / -0.0083 | -0.0033 / -0.0051 / -0.0069 | 5.33 / 5.68 | 8.84 / 8.87 | 13.15 / 12.20 | 18.67 / 17.21 | 9.64 / 10.14 | 2.2 | 3.8 | 6.4 | 10.1 | 1.8 |
| GPS + interleaved R=4 | 36.24 | 0.8921 | 0.4279 | 0.0502 | 35.88 | 0.8920 | 0.3835 | 0.0494 | -0.0027 / -0.0049 / -0.0081 | -0.0034 / -0.0051 / -0.0071 | 5.91 / 6.20 | 10.63 / 9.92 | 15.87 / 13.38 | 24.33 / 18.74 | 11.14 / 11.48 | 2.2 | 3.8 | 6.4 | 10.1 | 1.8 |

## Speed detail

| method | scene | Gaussians | pinhole ms | dof16 ms | mbcam48 ms | dof16 / GPS pinhole | mbcam48 / GPS pinhole | renders / frame | VRAM GB |
|---|---|---|---|---|---|---|---|---|---|
| 3DGS pinhole (gsplat) | x1 | 6.1M | 10.50 | 10.51 | 10.51 | 2.36 | 2.36 | 1/1/1 | 1.2 |
| 3DGS pinhole (gsplat) | x4 | 24.5M | 17.71 | 17.68 | 17.67 | 2.70 | 2.69 | 1/1/1 | 3.7 |
| 3DGS pinhole (gsplat) | x9 | 55.2M | 23.89 | 23.87 | 23.88 | 2.66 | 2.66 | 1/1/1 | 6.3 |
| 3DGS pinhole (gsplat) | x16 | 98.1M | 30.32 | 30.20 | 30.24 | 2.44 | 2.45 | 1/1/1 | 12.3 |
| 3DGS pinhole (gsplat) | truck | 2.5M | 8.88 | 8.88 | 8.88 | 1.18 | 1.18 | 1/1/1 | 1.3 |
| GPS pinhole | x1 | 6.1M | 4.46 | 4.46 | 4.46 | 1.00 | 1.00 | 1/1/1 | 2.2 |
| GPS pinhole | x4 | 24.5M | 6.56 | 6.56 | 6.57 | 1.00 | 1.00 | 1/1/1 | 3.8 |
| GPS pinhole | x9 | 55.2M | 8.99 | 8.99 | 8.99 | 1.00 | 1.00 | 1/1/1 | 6.4 |
| GPS pinhole | x16 | 98.1M | 12.36 | 12.37 | 12.37 | 1.00 | 1.00 | 1/1/1 | 10.1 |
| GPS pinhole | truck | 2.5M | 7.55 | 7.55 | 7.55 | 1.00 | 1.00 | 1/1/1 | 1.8 |
| 3DGS accumulation buffer N=16 | x1 | 6.1M | 10.51 | 162.35 | 162.28 | 36.42 | 36.40 | 1/16/16 | 1.2 |
| 3DGS accumulation buffer N=16 | x4 | 24.5M | 17.69 | 280.87 | 280.65 | 42.83 | 42.73 | 1/16/16 | 3.7 |
| 3DGS accumulation buffer N=16 | x9 | 55.2M | 23.88 | 366.76 | 354.86 | 40.81 | 39.49 | 1/16/16 | 6.4 |
| 3DGS accumulation buffer N=16 | x16 | 98.1M | 30.23 | 502.35 | 481.86 | 40.62 | 38.97 | 1/16/16 | 12.3 |
| 3DGS accumulation buffer N=16 | truck | 2.5M | 8.87 | 137.17 | 137.72 | 18.16 | 18.24 | 1/16/16 | 1.3 |
| 3DGS accumulation buffer N=64 | x1 | 6.1M | 10.51 | 647.63 | 647.87 | 145.29 | 145.33 | 1/64/64 | 1.2 |
| 3DGS accumulation buffer N=64 | x4 | 24.5M | 17.69 | 1124.52 | 1121.03 | 171.48 | 170.68 | 1/64/64 | 3.8 |
| 3DGS accumulation buffer N=64 | x9 | 55.2M | 23.84 | 1457.25 | 1414.97 | 162.13 | 157.47 | 1/64/64 | 6.4 |
| 3DGS accumulation buffer N=64 | x16 | 98.1M | 30.26 | 2052.10 | 1912.23 | 165.93 | 154.63 | 1/64/64 | 12.4 |
| 3DGS accumulation buffer N=64 | truck | 2.5M | 8.89 | 547.86 | 549.85 | 72.55 | 72.82 | 1/64/64 | 1.3 |
| 3DGS + DOF-GS-style CoC | x1 | 6.1M | 11.16 | 26.30 | 28.27 | 5.90 | 6.34 | 1/1/1 | 1.8 |
| 3DGS + DOF-GS-style CoC | x4 | 24.5M | 21.72 | 74.51 | 90.76 | 11.36 | 13.82 | 1/1/1 | 7.1 |
| 3DGS + DOF-GS-style CoC | x9 | 55.2M | 33.76 | 153.10 | 175.44 | 17.03 | 19.52 | 1/1/1 | 16.0 |
| 3DGS + DOF-GS-style CoC | x16 | 98.1M | 48.36 | 275.46 | 299.84 | 22.27 | 24.25 | 1/1/1 | 28.5 |
| 3DGS + DOF-GS-style CoC | truck | 2.5M | 8.95 | 16.40 | 17.62 | 2.17 | 2.33 | 1/1/1 | 1.5 |
| GPS + v1 moment matching | x1 | 6.1M | 4.46 | 4.44 | 4.36 | 1.00 | 0.98 | 1/1/1 | 2.2 |
| GPS + v1 moment matching | x4 | 24.5M | 6.56 | 9.28 | 6.93 | 1.41 | 1.05 | 1/1/1 | 3.8 |
| GPS + v1 moment matching | x9 | 55.2M | 8.99 | 15.44 | 9.43 | 1.72 | 1.05 | 1/1/1 | 6.4 |
| GPS + v1 moment matching | x16 | 98.1M | 12.36 | 27.19 | 13.35 | 2.20 | 1.08 | 1/1/1 | 10.1 |
| GPS + v1 moment matching | truck | 2.5M | 7.55 | 7.11 | 6.92 | 0.94 | 0.92 | 1/1/1 | 1.8 |
| GPS + interleaved R=2 (ours) | x1 | 6.1M | 4.46 | 5.33 | 5.68 | 1.19 | 1.27 | 1/1/1 | 2.2 |
| GPS + interleaved R=2 (ours) | x4 | 24.5M | 6.56 | 8.84 | 8.87 | 1.35 | 1.35 | 1/1/1 | 3.8 |
| GPS + interleaved R=2 (ours) | x9 | 55.2M | 8.99 | 13.15 | 12.20 | 1.46 | 1.36 | 1/1/1 | 6.4 |
| GPS + interleaved R=2 (ours) | x16 | 98.1M | 12.36 | 18.67 | 17.21 | 1.51 | 1.39 | 1/1/1 | 10.1 |
| GPS + interleaved R=2 (ours) | truck | 2.5M | 7.55 | 9.64 | 10.14 | 1.28 | 1.34 | 1/1/1 | 1.8 |
| GPS + interleaved R=4 | x1 | 6.1M | 4.46 | 5.91 | 6.20 | 1.33 | 1.39 | 1/1/1 | 2.2 |
| GPS + interleaved R=4 | x4 | 24.5M | 6.56 | 10.63 | 9.92 | 1.62 | 1.51 | 1/1/1 | 3.8 |
| GPS + interleaved R=4 | x9 | 55.2M | 8.99 | 15.87 | 13.38 | 1.77 | 1.49 | 1/1/1 | 6.4 |
| GPS + interleaved R=4 | x16 | 98.1M | 12.36 | 24.33 | 18.74 | 1.97 | 1.52 | 1/1/1 | 10.1 |
| GPS + interleaved R=4 | truck | 2.5M | 7.55 | 11.14 | 11.48 | 1.48 | 1.52 | 1/1/1 | 1.8 |

## Notes

- Quality: mean over the cameras c000, c050, c100 per effect, GPS methods at 64 frames (1 spp each, 2x2 SS), baselines one deterministic image; PSNR/SSIM/LPIPS/FLIP against the accumulation-buffer reference (dof16: 256 samples, mbcam48: 128 samples), 3DGS colour space.
- Crop bias: signed mean(test - ref) inside the E3 foreground crops (backrest, white_object: c050; bike_frame: c000); > 0 = too bright.
- = ref: the accumulation buffer is the reference estimator itself (unbiased; the reference uses N = 256 / 128 Sobol samples), so its quality is the reference by construction; only its speed is measured. †: the reference's own N-sample checkpoint against the full reference (Monte Carlo noise of N samples), where that checkpoint exists.
- Speed: width 1920 (height from the camera aspect: bicycle 1920x1276, i.e. 3840x2552 internal), 2x2 supersampling (gsplat renders at the internal resolution and box-downsamples), occlusion culling off, 8 cameras of the E4 path, 32 timed frames after 8 warm-up frames; cell = median over cameras of the per-camera median GPU ms per frame. Frame definitions: docs/headless_jobs.md 'E8 timing protocol' (GPS: one 1-spp frame of the progressive estimate; accumulation buffer: N renders = one finished image; DOF-GS / 3DGS pinhole: one render = one finished image).
- VRAM: GPS = device memory in use after the job (cudaMemGetInfo, incl. the CUDA context); gsplat rows = torch.cuda.max_memory_allocated (scene + peak transient, excl. context); OOM = the job ran out of memory.
- Post-process DoF: DoF only, the layered gather filter is a CPU reference implementation, so no speed.
