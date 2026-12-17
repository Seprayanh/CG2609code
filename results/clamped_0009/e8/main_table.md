# E8 main table

| method | dof16 PSNR | dof16 SSIM | dof16 LPIPS | dof16 FLIP | mbcam48 PSNR | mbcam48 SSIM | mbcam48 LPIPS | mbcam48 FLIP | dof16 crop bias (bike_frame / backrest / white_object) | mbcam48 crop bias (bike_frame / backrest / white_object) | x1 (6.1M) ms dof16 / mbcam48 | x4 (24.5M) ms dof16 / mbcam48 | x9 (55.2M) ms dof16 / mbcam48 | x16 (98.1M) ms dof16 / mbcam48 | truck (2.5M) ms dof16 / mbcam48 | x1 VRAM GB | x4 VRAM GB | x9 VRAM GB | x16 VRAM GB | truck VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3DGS pinhole (gsplat) | 21.57 | 0.5197 | 0.5359 | 0.2054 | 18.26 | 0.4084 | 0.5576 | 0.2878 | +0.0001 / +0.0009 / -0.0156 | +0.0021 / +0.0027 / +0.0263 | 10.50 / 10.49 | 17.70 / 17.70 | 23.90 / 23.87 | 30.17 / 30.26 | 8.87 / 8.86 | 1.2 | 3.7 | 6.3 | 12.3 | 1.3 |
| GPS pinhole | 21.70 | 0.5053 | 0.5671 | 0.2081 | 18.32 | 0.3949 | 0.5870 | 0.2886 | -0.0025 / -0.0039 / -0.0226 | -0.0005 / -0.0021 / +0.0192 | 4.45 / 4.45 | 6.55 / 6.55 | 8.98 / 8.98 | 12.37 / 12.37 | 7.55 / 7.55 | 2.2 | 3.8 | 6.4 | 10.1 | 1.8 |
| 3DGS accumulation buffer N=16 | = ref | = ref | = ref | = ref | = ref | = ref | = ref | = ref | = ref | = ref | 162.14 / 162.02 | 280.90 / 280.51 | 367.15 / 355.37 | 501.90 / 481.87 | 137.11 / 137.33 | 1.2 | 3.7 | 6.4 | 12.3 | 1.3 |
| 3DGS accumulation buffer N=64 | 45.30† | 0.9812† | 0.1655† | 0.0199† | = ref | = ref | = ref | = ref | +0.0000 / +0.0000 / +0.0008 | = ref | 646.50 / 646.70 | 1124.56 / 1121.01 | 1458.97 / 1418.23 | 2051.20 / 1911.80 | 547.49 / 548.50 | 1.2 | 3.8 | 6.4 | 12.4 | 1.3 |
| 3DGS + DOF-GS-style CoC | 26.38 | 0.9326 | 0.2210 | 0.1367 | 23.02 | 0.8538 | 0.2329 | 0.1662 | +0.0262 / -0.0010 / +0.1178 | +0.1020 / +0.0119 / +0.0521 | 26.45 / 28.29 | 76.13 / 90.74 | 152.47 / 175.61 | 265.94 / 299.82 | 16.40 / 17.60 | 1.8 | 7.1 | 16.0 | 28.5 | 1.5 |
| GPS + post-process DoF | 32.38 | 0.9399 | 0.2182 | 0.0871 | n.a. (DoF only) | n.a. (DoF only) | n.a. (DoF only) | n.a. (DoF only) | +0.0102 / +0.0007 / +0.0214 | n.a. (DoF only) | n.a. (CPU filter) | n.a. (CPU filter) | n.a. (CPU filter) | n.a. (CPU filter) | n.a. (CPU filter) | n.a. | n.a. | n.a. | n.a. | n.a. |
| GPS + v1 moment matching | 26.84 | 0.8315 | 0.4779 | 0.1188 | 22.76 | 0.7694 | 0.4562 | 0.1577 | +0.0451 / +0.0083 / +0.2528 | +0.1291 / +0.0202 / +0.0728 | 4.45 / 4.37 | 6.75 / 6.63 | 9.06 / 8.84 | 12.57 / 12.29 | 7.14 / 6.94 | 2.2 | 3.8 | 6.4 | 10.1 | 1.8 |
| GPS + interleaved R=2 (ours) | 36.20 | 0.8932 | 0.4252 | 0.0515 | 36.46 | 0.9032 | 0.3694 | 0.0488 | -0.0027 / -0.0059 / -0.0085 | -0.0026 / -0.0053 / -0.0075 | 5.31 / 5.70 | 8.19 / 8.47 | 10.90 / 11.32 | 15.18 / 15.59 | 9.53 / 10.12 | 2.2 | 3.8 | 6.4 | 10.1 | 1.8 |
| GPS + interleaved R=4 | 36.16 | 0.8918 | 0.4275 | 0.0511 | 35.89 | 0.8916 | 0.3839 | 0.0487 | -0.0026 / -0.0059 / -0.0080 | -0.0026 / -0.0052 / -0.0077 | 5.88 / 6.22 | 9.31 / 9.49 | 12.12 / 12.45 | 17.12 / 17.22 | 10.97 / 11.44 | 2.2 | 3.8 | 6.4 | 10.1 | 1.8 |

## Speed detail

| method | scene | Gaussians | pinhole ms | dof16 ms | mbcam48 ms | dof16 / GPS pinhole | mbcam48 / GPS pinhole | renders / frame | VRAM GB |
|---|---|---|---|---|---|---|---|---|---|
| 3DGS pinhole (gsplat) | x1 | 6.1M | 10.49 | 10.50 | 10.49 | 2.36 | 2.36 | 1/1/1 | 1.2 |
| 3DGS pinhole (gsplat) | x4 | 24.5M | 17.68 | 17.70 | 17.70 | 2.70 | 2.70 | 1/1/1 | 3.7 |
| 3DGS pinhole (gsplat) | x9 | 55.2M | 23.91 | 23.90 | 23.87 | 2.66 | 2.66 | 1/1/1 | 6.3 |
| 3DGS pinhole (gsplat) | x16 | 98.1M | 30.25 | 30.17 | 30.26 | 2.44 | 2.45 | 1/1/1 | 12.3 |
| 3DGS pinhole (gsplat) | truck | 2.5M | 8.86 | 8.87 | 8.86 | 1.18 | 1.17 | 1/1/1 | 1.3 |
| GPS pinhole | x1 | 6.1M | 4.45 | 4.45 | 4.45 | 1.00 | 1.00 | 1/1/1 | 2.2 |
| GPS pinhole | x4 | 24.5M | 6.55 | 6.55 | 6.55 | 1.00 | 1.00 | 1/1/1 | 3.8 |
| GPS pinhole | x9 | 55.2M | 8.98 | 8.98 | 8.98 | 1.00 | 1.00 | 1/1/1 | 6.4 |
| GPS pinhole | x16 | 98.1M | 12.36 | 12.37 | 12.37 | 1.00 | 1.00 | 1/1/1 | 10.1 |
| GPS pinhole | truck | 2.5M | 7.61 | 7.55 | 7.55 | 1.00 | 1.00 | 1/1/1 | 1.8 |
| 3DGS accumulation buffer N=16 | x1 | 6.1M | 10.50 | 162.14 | 162.02 | 36.41 | 36.39 | 1/16/16 | 1.2 |
| 3DGS accumulation buffer N=16 | x4 | 24.5M | 17.68 | 280.90 | 280.51 | 42.87 | 42.82 | 1/16/16 | 3.7 |
| 3DGS accumulation buffer N=16 | x9 | 55.2M | 23.89 | 367.15 | 355.37 | 40.86 | 39.56 | 1/16/16 | 6.4 |
| 3DGS accumulation buffer N=16 | x16 | 98.1M | 30.19 | 501.90 | 481.87 | 40.58 | 38.96 | 1/16/16 | 12.3 |
| 3DGS accumulation buffer N=16 | truck | 2.5M | 8.86 | 137.11 | 137.33 | 18.17 | 18.20 | 1/16/16 | 1.3 |
| 3DGS accumulation buffer N=64 | x1 | 6.1M | 10.49 | 646.50 | 646.70 | 145.16 | 145.26 | 1/64/64 | 1.2 |
| 3DGS accumulation buffer N=64 | x4 | 24.5M | 17.70 | 1124.56 | 1121.01 | 171.62 | 171.14 | 1/64/64 | 3.8 |
| 3DGS accumulation buffer N=64 | x9 | 55.2M | 23.91 | 1458.97 | 1418.23 | 162.39 | 157.86 | 1/64/64 | 6.4 |
| 3DGS accumulation buffer N=64 | x16 | 98.1M | 30.16 | 2051.20 | 1911.80 | 165.86 | 154.58 | 1/64/64 | 12.4 |
| 3DGS accumulation buffer N=64 | truck | 2.5M | 8.87 | 547.49 | 548.50 | 72.55 | 72.68 | 1/64/64 | 1.3 |
| 3DGS + DOF-GS-style CoC | x1 | 6.1M | 11.15 | 26.45 | 28.29 | 5.94 | 6.35 | 1/1/1 | 1.8 |
| 3DGS + DOF-GS-style CoC | x4 | 24.5M | 21.72 | 76.13 | 90.74 | 11.62 | 13.85 | 1/1/1 | 7.1 |
| 3DGS + DOF-GS-style CoC | x9 | 55.2M | 33.86 | 152.47 | 175.61 | 16.97 | 19.55 | 1/1/1 | 16.0 |
| 3DGS + DOF-GS-style CoC | x16 | 98.1M | 48.30 | 265.94 | 299.82 | 21.50 | 24.24 | 1/1/1 | 28.5 |
| 3DGS + DOF-GS-style CoC | truck | 2.5M | 8.94 | 16.40 | 17.60 | 2.17 | 2.33 | 1/1/1 | 1.5 |
| GPS + v1 moment matching | x1 | 6.1M | 4.45 | 4.45 | 4.37 | 1.00 | 0.98 | 1/1/1 | 2.2 |
| GPS + v1 moment matching | x4 | 24.5M | 6.55 | 6.75 | 6.63 | 1.03 | 1.01 | 1/1/1 | 3.8 |
| GPS + v1 moment matching | x9 | 55.2M | 8.98 | 9.06 | 8.84 | 1.01 | 0.98 | 1/1/1 | 6.4 |
| GPS + v1 moment matching | x16 | 98.1M | 12.36 | 12.57 | 12.29 | 1.02 | 0.99 | 1/1/1 | 10.1 |
| GPS + v1 moment matching | truck | 2.5M | 7.61 | 7.14 | 6.94 | 0.95 | 0.92 | 1/1/1 | 1.8 |
| GPS + interleaved R=2 (ours) | x1 | 6.1M | 4.45 | 5.31 | 5.70 | 1.19 | 1.28 | 1/1/1 | 2.2 |
| GPS + interleaved R=2 (ours) | x4 | 24.5M | 6.55 | 8.19 | 8.47 | 1.25 | 1.29 | 1/1/1 | 3.8 |
| GPS + interleaved R=2 (ours) | x9 | 55.2M | 8.98 | 10.90 | 11.32 | 1.21 | 1.26 | 1/1/1 | 6.4 |
| GPS + interleaved R=2 (ours) | x16 | 98.1M | 12.36 | 15.18 | 15.59 | 1.23 | 1.26 | 1/1/1 | 10.1 |
| GPS + interleaved R=2 (ours) | truck | 2.5M | 7.61 | 9.53 | 10.12 | 1.26 | 1.34 | 1/1/1 | 1.8 |
| GPS + interleaved R=4 | x1 | 6.1M | 4.45 | 5.88 | 6.22 | 1.32 | 1.40 | 1/1/1 | 2.2 |
| GPS + interleaved R=4 | x4 | 24.5M | 6.55 | 9.31 | 9.49 | 1.42 | 1.45 | 1/1/1 | 3.8 |
| GPS + interleaved R=4 | x9 | 55.2M | 8.98 | 12.12 | 12.45 | 1.35 | 1.39 | 1/1/1 | 6.4 |
| GPS + interleaved R=4 | x16 | 98.1M | 12.36 | 17.12 | 17.22 | 1.38 | 1.39 | 1/1/1 | 10.1 |
| GPS + interleaved R=4 | truck | 2.5M | 7.61 | 10.97 | 11.44 | 1.45 | 1.52 | 1/1/1 | 1.8 |

## Notes

- Quality: mean over the cameras c000, c050, c100 per effect, GPS methods at 64 frames (1 spp each, 2x2 SS), baselines one deterministic image; PSNR/SSIM/LPIPS/FLIP against the accumulation-buffer reference (dof16: 256 samples, mbcam48: 128 samples), 3DGS colour space.
- Crop bias: signed mean(test - ref) inside the E3 foreground crops (backrest, white_object: c050; bike_frame: c000); > 0 = too bright.
- = ref: the accumulation buffer is the reference estimator itself (unbiased; the reference uses N = 256 / 128 Sobol samples), so its quality is the reference by construction; only its speed is measured. †: the reference's own N-sample checkpoint against the full reference (Monte Carlo noise of N samples), where that checkpoint exists.
- Speed: width 1920 (height from the camera aspect: bicycle 1920x1276, i.e. 3840x2552 internal), 2x2 supersampling (gsplat renders at the internal resolution and box-downsamples), occlusion culling off, 8 cameras of the E4 path, 32 timed frames after 8 warm-up frames; cell = median over cameras of the per-camera median GPU ms per frame. Frame definitions: docs/headless_jobs.md 'E8 timing protocol' (GPS: one 1-spp frame of the progressive estimate; accumulation buffer: N renders = one finished image; DOF-GS / 3DGS pinhole: one render = one finished image).
- VRAM: GPS = device memory in use after the job (cudaMemGetInfo, incl. the CUDA context); gsplat rows = torch.cuda.max_memory_allocated (scene + peak transient, excl. context); OOM = the job ran out of memory.
- Post-process DoF: DoF only, the layered gather filter is a CPU reference implementation, so no speed.
