# 3DGS accumulation buffer at low sample counts (time-to-quality check)

gsplat accumulation buffer with N = 4/8/16/32 lens / shutter samples (scrambled Sobol, seeds 1001 and 1002,
i.e. not the reference's own samples), bicycle c000/c050/c100, against the 256 (dof16) / 128 (mbcam48)
sample reference. Mean over 3 cameras x 2 seeds. Rendered with `reference/render_reference.py --samples 32
--checkpoints 4,8,16,32` (0414, 2026-10-27).

| N | dof16 PSNR | mbcam48 PSNR | time per image, x1 6.1M (E8-S) | x16 98.1M |
|---|---|---|---|---|
| 4 | 28.45 | 28.45 | ≈ 41 ms | ≈ 125 ms |
| 8 | 32.23 | 33.00 | ≈ 81 ms | ≈ 250 ms |
| 16 | 36.67 | 39.45 | 162 ms | 502 ms |
| 32 | 40.65 | 46.49 | ≈ 324 ms | ≈ 1000 ms |

For comparison, ours (GPS + interleaved R=2, 0009) at 64 frames reaches 36.20 (dof16) / 36.46 dB (mbcam48)
in 64 × 5.31 / 5.70 ms = 340 / 365 ms on x1 and 64 × 15.2 ms ≈ 970 ms on x16. Times for N ≠ 16, 64 are
scaled linearly from the measured N = 16 / 64 rows (E8-S: the accumulation buffer is N full rasterisations).
