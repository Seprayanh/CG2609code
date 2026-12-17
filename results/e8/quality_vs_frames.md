# E8 quality vs frames

Mean over cameras c000, c050, c100. GPS rows at 64 (E8 quality run), 256 and 1024 frames (`eval/configs/e8_quality_frames.yaml`); baselines are one deterministic image (frame count does not apply). Reference: accumulation buffer, 256 (dof16) / 128 (mbcam48) samples.

## dof16

| method | frames | PSNR | SSIM | LPIPS | FLIP |
|---|---|---|---|---|---|
| GPS + interleaved R=2 (ours) | 64 | 36.29 | 0.8934 | 0.4254 | 0.0506 |
| GPS + interleaved R=2 (ours) | 256 | 40.49 | 0.9676 | 0.3078 | 0.0464 |
| GPS + interleaved R=2 (ours) | 1024 | 43.06 | 0.9892 | 0.1828 | 0.0453 |
| GPS + interleaved R=4 | 64 | 36.24 | 0.8921 | 0.4279 | 0.0502 |
| GPS + interleaved R=4 | 256 | 40.50 | 0.9677 | 0.3096 | 0.0463 |
| GPS + interleaved R=4 | 1024 | 43.05 | 0.9892 | 0.1829 | 0.0453 |
| GPS + v1 moment matching | 64 | 26.84 | 0.8314 | 0.4782 | 0.1190 |
| GPS + v1 moment matching | 256 | 27.22 | 0.9070 | 0.3948 | 0.1175 |
| GPS + v1 moment matching | 1024 | 27.32 | 0.9295 | 0.3155 | 0.1171 |
| GPS pinhole | 64 | 21.70 | 0.5053 | 0.5671 | 0.2081 |
| GPS pinhole | 256 | 21.78 | 0.5237 | 0.5413 | 0.2079 |
| GPS pinhole | 1024 | 21.80 | 0.5287 | 0.5298 | 0.2078 |
| GPS + post-process DoF | – | 32.39 | 0.9399 | 0.2182 | 0.0869 |
| 3DGS + DOF-GS-style CoC | – | 26.41 | 0.9331 | 0.2202 | 0.1362 |
| 3DGS pinhole | – | 21.57 | 0.5197 | 0.5359 | 0.2054 |

## mbcam48

| method | frames | PSNR | SSIM | LPIPS | FLIP |
|---|---|---|---|---|---|
| GPS + interleaved R=2 (ours) | 64 | 36.45 | 0.9035 | 0.3692 | 0.0496 |
| GPS + interleaved R=2 (ours) | 256 | 40.65 | 0.9719 | 0.2338 | 0.0459 |
| GPS + interleaved R=2 (ours) | 1024 | 43.13 | 0.9915 | 0.0970 | 0.0449 |
| GPS + interleaved R=4 | 64 | 35.88 | 0.8920 | 0.3835 | 0.0494 |
| GPS + interleaved R=4 | 256 | 40.24 | 0.9678 | 0.2530 | 0.0458 |
| GPS + interleaved R=4 | 1024 | 42.98 | 0.9907 | 0.1065 | 0.0449 |
| GPS + v1 moment matching | 64 | 22.76 | 0.7696 | 0.4558 | 0.1574 |
| GPS + v1 moment matching | 256 | 22.91 | 0.8328 | 0.3618 | 0.1562 |
| GPS + v1 moment matching | 1024 | 22.95 | 0.8511 | 0.2776 | 0.1559 |
| GPS pinhole | 64 | 18.32 | 0.3949 | 0.5870 | 0.2886 |
| GPS pinhole | 256 | 18.36 | 0.4103 | 0.5632 | 0.2885 |
| GPS pinhole | 1024 | 18.37 | 0.4145 | 0.5534 | 0.2885 |
| 3DGS + DOF-GS-style CoC | – | 23.02 | 0.8538 | 0.2329 | 0.1662 |
| 3DGS pinhole | – | 18.26 | 0.4084 | 0.5576 | 0.2878 |
