# E8 quality vs frames

Mean over cameras c000, c050, c100. GPS rows at 64 (E8 quality run), 256 and 1024 frames (`eval/configs/e8_quality_frames.yaml`); baselines are one deterministic image (frame count does not apply). Reference: accumulation buffer, 256 (dof16) / 128 (mbcam48) samples.

## dof16

| method | frames | PSNR | SSIM | LPIPS | FLIP |
|---|---|---|---|---|---|
| GPS + interleaved R=2 (ours) | 64 | 36.20 | 0.8932 | 0.4252 | 0.0515 |
| GPS + interleaved R=2 (ours) | 256 | 40.29 | 0.9674 | 0.3080 | 0.0473 |
| GPS + interleaved R=2 (ours) | 1024 | 42.77 | 0.9890 | 0.1825 | 0.0462 |
| GPS + interleaved R=4 | 64 | 36.16 | 0.8918 | 0.4275 | 0.0511 |
| GPS + interleaved R=4 | 256 | 40.30 | 0.9675 | 0.3102 | 0.0472 |
| GPS + interleaved R=4 | 1024 | 42.76 | 0.9891 | 0.1831 | 0.0462 |
| GPS + v1 moment matching | 64 | 26.84 | 0.8315 | 0.4779 | 0.1188 |
| GPS + v1 moment matching | 256 | 27.22 | 0.9069 | 0.3945 | 0.1173 |
| GPS + v1 moment matching | 1024 | 27.32 | 0.9294 | 0.3151 | 0.1169 |
| GPS pinhole | 64 | 21.70 | 0.5053 | 0.5671 | 0.2081 |
| GPS pinhole | 256 | 21.78 | 0.5237 | 0.5413 | 0.2079 |
| GPS pinhole | 1024 | 21.80 | 0.5287 | 0.5298 | 0.2078 |
| GPS + post-process DoF | – | 32.38 | 0.9399 | 0.2182 | 0.0871 |
| 3DGS + DOF-GS-style CoC | – | 26.38 | 0.9326 | 0.2210 | 0.1367 |
| 3DGS pinhole | – | 21.57 | 0.5197 | 0.5359 | 0.2054 |

## mbcam48

| method | frames | PSNR | SSIM | LPIPS | FLIP |
|---|---|---|---|---|---|
| GPS + interleaved R=2 (ours) | 64 | 36.46 | 0.9032 | 0.3694 | 0.0488 |
| GPS + interleaved R=2 (ours) | 256 | 40.70 | 0.9718 | 0.2344 | 0.0446 |
| GPS + interleaved R=2 (ours) | 1024 | 43.29 | 0.9915 | 0.0971 | 0.0434 |
| GPS + interleaved R=4 | 64 | 35.89 | 0.8916 | 0.3839 | 0.0487 |
| GPS + interleaved R=4 | 256 | 40.30 | 0.9677 | 0.2538 | 0.0445 |
| GPS + interleaved R=4 | 1024 | 43.13 | 0.9907 | 0.1068 | 0.0435 |
| GPS + v1 moment matching | 64 | 22.76 | 0.7694 | 0.4562 | 0.1577 |
| GPS + v1 moment matching | 256 | 22.91 | 0.8327 | 0.3620 | 0.1564 |
| GPS + v1 moment matching | 1024 | 22.95 | 0.8511 | 0.2774 | 0.1561 |
| GPS pinhole | 64 | 18.32 | 0.3949 | 0.5870 | 0.2886 |
| GPS pinhole | 256 | 18.36 | 0.4103 | 0.5632 | 0.2885 |
| GPS pinhole | 1024 | 18.37 | 0.4145 | 0.5534 | 0.2885 |
| 3DGS + DOF-GS-style CoC | – | 23.02 | 0.8538 | 0.2329 | 0.1662 |
| 3DGS pinhole | – | 18.26 | 0.4084 | 0.5576 | 0.2878 |
