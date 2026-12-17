# E9 time to quality

GPU time on an A100 (E8 timing protocol, median over the 3 quality cameras) against quality (mean over the same cameras; accumulation buffer also over 2 seeds). GPS methods: frames x per-frame time. Accumulation buffer: N x the 3DGS pinhole time (N rasterisations). Points from `eval/configs/e9_time_to_quality.yaml`, `eval/tools/time_to_quality.py`.

## 6.1 M Gaussians (bicycle)

| effect | method | N / frames | time ms | PSNR | FLIP |
|---|---|---|---|---|---|
| dof16 | r2 | 1 | 6.4 | 18.77 | 0.1949 |
| dof16 | r2 | 4 | 25.4 | 24.76 | 0.1107 |
| dof16 | r2 | 16 | 101.8 | 30.67 | 0.0682 |
| dof16 | r2 | 64 | 407.2 | 36.18 | 0.0517 |
| dof16 | r2 | 256 | 1628.7 | 40.29 | 0.0473 |
| dof16 | r2 | 1024 | 6515.0 | 42.77 | 0.0462 |
| dof16 | moment | 1 | 5.2 | 18.15 | 0.1998 |
| dof16 | moment | 4 | 20.7 | 22.73 | 0.1429 |
| dof16 | moment | 16 | 82.7 | 25.62 | 0.1244 |
| dof16 | moment | 64 | 330.9 | 26.84 | 0.1188 |
| dof16 | moment | 256 | 1323.4 | 27.22 | 0.1173 |
| dof16 | moment | 1024 | 5293.7 | 27.32 | 0.1169 |
| dof16 | accum | 1 | 11.3 | 19.96 | 0.2482 |
| dof16 | accum | 4 | 45.3 | 28.45 | 0.1098 |
| dof16 | accum | 16 | 181.2 | 36.67 | 0.0476 |
| dof16 | accum | 64 | 724.8 | 44.76 | 0.0205 |
| dof16 | dofgs | 1 | 28.5 | 26.38 | 0.1367 |
| mbcam48 | r2 | 1 | 6.8 | 18.96 | 0.1828 |
| mbcam48 | r2 | 4 | 27.2 | 25.15 | 0.0944 |
| mbcam48 | r2 | 16 | 108.7 | 31.09 | 0.0607 |
| mbcam48 | r2 | 64 | 434.7 | 36.45 | 0.0489 |
| mbcam48 | r2 | 256 | 1738.8 | 40.70 | 0.0446 |
| mbcam48 | r2 | 1024 | 6955.1 | 43.29 | 0.0434 |
| mbcam48 | moment | 1 | 5.2 | 17.23 | 0.2249 |
| mbcam48 | moment | 4 | 20.7 | 20.59 | 0.1776 |
| mbcam48 | moment | 16 | 82.6 | 22.21 | 0.1623 |
| mbcam48 | moment | 64 | 330.5 | 22.76 | 0.1577 |
| mbcam48 | moment | 256 | 1322.2 | 22.91 | 0.1564 |
| mbcam48 | moment | 1024 | 5288.7 | 22.95 | 0.1561 |
| mbcam48 | accum | 1 | 11.3 | 19.15 | 0.2648 |
| mbcam48 | accum | 4 | 45.3 | 28.45 | 0.1101 |
| mbcam48 | accum | 16 | 181.2 | 39.45 | 0.0339 |
| mbcam48 | accum | 64 | 724.8 | 52.41 | 0.0086 |
| mbcam48 | dofgs | 1 | 28.5 | 23.02 | 0.1662 |

Measured per image: 3DGS pinhole 11.32 ms, accumulation N=16 175.1 ms (the curve uses 16 x pinhole = 181.2 ms). GPS per frame: dof16 gps_pinhole 5.17, dof16 moment 5.17, dof16 r2 6.36, dof16nc gps_pinhole 5.17, dof16nc moment 5.17, dof16nc r2 6.38, mbcam48 gps_pinhole 5.16, mbcam48 moment 5.16, mbcam48 r2 6.79, mbcam48nc gps_pinhole 5.16, mbcam48nc moment 5.17, mbcam48nc r2 6.81 ms.

## 98.1 M Gaussians (bicycle x16)

| effect | method | N / frames | time ms | PSNR | FLIP |
|---|---|---|---|---|---|
| dof16 | r2 | 1 | 15.2 | 17.69 | 0.3045 |
| dof16 | r2 | 4 | 61.0 | 21.35 | 0.2515 |
| dof16 | r2 | 16 | 243.8 | 23.63 | 0.2245 |
| dof16 | r2 | 64 | 975.2 | 24.47 | 0.2148 |
| dof16 | r2 | 256 | 3900.9 | 24.68 | 0.2130 |
| dof16 | r2 | 1024 | 15603.5 | 24.74 | 0.2130 |
| dof16 | moment | 1 | 12.3 | 15.88 | 0.3086 |
| dof16 | moment | 4 | 49.4 | 17.81 | 0.2900 |
| dof16 | moment | 16 | 197.4 | 18.50 | 0.2846 |
| dof16 | moment | 64 | 789.7 | 18.69 | 0.2831 |
| dof16 | moment | 256 | 3159.0 | 18.74 | 0.2829 |
| dof16 | moment | 1024 | 12635.9 | 18.75 | 0.2829 |
| dof16 | accum | 1 | 34.1 | 16.64 | 0.3920 |
| dof16 | accum | 4 | 136.3 | 23.63 | 0.2316 |
| dof16 | accum | 16 | 545.1 | 30.59 | 0.1265 |
| dof16 | accum | 64 | 2180.4 | 37.01 | 0.0712 |
| dof16 | dofgs | 1 | 285.9 | 16.79 | 0.3765 |
| mbcam48 | r2 | 1 | 15.4 | 18.01 | 0.2831 |
| mbcam48 | r2 | 4 | 61.7 | 21.92 | 0.2213 |
| mbcam48 | r2 | 16 | 246.9 | 23.95 | 0.2000 |
| mbcam48 | r2 | 64 | 987.7 | 24.69 | 0.1947 |
| mbcam48 | r2 | 256 | 3950.8 | 24.91 | 0.1932 |
| mbcam48 | r2 | 1024 | 15803.1 | 24.96 | 0.1928 |
| mbcam48 | moment | 1 | 12.1 | 15.67 | 0.3160 |
| mbcam48 | moment | 4 | 48.4 | 17.51 | 0.2961 |
| mbcam48 | moment | 16 | 193.7 | 18.15 | 0.2913 |
| mbcam48 | moment | 64 | 774.9 | 18.32 | 0.2902 |
| mbcam48 | moment | 256 | 3099.6 | 18.37 | 0.2900 |
| mbcam48 | moment | 1024 | 12398.3 | 18.38 | 0.2899 |
| mbcam48 | accum | 1 | 34.1 | 17.65 | 0.3373 |
| mbcam48 | accum | 4 | 136.3 | 25.40 | 0.1797 |
| mbcam48 | accum | 16 | 545.1 | 33.76 | 0.0843 |
| mbcam48 | accum | 64 | 2180.4 | 42.81 | 0.0350 |
| mbcam48 | dofgs | 1 | 285.9 | 19.86 | 0.2892 |

Measured per image: 3DGS pinhole 34.07 ms, accumulation N=16 546.9 ms (the curve uses 16 x pinhole = 545.1 ms). GPS per frame: dof16 gps_pinhole 12.04, dof16 moment 12.34, dof16 r2 15.24, dof16nc gps_pinhole 12.03, dof16nc moment 30.16, dof16nc r2 23.08, mbcam48 gps_pinhole 12.03, mbcam48 moment 12.11, mbcam48 r2 15.43, mbcam48nc gps_pinhole 12.02, mbcam48nc moment 15.39, mbcam48nc r2 18.25 ms.
