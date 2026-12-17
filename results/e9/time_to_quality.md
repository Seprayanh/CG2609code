# E9 time to quality

GPU time on an A100 (E8 timing protocol, median over the 3 quality cameras) against quality (mean over the same cameras; accumulation buffer also over 2 seeds). GPS methods: frames x per-frame time. Accumulation buffer: N x the 3DGS pinhole time (N rasterisations). Points from `eval/configs/e9_time_to_quality.yaml`, `eval/tools/time_to_quality.py`.

## 6.1 M Gaussians (bicycle)

| effect | method | N / frames | time ms | PSNR | FLIP |
|---|---|---|---|---|---|
| dof16nc | r2 | 1 | 6.4 | 18.68 | 0.2024 |
| dof16nc | r2 | 4 | 25.5 | 24.76 | 0.1096 |
| dof16nc | r2 | 16 | 102.0 | 30.82 | 0.0654 |
| dof16nc | r2 | 64 | 408.0 | 36.28 | 0.0508 |
| dof16nc | r2 | 256 | 1632.0 | 40.49 | 0.0464 |
| dof16nc | r2 | 1024 | 6528.1 | 43.06 | 0.0452 |
| dof16nc | moment | 1 | 5.2 | 18.15 | 0.1996 |
| dof16nc | moment | 4 | 20.7 | 22.73 | 0.1430 |
| dof16nc | moment | 16 | 82.7 | 25.62 | 0.1244 |
| dof16nc | moment | 64 | 331.0 | 26.84 | 0.1190 |
| dof16nc | moment | 256 | 1324.0 | 27.22 | 0.1174 |
| dof16nc | moment | 1024 | 5295.8 | 27.32 | 0.1171 |
| dof16nc | accum | 1 | 11.3 | 19.96 | 0.2482 |
| dof16nc | accum | 4 | 45.3 | 28.45 | 0.1098 |
| dof16nc | accum | 16 | 181.2 | 36.67 | 0.0476 |
| dof16nc | accum | 64 | 724.8 | 44.76 | 0.0205 |
| dof16nc | dofgs | 1 | 28.5 | 26.41 | 0.1362 |
| mbcam48nc | r2 | 1 | 6.8 | 19.00 | 0.1803 |
| mbcam48nc | r2 | 4 | 27.2 | 25.14 | 0.0957 |
| mbcam48nc | r2 | 16 | 108.9 | 31.09 | 0.0611 |
| mbcam48nc | r2 | 64 | 435.6 | 36.46 | 0.0495 |
| mbcam48nc | r2 | 256 | 1742.2 | 40.64 | 0.0459 |
| mbcam48nc | r2 | 1024 | 6968.8 | 43.13 | 0.0449 |
| mbcam48nc | moment | 1 | 5.2 | 17.23 | 0.2242 |
| mbcam48nc | moment | 4 | 20.7 | 20.59 | 0.1771 |
| mbcam48nc | moment | 16 | 82.7 | 22.21 | 0.1620 |
| mbcam48nc | moment | 64 | 330.7 | 22.76 | 0.1575 |
| mbcam48nc | moment | 256 | 1322.6 | 22.91 | 0.1562 |
| mbcam48nc | moment | 1024 | 5290.5 | 22.95 | 0.1559 |
| mbcam48nc | accum | 1 | 11.3 | 19.15 | 0.2648 |
| mbcam48nc | accum | 4 | 45.3 | 28.45 | 0.1101 |
| mbcam48nc | accum | 16 | 181.2 | 39.45 | 0.0339 |
| mbcam48nc | accum | 64 | 724.8 | 52.41 | 0.0086 |
| mbcam48nc | dofgs | 1 | 28.5 | 23.02 | 0.1662 |

Measured per image: 3DGS pinhole 11.32 ms, accumulation N=16 175.1 ms (the curve uses 16 x pinhole = 181.2 ms). GPS per frame: dof16 gps_pinhole 5.17, dof16 moment 5.17, dof16 r2 6.36, dof16nc gps_pinhole 5.17, dof16nc moment 5.17, dof16nc r2 6.38, mbcam48 gps_pinhole 5.16, mbcam48 moment 5.16, mbcam48 r2 6.79, mbcam48nc gps_pinhole 5.16, mbcam48nc moment 5.17, mbcam48nc r2 6.81 ms.

## 98.1 M Gaussians (bicycle x16)

| effect | method | N / frames | time ms | PSNR | FLIP |
|---|---|---|---|---|---|
| dof16nc | r2 | 1 | 23.1 | 18.62 | 0.2580 |
| dof16nc | r2 | 4 | 92.3 | 24.52 | 0.1560 |
| dof16nc | r2 | 16 | 369.3 | 30.85 | 0.0875 |
| dof16nc | r2 | 64 | 1477.0 | 36.43 | 0.0574 |
| dof16nc | r2 | 256 | 5908.1 | 40.67 | 0.0462 |
| dof16nc | r2 | 1024 | 23632.3 | 42.80 | 0.0441 |
| dof16nc | moment | 1 | 30.2 | 17.06 | 0.2779 |
| dof16nc | moment | 4 | 120.6 | 20.02 | 0.2554 |
| dof16nc | moment | 16 | 482.5 | 21.25 | 0.2485 |
| dof16nc | moment | 64 | 1929.9 | 21.62 | 0.2468 |
| dof16nc | moment | 256 | 7719.7 | 21.71 | 0.2469 |
| dof16nc | moment | 1024 | 30878.9 | 21.74 | 0.2471 |
| dof16nc | accum | 1 | 34.1 | 16.64 | 0.3920 |
| dof16nc | accum | 4 | 136.3 | 23.63 | 0.2316 |
| dof16nc | accum | 16 | 545.1 | 30.59 | 0.1265 |
| dof16nc | accum | 64 | 2180.4 | 37.01 | 0.0712 |
| dof16nc | dofgs | 1 | 285.9 | 19.10 | 0.3060 |
| mbcam48nc | r2 | 1 | 18.2 | 19.43 | 0.2080 |
| mbcam48nc | r2 | 4 | 73.0 | 25.76 | 0.1085 |
| mbcam48nc | r2 | 16 | 292.0 | 32.01 | 0.0588 |
| mbcam48nc | r2 | 64 | 1167.8 | 37.43 | 0.0437 |
| mbcam48nc | r2 | 256 | 4671.3 | 41.26 | 0.0399 |
| mbcam48nc | r2 | 1024 | 18685.0 | 43.11 | 0.0389 |
| mbcam48nc | moment | 1 | 15.4 | 16.61 | 0.2493 |
| mbcam48nc | moment | 4 | 61.6 | 19.14 | 0.2330 |
| mbcam48nc | moment | 16 | 246.3 | 20.11 | 0.2297 |
| mbcam48nc | moment | 64 | 985.1 | 20.40 | 0.2291 |
| mbcam48nc | moment | 256 | 3940.3 | 20.47 | 0.2290 |
| mbcam48nc | moment | 1024 | 15761.3 | 20.49 | 0.2290 |
| mbcam48nc | accum | 1 | 34.1 | 17.65 | 0.3373 |
| mbcam48nc | accum | 4 | 136.3 | 25.40 | 0.1797 |
| mbcam48nc | accum | 16 | 545.1 | 33.76 | 0.0843 |
| mbcam48nc | accum | 64 | 2180.4 | 42.81 | 0.0350 |
| mbcam48nc | dofgs | 1 | 285.9 | 19.86 | 0.2892 |

Measured per image: 3DGS pinhole 34.07 ms, accumulation N=16 546.9 ms (the curve uses 16 x pinhole = 545.1 ms). GPS per frame: dof16 gps_pinhole 12.04, dof16 moment 12.34, dof16 r2 15.24, dof16nc gps_pinhole 12.03, dof16nc moment 30.16, dof16nc r2 23.08, mbcam48 gps_pinhole 12.03, mbcam48 moment 12.11, mbcam48 r2 15.43, mbcam48nc gps_pinhole 12.02, mbcam48nc moment 15.39, mbcam48nc r2 18.25 ms.
