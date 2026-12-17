# Blur statistics per scene (median over cameras)

dof16: CoC radius 16 px at 3 z_f; mbcam48: 48 px at z_f. Output pixels (width 1920), opacity-weighted quantiles over the visible Gaussians; max unweighted. `eval/tools/coc_stats.py`.

| scene | Gaussians | z_f | z p1 | CoC p50 | CoC p95 | CoC max | > 64 px | motion p50 | motion p95 | motion max | > 256 px |
|---|---|---|---|---|---|---|---|---|---|---|---|
| truck | 2.5M | 5.58 | 2.01 | 11.5 | 24.7 | 222 | 0.0 % | 48.0 | 97.4 | 493 | 0.0 % |
| x1 | 6.1M | 5.33 | 2.84 | 7.1 | 20.2 | 50 | 0.0 % | 48.0 | 82.3 | 147 | 0.0 % |
| x4 | 24.5M | 45.83 | 3.13 | 4.7 | 205.2 | 377 | 15.8 % | 48.0 | 458.3 | 801 | 14.5 % |
| x9 | 55.2M | 60.08 | 3.25 | 2.4 | 358.2 | 617 | 17.6 % | 48.0 | 764.5 | 1282 | 16.5 % |
| x16 | 98.1M | 90.98 | 3.60 | 4.3 | 407.3 | 817 | 10.1 % | 48.0 | 862.6 | 1682 | 7.4 % |
