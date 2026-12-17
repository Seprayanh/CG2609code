# Blur statistics per scene (median over cameras)

dof16: CoC radius 16 px at 3 z_f; mbcam48: 48 px at z_f. Output pixels (width 1920), opacity-weighted quantiles over the visible Gaussians; max unweighted. `eval/tools/coc_stats.py`.

| scene | Gaussians | z_f | z p1 | CoC p50 | CoC p95 | CoC max | > 64 px | motion p50 | motion p95 | motion max | > 256 px |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bicycle | 6.1M | 5.21 | 2.66 | 7.0 | 19.6 | 54 | 0.0 % | 48.0 | 78.3 | 157 | 0.0 % |
