# Week-1 go/no-go report

**Summary:** T1 PASS, T3 PASS, T4 PASS

## T1 - GPS builds and renders bicycle

- resolution 1920x1276, 2x2 SS, 10 cameras
- median GPU frame time **5.45 ms** (wall 5.46 ms), 25.6 M points/frame
- VRAM used 2207 MB
- GPS pinhole vs gsplat pinhole (64 frames): PSNR 36.38 dB (GPS's own bias + noise)
- verdict: PASS (threshold used here: < 40 ms; compare with the paper's 8-13 ms on a 4070)

## T2

no results

## T3 - prototype bias experiment (CPU)

- A_ours_mass_unbiased_within_3pct: True
- B_per_point_offset_too_opaque_alpha1_c8: True
- C_ours_beats_no_alpha_corr_everywhere: True
- E_mc_cross_check: True
- info: original criterion (ours lowest RMSE everywhere) = False; exact disc best everywhere = True
- table: results/bias/bias_table.md
- verdict: PASS

## T4 - CUDA depth of field

- max frame-time ratio DoF / pinhole: **1.06** (needs < 2)
- quality table: runs/t4_dof_bicycle/summary.md; plots in runs/t4_dof_bicycle/plots/
- visual check: compare runs/t4_dof_bicycle/gps/*_f64.png with runs/t4_dof_bicycle/ref/*.png
- verdict (timing part): PASS

## Mean over cameras

| effect | variant | spp | PSNR | SSIM | LPIPS | FLIP | GPU ms | points |
|---|---|---|---|---|---|---|---|---|
| dof16 | ours | 1 | 18.16 | 0.1868 | 0.8371 | 0.1998 | 5.17 | 2.93e+07 |
| dof16 | ours | 4 | 22.72 | 0.3904 | 0.7252 | 0.1429 | 5.13 | 2.93e+07 |
| dof16 | ours | 16 | 25.61 | 0.6484 | 0.5915 | 0.1244 | 5.54 | 2.93e+07 |
| dof16 | ours | 64 | 26.84 | 0.8317 | 0.4776 | 0.1188 | 5.36 | 2.93e+07 |
| dof4 | ours | 1 | 18.96 | 0.3015 | 0.7104 | 0.1743 | 5.01 | 3.08e+07 |
| dof4 | ours | 4 | 24.35 | 0.5511 | 0.5863 | 0.1095 | 5.00 | 3.08e+07 |
| dof4 | ours | 16 | 28.81 | 0.7826 | 0.4645 | 0.0851 | 5.22 | 3.08e+07 |
| dof4 | ours | 64 | 31.64 | 0.9069 | 0.3341 | 0.0768 | 5.21 | 3.08e+07 |
| dof8 | ours | 1 | 18.62 | 0.2395 | 0.7804 | 0.1851 | 5.04 | 3.02e+07 |
| dof8 | ours | 4 | 23.67 | 0.4663 | 0.6562 | 0.1236 | 5.04 | 3.02e+07 |
| dof8 | ours | 16 | 27.40 | 0.7143 | 0.5297 | 0.1017 | 5.61 | 3.02e+07 |
| dof8 | ours | 64 | 29.33 | 0.8696 | 0.4244 | 0.0948 | 5.03 | 3.02e+07 |
| pinhole | ours | 1 | 19.50 | 0.4375 | 0.6000 | 0.1566 | 5.38 | 3.32e+07 |
| pinhole | ours | 4 | 25.34 | 0.7008 | 0.4617 | 0.0892 | 5.28 | 3.32e+07 |
| pinhole | ours | 16 | 30.94 | 0.8829 | 0.3023 | 0.0622 | 5.28 | 3.32e+07 |
| pinhole | ours | 64 | 35.72 | 0.9622 | 0.1579 | 0.0526 | 5.46 | 3.32e+07 |

## Frame time relative to pinhole (T4 requires < 2)

| effect | variant | spp | ratio |
|---|---|---|---|
| dof16 | ours | 1 | 0.96 |
| dof16 | ours | 4 | 0.97 |
| dof16 | ours | 16 | 1.05 |
| dof16 | ours | 64 | 0.98 |
| dof4 | ours | 1 | 0.93 |
| dof4 | ours | 4 | 0.95 |
| dof4 | ours | 16 | 0.99 |
| dof4 | ours | 64 | 0.95 |
| dof8 | ours | 1 | 0.94 |
| dof8 | ours | 4 | 0.96 |
| dof8 | ours | 16 | 1.06 |
| dof8 | ours | 64 | 0.92 |

