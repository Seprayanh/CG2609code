# Clamped results (patch 0008/0009, before the unclamped default of patch 0010)

GPS clamped the CoC radius at `coc_max_px` = 64 and the screen motion at `motion_max_px` = 256; the reference
never clamps. These are the tables of E3, E8 (quality, quality vs frames, speed) and E4 as they were before the
unclamped reruns (daily 2026-10-27 Sec. 22), kept for the supplement (clamp bias). The clamp shows as the small
bottom-left error in `fullframe_c050_dof16.jpg` (see `results/paper_figs/spot_check_c050_dof16.png`) and as the
24.7 dB plateau at 98M Gaussians (`results/paper_figs/time_to_quality_98M_clamped.png`, `results/e9/`).
Full per-image data of these runs is in git history (commit d988b5f and earlier).
