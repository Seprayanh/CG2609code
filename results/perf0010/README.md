# Patch 0010 on the GPU (0414, A100, 2026-10-27 PDT ~06:30–07:00)

Patch 0010 (`docs/gps_notes.md`, "Patch 0010") does two things:
- pins the arithmetic of the interleaved splat with explicit `__fmaf_rn` / `__fmul_rn` / `__fadd_rn`, shared by
  the compacted and the per-lane kernel;
- makes `coc_max_px = motion_max_px = 0` (unclamped) the default.

All six checks of daily 2026-10-27 Sec. 22 **pass**.
Scripts: `check0010.py` (byte identity) and `ab10.py` (frame time); raw timings are in `ab0010_raw.json`.

| # | check | result |
|---|---|---|
| 1 | compaction on == off, PFM byte identity: E1's 18 jobs (dof16 r2/r4, dof4 r2_ld, mbcam48 r2/r4, mbobj32 r2_ld × 3 cameras) clamped, plus the same 18 unclamped | **36 / 36 identical** (0009: 7 / 18) ✅ |
| 2 | frame time 0010 / 0009 (64 frames, three alternating reps, same jobs with explicit clamps, compaction on) | **0.996–1.007** (≤ 1.02) ✅ |
| 3 | pinhole / moment PFM 0010 == 0009 | 10 / 12 at first. The 2 mbcam48 moment jobs had no `motion_max_px`, so they took the binary default: 256 in 0009, 0 in 0010. With `motion_max_px: 256` written explicitly: **3 / 3 identical** ✅ |
| 4 | registers ±2, local memory 0 | compacted 53 / 60 / 54 / 60 (0009: 54 / 59 / 54 / 60), others 46–54, pinhole 51; LOCAL 0 everywhere ✅ |
| 5 | missing field == explicit 0 == unclamped (100000) | c050 dof16 r2 and c000 mbcam48 r2: all three identical ✅ |
| 6 | baselines read 0 / missing as unclamped | `blur_model.py` (DOF-GS-style): `if dof.get("coc_max_px")`. `postprocess_dof.py`: `if coc_max:`. Both are falsy for 0, and DOF-GS never applies the motion clamp ✅ |

Frame time / pinhole on bicycle (64 frames; clamped vs unclamped, 0010):

| job | c000 | c050 | c100 |
|---|---|---|---|
| R=2 dof16 (ld), clamped / unclamped | 1.24 / 1.24 | 1.33 / **1.37** | 1.19 / 1.19 |
| R=4 dof16, clamped / unclamped | 1.39 / 1.39 | 1.56 / 1.60 | 1.32 / 1.33 |
| R=2 mbcam48 (ld), clamped / unclamped | 1.31 / 1.31 | 1.37 / 1.36 | 1.29 / 1.28 |

On bicycle the unclamped default costs at most 0.04× (c050 dof16, the view with the very near plant).
At 98M Gaussians (x16, z_f ≈ 129) it costs much more (E9: 1.5–1.9×); the unclamped E4 / E8 speed reruns
quantify it per scene, together with the CoC statistics in `results/e4/coc_stats.md`.
