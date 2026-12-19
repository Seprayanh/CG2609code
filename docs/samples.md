# Sample cases (release `samples-v1`)

Release [`samples-v1`](https://github.com/Seprayanh/CG2609code/releases/tag/samples-v1) holds 19
selected cases for Figures 1–4 with their 3DGS models, cameras, job files and the numbers recorded
in the original runs, plus the re-verification report of 2026-12-18. `scripts/run_samples.py` renders
any of them with this repository and prints the result next to the recorded numbers.

| Archive | Figure | Cases | Job file | What is measured |
|---|---|---|---|---|
| `dof16_cases.zip` (861 MB) | Fig. 1A, depth of field | 2 objects (Met Splats), 2 real scenes (Wanderland) | `jobs_scps_ours.json` | PSNR / SSIM / LPIPS / FLIP vs. 256-sample thin-lens reference |
| `motion_blur_mbcam48_cases.zip` (359 MB) | Fig. 1B, camera motion blur | `counter` (Mip-NeRF 360), `cafe_poster_alcove` (Wanderland) | `jobs_scps_ours.json` | same, vs. 128-sample shutter reference |
| `sampling_ablation_cases.zip` (751 MB) | Fig. 2, sampling ablation | 2 objects, 2 real scenes | `jobs_sampling_ablation_a_b_c.json` | (a) / (b) / (c) at 16 and 64 frames |
| `gpu_ablation_cases.zip` (281 MB) | Fig. 3, GPU ablation | 2 objects, 2 real scenes (Tanks and Temples) | `jobs_scps_ours.json` | G0–G3 times and byte identity with G0 (`--g3`, `--ablation-bin`) |
| `scaling_and_efficiency_cases.zip` (832 MB) | Fig. 4, efficiency and scaling | Truck 2.5M, Bicycle x1 / x4 / x9 / x16 | `jobs_speed_c*.json` | median GPU time per frame |
| `reverification_report.md`, `reverify_results.json` | all | — | — | re-run on an RTX 3060 (WSL2) |

The scene models `bicycle.zip` and `truck.zip` are in release `v1.0.0` (see the main README).

## Job settings of the figures

All cases use the job format of [`headless_jobs.md`](headless_jobs.md); the variants differ only in these fields:

| Configuration | `method` | `interleave` (R) | `frame_sampler` | `interleave_compaction` |
|---|---|---|---|---|
| SCPS, Figs. 1 and 3 (G0) | `interleaved` | 2 | `ld_fixed_jitter` | `true` |
| Fig. 2 (a) shared random | `interleaved` | 1 | `random` | `true` |
| Fig. 2 (b) interleaved random | `interleaved` | 2 | `random` | `true` |
| Fig. 2 (c) interleaved LD (ours) | `interleaved` | 2 | `ld_fixed_jitter` | `true` |
| Fig. 3 G1, without kernel specialization | as G0, rendered by `gps_headless_ablation` with `GPS_GPU_ABLATION=G1` | | | |
| Fig. 3 G2, without early class testing | as G0, rendered by `gps_headless_ablation` with `GPS_GPU_ABLATION=G2` | | | |
| Fig. 3 G3, without warp compaction | `interleaved` | 2 | `ld_fixed_jitter` | `false` |
| Fig. 4 GPS pinhole | — | — | — | — |
| Fig. 4 SCPS R = 2 / R = 4 | `interleaved` | 2 / 4 | `ld_fixed_jitter` | `true` |

Fig. 3 variants G1 and G2 need a second binary, `gps_headless_ablation`, built from the same
sources by [`experiments/gpu_ablation/build_ablation.py`](../experiments/gpu_ablation/build_ablation.py)
(see [`experiments/README.md`](../experiments/README.md)). With `GPS_GPU_ABLATION` unset it renders
exactly like `gps_headless` (G0).

## Running the cases

Requires the environment and the `gps_headless` build of the main README (NVIDIA GPU).

```bash
# 1. download and unpack (private repository: gh must be logged in)
gh release download samples-v1 -R Seprayanh/CG2609code -D data/samples -p "*_cases.zip" -p "reverif*"
for z in data/samples/*_cases.zip; do python -m zipfile -e "$z" data/samples/; done

# 2. Figs. 1A, 1B and 2: render, reference, metrics
python scripts/run_samples.py data/samples/图1A_DoF16_景深优秀样例 --out runs/samples
python scripts/run_samples.py data/samples/图1B_MBcam48_运动模糊优秀样例 --out runs/samples
python scripts/run_samples.py data/samples/图2_采样消融优秀样例 --out runs/samples

# 3. Fig. 3: G0, G3 and (with the ablation binary) G1 / G2, each checked byte for byte against G0
python experiments/gpu_ablation/build_ablation.py --graphics-dir . --out-dir build/ablation   # in the gps / scps environment
python scripts/run_samples.py data/samples/图3_GPU消融100%一致优秀样例 --out runs/samples --g3 \
    --ablation-bin build/ablation/gps_headless_ablation

# 4. Fig. 4: timing only; --generate-tiled builds the x4 / x9 / x16 scenes from x1
python scripts/run_samples.py data/samples/图4_渲染效率与大规模优秀样例 --out runs/samples --only-gps --generate-tiled
```

`python scripts/run_samples.py data/samples --out runs/samples` runs every case in one go.
For each case the script writes `runs/samples/<case>/` with `gps/` (SCPS images and per-job
reports), `ref/` (reference images), `results.json` (per view, per configuration and the
recorded numbers) and logs; `runs/samples/summary.json` collects all cases.

## What to expect

- **Image metrics (Figs. 1 and 2).** Rendering is deterministic for a given job file. Object cases
  and every Fig. 2 configuration match the recorded seed-17 values to many decimal places; the
  real-scene values of Fig. 1 were recorded as the mean of seeds 17, 29 and 43 while the job files
  contain seed 17, so they differ by up to about 0.02 dB.
- **Fig. 2 Crop RMSE** is recorded in `recorded_metrics.json` but not recomputed by the script.
- **Fig. 3 byte identity.** G2 and G3 match G0 byte for byte in all recorded views; G1 matches in
  122 of 135 views and differs by at most 7.4e-4 (below one 8-bit level) in the other 13.
- **Timings (Figs. 3 and 4)** depend on the GPU. The recorded Fig. 4 numbers come from an A100
  80 GB; compare the ratio SCPS / GPS pinhole rather than milliseconds.
- **Memory.** Bicycle x4 (24.5M Gaussians, 1.3 GB file) needed more than 7.7 GB of host RAM to build
  the BVH; x9 (55.2M) and x16 (98.1M) were measured on an A100 80 GB host.
- The cases were selected for good results, so their averages are higher than the full-set averages
  of Table 1 and Table 2; they demonstrate that recorded numbers can be reproduced, not the full table.
