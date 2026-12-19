# Code map: which code implements which part of SCPS

The renderer is upstream Gaussian Point Splatting (`third_party/gaussian-point-splatting`, pinned,
never edited) plus our changes in `patches/`, applied by `scripts/apply_patches.sh` into `build/gps/`.
Every source file starts with a comment that names its module; the tags follow the overview figure
(`assets/overview.jpg`).

## 1. SCPS modules (overview figure)

| Overview module | CUDA (in `build/gps/src/` after `scripts/apply_patches.sh`) | Python twin / test |
|---|---|---|
| Lens & shutter samples (a_s, t_s per class, per frame) | `dof/camera_effects.cuh`: `make_samples`, `run_offsets`, `InterleaveSamples` | `prototype/interleave.py`: `make_samples` |
| Subpixel classes s = (x mod R) + R (y mod R) | `dof/camera_effects.cuh`: `class_of`, `class_of_pow2` | `prototype/interleave.py`: `class_of` |
| (a) Candidates q_s = q0 + δ_s | `dof/camera_effects.cuh`: `class_point`; `core/rendering/passes/gaussian_point_splatting.cu`: `splatGaussianPointInterleaved` | `prototype/interleave.py`: `shifted_mean`; `prototype/gps_proto.py`: `render_frame_chunks` |
| (a) Class-consistent match: keep iff s(q_s) = s | `dof/camera_effects.cuh`: `class_hit`, `class_splat` | `prototype/gps_proto.py` (mode `interleaved`) |
| (b) Per-class statistical property (unbiasedness) | — | `prototype/test_multilayer.py`, `tests/test_interleave_proto.py` |
| (c) Shared-Σ early screening | `dof/camera_effects.cuh`: `class_hit` (class test before any Gaussian evaluation) | `tests/cpp/test_camera_effects.cpp` (`selfcheck`) |
| (c) Multi-draw warp compaction | `gaussian_point_splatting.cu`: `splatGaussianPointInterleavedCompact`; `dof/camera_effects.cuh`: `popc32`, `nth_set_bit`, `CompactStage` | `tests/cpp/test_camera_effects.cpp` (`compaction`) |
| Frame accumulation | `dof/headless_main.cu`: `accumulateKernel`; frame-indexed sampler in `make_samples` | `prototype/ld_study.py` |
| Per-Gaussian preprocess for SCPS (open/close position, bounds over all classes) | `gaussian_point_splatting.cu`: `loadAndTransformGaussianInterleaved`, `preprocessGaussiansKernel<true>` | — |
| Kernel selection and per-frame sample upload | `gaussian_point_splatting.cu`: `GaussianPointSplatting::render` | — |

## 2. Rows of the bicycle comparison table (`results/e8/main_table.md`)

| Row | Code |
|---|---|
| SCPS R = 2 (ours) / R = 4 | section 1 (`gps_headless`, job field `"method": "interleaved"`) |
| GPS + v1 moment matching (independent per-Gaussian blur, the biased approach of Fig. 1) | `dof/camera_effects.cuh`: `blur_footprint`; `gaussian_point_splatting.cu`: `loadAndTransformGaussian`; Python: `prototype/dof_footprint.py` |
| GPS pinhole | upstream GPS kernels (`splatGaussianPointsKernel`) |
| 3DGS pinhole | `reference/rasterize.py` (gsplat), taken from the reference run |
| Accumulation buffer (reference, N = 64 / 256) | `reference/render_reference.py` (+ `cameras.py`, `lens_sampling.py`) |

## 3. Pipeline

| Step | Code |
|---|---|
| Experiment config → render jobs | `eval/configs/*.yaml`, `eval/make_jobs.py` |
| Driver: jobs → reference → GPS / SCPS renders → metrics → plots | `eval/run_eval.py` |
| Batch renderer (GPS / SCPS / v1) | `src/dof/headless_main.cu` → `build/gps/build/gps_headless` |
| Reference renderer | `reference/render_reference.py` |
| Metrics (PSNR, SSIM, LPIPS, FLIP, crop bias) | `eval/metrics.py` |
| Tables and figures | `eval/plots.py`, `eval/tools/quality_vs_frames.py`, `eval/tools/time_to_quality.py`, `eval/tools/paper_diagrams.py` |
| GPU timing of the gsplat rows | `eval/tools/time_gsplat.py` |
| Scaled scenes (25 M–98 M Gaussians) | `eval/tools/replicate_scene.py` |
| Re-run vs. table check | `eval/tools/verify_table.py`, `scripts/verify_main_table.sh` |

## 4. Patches (renderer changes, one per module)

| Patch | Content |
|---|---|
| `0001-scps-camera-effects-settings-...` | `src/dof/camera_effects.cuh` (SCPS sampler, classes, screening, compaction helpers, v1 footprint), settings |
| `0002-scps-render-pass-SCPS-kernels-...` | `gaussian_point_splatting.cu`: SCPS preprocess / splat kernels, warp compaction, v1 path, stage timing |
| `0003-scps-interactive-viewer-...` | viewer tab "Camera Effects", right-click focus, command-line flags |
| `0004-scps-headless-batch-renderer-...` | `gps_headless` (used by all experiments), CMake options |
| `0005-scps-Linux-build-fix-...` | `sinf` / `cosf` for GCC |

## 5. Experiments → code → results

| Experiment | Config / script | Results |
|---|---|---|
| Bicycle comparison table (quality + speed) | `eval/configs/e8_main_table.yaml`, `scripts/run_e8.sh` | `results/e8/main_table.md` |
| Frame accumulation (64 / 256 / 1024 frames) | `eval/configs/e8_quality_frames.yaml`, `scripts/run_ablation.sh frames` | `results/e8/quality_vs_frames.md` |
| R ablation (R = 1 / 2 / 4, frame sampler) | `eval/configs/e1_interleave_bicycle.yaml`, `scripts/run_ablation.sh r` | `results/e1/` |
| Early screening + warp compaction | job field `interleave_compaction`; raw timings | `results/perf0008/`, `results/perf0009/` |
| Time to quality | `eval/configs/e9_time_to_quality.yaml`, `scripts/run_ablation.sh time` | `results/e9/`, `results/paper_figs/time_to_quality_*.png` |
| Scaling to 98.1 M Gaussians | `eval/configs/e4_scaling_v2.yaml`, `scripts/run_scaling.sh` | `results/e4/`, `results/paper_figs/fig_scaling_ms.png` |
| Sample cases of Figs. 1–4 (release `samples-v1`) | `scripts/run_samples.py`, [samples.md](samples.md) | `runs/samples/<case>/results.json` |
| Fig. 1 bias (correlated visibility, CPU) | `prototype/test_multilayer.py`, `prototype/test_bias.py`, `eval/tools/paper_diagrams.py` | `results/multilayer/`, `results/bias/`, `results/paper_figs/fig_bias_1d.png` |
| GPS prototype validation (CPU) | `prototype/test_gps_proto.py` | `results/proto/` |

## 6. Report tables → code → records

Details, environment variables and the experiment-machine layout: [experiments/README.md](../experiments/README.md).

| Table | Code | Records |
|---|---|---|
| 1 left, DoF16 (167 models, 5 methods) | SCPS `gps_headless`; reference `reference/render_reference.py`; DOF-GS / DoF-Gaussian `experiments/table1/baselines/`; batch `experiments/table1/batch_runners/dof16_cohort/`, `dof16_extension_and_ablations/` | `experiments/table1/aggregation_and_records/records/` (`dof16_case_metrics.csv`, `*scene_means*`) |
| 1 right, MBcam48 (30 scenes, 3 methods) | `experiments/table1/batch_runners/mbcam48_motion_blur/` | `records/mbcam48_means.json` |
| 2, sampling (65 models) | job fields `interleave`, `frame_sampler`; `dof16_extension_and_ablations/ablations.py`, `historical_protocols/run_sampling.py` | `records/sampling_case_metrics.json` |
| 3, GPU ablation (65 models, 135 views) | G1 / G2 `experiments/gpu_ablation/build_ablation.py`; G3 job field `interleave_compaction` | `records/gpu_per_view.csv`, `experiments/gpu_ablation/compiler_resources.json`, `verification_a77c000.json` |
| All tables | `experiments/table1/recompute_paper_tables.py` (recompute and assert) | — |
