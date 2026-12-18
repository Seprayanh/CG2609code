# SCPS: Subpixel-Consistent Point Splatting for Depth of Field and Motion Blur

Computer-graphics course project (CG 2609). SCPS renders depth of field and motion blur for
3D Gaussian Splatting scenes on top of **Gaussian Point Splatting (GPS)**, a sorting-free stochastic
renderer. Instead of blurring every Gaussian independently (which makes overlapping foreground
Gaussians too opaque), SCPS assigns one lens sample and one shutter time to each interleaved
**subpixel class** and keeps a point only where it lands on a subpixel of its own class
(**class-consistent candidate filtering**). Frames are accumulated over time.

## 1. Code map: which code implements which part

The renderer is upstream GPS (`third_party/gaussian-point-splatting`, pinned, never edited) plus our
changes in `patches/` (applied by `scripts/apply_patches.sh` into `build/gps/`).
Every file starts with a comment naming its module; tags in comments follow the overview figure.

### Our method (SCPS) — overview figure modules

| Overview module | CUDA (after `scripts/apply_patches.sh`) | Python twin / test |
|---|---|---|
| Lens & shutter samples (a_s, t_s per class, per frame) | `src/dof/camera_effects.cuh`: `make_samples`, `run_offsets`, `InterleaveSamples` | `prototype/interleave.py`: `make_samples` |
| Subpixel classes s = (x mod R) + R (y mod R) | `camera_effects.cuh`: `class_of`, `class_of_pow2` | `prototype/interleave.py`: `class_of` |
| (a) Enumerate R² candidates q_s = q0 + δ_s | `camera_effects.cuh`: `class_point`; `gaussian_point_splatting.cu`: `splatGaussianPointInterleaved` | `prototype/interleave.py`: `shifted_mean`; `prototype/gps_proto.py`: `render_frame_chunks` |
| (a) Class-consistent match, keep iff s(q_s) = s | `camera_effects.cuh`: `class_hit`, `class_splat` | `prototype/gps_proto.py` (mode `interleaved`) |
| (c) Shared-Σ early screening | `camera_effects.cuh`: `class_hit` (class test before any Gaussian evaluation) | `tests/cpp/test_camera_effects.cpp` (`selfcheck`) |
| (c) Multi-draw warp compaction | `gaussian_point_splatting.cu`: `splatGaussianPointInterleavedCompact`; `camera_effects.cuh`: `popc32`, `nth_set_bit`, `CompactStage` | `tests/cpp/test_camera_effects.cpp` (`compaction`) |
| (b) Per-class statistical property (unbiasedness) | — | `prototype/test_multilayer.py`, `tests/test_interleave_proto.py` |
| Frame accumulation | `src/dof/headless_main.cu`: `accumulateKernel`; frame sampler in `make_samples` | `prototype/ld_study.py`, `eval/tools/quality_vs_frames.py` |
| Per-Gaussian preprocess for SCPS (open/close position, bounds) | `gaussian_point_splatting.cu`: `loadAndTransformGaussianInterleaved`, `preprocessGaussiansKernel<true>` | — |

### Baselines and reference (rows of `results/e8/main_table.md`)

| Table row | Code |
|---|---|
| 3DGS pinhole | `reference/rasterize.py` (gsplat) |
| GPS pinhole | upstream GPS kernels (`splatGaussianPointsKernel`), run by `gps_headless` |
| 3DGS accumulation buffer (reference) | `reference/render_reference.py` (+ `cameras.py`, `lens_sampling.py`) |
| 3DGS + DOF-GS-style CoC | `eval/baselines/dofgs_gsplat.py`, `eval/baselines/blur_model.py` |
| GPS + post-process DoF | `eval/baselines/postprocess_dof.py` |
| GPS + v1 moment matching (independent per-Gaussian blur) | `camera_effects.cuh`: `blur_footprint`; `gaussian_point_splatting.cu`: `loadAndTransformGaussian`; Python: `prototype/dof_footprint.py` |
| SCPS R = 2 (ours) / R = 4 | see the table above |

### Evaluation pipeline

| Step | Code |
|---|---|
| Experiment config → render jobs | `eval/configs/*.yaml`, `eval/make_jobs.py` |
| Driver (jobs → reference → renders → baselines → metrics → plots) | `eval/run_eval.py` |
| Batch renderer for GPS / SCPS / v1 | `src/dof/headless_main.cu` → `build/gps/build/gps_headless` |
| Metrics (PSNR, SSIM, LPIPS, FLIP, crop bias) | `eval/metrics.py` |
| Main table and figures | `eval/plots.py e8_table`, `eval/tools/*` |
| Timing of the gsplat rows | `eval/tools/time_gsplat.py` |
| Re-run vs. table check | `eval/tools/verify_table.py`, `scripts/verify_main_table.sh` |

### Patches (renderer changes, one per module)

| Patch | Content |
|---|---|
| `0001-scps-camera-effects-settings-...` | `src/dof/camera_effects.cuh` (SCPS sampler, classes, screening, compaction helpers, v1 footprint), settings |
| `0002-scps-render-pass-SCPS-kernels-...` | `gaussian_point_splatting.cu`: SCPS preprocess/splat kernels, warp compaction, v1 path, stage timing |
| `0003-scps-interactive-viewer-...` | viewer tab "Camera Effects", right-click focus, command-line flags |
| `0004-scps-headless-batch-renderer-...` | `gps_headless` (used by all experiments), CMake options |
| `0005-scps-Linux-build-fix-...` | `sinf` / `cosf` for GCC |

## 2. Installation

Tested on Ubuntu with an NVIDIA A100 (driver ≥ 535), Python 3.10, CUDA toolkit 12.x,
torch 2.4.1 + cu124, gsplat 1.5.3. Any GPU with compute capability ≥ 7.5 should work.

**One command** (conda environment, renderer build, scenes, CPU checks):

```bash
git clone --recursive https://github.com/Seprayanh/CG2609code.git
cd CG2609code
scripts/install.sh            # set CUDA_ARCHS=80 (A100), 86 (RTX 30xx) or 89 (RTX 40xx) if nvidia-smi is not available
```

**Step by step** (what `scripts/install.sh` does):

```bash
# 1. environment
conda env create -f environment.yml        # CUDA 12.4 toolchain, CMake, GCC 12, torch 2.4.1+cu124, gsplat, metrics
conda activate scps
export CUDA_HOME=$CONDA_PREFIX
python -c "from gsplat.cuda._backend import _C"   # compiles gsplat's CUDA extension once (~3-5 min)

# 2. renderer: upstream GPS + our patches -> build/gps/build/gps_headless
git submodule update --init
scripts/apply_patches.sh
CUDA_ARCHS=80 scripts/build_gps.sh          # --viewer also builds the interactive viewer (X11 + OpenGL)

# 3. scenes: official pretrained 3DGS models bicycle (6.1 M Gaussians) and truck (2.5 M), ~1.9 GB,
#    from this repository's release v1.0.0 (falls back to the Inria archive), checked against data/SHA256SUMS
python scripts/fetch_scenes.py bicycle truck     # -> data/models/{bicycle,truck}
# private repository: run `gh auth login` first, or download bicycle.zip / truck.zip from the
# Releases page and unzip them into data/models/, then: python scripts/fetch_scenes.py --check-only

# 4. checks without a GPU (unit tests, CUDA/Python parity, CUDA syntax check)
scripts/check_cpu.sh
```

Without conda: CUDA ≥ 12.0 with `nvcc`, CMake ≥ 3.27, GCC ≤ 13, then
`pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124`
and `pip install -r requirements.txt -c constraints.txt`.

## 3. Running

**Interactive viewer** (needs a display):

```bash
scripts/build_gps.sh --viewer
build/gps/build/GaussianPointSplatting --model-path data/models/bicycle --dof 0.05 4.0
```

Tab *Camera Effects*: aperture, focus distance, camera / object motion blur, method (SCPS or v1
moment matching), R, frame sampler, warp compaction. Right-click focuses on the clicked pixel.

**Batch renders** (what all experiments use): `build/gps/build/gps_headless --model-path data/models/bicycle --jobs jobs.json --out-dir out`
(job format: `docs/headless_jobs.md`).

**Experiments**: `python eval/run_eval.py eval/configs/<config>.yaml` (configs: `eval/configs/README.md`).

| Result | Command | Output |
|---|---|---|
| Bicycle comparison table (quality + speed) | `ALLOW_REF_RENDER=1 scripts/run_e8.sh` | `results/e8/main_table.md` |
| Bicycle comparison, quality part only | `ALLOW_REF_RENDER=1 scripts/run_e8.sh --quality-only` | `results/e8/quality/` |
| Quality vs. frames (64 / 256 / 1024) | `python eval/run_eval.py eval/configs/e8_quality_frames.yaml --reference-from runs/e8_baselines_quality` | `results/e8/quality_vs_frames.md` |
| Foreground bias (crops) + scaling | `scripts/run_e3_e4.sh` | `results/e3/`, `results/e4/` |
| R ablation, parity, low-frame crops | `scripts/run_e0_e1.sh` | `results/e0/`, `results/e1/`, `results/e2/` |
| Demo renders (10 views) | `python eval/run_eval.py eval/configs/demo_samples.yaml` + `eval/tools/demo_sheet.py` | `results/demo/` |
| Bias experiments on CPU | `python prototype/test_bias.py`, `python prototype/test_multilayer.py` | `results/bias/`, `results/multilayer/` |

## 4. Reproducing the results

### 4.1 Bicycle comparison (`results/e8/main_table.md`)

This table compares all methods on the **bicycle** scene
(`data/models/bicycle/point_cloud/iteration_30000/point_cloud.ply`, 6.1 M Gaussians), cameras 0 / 50 / 100,
1920 px wide, 2×2 supersampling, 64 accumulated frames, against the accumulation-buffer reference
(256 lens samples for dof16, 128 shutter samples for mbcam48). Its speed columns use bicycle tiled
1× / 4× / 9× / 16× (`eval/tools/replicate_scene.py`) and truck.

```bash
scripts/verify_main_table.sh       # re-renders the quality part with the same seeds, compares with results/e8/quality/metrics.csv
```

It prints, per camera and as the camera mean, PSNR / SSIM / LPIPS / FLIP of the re-run next to the
table values and writes `results/verify/main_table_check.md`. The table itself can be rebuilt from
the committed per-camera metrics with

```bash
python eval/plots.py e8_table --quality results/e8/quality \
  --speed x1=results/e8/speed/x1 x4=results/e8/speed/x4 x9=results/e8/speed/x9 x16=results/e8/speed/x16 truck=results/e8/speed/truck \
  --out /tmp/e8_check && diff /tmp/e8_check/main_table.md results/e8/main_table.md
```

### 4.2 Multi-dataset comparison (presentation / report)

The comparison over 100 pretrained models from seven datasets with the official DOF-GS and
DoF-Gaussian implementations uses a separate evaluation setup; its scripts, configs and sample
scenes will be added in `experiments/`.

## 5. Repository layout

```
third_party/gaussian-point-splatting/  upstream GPS (git submodule, pinned commit 54d1308)
patches/                               our renderer changes (5 patches, one per module)
prototype/                             NumPy GPS / SCPS prototypes and the CPU bias experiments
reference/                             accumulation-buffer reference renderer and 3DGS pinhole (gsplat)
eval/                                  job generation, driver, metrics, plots, baselines, configs, tools
tests/                                 CPU tests, CUDA/Python parity, CUDA syntax check
scripts/                               install, build, data, experiment and verification scripts
results/                               committed results (tables, metrics CSVs, figures)
docs/                                  math notes (docs/math.md) and the job-file format
```

## Acknowledgements

* **Gaussian Point Splatting** — J. Rijsdijk, C. Peters, M. Weinmann, R. Marroquim, ACM TOG 45(4), SIGGRAPH 2026,
  BSD 3-Clause. Our renderer is a patch set on top of their code.
* **gsplat** (nerfstudio, Apache-2.0) for the reference renderer and the DOF-GS-style baseline.
* **3D Gaussian Splatting** (Kerbl et al. 2023) pretrained scenes (Mip-NeRF 360, Tanks & Temples).

License: BSD 3-Clause (see `LICENSE`); GPS keeps its own license.
