# SCPS: Subpixel-Consistent Point Splatting for Depth of Field and Motion Blur

**CG 2609 course project, Group 3** — Chenhao Guan, Ruihan Su, Xiayan Lyu, Junzhe Yin, Xun Liu

[Code map](docs/CODE_MAP.md) | [Method notes](docs/math.md) | [Results](results/) | [Scenes (release v1.0.0)](https://github.com/Seprayanh/CG2609code/releases/tag/v1.0.0) | [Sample cases (release samples-v1)](docs/samples.md)

![SCPS overview](assets/overview.jpg)

Depth of field and motion blur need radiance integrated over the lens and the shutter interval.
Efficient single-pass methods blur every Gaussian independently before compositing, which replaces
the expectation of a product of transmittances with the product of expectations: overlapping
foreground Gaussians become too opaque, and more samples do not remove this bias.
**SCPS** is an unbiased, sorting-free stochastic renderer built on Gaussian Point Splatting (GPS).
It assigns a shared lens sample and shutter time to each interleaved **subpixel class**, resolves the
circular dependency between a point's camera sample and its destination with **class-consistent
candidate filtering**, and keeps the cost low with **shared-Σ early screening** and
**multi-draw warp compaction**. Frames are accumulated over time.

## Environment Setup

```bash
git clone --recursive https://github.com/Seprayanh/CG2609code.git
cd CG2609code
bash deploy/deploy_env.sh        # two conda environments, gsplat CUDA extension, gps_headless, self-check
```

[`deploy/deploy_env.sh`](deploy/) creates

- `gps` (`deploy/environment_gps_build.yml`): CUDA 12.6 toolchain, GCC 13, CMake, Ninja — builds the
  renderer (upstream GPS + `patches/` → `build/gps/build/gps_headless`);
- `gpsref` (`deploy/environment_scps.yml`): Python 3.10, CUDA 12.4 nvcc, torch 2.4.1+cu124,
  gsplat 1.5.3 and [`requirements.txt`](requirements.txt) — reference renderer, metrics, scripts;

then runs `deploy/verify_env.py`. It also works on a machine without an NVIDIA GPU (it then
compiles for compute capabilities 7.5 / 8.6 / 8.9) to test an installation; rendering needs a GPU.
Exact package lists of the experiment machine are in `deploy/lockfiles/`; a Chinese guide with the
manual steps is [`deploy/README_zh.md`](deploy/README_zh.md), and
[`docs/gpu_verification.md`](docs/gpu_verification.md) lists the checks of a fresh installation.

| Component | Version | Where it is set |
|---|---|---|
| OS / GPU | Linux or WSL2, NVIDIA GPU with compute capability ≥ 7.5, driver ≥ 535 | — |
| Python | 3.10 | `deploy/environment_scps.yml` |
| CUDA toolkit (nvcc) | 12.6 for the renderer, 12.4 for gsplat (conda-forge) | `deploy/environment_*.yml` |
| CMake / GCC | ≥ 3.27, < 4 / 13 (renderer), 12 (gsplat) | `deploy/environment_*.yml` |
| PyTorch / torchvision | 2.4.1 / 0.19.1, CUDA 12.4 wheels | `deploy/deploy_env.sh`, `constraints.txt` |
| gsplat | 1.5.3 (reference renderer, 3DGS pinhole) | `requirements.txt` |
| NumPy, SciPy, scikit-image, Matplotlib, imageio, Pillow, PyYAML, lpips, flip-evaluator | pinned (NumPy 1.26.4: torch 2.4 / gsplat 1.5 / lpips were only tested with NumPy 1) | `requirements.txt` |

Tested: from a clean Miniforge on a laptop without NVIDIA GPU (WSL2); environments, GPU detection,
rendering and the Table 3 ablation build on an RTX 3060 (WSL2); the experiments ran on an NVIDIA
A100 (driver 535) and an RTX 3060.

Alternative with a single environment: `scripts/install.sh` (uses `environment.yml`, environment
`scps`, CUDA 12.4 for both parts) also downloads the scenes and runs the CPU checks.

## Data Preparation

The experiments use the official pretrained 3DGS models (Kerbl et al. 2023):
**bicycle** (Mip-NeRF 360, 6,131,954 Gaussians) and **truck** (Tanks and Temples, 2,541,226 Gaussians).

```bash
python scripts/fetch_scenes.py bicycle truck     # -> data/models/{bicycle,truck}, checked against data/SHA256SUMS
```

The script downloads `bicycle.zip` / `truck.zip` from release v1.0.0 (private repository: run
`gh auth login` first) and falls back to the official Inria archive. The 25 M–98 M Gaussian scenes of
the scaling study are built from bicycle by `eval/tools/replicate_scene.py` (done by `scripts/run_scaling.sh`).

## Rendering

**Interactive viewer** (needs a display):

```bash
scripts/build_gps.sh --viewer
build/gps/build/GaussianPointSplatting --model-path data/models/bicycle --dof 0.05 4.0
```

Tab *Camera Effects*: aperture, focus distance, camera / object motion blur, method (SCPS or v1
moment matching), R, frame sampler, warp compaction. Right-click focuses on the clicked pixel.

**Batch renderer** (used by every experiment):

```bash
build/gps/build/gps_headless --model-path data/models/bicycle --jobs jobs.json --out-dir out
```

Job format: `docs/headless_jobs.md`.

## Evaluation

The result tables of the report (Tables 1–3: 167 / 30 / 65 models from 7 datasets, with the
DOF-GS and DoF-Gaussian baselines) are documented in [experiments/README.md](experiments/README.md),
where `experiments/table1/recompute_paper_tables.py` recomputes every number from the records.
The bicycle table below is the single-scene comparison run with this repository's pipeline.

The quality numbers of `results/e8/main_table.md` come from bicycle, cameras 0 / 50 / 100,
1920 px, 2×2 supersampling, 64 accumulated frames, against an accumulation-buffer reference
(256 lens samples for dof16, 128 shutter samples for mbcam48).

```bash
scripts/verify_main_table.sh     # re-renders with the same config and seeds, compares with results/e8/quality/metrics.csv
scripts/run_e8.sh                # full table: quality + speed (speed needs the tiled scenes, see run_scaling.sh)
```

`verify_main_table.sh` prints PSNR / SSIM / LPIPS / FLIP per camera and as the camera mean, next to
the committed values, and writes `results/verify/main_table_check.md`. `scripts/pack_results.sh`
packs the logs, metrics and images of a re-run into one archive.

## Experiments

| Experiment | Command | Results |
|---|---|---|
| Bicycle comparison table | `scripts/run_e8.sh` | `results/e8/main_table.md` |
| Frame accumulation (64 / 256 / 1024 frames) | `scripts/run_ablation.sh frames` | `results/e8/quality_vs_frames.md` |
| Ablation of R (1 / 2 / 4) and frame sampler | `scripts/run_ablation.sh r` | `results/e1/` |
| Early screening + warp compaction | job field `interleave_compaction` | `results/perf0008/`, `results/perf0009/` |
| Time to quality vs. accumulation buffer | `scripts/run_ablation.sh time` | `results/e9/` |
| Scaling to 98.1 M Gaussians | `scripts/run_scaling.sh` | `results/e4/` |
| Tables 1–3: recompute every number from the records (any computer) | `python experiments/table1/recompute_paper_tables.py` ([experiments/README.md](experiments/README.md)) | `experiments/table1/aggregation_and_records/records/` |
| Table 3: GPU ablation G1 / G2 build | `python experiments/gpu_ablation/build_ablation.py --graphics-dir . --out-dir build/ablation` | `experiments/gpu_ablation/` |
| Sample cases of Figs. 1–4 (release `samples-v1`) | `python scripts/run_samples.py data/samples --out runs/samples` ([docs/samples.md](docs/samples.md)) | `runs/samples/summary.json` |
| Fig. 1: bias of independent blurring (CPU) | `python prototype/test_multilayer.py`, `python prototype/test_bias.py` | `results/multilayer/`, `results/bias/` |
| CPU checks (no GPU) | `scripts/check_cpu.sh` | — |

## Code Structure

```
patches/            our renderer changes on top of GPS (5 patches, one per module)
third_party/        upstream Gaussian Point Splatting (git submodule, commit 54d1308)
prototype/          NumPy prototypes of GPS / SCPS and the CPU bias experiments
reference/          accumulation-buffer reference renderer and 3DGS pinhole (gsplat)
eval/               job generation, driver, metrics, plots, configs and tools
tests/              CPU tests, CUDA / Python parity, CUDA syntax check
scripts/            install, build, data, experiments, verification
results/            committed results (tables, metrics, figures)
docs/               code map, method notes, job format, sample cases, installation checks
deploy/             one-command installation (two conda environments), self-check, lock files
experiments/        Tables 1-3: model list, batch scripts, baseline adapters, records, GPU ablation
```

| Important file | Role |
|---|---|
| `src/dof/camera_effects.cuh` (patch 0001) | SCPS sampler, subpixel classes, class-consistent match, early screening, warp-compaction helpers |
| `src/core/rendering/passes/gaussian_point_splatting.cu` (patch 0002) | SCPS preprocess and splat kernels, warp compaction, kernel selection |
| `src/dof/headless_main.cu` (patch 0004) | batch renderer and frame accumulation |
| `reference/render_reference.py` | accumulation-buffer reference |
| `eval/run_eval.py`, `eval/make_jobs.py` | experiment driver and job generation |
| `prototype/interleave.py`, `prototype/gps_proto.py` | Python twins of the CUDA code (checked bit for bit) |

The full mapping from the overview figure to files and functions is in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

```bibtex
@misc{scps2026,
  title  = {{SCPS}: Subpixel-Consistent Point Splatting for Depth of Field and Motion Blur},
  author = {Guan, Chenhao and Su, Ruihan and Lyu, Xiayan and Yin, Junzhe and Liu, Xun},
  note   = {CG 2609 course project},
  year   = {2026}
}
```

## Acknowledgement

Our renderer is a patch set on **Gaussian Point Splatting** (J. Rijsdijk, C. Peters, M. Weinmann,
R. Marroquim, ACM TOG 45(4), 2026; BSD 3-Clause). The reference renderer uses **gsplat**
(nerfstudio, Apache-2.0). Scenes are the pretrained **3D Gaussian Splatting** models (Kerbl et al. 2023)
of Mip-NeRF 360 and Tanks and Temples. The repository layout follows ArtGS and GPS.

License: BSD 3-Clause (`LICENSE`); GPS keeps its own license.
