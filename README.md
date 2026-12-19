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

conda env create -f environment.yml          # Python 3.10, CUDA 12.4 toolchain, CMake, GCC 12, torch 2.4.1+cu124
conda activate scps
export CUDA_HOME=$CONDA_PREFIX
python -c "from gsplat.cuda._backend import _C"   # builds gsplat's CUDA extension once (~3-5 min)

# renderer: upstream GPS (submodule) + patches/ -> build/gps/build/gps_headless
scripts/apply_patches.sh
CUDA_ARCHS=80 scripts/build_gps.sh           # 80 = A100, 86 = RTX 30xx, 89 = RTX 40xx; --viewer adds the GUI
```

`scripts/install.sh` runs all of the above plus the data download and the CPU checks in one command.

| Component | Version | Where it is set |
|---|---|---|
| OS / GPU | Linux, NVIDIA GPU with compute capability ≥ 7.5, driver ≥ 535 | — |
| Python | 3.10 | `environment.yml` |
| CUDA toolkit (nvcc) | 12.4 from conda-forge (12.0–12.9 work) | `environment.yml` |
| CMake / GCC | ≥ 3.27 / 12 (GCC ≤ 13 for nvcc 12.x) | `environment.yml` |
| PyTorch / torchvision | 2.4.1 / 0.19.1, CUDA 12.4 wheels | `environment.yml`, `constraints.txt` |
| gsplat | 1.5.3 (reference renderer, 3DGS pinhole) | `requirements.txt` |
| NumPy | 1.x (`numpy<2`): the combination torch 2.4 / gsplat 1.5 / lpips was only tested with NumPy 1 | `requirements.txt` |
| SciPy, scikit-image, Matplotlib, PyYAML, imageio, Pillow, lpips, flip-evaluator, remotezip | latest compatible | `requirements.txt` |

`constraints.txt` keeps pip from replacing the CUDA 12.4 build of torch when it installs lpips.
The experiments were run on an NVIDIA A100 (driver 535) with Python 3.10, torch 2.4.1+cu124,
torchvision 0.19.1 and gsplat 1.5.3.
Without conda: install CUDA ≥ 12.0, CMake ≥ 3.27 and GCC ≤ 13, then
`pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124`
and `pip install -r requirements.txt -c constraints.txt`.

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
docs/               code map, method notes, job format, sample cases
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
