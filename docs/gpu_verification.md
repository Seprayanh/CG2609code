# Verifying a fresh installation on a GPU machine

Two checks for a Linux / WSL2 machine with an NVIDIA GPU: (1) a clean install with
[`deploy/`](../deploy/) plus one rendered sample, (2) the Table 3 ablation build on the same sources.
They use `dof16_cases.zip` and `gpu_ablation_cases.zip` of release `samples-v1`
([samples.md](samples.md)); `<samples>` below is the folder they were unpacked into.

## 1. Clean install

Use a separate Miniforge and a fresh clone: with existing `gps` / `gpsref` environments the script
skips their creation and tests nothing. About 20 GB of free disk space are needed.

```bash
mkdir -p ~/scps_test && cd ~/scps_test
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p ~/scps_test/miniforge
source ~/scps_test/miniforge/bin/activate
git clone --recursive https://github.com/Seprayanh/CG2609code.git && cd CG2609code
bash deploy/deploy_env.sh 2>&1 | tee deploy.log
```

Pass when `deploy.log` contains

- `[gpu] NVIDIA GPU detected: <GPU name>` and `gsplat CUDA extension ready`;
- `available: True` followed by `GPU: <GPU name>`, ten `[OK]` lines and
  `[PASS] All pinned package versions match`;
- `gps_headless binary verified at: ...` (`exit=1` is expected: the check calls it with `--help`);
- no `[WARN] torch.cuda.is_available() is False`, and `=== Deployment Complete! ===` at the end.

Then render one sample (about a minute):

```bash
conda activate gpsref
CASE="<samples>/图1A_DoF16_景深优秀样例/reclining_figure"
python scripts/run_samples.py "$CASE" --out runs/check
```

Pass when the result is PSNR 54.23, SSIM 0.9989, LPIPS 0.0076, FLIP 0.0039 (rendering is
deterministic; allow ±0.01 in the last printed digit).

## 2. Table 3 ablation build

```bash
conda activate gps
python experiments/gpu_ablation/build_ablation.py --graphics-dir . --out-dir build/ablation
CASE="<samples>/图3_GPU消融100%一致优秀样例/column_base"
build/ablation/gps_headless_ablation --model-path "$CASE" --camera-path "$CASE/cameras.json" \
  --set-target-width 1920 --samples-per-pixel 1 --supersampling-factor 2 \
  --jobs "$CASE/jobs_scps_ours.json" --out-dir runs/check_g0
conda activate gpsref
python scripts/run_samples.py "$CASE" --out runs/check --g3 --ablation-bin build/ablation/gps_headless_ablation
sha256sum runs/check/column_base/gps/*.pfm runs/check_g0/*.pfm
```

Pass when

- the build ends with `[OK] Built gps_headless_ablation`;
- the two `sha256sum` lines are equal (the ablation binary without `GPS_GPU_ABLATION` is G0);
- `run_samples.py` reports `G2_identical_all=True` and `G3_identical_all=True`, and G1 identical or
  within 1e-3 per pixel;
- optional: `build/ablation/ptxas.log` lists 52 / 61 / 51 / 46 registers for the G0 / G1 / G2 / G3
  splat kernels (depends on GPU architecture and CUDA version).

## Recorded results

- 2026-12-19, laptop without NVIDIA GPU (Windows 11, WSL2 Ubuntu): `deploy_env.sh` completed from a
  clean Miniforge (`Deployment Complete!`, `GPU available: False` as expected).
- 2026-12-19, RTX 3060 (driver 610.88, WSL2 Ubuntu 22.04): environment creation and GPU detection
  passed from a clean Miniforge (the torch download stopped when the disk was full);
  `reclining_figure` gave PSNR 54.2282 / SSIM 0.9989 / LPIPS 0.0076 / FLIP 0.0039; check 2 passed
  completely ([`experiments/gpu_ablation/verification_a77c000.json`](../experiments/gpu_ablation/verification_a77c000.json)).
