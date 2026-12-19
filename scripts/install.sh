#!/usr/bin/env bash
# [Environment] One-shot setup on a new Linux + NVIDIA GPU machine.
#
#   scripts/install.sh              environment + renderer build + data + CPU checks
#   scripts/install.sh env          only the conda environment "scps"
#   scripts/install.sh build        only the renderer (build/gps/build/gps_headless)
#   scripts/install.sh data         only the scenes (bicycle, truck; ~2.1 GB)
#   scripts/install.sh check        only the CPU checks
#
# Environment variables: SCPS_ENV (default scps), CUDA_ARCHS (e.g. "80" for A100, "86" for RTX 30xx,
# "89" for RTX 40xx; default: detected with nvidia-smi).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
STEP="${1:-all}"
ENV_NAME="${SCPS_ENV:-scps}"

command -v conda >/dev/null || { echo "conda not found: install Miniforge or Miniconda first"; exit 1; }
eval "$(conda shell.bash hook)"

if [ "$STEP" = all ] || [ "$STEP" = env ]; then
  echo "=== [1/4] conda environment '$ENV_NAME' (CUDA 12.4 toolchain, torch 2.4.1+cu124, gsplat 1.5.3) ==="
  if conda env list | grep -qE "^$ENV_NAME\s"; then
    conda env update -n "$ENV_NAME" -f environment.yml
  else
    conda env create -n "$ENV_NAME" -f environment.yml
  fi
fi
# conda activation hooks (activate-gcc_linux-64.sh) read unset variables
set +u; conda activate "$ENV_NAME"; set -u
export CUDA_HOME="$CONDA_PREFIX"

if [ -z "${CUDA_ARCHS:-}" ]; then
  CUDA_ARCHS=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d '.' | sort -u | paste -sd';' -)
fi
export CUDA_ARCHS="${CUDA_ARCHS:-80;86;89}"

if [ "$STEP" = all ] || [ "$STEP" = env ]; then
  echo "=== gsplat CUDA extension (compiled once, ~3-5 min) ==="
  # conda-forge CUDA 12 keeps its headers in targets/x86_64-linux/include (gsplat's C++ files need them)
  CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}" \
  TORCH_CUDA_ARCH_LIST="$(echo "$CUDA_ARCHS" | sed 's/;/ /g; s/\([0-9]\)\([0-9]\)/\1.\2/g')" \
    python -c "from gsplat.cuda._backend import _C; print('gsplat extension ready')" \
    || echo "gsplat extension not built now; it will compile on first use"
  python - <<'PY'
import torch, gsplat
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU available:", torch.cuda.is_available())
print("gsplat", gsplat.__version__)
PY
fi

if [ "$STEP" = all ] || [ "$STEP" = build ]; then
  echo "=== [2/4] renderer: upstream GPS + patches/ -> build/gps/build/gps_headless (CUDA_ARCHS=$CUDA_ARCHS) ==="
  [ -d .git ] && git submodule update --init third_party/gaussian-point-splatting || true
  [ -d build/gps ] || scripts/apply_patches.sh
  CUDA_ARCHS="$CUDA_ARCHS" scripts/build_gps.sh
fi

if [ "$STEP" = all ] || [ "$STEP" = data ]; then
  echo "=== [3/4] scenes: bicycle, truck (release v1.0.0 or Inria, SHA-256 checked) ==="
  python scripts/fetch_scenes.py bicycle truck || scripts/download_scenes.sh bicycle truck
fi

if [ "$STEP" = all ] || [ "$STEP" = check ]; then
  echo "=== [4/4] CPU checks ==="
  scripts/check_cpu.sh
fi
echo "done. Next: scripts/verify_main_table.sh"
