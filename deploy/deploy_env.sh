#!/usr/bin/env bash
# ==============================================================================
# One-click Deployment Script for SCPS (Ours) + Reference & Evaluation Env
# Target OS: Linux x86_64 or Windows WSL2 (Ubuntu 22.04 LTS recommended)
# GPU Requirement: NVIDIA GPU (Compute Capability >= 7.5, Driver >= 535)
#
# Usage:
#   bash deploy/deploy_env.sh [REPO_DIR]      (default: the repository that contains deploy/)
# ==============================================================================
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GRAPHICS_DIR="${1:-$PKG_DIR/..}"
REQUIREMENTS="$PKG_DIR/../requirements.txt"   # ArtGS-style pinned list at the repository root

command -v conda >/dev/null 2>&1 || {
  echo "[ERROR] conda not found. Please install Miniforge / Miniconda first."
  exit 1
}
eval "$(conda shell.bash hook)"

# conda activation hooks (e.g. activate-gcc_linux-64.sh) read unset variables,
# so nounset is switched off while (de)activating an environment.
activate_env() { set +u; conda activate "$1"; set -u; }

echo "=== [1/4] Creating CUDA C++ build environment: gps ==="
if ! conda env list | grep -qE '^gps\s'; then
  conda env create -f "$PKG_DIR/environment_gps_build.yml"
else
  echo "[gps] already exists, skipping creation."
fi

echo "=== [2/4] Creating Python reference & evaluation environment: gpsref ==="
# gpsref includes nvcc 12.4: gsplat 1.5.3 (PyPI) compiles its CUDA kernels on first use, as on the experiment machine
if ! conda env list | grep -qE '^gpsref\s'; then
  conda env create -f "$PKG_DIR/environment_scps.yml"
else
  echo "[gpsref] already exists, skipping creation."
fi

activate_env gpsref
export CUDA_HOME="$CONDA_PREFIX"
# conda-forge CUDA 12 keeps its headers under targets/x86_64-linux/include; gsplat's
# plain C++ sources (compiled by g++, not nvcc) need this path to find cuda_runtime_api.h.
OLD_CPATH="${CPATH:-}"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"

# gsplat reads the GPU to pick CUDA architectures; without a visible NVIDIA GPU
# (e.g. a laptop or CI machine used only to test installation) set them explicitly.
# A value already set by the user is kept.
if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
  if nvidia-smi --query-gpu=compute_cap --format=csv,noheader >/dev/null 2>&1; then
    echo "[gpu] NVIDIA GPU detected: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
  else
    export TORCH_CUDA_ARCH_LIST="7.5;8.6;8.9"
    echo "[gpu] No NVIDIA GPU detected: compiling gsplat for $TORCH_CUDA_ARCH_LIST (install test only, rendering needs a GPU)"
  fi
fi

pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install gsplat==1.5.3
pip install -r "$REQUIREMENTS"
echo "--- compiling gsplat CUDA extension (one time, ~3-5 min) ---"
python -c "from gsplat.cuda._backend import _C; print('gsplat CUDA extension ready')"
# restore CPATH so the CUDA 12.4 headers do not leak into the gps (CUDA 12.6) build
export CPATH="$OLD_CPATH"

echo "=== [3/4] Building patched SCPS CUDA binary (gps_headless) ==="
if [ -d "$GRAPHICS_DIR" ]; then
  # A clone made by Git for Windows (core.autocrlf=true) has CRLF shell scripts,
  # which bash cannot run ("set: pipefail: invalid option name"). Convert them to LF.
  if grep -rlI $'\r' --include='*.sh' "$GRAPHICS_DIR/scripts" >/dev/null 2>&1; then
    echo "[fix] converting CRLF line endings in $GRAPHICS_DIR/scripts/*.sh to LF"
    grep -rlI $'\r' --include='*.sh' "$GRAPHICS_DIR/scripts" | xargs sed -i 's/\r$//'
  fi
  # git refuses repositories owned by another user (e.g. a Windows drive under WSL)
  git config --global --get-all safe.directory | grep -qxF '*' \
    || git config --global --add safe.directory '*'
  activate_env gps
  (
    cd "$GRAPHICS_DIR"
    bash scripts/apply_patches.sh --force
    bash scripts/build_gps.sh
  )
else
  echo "[WARN] Graphics directory not found at $GRAPHICS_DIR; skip building gps_headless."
fi

echo "=== [4/4] Running environment verification ==="
activate_env gpsref
python "$PKG_DIR/verify_env.py" "$GRAPHICS_DIR"
echo "=== Deployment Complete! ==="
