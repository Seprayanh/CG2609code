#!/usr/bin/env bash
# [Experiments] Scaling: frame time of pinhole / dof16 / mbcam48 for SCPS (R=2, R=4) and v1 moment
# matching from 6.1 M to 98.1 M Gaussians (bicycle tiled 1x/4x/9x/16x, SH dropped) and truck.
#
#   scripts/run_scaling.sh            -> results/e4/ (scaling.png, scaling_ratio.png, coc_stats)
# Needs ~55 GB free GPU memory for the 98.1 M scene; the tiled scenes need ~25 GB of disk.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ -n "${ENV_SH:-}" ] && [ -f "$ENV_SH" ] && source "$ENV_SH"
if [ -z "${CONDA_PREFIX:-}" ] && command -v conda >/dev/null; then
  eval "$(conda shell.bash hook)"
  conda activate "${SCPS_ENV:-scps}"
fi
[ -x build/gps/build/gps_headless ] || { echo "missing build/gps/build/gps_headless: scripts/install.sh build"; exit 1; }
[ -d data/models/bicycle ] && [ -d data/models/truck ] || { echo "missing scenes: python scripts/fetch_scenes.py"; exit 1; }
RUNS="${RUNS:-$ROOT/runs}"

for n in 1 4 9 16; do
  d="data/synthetic/bicycle_dc_x$n"
  if [ ! -d "$d" ]; then
    case $n in 1) g="1 1";; 4) g="2 2";; 9) g="3 3";; 16) g="4 4";; esac
    python eval/tools/replicate_scene.py data/models/bicycle --grid $g --drop-sh --out "$d"
  fi
done

python eval/run_eval.py eval/configs/e4_scaling_v2.yaml --out "$RUNS" --steps jobs,gps
python eval/plots.py scaling "$RUNS"/e4_scaling_v2_* --out results/e4
python eval/tools/coc_stats.py --scene x1=data/synthetic/bicycle_dc_x1 --scene x4=data/synthetic/bicycle_dc_x4 \
  --scene x9=data/synthetic/bicycle_dc_x9 --scene x16=data/synthetic/bicycle_dc_x16 --scene truck=data/models/truck \
  --out results/e4/coc_stats.json || echo "coc_stats failed (optional)"
for t in x1 x4 x9 x16 truck; do
  mkdir -p "results/e4/per_scene/e4_scaling_v2_$t"
  cp "$RUNS/e4_scaling_v2_$t/gps/run_summary.json" "results/e4/per_scene/e4_scaling_v2_$t/" 2>/dev/null || true
done
echo "done: results/e4 (frame images are not needed: rm -f $RUNS/e4_scaling_v2_*/gps/*.pfm)"
