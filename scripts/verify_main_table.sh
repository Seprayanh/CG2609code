#!/usr/bin/env bash
# [Verification] Re-renders the quality part of the main table and compares it with the committed numbers.
#
# Same config, cameras, seeds and references as the table (eval/configs/e8_baselines.yaml, scene "quality":
# bicycle, cameras 0/50/100, dof16 + mbcam48, 64 frames). The GPS-based rows (SCPS R=2 / R=4, v1 moment
# matching, GPS pinhole) are rendered with gps_headless; the references with the accumulation buffer.
#
#   scripts/verify_main_table.sh                  GPS rows only (references ~10-20 min, GPS < 1 min)
#   scripts/verify_main_table.sh --baselines      also DOF-GS-style and post-process DoF
#   OUT=/path/to/runs scripts/verify_main_table.sh
#
# Output: $OUT/e8_baselines_quality/metrics.csv and results/verify/main_table_check.md
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="${OUT:-$ROOT/runs_verify}"
STEPS="jobs,ref,gps,metrics"
METHODS="r2,r4,moment,gps_pinhole"
if [ "${1:-}" = "--baselines" ]; then
  STEPS="jobs,ref,gps,baseline,metrics"
  METHODS="all"
fi

if [ -z "${CONDA_PREFIX:-}" ] && command -v conda >/dev/null; then
  eval "$(conda shell.bash hook)"
  conda activate "${SCPS_ENV:-scps}"
fi
[ -x build/gps/build/gps_headless ] || { echo "missing build/gps/build/gps_headless: scripts/install.sh build"; exit 1; }
[ -d data/models/bicycle ] || { echo "missing data/models/bicycle: scripts/install.sh data"; exit 1; }
python -c "import gsplat, torch; assert torch.cuda.is_available()" || { echo "conda activate scps (torch + gsplat with CUDA)"; exit 1; }

python eval/run_eval.py eval/configs/e8_baselines.yaml --scene quality --out "$OUT" --steps "$STEPS"
mkdir -p results/verify
python eval/tools/verify_table.py --metrics "$OUT/e8_baselines_quality/metrics.csv" --methods "$METHODS" \
  --out results/verify/main_table_check.md
