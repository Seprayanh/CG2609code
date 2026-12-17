#!/usr/bin/env bash
# [Experiments] Foreground bias of overlapping Gaussians (crop metrics) and scaling with scene size.
#
#   scripts/run_e3_e4.sh            both
#   scripts/run_e3_e4.sh e3|e4      one step
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
WHAT="${1:-all}"

[ -n "${ENV_SH:-}" ] && [ -f "$ENV_SH" ] && source "$ENV_SH"
if [ -z "${CONDA_PREFIX:-}" ] && command -v conda >/dev/null; then
  eval "$(conda shell.bash hook)"
  conda activate "${SCPS_ENV:-scps}"
fi
echo "GPU_PICK_ALLOWED=${GPU_PICK_ALLOWED:-all}  python=$(command -v python)"

BIN="$ROOT/build/gps/build/gps_headless"
[ -x "$BIN" ] || { echo "missing $BIN -> scripts/build_gps.sh"; exit 1; }
python -c "import gsplat, torch; assert torch.cuda.is_available()" || { echo "conda activate scps (see README, Installation)"; exit 1; }

RUNS="${RUNS:-$ROOT/runs}"
T4_RUN="${T4_RUN:-$ROOT/runs/t4_dof_bicycle}"
if [ -z "${MB_RUN:-}" ]; then
  for c in "$ROOT/runs/mb_ablation_bicycle"; do
    [ -f "$c/jobs_ref.json" ] && { MB_RUN="$c"; break; }
  done
fi
MB_RUN="${MB_RUN:-$ROOT/runs/mb_ablation_bicycle}"
REF_FROM="$T4_RUN,$MB_RUN"

check_echo() {
  local j; j="$(ls "$1"/gps/*_r*_f*.json "$1"/gps/*_moment_f*.json 2>/dev/null | head -1 || true)"
  [ -n "$j" ] || { echo "no GPS reports in $1/gps"; exit 1; }
  grep -q '"method"' "$j" || { echo "$j does not echo 'method': gps_headless is outdated (rebuild with scripts/build_gps.sh)"; exit 1; }
}

copy_small() {
  mkdir -p "$2"
  for f in metrics.csv metrics_crops.csv summary.md summary.json summary_crops.json resolved.json ref/reused.json; do
    [ -f "$1/$f" ] && cp "$1/$f" "$2/"
  done
  [ -d "$1/plots" ] && mkdir -p "$2/plots" && cp "$1"/plots/*.png "$1"/plots/*.json "$2/plots/" 2>/dev/null || true
  [ -f "$1/gps/run_summary.json" ] && cp "$1/gps/run_summary.json" "$2/gps_run_summary.json" || true
  for b in "$1"/baseline_*/; do
    [ -d "$b" ] && cp "$b"/*timings.json "$2/" 2>/dev/null || true
  done
}

E3="$RUNS/e3_multilayer_bias"

if [ "$WHAT" = all ] || [ "$WHAT" = e3 ]; then
  echo "=== E3: foreground-crop bias: moment vs interleaved R=2/R=4 vs DOF-GS-style baseline ==="
  for r in "$T4_RUN" "$MB_RUN"; do
    [ -f "$r/jobs_ref.json" ] || { echo "reference source $r not found (T4_RUN / MB_RUN)"; [ "${ALLOW_REF_RENDER:-0}" = 1 ] || exit 1; }
  done
  python eval/run_eval.py eval/configs/e3_multilayer_bias.yaml --out "$E3" --reference-from "$REF_FROM"
  check_echo "$E3"
  copy_small "$E3" results/e3
  python eval/tools/ghosting_grid.py "$E3" --auto --cols moment r2 r4 dofgs ref --frames 1 4 16 64 \
    --out-dir results/e3/grids
  echo "bar chart: results/e3/plots/crop_bias.png; table: results/e3/summary.md (Crop regions)"
  echo "crop rectangles can be refined against the PFMs: python eval/metrics.py --ref R --test T --crop x0,y0,x1,y1"
fi

if [ "$WHAT" = all ] || [ "$WHAT" = e4 ]; then
  echo "=== E4: scaling, pinhole / dof16 / mbcam48 x {R=2, R=4, moment}, occlusion culling off ==="
  SYNTH="${SYNTH:-$ROOT/data/synthetic}"
  for n in 1 4 9 16; do
    d="$ROOT/data/synthetic/bicycle_dc_x$n"
    if [ ! -d "$d" ]; then
      case $n in 1) g="1 1";; 4) g="2 2";; 9) g="3 3";; 16) g="4 4";; esac
      mkdir -p "$SYNTH"
      [ "$SYNTH" != "$ROOT/data/synthetic" ] && [ ! -e "$ROOT/data/synthetic" ] && ln -s "$SYNTH" "$ROOT/data/synthetic"
      python eval/tools/replicate_scene.py data/models/bicycle --grid $g --drop-sh --out "data/synthetic/bicycle_dc_x$n"
    fi
  done
  [ -d data/models/truck ] || { echo "missing data/models/truck"; exit 1; }
  python eval/run_eval.py eval/configs/e4_scaling_v2.yaml --out "$RUNS" --steps jobs,gps
  check_echo "$RUNS/e4_scaling_v2_x1"
  python eval/plots.py scaling "$RUNS"/e4_scaling_v2_* --out results/e4
  for t in x1 x4 x9 x16 truck; do
    mkdir -p "results/e4/per_scene/e4_scaling_v2_$t"
    cp "$RUNS/e4_scaling_v2_$t/gps/run_summary.json" "results/e4/per_scene/e4_scaling_v2_$t/" 2>/dev/null || true
  done
  echo "overhead vs pinhole (R=2 <= 1.30): results/e4/scaling_ratio.json / scaling_ratio.png"
  echo "frame images are not needed for timing: rm -f $RUNS/e4_scaling_v2_*/gps/*.pfm to free space"
fi
echo "done: results/e3 results/e4"
