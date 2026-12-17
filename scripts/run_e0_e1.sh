#!/usr/bin/env bash
# [Experiments] SCPS parity (R=1 vs. shared sample) and SCPS R=1/2/4 vs. v1 moment matching,
# plus the low-frame crop grids.
#
#   scripts/run_e0_e1.sh            all steps
#   scripts/run_e0_e1.sh e0|e1|e2   one step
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
for r in "$T4_RUN" "$MB_RUN"; do
  if [ ! -f "$r/jobs_ref.json" ] || [ -z "$(ls "$r"/ref/*.pfm 2>/dev/null | head -1)" ]; then
    echo "reference source $r not found (set T4_RUN / MB_RUN); missing references would be re-rendered"
    [ "${ALLOW_REF_RENDER:-0}" = 1 ] || { echo "set ALLOW_REF_RENDER=1 to accept that"; exit 1; }
  fi
done
REF_FROM="$T4_RUN,$MB_RUN"
echo "reference_from: $REF_FROM"

check_echo() {
  local j; j="$(ls "$1"/gps/*_r*_f*.json 2>/dev/null | head -1 || true)"
  [ -n "$j" ] || { echo "no GPS reports in $1/gps"; exit 1; }
  grep -q '"interleave"' "$j" || { echo "$j does not echo 'interleave': gps_headless is outdated (rebuild with scripts/build_gps.sh)"; exit 1; }
}

copy_small() {
  mkdir -p "$2"
  for f in metrics.csv metrics_crops.csv summary.md summary.json summary_crops.json resolved.json ref/reused.json; do
    [ -f "$1/$f" ] && cp "$1/$f" "$2/"
  done
  [ -d "$1/plots" ] && mkdir -p "$2/plots" && cp "$1"/plots/*.png "$1"/plots/*.json "$2/plots/" 2>/dev/null || true
  [ -f "$1/gps/run_summary.json" ] && cp "$1/gps/run_summary.json" "$2/gps_run_summary.json" || true
}

E0="$RUNS/e0_interleave_parity"
E1="$RUNS/e1_interleave_bicycle"

if [ "$WHAT" = all ] || [ "$WHAT" = e0 ]; then
  echo "=== E0: interleaved R=1 vs shared_sample.py (c050 dof16, c000 mbcam48, 64 frames; +-0.3 dB) ==="
  python eval/run_eval.py eval/configs/e0_interleave_parity.yaml --out "$E0" --reference-from "$REF_FROM"
  check_echo "$E0"
  copy_small "$E0" results/e0
  python eval/tools/compare_e0.py "$E0" --out results/e0 ${SHARED_DIRS:+--shared-dir $SHARED_DIRS} \
    || echo "!! E0 PSNR check FAILED (see results/e0/e0_compare.md) - investigate before trusting E1"
fi

if [ "$WHAT" = all ] || [ "$WHAT" = e1 ]; then
  echo "=== E1: R=1/2/4 vs moment vs reference, 1/4/16/64 frames, dof4/8/16 mbcam16/48 mbobj32 ==="
  python eval/run_eval.py eval/configs/e1_interleave_bicycle.yaml --out "$E1" --reference-from "$REF_FROM"
  check_echo "$E1"
  copy_small "$E1" results/e1
  echo "pass criteria: 64 fr R=2/4 >= 35 dB for every effect; 4 fr R=4 >> R=1; time ratio <= 1.15 -> results/e1/summary.md"
fi

if [ "$WHAT" = all ] || [ "$WHAT" = e2 ]; then
  echo "=== E2: low-frame crop grids from the E1 run (moment | R=1 | R=2 | R=4 | reference) ==="
  for spec in "50 dof16 backrest" "50 dof16 white_object" "0 dof16 bike_frame" \
              "0 mbcam48 bike_frame" "50 mbcam48 backrest" "50 dof8 backrest" "0 mbobj32 bike_frame"; do
    set -- $spec
    python eval/tools/ghosting_grid.py "$E1" --camera "$1" --effect "$2" --crop "$3" \
      --cols moment r1 r2 r4 ref --frames 1 4 16 64 --out "results/e2/grid_c$(printf %03d "$1")_$2_$3.jpg"
  done
fi
echo "done: results/e0 results/e1 results/e2"
