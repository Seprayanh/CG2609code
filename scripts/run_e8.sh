#!/usr/bin/env bash
# [Experiments] Main comparison table (quality + speed), config eval/configs/e8_baselines.yaml.
#
#   scripts/run_e8.sh                  quality, speed, table
#   scripts/run_e8.sh --quality-only   quality part + table
#   scripts/run_e8.sh --speed-only     speed part + table
#   scripts/run_e8.sh --table-only     rebuild results/e8 from existing runs
# Raw runs go to $RUNS (default runs/); the table goes to results/e8/main_table.md.
# On a fresh machine set ALLOW_REF_RENDER=1 so missing references are rendered.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
DO_Q=1; DO_S=1
case "${1:-}" in
  --quality-only) DO_S=0 ;;
  --speed-only) DO_Q=0 ;;
  --table-only) DO_Q=0; DO_S=0 ;;
  "") ;;
  *) echo "usage: $0 [--quality-only | --speed-only | --table-only]"; exit 2 ;;
esac

[ -n "${ENV_SH:-}" ] && [ -f "$ENV_SH" ] && source "$ENV_SH"
if [ -z "${CONDA_PREFIX:-}" ] && command -v conda >/dev/null; then
  eval "$(conda shell.bash hook)"
  conda activate "${SCPS_ENV:-scps}"
fi
echo "GPU_PICK_ALLOWED=${GPU_PICK_ALLOWED:-all}  python=$(command -v python)"

CFG=eval/configs/e8_baselines.yaml
RUNS="${RUNS:-$ROOT/runs}"
OUT="${OUT:-results/e8}"
SPEED_TAGS="${SPEED_TAGS:-x1,x4,x9,x16,truck}"
BIN="$ROOT/build/gps/build/gps_headless"
if [ "$DO_Q" = 1 ] || [ "$DO_S" = 1 ]; then
  [ -x "$BIN" ] || { echo "missing $BIN -> scripts/build_gps.sh "; exit 1; }
  python -c "import gsplat, torch; assert torch.cuda.is_available()" || { echo "conda activate scps (see README, Installation)"; exit 1; }
fi

check_echo() {
  local j; j="$(ls "$1"/gps/*_r2_f*.json 2>/dev/null | head -1 || true)"
  [ -n "$j" ] || { echo "no r2 GPS reports in $1/gps"; exit 1; }
  grep -q '"method"' "$j" || { echo "$j does not echo 'method': gps_headless is outdated (rebuild with scripts/build_gps.sh)"; exit 1; }
  grep -q '"frame_sampler"' "$j" || echo "WARNING: $j does not echo 'frame_sampler': gps_headless is outdated"
}

if [ "$DO_Q" = 1 ]; then
  echo "=== E8 quality: bicycle c000/c050/c100, dof16 + mbcam48, 64 frames, every row ==="
  E1_RUN="${E1_RUN:-$ROOT/runs/e1_interleave_bicycle}"
  E3_RUN="${E3_RUN:-$ROOT/runs/e3_multilayer_bias}"
  T4_RUN="${T4_RUN:-$ROOT/runs/t4_dof_bicycle}"
  if [ -z "${MB_RUN:-}" ]; then
    for c in "$ROOT/runs/mb_ablation_bicycle"; do
      [ -f "$c/jobs_ref.json" ] && { MB_RUN="$c"; break; }
    done
  fi
  MB_RUN="${MB_RUN:-$ROOT/runs/mb_ablation_bicycle}"
  REF_FROM=""
  for r in "$E1_RUN" "$E3_RUN" "$T4_RUN" "$MB_RUN"; do
    if [ -f "$r/jobs_ref.json" ]; then REF_FROM="${REF_FROM:+$REF_FROM,}$r"; else echo "reference source $r not found, skipped"; fi
  done
  echo "reference_from: $REF_FROM"
  Q="$RUNS/e8_baselines_quality"
  python eval/run_eval.py "$CFG" --scene quality --out "$RUNS" --reference-from "$REF_FROM" --steps jobs
  n_ref=$(python -c "import json; print(len(json.load(open('$Q/jobs_ref.json'))['jobs']))")
  n_reused=$(python -c "import json, os; p='$Q/ref/reused.json'; print(len(json.load(open(p))) if os.path.exists(p) else 0)")
  echo "references: $n_reused of $n_ref reused"
  if [ "$n_reused" != "$n_ref" ] && [ "${ALLOW_REF_RENDER:-0}" != 1 ]; then
    echo "missing references would be rendered (~minutes each): set E1_RUN/E3_RUN/T4_RUN/MB_RUN or ALLOW_REF_RENDER=1"
    exit 1
  fi
  python eval/run_eval.py "$CFG" --scene quality --out "$RUNS" --reference-from "$REF_FROM" \
    --steps ref,gps,baseline,metrics,plots
  check_echo "$Q"
  mkdir -p "$OUT/quality"
  for f in metrics.csv metrics_crops.csv summary.md summary.json summary_crops.json resolved.json ref/reused.json; do
    [ -f "$Q/$f" ] && cp "$Q/$f" "$OUT/quality/"
  done
  [ -d "$Q/plots" ] && mkdir -p "$OUT/quality/plots" && cp "$Q"/plots/*.png "$OUT/quality/plots/" 2>/dev/null || true
  cp "$Q"/baseline_dofgs/dofgs_timings.json "$OUT/quality/" 2>/dev/null || true
  python eval/tools/ghosting_grid.py "$Q" --auto --cols gps_pinhole moment r2 dofgs postdof ref --frames 64 \
    --out-dir "$OUT/quality/grids" || echo "ghosting_grid failed (optional)"
fi

if [ "$DO_S" = 1 ]; then
  echo "=== E8 speed: $SPEED_TAGS, 8 cameras, 32 frames, pinhole / dof16 / mbcam48 for every row ==="
  SYNTH="${SYNTH:-$ROOT/data/synthetic}"
  for n in 1 4 9 16; do
    case ",$SPEED_TAGS," in *",x$n,"*) ;; *) continue ;; esac
    d="$ROOT/data/synthetic/bicycle_dc_x$n"
    if [ ! -d "$d" ]; then
      case $n in 1) g="1 1";; 4) g="2 2";; 9) g="3 3";; 16) g="4 4";; esac
      mkdir -p "$SYNTH"
      [ "$SYNTH" != "$ROOT/data/synthetic" ] && [ ! -e "$ROOT/data/synthetic" ] && ln -s "$SYNTH" "$ROOT/data/synthetic"
      python eval/tools/replicate_scene.py data/models/bicycle --grid $g --drop-sh --out "data/synthetic/bicycle_dc_x$n"
    fi
  done
  case ",$SPEED_TAGS," in *",truck,"*) [ -d data/models/truck ] || { echo "missing data/models/truck"; exit 1; } ;; esac
  python eval/run_eval.py "$CFG" --scene "$SPEED_TAGS" --out "$RUNS" --steps jobs,gps,gsplat_time,metrics
  IFS=, read -r -a TAGS <<< "$SPEED_TAGS"
  check_echo "$RUNS/e8_baselines_${TAGS[0]}"
  for t in "${TAGS[@]}"; do
    r="$RUNS/e8_baselines_$t"
    mkdir -p "$OUT/speed/$t"
    cp "$r/metrics.csv" "$OUT/speed/$t/" 2>/dev/null || echo "no metrics.csv in $r"
    cp "$r/gps/run_summary.json" "$OUT/speed/$t/gps_run_summary.json" 2>/dev/null || true
    cp "$r/gsplat_time/run_summary.json" "$OUT/speed/$t/gsplat_time_run_summary.json" 2>/dev/null || true
    grep -l '"OOM"' "$r"/gsplat_time/*.json 2>/dev/null | sed "s|^|OOM: |" | head -5 || true
  done
  echo "frame images are not needed for timing: rm -f $RUNS/e8_baselines_{${SPEED_TAGS}}/gps/*.pfm to free space"
fi

echo "=== E8 table ==="
QARG=()
[ -f "$RUNS/e8_baselines_quality/metrics.csv" ] && QARG=(--quality "$RUNS/e8_baselines_quality")
[ ${#QARG[@]} -eq 0 ] && [ -f "$OUT/quality/metrics.csv" ] && QARG=(--quality "$OUT/quality")
SARG=()
IFS=, read -r -a TAGS <<< "$SPEED_TAGS"
for t in "${TAGS[@]}"; do
  if [ -f "$RUNS/e8_baselines_$t/metrics.csv" ]; then SARG+=("$t=$RUNS/e8_baselines_$t")
  elif [ -f "$OUT/speed/$t/metrics.csv" ]; then SARG+=("$t=$OUT/speed/$t"); fi
done
python eval/plots.py e8_table "${QARG[@]}" ${SARG[@]:+--speed "${SARG[@]}"} --out "$OUT"
echo "done: $OUT/main_table.md, $OUT/main_table.csv, $OUT/main_figure.png"
