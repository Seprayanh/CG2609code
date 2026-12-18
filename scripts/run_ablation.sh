#!/usr/bin/env bash
# [Experiments] Ablations of SCPS on bicycle.
#
#   scripts/run_ablation.sh r        R = 1 / 2 / 4, frame sampler, v1 moment matching at 1/4/16/64 frames -> results/e1
#   scripts/run_ablation.sh frames   quality at 64 / 256 / 1024 accumulated frames                       -> results/e8/quality_vs_frames*
#   scripts/run_ablation.sh time     time to quality, SCPS vs. accumulation buffer (6.1 M and 98.1 M)     -> results/e9
#   scripts/run_ablation.sh          all three
# Early screening and warp compaction (on / off, same images): raw timings in results/perf0008, results/perf0009;
# switch compaction per job with "interleave_compaction": false (docs/headless_jobs.md).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
WHAT="${1:-all}"
[ -n "${ENV_SH:-}" ] && [ -f "$ENV_SH" ] && source "$ENV_SH"
if [ -z "${CONDA_PREFIX:-}" ] && command -v conda >/dev/null; then
  eval "$(conda shell.bash hook)"
  conda activate "${SCPS_ENV:-scps}"
fi
[ -x build/gps/build/gps_headless ] || { echo "missing build/gps/build/gps_headless: scripts/install.sh build"; exit 1; }
[ -d data/models/bicycle ] || { echo "missing data/models/bicycle: python scripts/fetch_scenes.py"; exit 1; }
RUNS="${RUNS:-$ROOT/runs}"

copy_small() {
  mkdir -p "$2"
  for f in metrics.csv metrics_crops.csv summary.md summary.json summary_crops.json resolved.json ref/reused.json; do
    [ -f "$1/$f" ] && cp "$1/$f" "$2/"
  done
  [ -d "$1/plots" ] && mkdir -p "$2/plots" && cp "$1"/plots/*.png "$1"/plots/*.json "$2/plots/" 2>/dev/null || true
  [ -f "$1/gps/run_summary.json" ] && cp "$1/gps/run_summary.json" "$2/gps_run_summary.json" || true
}

if [ "$WHAT" = all ] || [ "$WHAT" = r ]; then
  echo "=== R ablation: R=1/2/4, moment, 1/4/16/64 frames ==="
  python eval/run_eval.py eval/configs/e1_interleave_bicycle.yaml --out "$RUNS/e1_interleave_bicycle"
  copy_small "$RUNS/e1_interleave_bicycle" results/e1
fi

if [ "$WHAT" = all ] || [ "$WHAT" = frames ]; then
  echo "=== frame accumulation: 64 / 256 / 1024 frames (references of the main-table run are reused) ==="
  python eval/run_eval.py eval/configs/e8_quality_frames.yaml --out "$RUNS/e8_quality_frames" \
    --reference-from "$RUNS/e8_main_table_quality"
  python - "$RUNS" <<'PY'
import csv, os, sys
runs = sys.argv[1]
cols = ["source", "camera", "effect", "method", "frames", "psnr", "ssim", "lpips", "flip"]
out = []
for d in (f"{runs}/e8_main_table_quality", f"{runs}/e8_quality_frames"):
    if not os.path.exists(f"{d}/metrics.csv"):
        continue
    for r in csv.DictReader(open(f"{d}/metrics.csv")):
        if r.get("psnr"):
            out.append({"source": os.path.basename(d), **{k: r.get(k, "") for k in cols[1:]}})
with open("results/e8/quality_vs_frames_raw.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out)
PY
  python eval/tools/quality_vs_frames.py results/e8/quality_vs_frames_raw.csv --out results/e8
fi

if [ "$WHAT" = all ] || [ "$WHAT" = time ]; then
  echo "=== time to quality (needs data/synthetic/bicycle_dc_x16: scripts/run_scaling.sh) ==="
  python eval/run_eval.py eval/configs/e9_time_to_quality.yaml --out "$RUNS"
  python eval/tools/time_to_quality.py collect --runs "$RUNS" --accum "$RUNS" --out results/e9/points.csv
  python eval/tools/time_to_quality.py plot results/e9/points.csv
fi
echo "done"
