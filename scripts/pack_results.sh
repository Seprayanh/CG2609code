#!/usr/bin/env bash
# [Verification] Packs the logs and re-run results into one archive to send back for checking.
#
#   scripts/pack_results.sh                 -> scps_results_<host>_<date>.tar.gz
#   scripts/pack_results.sh --no-images     logs and metrics only (small)
# Contents: install.log, verify.log, results/verify/, environment info, and from
# runs_verify/e8_main_table_quality: manifest.json, metrics*.csv, jobs, reports and the PFM images.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
RUN="${OUT:-$ROOT/runs_verify}/e8_main_table_quality"
NAME="scps_results_$(hostname -s)_$(date +%Y%m%d_%H%M)"
TMP="$(mktemp -d)/$NAME"
mkdir -p "$TMP"

for f in install.log verify.log; do [ -f "$f" ] && cp "$f" "$TMP/"; done
[ -d results/verify ] && cp -r results/verify "$TMP/"
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"; uname -a
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>&1
  command -v nvcc >/dev/null && nvcc --version | tail -2
  python -c "import torch, gsplat; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gsplat', gsplat.__version__)" 2>&1
  git rev-parse HEAD 2>/dev/null
  ls -la build/gps/build/gps_headless 2>&1
  python scripts/fetch_scenes.py --check-only 2>&1 | tail -1
} > "$TMP/environment.txt"

if [ -d "$RUN" ]; then
  mkdir -p "$TMP/run"
  (cd "$RUN" && find . -maxdepth 2 \( -name '*.json' -o -name '*.csv' -o -name '*.md' -o -name '*.log' \) -print0 \
     | xargs -0 -I{} cp --parents {} "$TMP/run/")
  if [ "${1:-}" != "--no-images" ]; then
    (cd "$RUN" && find . \( -name '*.pfm' -o -name '*.png' \) -print0 | xargs -0 -I{} cp --parents {} "$TMP/run/")
  fi
else
  echo "no run directory $RUN (run scripts/verify_main_table.sh first)" | tee "$TMP/run_missing.txt"
fi

tar czf "$ROOT/$NAME.tar.gz" -C "$(dirname "$TMP")" "$NAME"
echo "wrote $ROOT/$NAME.tar.gz ($(du -h "$ROOT/$NAME.tar.gz" | cut -f1))"
