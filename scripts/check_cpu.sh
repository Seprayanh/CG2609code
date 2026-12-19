#!/usr/bin/env bash
# [Tests] Everything that runs without a GPU: unit tests, CUDA/Python parity,
# CUDA syntax check, GPS prototype validation and the single-Gaussian bias experiment.
#
#   scripts/check_cpu.sh          quick mode (~1-2 min)
#   scripts/check_cpu.sh --full   also regenerates results/proto and results/bias
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
FULL=0; [ "${1:-}" = "--full" ] && FULL=1
fail=0
run() { echo "== $*"; "$@" || { echo "!! FAILED: $*"; fail=1; }; }
[ -d build/gps ] || scripts/apply_patches.sh
run python3 tests/test_reference_cpu.py
run python3 tests/test_pipeline_cpu.py
run python3 tests/test_run_samples_cpu.py
run python3 experiments/table1/recompute_paper_tables.py
run python3 tests/test_camera_effects_parity.py --gps-src build/gps/src
if command -v clang++ >/dev/null; then run tests/cuda_syntax/check.sh build/gps; else echo "(clang++ missing: skipping CUDA syntax check)"; fi
if [ $FULL = 1 ]; then
  run python3 prototype/test_gps_proto.py --spp 200000 --out results/proto
  run python3 prototype/test_bias.py --lens 2048 --out results/bias
else
  run python3 prototype/test_gps_proto.py --spp 20000 --out /tmp/scps_proto
  run python3 prototype/test_bias.py --quick --lens 256 --out /tmp/scps_bias
fi
[ $fail = 0 ] && echo "ALL CPU CHECKS PASSED" || echo "SOME CPU CHECKS FAILED"
exit $fail
