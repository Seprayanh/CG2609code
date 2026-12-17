#!/usr/bin/env bash
# [Tests] Syntax-only check of the patched renderer with clang in CUDA mode,
# using the stub CUDA headers in ./stub (no CUDA toolkit or GPU needed).
#
#   tests/cuda_syntax/check.sh [path/to/patched/gps]   (default: build/gps)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
GPS="${1:-$ROOT/build/gps}"
CLANG="${CLANG:-clang++}"
STUB="$HERE/stub"
INC=(-I"$STUB" -I"$GPS/src" -I"$GPS/packages" -I"$GPS/packages/glm" -I"$GPS/packages/stb"
     -I"$GPS/packages/imgui" -I"$GPS/packages/glad/include" -I"$GPS/packages/tinybvh" -I"$GPS/packages/glfw/include")
COMMON=(-fsyntax-only -std=c++17 -DNDEBUG -DPROJECT_ROOT=\"/x\" -Wno-unknown-cuda-version -Wno-macro-redefined
        -Wno-implicit-const-int-float-conversion -Wno-cuda-compat -Wno-\#pragma-messages -ferror-limit=30)
fail=0; n_ok=0; n_fail=0; n_skip=0
check() {  # $1 = file, rest = extra flags
  local f="$1"; shift
  local out
  out=$("$CLANG" "${COMMON[@]}" "${INC[@]}" "$@" "$f" 2>&1 | grep -E "(^|[^a-zA-Z_])error:" )
  if [ -n "$out" ]; then echo "FAIL $f $*"; echo "$out" | head -20; fail=1; n_fail=$((n_fail+1)); else echo "ok   $f $*"; n_ok=$((n_ok+1)); fi
}
CU=(-x cuda -nocudainc -nocudalib -D__CUDACC__ -include "$STUB/cuda_runtime.h")
SKIP="src/core/gaussians/gaussian_loader.cu src/core/random/workload/workload_distributor.cu src/core/rendering/passes/frustum_renderer.cu"
for f in $(cd "$GPS" && find src -name '*.cu' | sort); do
  case " $SKIP " in *" $f "*) echo "skip $f (see comment)"; n_skip=$((n_skip+1)); continue;; esac
  extra=()
  case "$f" in src/dof/headless_*) extra=(-DGPS_HEADLESS -DGLFW_INCLUDE_NONE);; esac
  check "$GPS/$f" "${CU[@]}" --cuda-host-only "${extra[@]}"
  check "$GPS/$f" "${CU[@]}" --cuda-device-only --cuda-gpu-arch=sm_86 "${extra[@]}"
done
for f in $(cd "$GPS" && find src -name '*.cpp' | sort); do
  extra=(-x c++)
  case "$f" in src/dof/headless_*) extra+=(-DGLFW_INCLUDE_NONE);; esac
  check "$GPS/$f" "${extra[@]}"
done
echo "summary: $n_ok ok, $n_fail failed, $n_skip skipped (clang $("$CLANG" --version | head -1))"
exit $fail
