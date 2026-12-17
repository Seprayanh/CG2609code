#!/usr/bin/env bash
# [Renderer build] Regenerates patches/ from the commits in build/gps.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/build/gps"
BASE="$(git -C "$ROOT" ls-tree HEAD third_party/gaussian-point-splatting | awk '{print $3}')"
[ -n "$BASE" ] || BASE="$(git -C "$ROOT/third_party/gaussian-point-splatting" rev-parse HEAD)"
if [ -n "$(git -C "$DEST" status --porcelain)" ]; then
  echo "build/gps has uncommitted changes; commit them first." >&2
  exit 1
fi
rm -f "$ROOT"/patches/*.patch
git -C "$DEST" format-patch -q "$BASE"..HEAD -o "$ROOT/patches"
ls "$ROOT"/patches
