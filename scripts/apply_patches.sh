#!/usr/bin/env bash
# [Renderer build] Creates build/gps: upstream GPS (pinned submodule) + our patches/*.patch.
#
#   scripts/apply_patches.sh            create build/gps
#   scripts/apply_patches.sh --force    recreate build/gps (local edits there are lost)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SUB="$ROOT/third_party/gaussian-point-splatting"
DEST="$ROOT/build/gps"
FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

if [ -e "$DEST" ]; then
  if [ "$FORCE" = 1 ]; then
    git -C "$SUB" worktree remove --force "$DEST" 2>/dev/null || rm -rf "$DEST"
    git -C "$SUB" worktree prune 2>/dev/null || true
  else
    echo "$DEST exists. Use --force to recreate it (local edits there will be lost)." >&2
    exit 1
  fi
fi
mkdir -p "$ROOT/build"

if git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1 && [ -f "$ROOT/.gitmodules" ]; then
  git -C "$ROOT" submodule update --init third_party/gaussian-point-splatting
fi
if git -C "$SUB" rev-parse HEAD >/dev/null 2>&1; then
  BASE="$(git -C "$ROOT" ls-tree HEAD third_party/gaussian-point-splatting 2>/dev/null | awk '{print $3}')"
  [ -n "$BASE" ] || BASE="$(git -C "$SUB" rev-parse HEAD)"
  echo "GPS base commit: $BASE"
  git -C "$SUB" worktree prune
  git -C "$SUB" worktree add --detach "$DEST" "$BASE"
else
  [ -f "$SUB/CMakeLists.txt" ] || { echo "missing upstream GPS sources in $SUB (git clone --recursive, or use the full zip)" >&2; exit 1; }
  echo "GPS sources without git metadata (offline package): copying $SUB"
  cp -r "$SUB" "$DEST"
  git -C "$DEST" init -q
  git -C "$DEST" add -A
  git -C "$DEST" -c user.name="scps" -c user.email="scps@localhost" commit -q -m "upstream GPS 54d1308"
fi
git -C "$DEST" -c user.name="scps" -c user.email="scps@localhost" am --3way "$ROOT"/patches/*.patch
git -C "$DEST" checkout -q -B scps-patched
echo "Patched sources ready in $DEST ($(ls "$ROOT"/patches/*.patch | wc -l) patches)."
