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

git -C "$ROOT" submodule update --init third_party/gaussian-point-splatting
BASE="$(git -C "$ROOT" ls-tree HEAD third_party/gaussian-point-splatting | awk '{print $3}')"
[ -n "$BASE" ] || BASE="$(git -C "$SUB" rev-parse HEAD)"
echo "GPS base commit: $BASE"

if [ -e "$DEST" ]; then
  if [ "$FORCE" = 1 ]; then
    git -C "$SUB" worktree remove --force "$DEST" 2>/dev/null || rm -rf "$DEST"
    git -C "$SUB" worktree prune
  else
    echo "$DEST exists. Use --force to recreate it (local edits there will be lost)." >&2
    exit 1
  fi
fi
mkdir -p "$ROOT/build"
git -C "$SUB" worktree add --detach "$DEST" "$BASE"
git -C "$DEST" -c user.name="scps" -c user.email="scps@localhost" am --3way "$ROOT"/patches/*.patch
git -C "$DEST" checkout -q -B scps-patched
echo "Patched sources ready in $DEST ($(ls "$ROOT"/patches/*.patch | wc -l) patches)."
