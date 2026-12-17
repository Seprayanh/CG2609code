#!/usr/bin/env bash
# [Data] Downloads the pretrained 3DGS models (Kerbl et al. 2023) and extracts scenes.
#
#   scripts/download_scenes.sh [scene ...]      default: bicycle truck
# Result: data/models/<scene>/{cameras.json, cfg_args, point_cloud/iteration_*/point_cloud.ply}
# Scenes with 25M-98M Gaussians are built with eval/tools/replicate_scene.py.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
URL="https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip"
DL="$ROOT/data/downloads"
mkdir -p "$DL" "$ROOT/data/models"
SCENES=("$@")
[ ${#SCENES[@]} -eq 0 ] && SCENES=(bicycle truck)

if [ ! -f "$DL/models.zip" ]; then
  echo "downloading $URL"
  wget -c -O "$DL/models.zip.part" "$URL"
  mv "$DL/models.zip.part" "$DL/models.zip"
fi
for s in "${SCENES[@]}"; do
  if [ -d "$ROOT/data/models/$s/point_cloud" ]; then echo "$s: already extracted"; continue; fi
  prefix=$(unzip -Z1 "$DL/models.zip" | grep -E "(^|/)$s/cameras.json$" | head -n1 | sed 's#cameras.json$##')
  if [ -z "$prefix" ]; then echo "scene $s not found in archive"; continue; fi
  tmp=$(mktemp -d)
  unzip -q "$DL/models.zip" "${prefix}*" -d "$tmp"
  mv "$tmp/$prefix" "$ROOT/data/models/$s"
  rm -rf "$tmp"
  n=$(head -c 2000 "$ROOT"/data/models/$s/point_cloud/iteration_*/point_cloud.ply | grep -a "element vertex" | awk '{print $3}')
  echo "$s: $n Gaussians"
done
