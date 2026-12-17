"""[Evaluation tool] Crop grids (frame count x method) for the low-frame and foreground figures.

Usage:
    python eval/tools/ghosting_grid.py runs/e3_multilayer_bias --auto --out-dir results/e3/grids
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "reference"))
from image_io import read_image

METHOD_ORDER = ["moment", "r1", "r2", "r4", "dofgs", "default"]


def load_manifest(run):
    with open(os.path.join(run, "manifest.json")) as f:
        return json.load(f)


def pairs_for(man, camera, effect, variant="ours"):
    out = []
    for p in man["pairs"]:
        m = p["meta"]
        if int(m["camera"]) == int(camera) and m["effect"] == effect and m["variant"] in (variant, "baseline"):
            out.append(p)
    return out


def default_columns(pairs):
    ms = {p["meta"].get("method", "default") for p in pairs}
    cols = [m for m in METHOD_ORDER if m in ms] + sorted(m for m in ms if m not in METHOD_ORDER)
    return cols + ["ref"]


def crop_rect(man, camera, effect, name):
    for p in man["pairs"]:
        m = p["meta"]
        if int(m["camera"]) == int(camera) and m["effect"] == effect:
            for c in p.get("crops") or []:
                if c["name"] == name:
                    return c["rect"]
    raise SystemExit(f"crop {name!r} not in the manifest for camera {camera} {effect}")


def _cut(img, rect):
    x0, y0, x1, y1 = rect
    h, w = img.shape[:2]
    return np.clip(img[max(0, y0):min(h, y1), max(0, x0):min(w, x1), :3], 0, 1)


def build_grid(man, camera, effect, rect, cols, frames, extra=None, variant="ours", scale=None):
    """Returns (uint8 HxWx3 grid without labels, cell size, cell images dict) for testing."""
    extra = extra or {}
    ps = pairs_for(man, camera, effect, variant)
    if not ps:
        raise SystemExit(f"no pairs for camera {camera} effect {effect}")
    ref_path = ps[0]["ref"]
    x0, y0, x1, y1 = rect
    cw, ch = x1 - x0, y1 - y0
    s = scale or max(1, int(round(360 / max(cw, 1))))
    cells = {}
    for fr in frames:
        for c in cols:
            path = None
            if c == "ref":
                path = ref_path
            elif c in extra:
                path = extra[c].format(frames=fr)
            else:
                cand = [p for p in ps if p["meta"].get("method", "default") == c]
                exact = [p for p in cand if int(p["meta"]["frames"]) == int(fr)]
                if exact:
                    path = exact[0]["test"]
                elif cand and all(p["meta"]["variant"] == "baseline" for p in cand):
                    path = cand[0]["test"]
            img = None
            if path and os.path.exists(path):
                img = _cut(read_image(path), rect)
                if img.shape[:2] != (ch, cw):
                    pad = np.full((ch, cw, 3), 0.5, np.float32)
                    pad[:img.shape[0], :img.shape[1]] = img
                    img = pad
            cells[(fr, c)] = img
    gap = 4
    H = len(frames) * ch * s + (len(frames) - 1) * gap
    W = len(cols) * cw * s + (len(cols) - 1) * gap
    grid = np.full((H, W, 3), 255, np.uint8)
    for i, fr in enumerate(frames):
        for j, c in enumerate(cols):
            img = cells[(fr, c)]
            tile = (np.full((ch, cw, 3), 0.5) if img is None else img)
            tile = np.repeat(np.repeat((tile * 255 + 0.5).astype(np.uint8), s, 0), s, 1)
            yy, xx = i * (ch * s + gap), j * (cw * s + gap)
            grid[yy:yy + ch * s, xx:xx + cw * s] = tile
    return grid, (cw * s, ch * s), cells


def save_with_labels(grid, cell, cols, frames, out, title=None):
    from PIL import Image, ImageDraw
    top, left = 26 + (18 if title else 0), 56
    H, W = grid.shape[:2]
    canvas = Image.new("RGB", (W + left, H + top), (255, 255, 255))
    canvas.paste(Image.fromarray(grid), (left, top))
    d = ImageDraw.Draw(canvas)
    if title:
        d.text((left, 4), title, fill=(11, 11, 11))
    for j, c in enumerate(cols):
        d.text((left + j * (cell[0] + 4) + 4, top - 18), c, fill=(11, 11, 11))
    for i, fr in enumerate(frames):
        d.text((4, top + i * (cell[1] + 4) + cell[1] // 2 - 6), f"{fr} fr", fill=(82, 81, 78))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    canvas.save(out, quality=90)
    print(f"grid -> {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--camera", type=int)
    ap.add_argument("--effect")
    ap.add_argument("--crop", default=None, help="crop name from the run's config (crops:)")
    ap.add_argument("--rect", default=None, help="x0,y0,x1,y1 in output pixels")
    ap.add_argument("--cols", nargs="+", default=None)
    ap.add_argument("--frames", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--variant", default="ours")
    ap.add_argument("--extra", action="append", default=[], help="LABEL=PATTERN with {frames}")
    ap.add_argument("--scale", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--auto", action="store_true", help="one grid per (camera, effect, crop) in the manifest")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    man = load_manifest(a.run)
    extra = dict(e.split("=", 1) for e in a.extra)
    jobs = []
    if a.auto:
        seen = set()
        for p in man["pairs"]:
            m = p["meta"]
            for c in p.get("crops") or []:
                k = (int(m["camera"]), m["effect"], c["name"])
                if k not in seen:
                    seen.add(k)
                    jobs.append((k[0], k[1], c["name"], c["rect"]))
        if not jobs:
            raise SystemExit("--auto: the manifest has no crops")
    else:
        if a.camera is None or not a.effect or not (a.rect or a.crop):
            ap.error("give --camera, --effect and --rect or --crop (or --auto)")
        rect = [int(v) for v in a.rect.split(",")] if a.rect else crop_rect(man, a.camera, a.effect, a.crop)
        jobs.append((a.camera, a.effect, a.crop or "rect", rect))
    outs = []
    for cam, eff, cname, rect in jobs:
        ps = pairs_for(man, cam, eff, a.variant)
        fr_avail = sorted({int(p["meta"]["frames"]) for p in ps if p["meta"]["variant"] != "baseline"})
        frames = [f for f in a.frames if f in fr_avail] or fr_avail
        cols = a.cols or default_columns(ps)
        for lab in extra:
            if lab not in cols:
                cols.insert(len(cols) - 1 if cols and cols[-1] == "ref" else len(cols), lab)
        grid, cell, _ = build_grid(man, cam, eff, rect, cols, frames, extra, a.variant, a.scale)
        out = a.out if (a.out and len(jobs) == 1) else os.path.join(
            a.out_dir or os.path.join(a.run, "grids"), f"grid_c{cam:03d}_{eff}_{cname}.jpg")
        outs.append(save_with_labels(grid, cell, cols, frames, out,
                                     title=f"c{cam:03d} {eff} {cname} [{','.join(map(str, rect))}]"))
    return outs


if __name__ == "__main__":
    main()
