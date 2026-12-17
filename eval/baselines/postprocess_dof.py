"""[Baseline: GPS + post-process DoF] Layered screen-space depth of field.

Blurs a pinhole colour image per depth layer and composites the layers (game-style).

Usage:
    python eval/baselines/postprocess_dof.py --jobs runs/<run>/jobs_ref.json \
        --model-path data/models/bicycle --width 1920 --out-dir runs/<run>/baseline_pp
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.signal import fftconvolve

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "reference"))
from image_io import read_image, write_image_set


def disc_kernel(r):
    r = max(float(r), 0.0)
    if r < 0.5:
        return np.ones((1, 1))
    R = int(np.ceil(r))
    ys, xs = np.mgrid[-R:R + 1, -R:R + 1]
    o = (np.arange(4) + 0.5) / 4 - 0.5
    k = np.zeros_like(xs, dtype=np.float64)
    for dy in o:
        for dx in o:
            k += ((xs + dx) ** 2 + (ys + dy) ** 2) <= r * r
    return k / k.sum()


def layered_dof(color, depth, focal, aperture, focus, n_layers=24, coc_max=None):
    H, W, _ = color.shape
    z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nanmax(depth[np.isfinite(depth)]))
    edges = np.quantile(z, np.linspace(0, 1, n_layers + 1))
    edges[-1] += 1e-6
    out = np.zeros((H, W, 3))
    acc = np.zeros((H, W))
    for li in range(n_layers - 1, -1, -1):
        m = ((z >= edges[li]) & (z < edges[li + 1])).astype(np.float64)
        if m.sum() == 0:
            continue
        zl = float(np.median(z[m > 0]))
        c = focal * aperture * abs(1.0 / zl - 1.0 / focus)
        if coc_max:
            c = min(c, coc_max)
        k = disc_kernel(c)
        a = np.clip(fftconvolve(m, k, mode="same"), 0, 1)
        pc = np.stack([fftconvolve(color[..., ch] * m, k, mode="same") for ch in range(3)], -1)
        out = out * (1 - a[..., None]) + pc
        acc = acc * (1 - a) + a
    return (out / np.maximum(acc, 1e-6)[..., None]).astype(np.float32)


def render_color_depth_gsplat(scene, cam, device="cuda"):
    import torch
    from gsplat import rasterization
    from rasterize import FAR_PLANE, NEAR_PLANE
    t = lambda x: torch.tensor(x, device=device, dtype=torch.float32)
    with torch.no_grad():
        out, _, _ = rasterization(t(scene.means), t(scene.quats), t(scene.scales), t(scene.opacities), t(scene.sh),
                                  t(cam.w2c[None]), t(cam.K[None]), cam.width, cam.height,
                                  sh_degree=scene.sh_degree, near_plane=NEAR_PLANE, far_plane=FAR_PLANE,
                                  render_mode="RGB+ED", eps2d=0.3)
    o = out[0].float().cpu().numpy()
    return o[..., :3], o[..., 3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--color")
    ap.add_argument("--depth")
    ap.add_argument("--focal", type=float)
    ap.add_argument("--aperture", type=float)
    ap.add_argument("--focus", type=float)
    ap.add_argument("--out")
    ap.add_argument("--jobs")
    ap.add_argument("--model-path")
    ap.add_argument("--camera-path", default=None)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--out-dir")
    ap.add_argument("--layers", type=int, default=24)
    a = ap.parse_args()
    if a.color:
        img = layered_dof(read_image(a.color), read_image(a.depth), a.focal, a.aperture, a.focus, a.layers)
        write_image_set(a.out, img)
        return
    from cameras import load_cameras_json
    from ply_io import load_3dgs_ply
    from render_reference import job_camera
    with open(a.jobs) as f:
        jobs = json.load(f)["jobs"]
    cam_path = a.camera_path or os.path.join(a.model_path, "cameras.json")
    cams = load_cameras_json(cam_path)
    scene = load_3dgs_ply(a.model_path)
    os.makedirs(a.out_dir, exist_ok=True)
    for job in jobs:
        if not job.get("dof"):
            continue
        cam = job_camera(job, cams, a.width)
        color, depth = render_color_depth_gsplat(scene, cam)
        src = "gsplat"
        if job.get("color_from"):
            if os.path.exists(job["color_from"]):
                c = read_image(job["color_from"])[..., :3]
                if c.shape[:2] != color.shape[:2]:
                    raise ValueError(f"{job['color_from']}: {c.shape[:2]} != render size {color.shape[:2]}")
                color, src = c, job["color_from"]
            else:
                print(f"WARNING: {job['name']}: color_from {job['color_from']} missing, using the gsplat colour")
        t0 = time.time()
        img = layered_dof(color, depth, cam.fy, job["dof"]["aperture_radius"], job["dof"]["focus_distance"],
                          a.layers, job["dof"].get("coc_max_px"))
        write_image_set(os.path.join(a.out_dir, job["name"]), img)
        print(f"{job['name']}: {time.time() - t0:.1f}s (CPU filter), colour from {src}")


if __name__ == "__main__":
    main()
