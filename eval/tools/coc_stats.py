"""[Evaluation tool] Blur size statistics (CoC / motion length) per scene and camera.

Usage:
    python eval/tools/coc_stats.py --scene x1=data/synthetic/bicycle_dc_x1 --out results/e4/coc_stats.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "eval"))
sys.path.insert(0, os.path.join(ROOT, "reference"))
import make_jobs
from cameras import gps_camera, load_cameras_json
from ply_io import sample_means_opacity


def wq(x, w, q):
    return make_jobs.weighted_quantile(x, w, q)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", action="append", required=True, help="TAG=MODEL_PATH")
    ap.add_argument("--cameras", default="every:25,max:8", help="every:N,max:M or a comma list of indices")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--coc-px", type=float, default=16.0)
    ap.add_argument("--at-depth-factor", type=float, default=3.0)
    ap.add_argument("--shift-px", type=float, default=48.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    res = {}
    for spec in a.scene:
        tag, mp = spec.split("=", 1)
        mp, cam_path = make_jobs.resolve_paths({"model_path": mp})
        entries = load_cameras_json(cam_path)
        if a.cameras.startswith("every"):
            kv = dict(p.split(":") for p in a.cameras.split(","))
            idx = list(range(0, len(entries), int(kv["every"])))[: int(kv["max"])]
        else:
            idx = [int(c) for c in a.cameras.split(",")]
        xyz, op, n_total = sample_means_opacity(mp)
        rows = []
        for ci in idx:
            cam = gps_camera(entries[ci], a.width, size_from=entries[0])
            z, w = make_jobs.visible_depths(xyz, op, cam)
            zf = wq(z, w, 0.5)
            A = a.coc_px * zf / (cam.fy * abs(1.0 - 1.0 / a.at_depth_factor))
            c = cam.fy * A * np.abs(1.0 / z - 1.0 / zf)
            s = a.shift_px * zf / cam.fx
            d = cam.fx * s / z
            rows.append(dict(camera=ci, z_f=zf, z_p01=wq(z, w, 0.01), aperture=A, n_visible=int(len(z)),
                             coc_p50=wq(c, w, 0.5), coc_p95=wq(c, w, 0.95), coc_max=float(c.max()),
                             coc_frac_gt64=float((w * (c > 64)).sum() / w.sum()),
                             mot_p50=wq(d, w, 0.5), mot_p95=wq(d, w, 0.95), mot_max=float(d.max()),
                             mot_frac_gt256=float((w * (d > 256)).sum() / w.sum())))
        med = {k: statistics.median(r[k] for r in rows) for k in rows[0] if k != "camera"}
        res[tag] = {"model_path": mp, "n_gaussians": int(n_total), "cameras": rows, "median_over_cameras": med}
        print(tag, {k: round(v, 3) for k, v in med.items()})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.md:
        L = ["# Blur statistics per scene (median over cameras)", "",
             f"dof16: CoC radius {a.coc_px:g} px at {a.at_depth_factor:g} z_f; mbcam48: {a.shift_px:g} px at z_f. Output pixels "
             f"(width {a.width}), opacity-weighted quantiles over the visible Gaussians; max unweighted. "
             "`eval/tools/coc_stats.py`.", "",
             "| scene | Gaussians | z_f | z p1 | CoC p50 | CoC p95 | CoC max | > 64 px | motion p50 | motion p95 | motion max | > 256 px |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for tag, r in res.items():
            m = r["median_over_cameras"]
            L.append(f"| {tag} | {r['n_gaussians'] / 1e6:.1f}M | {m['z_f']:.2f} | {m['z_p01']:.2f} | {m['coc_p50']:.1f} | "
                     f"{m['coc_p95']:.1f} | {m['coc_max']:.0f} | {100 * m['coc_frac_gt64']:.1f} % | {m['mot_p50']:.1f} | "
                     f"{m['mot_p95']:.1f} | {m['mot_max']:.0f} | {100 * m['mot_frac_gt256']:.1f} % |")
        open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
