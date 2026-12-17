"""[Reference: 3DGS accumulation buffer] Motion-blur reference for one camera.

Usage:
    python reference/render_mb_reference.py --model-path data/models/bicycle --cam-index 10 \
        --open-offset 0.1 0 0 --samples 128 --out-dir out/ref_mb
"""

import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_reference
from cameras import load_cameras_json

ap = argparse.ArgumentParser()
ap.add_argument("--model-path", required=True)
ap.add_argument("--camera-path", default=None)
ap.add_argument("--cam-index", type=int, default=0)
ap.add_argument("--width", type=int, default=1920)
g = ap.add_mutually_exclusive_group()
g.add_argument("--open-cam-index", type=int, default=None)
g.add_argument("--open-offset", type=float, nargs=3, default=None)
ap.add_argument("--aabb", type=float, nargs=6, default=None, metavar=("MINX", "MINY", "MINZ", "MAXX", "MAXY", "MAXZ"))
ap.add_argument("--obj-offset-open", type=float, nargs=3, default=[0, 0, 0])
ap.add_argument("--obj-offset-close", type=float, nargs=3, default=[0, 0, 0])
ap.add_argument("--samples", type=int, default=128)
ap.add_argument("--checkpoints", default="")
ap.add_argument("--backend", default="gsplat")
ap.add_argument("--name", default=None)
ap.add_argument("--out-dir", required=True)
a = ap.parse_args()

motion = {}
if a.open_cam_index is not None:
    motion["shutter_open_camera_index"] = a.open_cam_index
elif a.open_offset is not None:
    cam_path = a.camera_path or os.path.join(a.model_path if os.path.isdir(a.model_path) else
                                             os.path.dirname(os.path.dirname(os.path.dirname(a.model_path))), "cameras.json")
    e = load_cameras_json(cam_path)[a.cam_index]
    pos = [e["position"][i] + a.open_offset[i] for i in range(3)]
    motion["shutter_open_camera"] = {"position": pos, "rotation": e["rotation"]}
if a.aabb is not None:
    motion["object"] = {"aabb_min": a.aabb[:3], "aabb_max": a.aabb[3:],
                        "offset_open": a.obj_offset_open, "offset_close": a.obj_offset_close}
if not motion:
    ap.error("give --open-cam-index, --open-offset and/or --aabb")
name = a.name or f"mb_cam{a.cam_index:03d}"
job = {"jobs": [{"name": name, "camera_index": a.cam_index, "motion": motion}]}
fd, path = tempfile.mkstemp(suffix=".json")
with os.fdopen(fd, "w") as f:
    json.dump(job, f)
argv = ["--jobs", path, "--model-path", a.model_path, "--width", str(a.width), "--out-dir", a.out_dir,
        "--samples", str(a.samples), "--backend", a.backend]
if a.checkpoints:
    argv += ["--checkpoints", a.checkpoints]
if a.camera_path:
    argv += ["--camera-path", a.camera_path]
render_reference.main(argv)
