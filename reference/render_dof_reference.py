"""[Reference: 3DGS accumulation buffer] Depth-of-field reference for one camera.

Usage:
    python reference/render_dof_reference.py --model-path data/models/bicycle --cam-index 0 \
        --aperture 0.05 --focus 4.0 --samples 256 --out-dir out/ref_dof
"""

import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_reference

ap = argparse.ArgumentParser()
ap.add_argument("--model-path", required=True)
ap.add_argument("--camera-path", default=None)
ap.add_argument("--cam-index", type=int, default=0)
ap.add_argument("--width", type=int, default=1920)
ap.add_argument("--aperture", type=float, required=True, help="lens radius A (world units)")
ap.add_argument("--focus", type=float, required=True, help="focus distance z_f (view depth, world units)")
ap.add_argument("--samples", type=int, default=256)
ap.add_argument("--checkpoints", default="64,256")
ap.add_argument("--sampler", default="sobol")
ap.add_argument("--backend", default="gsplat")
ap.add_argument("--name", default=None)
ap.add_argument("--out-dir", required=True)
a = ap.parse_args()
name = a.name or f"dof_cam{a.cam_index:03d}_A{a.aperture:g}_f{a.focus:g}"
job = {"jobs": [{"name": name, "camera_index": a.cam_index,
                 "dof": {"aperture_radius": a.aperture, "focus_distance": a.focus}}]}
fd, path = tempfile.mkstemp(suffix=".json")
with os.fdopen(fd, "w") as f:
    json.dump(job, f)
argv = ["--jobs", path, "--model-path", a.model_path, "--width", str(a.width), "--out-dir", a.out_dir,
        "--samples", str(a.samples), "--checkpoints", a.checkpoints, "--sampler", a.sampler, "--backend", a.backend]
if a.camera_path:
    argv += ["--camera-path", a.camera_path]
render_reference.main(argv)
