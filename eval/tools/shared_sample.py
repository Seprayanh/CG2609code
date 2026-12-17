"""[Ablation: one camera sample per frame] Shared-sample estimator with plain GPS.

Every frame renders the whole scene with one lens sample / shutter time (GPS + frame
averaging, no subpixel classes). Shows the ghosting that motivates SCPS.

Usage:
    python eval/tools/shared_sample.py runs/<run> <job name> --frames 4 16 64
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "reference"))
sys.path.insert(0, os.path.join(ROOT, "eval"))
from cameras import interpolate_c2w, load_cameras_json
from image_io import read_pfm, write_pfm
from render_reference import job_camera, job_effects, job_samples, open_c2w


def frame_camera(cam, c2w_open, has_cam_mb, lens, t, focus):
    c2w = interpolate_c2w(c2w_open, cam.c2w, float(t)) if has_cam_mb else cam.c2w
    R = c2w[:3, :3]
    a = np.array([lens[0], lens[1], 0.0])
    fc = {"position": (c2w[:3, 3] + R @ a).tolist(), "rotation": R.tolist()}
    if focus is not None and (lens[0] != 0.0 or lens[1] != 0.0):
        fc["principal_offset_px"] = [cam.fx * lens[0] / focus, cam.fy * lens[1] / focus]
    return fc


def make_jobs(ref_scene, ref_job, cams, width, frames, seed, sampler="sobol"):
    """GPS jobs whose frame average is the shared-sample estimate with `frames` samples."""
    has_dof, has_cam_mb, has_obj_mb = job_effects(ref_job)
    cam = job_camera(ref_job, cams, width)
    lens, ts = job_samples(ref_job, frames, sampler, seed)
    if len(ts) < frames:
        lens, ts = np.zeros((frames, 2)), np.ones(frames)
    focus = float(ref_job["dof"]["focus_distance"]) if has_dof else None
    c2w_open = open_c2w(ref_job, cams, cam)
    base = {"camera_index": int(ref_job.get("camera_index", 0)), "warmup_frames": 0, "seed": seed,
            "supersampling_factor": 2, "occlusion_culling": False, "hierarchical_culling": False,
            "save_pfm": True, "save_png": False, "profile_stages": False}
    if "background" in ref_job:
        base["background"] = ref_job["background"]
    name = ref_job["name"]
    if not has_obj_mb:
        fcs = [frame_camera(cam, c2w_open, has_cam_mb, lens[k], ts[k], focus) for k in range(frames)]
        return [dict(base, name=f"{name}_shared_f{frames}", frames=frames, frame_cameras=fcs)], False
    o = ref_job["motion"]["object"]
    jobs = []
    for k in range(frames):
        off = ((1 - ts[k]) * np.asarray(o["offset_open"]) + ts[k] * np.asarray(o["offset_close"])).tolist()
        j = dict(base, name=f"{name}_shared_f{frames}_t{k:03d}", frames=1, seed=seed + k,
                 motion={"object": {"aabb_min": o["aabb_min"], "aabb_max": o["aabb_max"],
                                    "offset_open": off, "offset_close": off}})
        j["frame_cameras"] = [frame_camera(cam, c2w_open, has_cam_mb, lens[k], ts[k], focus)]
        jobs.append(j)
    return jobs, True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run directory with jobs_ref.json, ref/ and gps/")
    ap.add_argument("names", nargs="+", help="reference job names")
    ap.add_argument("--frames", type=int, nargs="+", default=[64])
    ap.add_argument("--seed", type=int, default=777, help="differs from the reference's sampler seed")
    ap.add_argument("--sampler", default="sobol", choices=["sobol", "halton", "random"],
                    help="lens sampler across frames (random = what interleaved R=1 does per frame)")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", default=None, help="default <run>/shared_sample")
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--gps-bin", default=os.path.join(ROOT, "build/gps/build/gps_headless"))
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, "shared_sample")
    os.makedirs(out, exist_ok=True)
    ref_jobs = json.load(open(os.path.join(a.run, "jobs_ref.json")))
    sc = ref_jobs["scene"]
    cams = load_cameras_json(os.path.join(ROOT, sc["camera_path"]) if not os.path.isabs(sc["camera_path"]) else sc["camera_path"])

    jobs, multi = [], {}
    for name in a.names:
        rj = next(x for x in ref_jobs["jobs"] if x["name"] == name)
        for n in a.frames:
            js, is_multi = make_jobs(sc, rj, cams, int(sc["width"]), n, a.seed, a.sampler)
            jobs += js
            multi[(name, n)] = is_multi
    jpath = os.path.join(out, "jobs.json")
    with open(jpath, "w") as f:
        json.dump({"scene": sc, "jobs": jobs}, f)
    subprocess.run([a.gps_bin, "--model-path", sc["model_path"], "--camera-path", sc["camera_path"],
                    "--set-target-width", str(sc["width"]), "--samples-per-pixel", "1",
                    "--jobs", jpath, "--out-dir", os.path.join(out, "frames")],
                   check=True, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu), stdout=subprocess.DEVNULL)

    import metrics
    res = {}
    for name in a.names:
        ref = read_pfm(os.path.join(a.run, "ref", name + ".pfm"))
        for n in a.frames:
            if multi[(name, n)]:
                img = np.mean([read_pfm(p) for p in sorted(glob.glob(os.path.join(out, "frames", f"{name}_shared_f{n}_t*.pfm")))], axis=0)
            else:
                img = read_pfm(os.path.join(out, "frames", f"{name}_shared_f{n}.pfm"))
            avg_path = os.path.join(out, f"{name}_shared_f{n}.pfm")
            write_pfm(avg_path, img)
            entry = {"shared": metrics.compare(img, ref, use_lpips=not a.no_lpips)}
            cur = os.path.join(a.run, "gps", f"{name}_ours_f{n}.pfm")
            if os.path.exists(cur):
                entry["current"] = metrics.compare(read_pfm(cur), ref, use_lpips=not a.no_lpips)
            res[f"{name}_f{n}"] = entry
            print(name, n, {k: {m: (round(v, 4) if v is not None else None) for m, v in d.items()} for k, d in entry.items()}, flush=True)
    with open(os.path.join(out, "shared_sample.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
