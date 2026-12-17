"""[Reference: 3DGS accumulation buffer] Ground-truth depth of field and motion blur.

Averages many pinhole 3DGS renders over lens samples and shutter times
(Monte Carlo only, no approximation). Its images are the reference of every metric.

Usage:
    python reference/render_reference.py --jobs jobs.json --model-path <ply|3DGS dir> \
        --width 1920 --out-dir out/ref --samples 256 [--backend gsplat|numpy]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from cameras import (
    gps_camera,
    interpolate_c2w,
    lens_camera,
    load_cameras_json,
    pose_to_c2w,
    with_pose,
)
from image_io import linear_to_srgb, srgb_to_linear, write_image_set
from lens_sampling import concentric_disc, disc_samples, shutter_samples, unit_square
from ply_io import load_3dgs_ply
from rasterize import make_backend


# ------------------------------------------------------------------------------
# Lens / shutter sampling of one job
# ------------------------------------------------------------------------------
def job_effects(job):
    dof = job.get("dof") or {}
    if dof and ("aperture_radius" not in dof or "focus_distance" not in dof):
        raise ValueError(f"job {job.get('name')}: dof needs both aperture_radius and focus_distance")
    has_dof = bool(dof) and dof.get("enabled", True) and float(dof["aperture_radius"]) > 0
    mot = job.get("motion") or {}
    has_cam_mb = "shutter_open_camera_index" in mot or "shutter_open_camera" in mot
    has_obj_mb = bool(mot.get("object"))
    return has_dof, has_cam_mb, has_obj_mb


def job_samples(job, n, sampler="sobol", seed=0):
    """Returns (lens offsets in world units (n, 2), shutter times (n,))."""
    has_dof, has_cam_mb, has_obj_mb = job_effects(job)
    has_mb = has_cam_mb or has_obj_mb
    A = float((job.get("dof") or {}).get("aperture_radius", 0.0))
    if has_dof and has_mb:
        from scipy.stats import qmc
        m = int(np.ceil(np.log2(max(n, 1))))
        u = qmc.Sobol(d=3, scramble=True, seed=seed).random_base2(m)[:n]
        return concentric_disc(u[:, :2]) * A, u[:, 2]
    if has_dof:
        return disc_samples(n, sampler, seed) * A, np.ones(n)
    if has_mb:
        return np.zeros((n, 2)), shutter_samples(n, "sobol" if sampler == "sobol" else "stratified", seed)
    return np.zeros((1, 2)), np.ones(1)


def job_camera(job, cams, width):
    idx = int(job.get("camera_index", 0))
    if not 0 <= idx < len(cams):
        raise IndexError(f"job {job.get('name')}: camera_index {idx} out of range")
    cam = gps_camera(cams[idx], width, size_from=cams[0])
    if job.get("camera"):
        cam = with_pose(cam, job["camera"]["position"], job["camera"]["rotation"])
    return cam


def open_c2w(job, cams, cam_close):
    mot = job.get("motion") or {}
    if "shutter_open_camera_index" in mot:
        e = cams[int(mot["shutter_open_camera_index"])]
        return pose_to_c2w(e["position"], e["rotation"])
    if "shutter_open_camera" in mot:
        return pose_to_c2w(mot["shutter_open_camera"]["position"], mot["shutter_open_camera"]["rotation"])
    return cam_close.c2w


# ------------------------------------------------------------------------------
# Accumulation buffer: average of pinhole renders
# ------------------------------------------------------------------------------
def render_job(scene, backend, job, cams, width, n_samples, sampler="sobol", seed=0, batch=16,
               checkpoints=(), linear_average=False, background=(0.0, 0.0, 0.0), log=print):
    cam = job_camera(job, cams, width)
    W, H = cam.width, cam.height
    has_dof, has_cam_mb, has_obj_mb = job_effects(job)
    focus = float((job.get("dof") or {}).get("focus_distance", 1.0))
    lens, ts = job_samples(job, n_samples, sampler, seed)
    c2w_open = open_c2w(job, cams, cam)
    obj = (job.get("motion") or {}).get("object") if has_obj_mb else None
    if obj:
        sel = np.all((scene.means >= np.asarray(obj["aabb_min"])) & (scene.means <= np.asarray(obj["aabb_max"])), axis=1)
        off_open = np.asarray(obj["offset_open"], dtype=np.float32)
        off_close = np.asarray(obj["offset_close"], dtype=np.float32)
        log(f"  object motion: {int(sel.sum())} Gaussians selected")

    acc = np.zeros((H, W, 3), dtype=np.float64)
    saved = {}
    ck = sorted(set(int(c) for c in checkpoints if 0 < int(c) <= len(ts)))
    done = 0
    t0 = time.time()
    while done < len(ts):
        step = 1 if obj else batch
        if ck:
            nxt = next((c for c in ck if c > done), len(ts))
            step = min(step, nxt - done)
        step = min(step, len(ts) - done)
        views = []
        for k in range(done, done + step):
            c2w = interpolate_c2w(c2w_open, cam.c2w, float(ts[k])) if has_cam_mb else cam.c2w
            cam_k = with_pose(cam, c2w[:3, 3], c2w[:3, :3])
            if has_dof:
                views.append(lens_camera(cam_k, lens[k], focus))
            else:
                views.append((cam_k.w2c, cam_k.K))
        means = None
        if obj:
            t = float(ts[done])
            means = scene.means.copy()
            means[sel] += (1 - t) * off_open + t * off_close
        imgs = backend.render(views, W, H, background, means=means)
        if linear_average:
            imgs = srgb_to_linear(imgs)
        acc += imgs.sum(axis=0)
        done += step
        if done in ck:
            m = acc / done
            saved[done] = linear_to_srgb(m) if linear_average else m
    mean = acc / len(ts)
    if linear_average:
        mean = linear_to_srgb(mean)
    log(f"  {len(ts)} samples in {time.time() - t0:.1f}s")
    return mean.astype(np.float32), {k: v.astype(np.float32) for k, v in saved.items()}


def psnr(a, b):
    mse = float(np.mean((np.clip(a, 0, 1) - np.clip(b, 0, 1)) ** 2))
    return float("inf") if mse == 0 else -10.0 * np.log10(mse)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--camera-path", default=None, help="defaults to <model dir>/cameras.json")
    ap.add_argument("--width", type=int, default=1920, help="same as GPS --set-target-width")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--samples", type=int, default=None, help="override job['reference']['samples'] (default 256)")
    ap.add_argument("--sampler", default="sobol", choices=["sobol", "halton", "random"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="gsplat", choices=["gsplat", "numpy"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--checkpoints", default="", help="comma separated sample counts to also save")
    ap.add_argument("--linear-average", action="store_true")
    ap.add_argument("--only", default=None, help="comma separated job names to render")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)

    with open(args.jobs) as f:
        jobs = json.load(f)
    job_list = jobs["jobs"] if isinstance(jobs, dict) else jobs
    if args.only:
        keep = set(args.only.split(","))
        job_list = [j for j in job_list if j["name"] in keep]
    cam_path = args.camera_path
    if cam_path is None:
        base = args.model_path if os.path.isdir(args.model_path) else os.path.dirname(
            os.path.dirname(os.path.dirname(args.model_path)))
        cam_path = os.path.join(base, "cameras.json")
    cams = load_cameras_json(cam_path)
    print(f"loading {args.model_path}")
    scene = load_3dgs_ply(args.model_path)
    print(f"  {len(scene)} Gaussians, SH degree {scene.sh_degree}")
    backend = make_backend(args.backend, scene)
    os.makedirs(args.out_dir, exist_ok=True)
    checkpoints = [int(c) for c in args.checkpoints.split(",") if c.strip()]

    report = []
    for job in job_list:
        name = job["name"]
        base = os.path.join(args.out_dir, name)
        if args.skip_existing and os.path.exists(base + ".pfm"):
            print(f"skip {name} (exists)")
            continue
        n = args.samples or int((job.get("reference") or {}).get("samples", 256))
        print(f"[{name}] {n} samples")
        bg = tuple(job.get("background", (0.0, 0.0, 0.0)))
        mean, saved = render_job(scene, backend, job, cams, args.width, n, args.sampler, args.seed,
                                 args.batch, checkpoints, args.linear_average, bg)
        write_image_set(base, mean)
        rep = {"name": name, "samples": n, "sampler": args.sampler, "backend": args.backend,
               "linear_average": args.linear_average}
        for k, img in saved.items():
            write_image_set(f"{base}_n{k}", img, png=False)
            rep[f"psnr_n{k}_vs_n{n}"] = psnr(img, mean)
        if len(saved) >= 2:
            ks = sorted(saved)
            rep["psnr_checkpoints"] = {f"{a}_vs_{b}": psnr(saved[a], saved[b]) for a, b in zip(ks[:-1], ks[1:])}
        with open(base + "_ref.json", "w") as f:
            json.dump(rep, f, indent=2)
        report.append(rep)
        print("  ", {k: v for k, v in rep.items() if k.startswith("psnr")})
    with open(os.path.join(args.out_dir, "reference_summary.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
