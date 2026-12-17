"""[Evaluation tool] GPU frame timing of the gsplat rows (3DGS pinhole, accumulation buffer, DOF-GS-style).

Usage:
    python eval/tools/time_gsplat.py --jobs runs/<run>/jobs_gsplat_time.json \
        --model-path data/synthetic/bicycle_dc_x4 --width 1920 --out-dir runs/<run>/gsplat_time
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "reference"))
sys.path.insert(0, os.path.join(ROOT, "eval", "baselines"))
from cameras import PinholeCamera, interpolate_c2w, lens_camera, load_cameras_json, with_pose

MODES = ("pinhole", "accum", "dofgs")
TIMER_DEFAULTS = {"mode": "pinhole", "samples": 1, "frames": 32, "warmup_frames": 8,
                  "supersampling_factor": 2, "batch": 1, "sampler": "sobol"}


class FakeOOM(MemoryError):
    """Raised by the fake backend; classified like a CUDA OOM."""


def is_oom(exc):
    if isinstance(exc, MemoryError):
        return True
    name = type(exc).__name__
    return name == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def ss_camera(cam, ss):
    """The camera at the GPS-internal resolution ss*W x ss*H (same field of view)."""
    return PinholeCamera(cam.width * ss, cam.height * ss, cam.fx * ss, cam.fy * ss, cam.cx * ss, cam.cy * ss,
                         cam.c2w, cam.name)


def frame_plan(job, cams, width, timer):
    """Backend-independent description of one frame of a timing job."""
    from render_reference import job_camera, job_effects, job_samples, open_c2w
    t = dict(TIMER_DEFAULTS, **timer)
    if t["mode"] not in MODES:
        raise ValueError(f"job {job['name']}: timer.mode must be one of {MODES}, got {t['mode']!r}")
    ss = int(t["supersampling_factor"])
    cam = job_camera(job, cams, width)
    cs = ss_camera(cam, ss)
    has_dof, has_cam_mb, has_obj_mb = job_effects(job)
    plan = {"mode": t["mode"], "W": cam.width, "H": cam.height, "Ws": cs.width, "Hs": cs.height, "ss": ss,
            "cam": cam, "cam_ss": cs, "obj_t": None, "timer": t}
    if t["mode"] == "accum":
        lens, ts = job_samples(job, int(t["samples"]), t["sampler"], int(job.get("seed", 0)))
        focus = float((job.get("dof") or {}).get("focus_distance", 1.0))
        c2w_open = open_c2w(job, cams, cam)
        views = []
        for k in range(len(ts)):
            c2w = interpolate_c2w(c2w_open, cam.c2w, float(ts[k])) if has_cam_mb else cam.c2w
            ck = with_pose(cs, c2w[:3, 3], c2w[:3, :3])
            views.append(lens_camera(ck, lens[k], focus) if has_dof else (ck.w2c, ck.K))
        plan["views"] = views
        plan["obj_t"] = [float(x) for x in ts] if has_obj_mb else None
    else:
        plan["views"] = [(cs.w2c, cs.K)]
    plan["renders_per_frame"] = len(plan["views"])
    return plan


class GsplatTimer:
    """gsplat + torch.cuda.Event timing."""

    def __init__(self, scene, device="cuda", need_cov=False):
        import torch
        from gsplat import rasterization
        from blur_model import covariances
        self.torch = torch
        self.dev = device
        self.scene = scene
        T = self.T
        self.means, self.quats, self.scales = T(scene.means), T(scene.quats), T(scene.scales)
        self.opac, self.sh = T(scene.opacities), T(scene.sh)
        self.cov3 = covariances(self.quats, self.scales, xp=torch) if need_cov else None
        torch.cuda.synchronize()

    def T(self, x):
        return self.torch.tensor(np.asarray(x), device=self.dev, dtype=self.torch.float32)

    def reset_peak(self):
        self.torch.cuda.reset_peak_memory_stats()

    def memory(self):
        tc = self.torch.cuda
        free_b, total_b = tc.mem_get_info()
        return {"peak_mem_mb": tc.max_memory_allocated() / 2 ** 20, "peak_reserved_mb": tc.max_memory_reserved() / 2 ** 20,
                "device_used_mb": (total_b - free_b) / 2 ** 20}

    def release(self):
        self.torch.cuda.empty_cache()

    def _raster(self, means, opac, viewmats, Ks, W, H, covars=None):
        from gsplat import rasterization
        from rasterize import FAR_PLANE, NEAR_PLANE
        out, _, _ = rasterization(means, self.quats, self.scales, opac, self.sh, viewmats, Ks, W, H,
                                  sh_degree=self.scene.sh_degree, near_plane=NEAR_PLANE, far_plane=FAR_PLANE,
                                  eps2d=0.3, rasterize_mode="classic", covars=covars)
        return out

    def _down(self, img, plan):
        ss = plan["ss"]
        return img.view(plan["H"], ss, plan["W"], ss, 3).mean(dim=(1, 3))

    def prepare(self, job, cams, plan):
        """A zero-argument callable rendering one frame (GPU work only, no sync)."""
        torch = self.torch
        Ws, Hs = plan["Ws"], plan["Hs"]
        if plan["mode"] == "dofgs":
            from blur_model import blurred_gaussians, job_motion, motion_displacement
            from render_reference import job_effects
            has_dof, has_cam_mb, has_obj_mb = job_effects(job)
            cs = plan["cam_ss"]
            dof = None
            if has_dof:
                dof = dict(job["dof"])
                if dof.get("coc_max_px"):
                    dof["coc_max_px"] = float(dof["coc_max_px"]) * plan["ss"]
            mot = None
            if has_cam_mb or has_obj_mb:
                M, sel, oo, oc = job_motion(job, cams, plan["cam"], self.scene.means)
                mot = tuple(self.T(x) if x is not None else None for x in (M, sel, oo, oc))
            w2c = self.T(cs.w2c)
            K = self.T(cs.K)

            def frame():
                d, xc = (motion_displacement(self.means, *mot) if mot else (None, self.means))
                mu, cov, op, _ = blurred_gaussians(xc, self.cov3, self.opac, w2c, float(cs.fy), dof, d, xp=torch)
                return self._down(self._raster(mu, op, w2c[None], K[None], Ws, Hs, covars=cov)[0], plan)
            return frame
        views = plan["views"]
        vm = self.T(np.stack([v[0] for v in views]))
        Ks = self.T(np.stack([v[1] for v in views]))
        obj = None
        if plan["obj_t"] is not None:
            o = job["motion"]["object"]
            sel = np.all((self.scene.means >= np.asarray(o["aabb_min"])) & (self.scene.means <= np.asarray(o["aabb_max"])),
                         axis=1)
            obj = (self.T(sel.astype(np.float32))[:, None], self.T(o["offset_open"]), self.T(o["offset_close"]))
        b = 1 if obj is not None else max(1, int(plan["timer"]["batch"]))
        n = len(views)

        def frame():
            acc = torch.zeros(Hs, Ws, 3, device=self.dev)
            for i in range(0, n, b):
                m = self.means
                if obj is not None:
                    tt = plan["obj_t"][i]
                    m = self.means + obj[0] * ((1 - tt) * obj[1] + tt * obj[2])
                acc += self._raster(m, self.opac, vm[i:i + b], Ks[i:i + b], Ws, Hs).sum(0)
            return self._down(acc / n, plan)
        return frame

    def time_frame(self, frame):
        torch = self.torch
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        e0.record()
        with torch.no_grad():
            frame()
        e1.record()
        e1.synchronize()
        wall = (time.perf_counter() - t0) * 1000
        return float(e0.elapsed_time(e1)), wall


class FakeTimer:
    """CPU stand-in with the GsplatTimer interface (tests only)."""

    def __init__(self, scene, oom_gaussians=None, need_cov=False):
        self.n = len(scene)
        self.scene = scene
        self.oom = oom_gaussians
        if self.oom is not None and self.n > self.oom:
            raise FakeOOM(f"fake: scene of {self.n} Gaussians does not fit (limit {self.oom})")
        self.peak = 0.0

    def reset_peak(self):
        self.peak = 0.0

    def memory(self):
        return {"peak_mem_mb": self.peak, "peak_reserved_mb": self.peak, "device_used_mb": self.peak + 500.0}

    def release(self):
        pass

    def prepare(self, job, cams, plan):
        per_call = 1 if plan["mode"] != "accum" else (1 if plan["obj_t"] is not None else int(plan["timer"]["batch"]))
        mult = {"pinhole": 1.0, "accum": 1.0, "dofgs": 1.5}[plan["mode"]]
        if plan["mode"] == "dofgs":
            from blur_model import blurred_gaussians, covariances
            cov = covariances(self.scene.quats.astype(np.float64), self.scene.scales.astype(np.float64))
            dof = job.get("dof")
            _, _, op, _ = blurred_gaussians(self.scene.means.astype(np.float64), cov,
                                            self.scene.opacities.astype(np.float64), plan["cam_ss"].w2c,
                                            float(plan["cam_ss"].fy), dof, None)
            assert np.all(np.isfinite(op)) and np.all(op <= self.scene.opacities + 1e-6)

        def frame():
            if self.oom is not None and self.n * per_call * mult > self.oom:
                raise FakeOOM("fake CUDA out of memory")
            self.peak = max(self.peak, self.n * 1e-3 * per_call * mult)
            return plan["renders_per_frame"] * mult * (1.0 + self.n / 1e3)
        return frame

    def time_frame(self, frame):
        ms = frame()
        return float(ms), float(ms) + 0.1


def time_job(timer, job, cams, width):
    """Run one timing job; returns its report dict (status ok / OOM / error)."""
    t = dict(TIMER_DEFAULTS, **job.get("timer", {}))
    rep = {"name": job["name"], "mode": t["mode"], "samples": int(t["samples"]),
           "supersampling_factor": int(t["supersampling_factor"]), "frames": int(t["frames"]),
           "warmup_frames": int(t["warmup_frames"]), "batch": int(t["batch"]),
           "camera_index": int(job.get("camera_index", 0))}
    try:
        plan = frame_plan(job, cams, width, t)
        rep.update({"renders_per_frame": plan["renders_per_frame"], "resolution": [plan["Ws"], plan["Hs"]],
                    "output_resolution": [plan["W"], plan["H"]]})
        timer.reset_peak()
        frame = timer.prepare(job, cams, plan)
        for _ in range(int(t["warmup_frames"])):
            timer.time_frame(frame)
        gpu, wall = [], []
        for _ in range(int(t["frames"])):
            g, w = timer.time_frame(frame)
            gpu.append(g)
            wall.append(w)
        rep.update({"status": "ok", "gpu_ms": gpu, "wall_ms": wall, "gpu_ms_median": float(np.median(gpu)),
                    "wall_ms_median": float(np.median(wall))})
        rep.update(timer.memory())
    except Exception as exc:
        if not is_oom(exc):
            import traceback
            traceback.print_exc()
        rep.update({"status": "OOM" if is_oom(exc) else "error", "error": f"{type(exc).__name__}: {exc}"[:500],
                    "gpu_ms_median": None})
        try:
            rep.update(timer.memory())
        except Exception:
            pass
    finally:
        frame = None
        timer.release()
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--camera-path", default=None)
    ap.add_argument("--width", type=int, default=1920, help="output width (GPS --set-target-width)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--backend", default="gsplat", choices=["gsplat", "fake"])
    ap.add_argument("--fake-oom-gaussians", type=float, default=None, help="fake backend: OOM threshold")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args(argv)
    with open(a.jobs) as f:
        jobs = json.load(f)["jobs"]
    cam_path = a.camera_path or os.path.join(a.model_path, "cameras.json")
    cams = load_cameras_json(cam_path)
    os.makedirs(a.out_dir, exist_ok=True)
    from ply_io import load_3dgs_ply
    scene = load_3dgs_ply(a.model_path)
    n = len(scene)
    print(f"{n} Gaussians, {len(jobs)} timing jobs, backend {a.backend}")
    need_cov = any((j.get("timer") or {}).get("mode") == "dofgs" for j in jobs)
    timer, load_err = None, None
    try:
        timer = (FakeTimer(scene, a.fake_oom_gaussians, need_cov) if a.backend == "fake"
                 else GsplatTimer(scene, need_cov=need_cov))
    except Exception as exc:
        if not is_oom(exc):
            raise
        load_err = f"{type(exc).__name__} at scene upload: {exc}"[:500]
        print("OOM at scene upload: every job is recorded as OOM")
    summary = []
    for job in jobs:
        p = os.path.join(a.out_dir, job["name"] + ".json")
        if a.skip_existing and os.path.exists(p):
            with open(p) as f:
                rep = json.load(f)
        elif timer is None:
            t = dict(TIMER_DEFAULTS, **job.get("timer", {}))
            rep = {"name": job["name"], "mode": t["mode"], "samples": int(t["samples"]), "status": "OOM",
                   "error": load_err, "gpu_ms_median": None, "camera_index": int(job.get("camera_index", 0))}
        else:
            rep = time_job(timer, job, cams, a.width)
        rep["n_gaussians"] = n
        rep["backend"] = a.backend
        with open(p, "w") as f:
            json.dump(rep, f, indent=1)
        ms = rep.get("gpu_ms_median")
        print(f"[time_gsplat] {job['name']}: " + (f"{ms:.2f} ms (GPU, median), peak {rep.get('peak_mem_mb', 0):.0f} MB"
                                                  if rep["status"] == "ok" else rep["status"]), flush=True)
        summary.append({k: rep.get(k) for k in ("name", "mode", "samples", "status", "gpu_ms_median", "peak_mem_mb",
                                                "renders_per_frame")})
    with open(os.path.join(a.out_dir, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


if __name__ == "__main__":
    main()
