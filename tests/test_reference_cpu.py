"""[Test: reference renderer] Camera conventions and thin-lens / motion blur of the reference (CPU).

Usage:
    python tests/test_reference_cpu.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "reference"))

from cameras import c_roundf, gps_camera, lens_camera
from image_io import read_pfm, write_pfm
from ply_io import GaussianScene, load_3dgs_ply, write_3dgs_ply
from rasterize import SH_C0, NumpyBackend
import render_reference

W0, H0 = 1000, 750
TARGET_W = 240


def make_scene(points, sigma=0.01, opacity=0.3):
    n = len(points)
    dc = (1.0 - 0.5) / SH_C0
    sh = np.zeros((n, 1, 3), np.float32)
    sh[:, 0, :] = dc
    return GaussianScene(np.asarray(points, np.float32), np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
                         np.full((n, 3), sigma, np.float32), np.full(n, opacity, np.float32), sh, 0)


def camera_entry(fy=900.0):
    return {"id": 0, "img_name": "c0", "width": W0, "height": H0, "position": [0, 0, 0],
            "rotation": np.eye(3).tolist(), "fx": fy, "fy": fy}


def moments(img):
    w = img[..., 0].astype(np.float64)
    ys, xs = np.mgrid[0:w.shape[0], 0:w.shape[1]] + 0.5
    m = w.sum()
    cx, cy = (w * xs).sum() / m, (w * ys).sum() / m
    vx = (w * (xs - cx) ** 2).sum() / m
    vy = (w * (ys - cy) ** 2).sum() / m
    return m, cx, cy, vx, vy


def test_gps_camera_rules():
    cam = gps_camera(camera_entry(), TARGET_W)
    assert cam.width == TARGET_W and cam.height == c_roundf(TARGET_W * H0 / W0)
    assert abs(cam.fy - 900.0 * cam.height / H0) < 1e-9 and cam.fx == cam.fy
    assert cam.cx == cam.width / 2 and cam.cy == cam.height / 2


def test_pfm_roundtrip():
    a = np.random.default_rng(0).random((7, 5, 3)).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        write_pfm(os.path.join(d, "x.pfm"), a)
        b = read_pfm(os.path.join(d, "x.pfm"))
    assert np.array_equal(a, b)


def test_lens_camera_keeps_focal_plane():
    cam = gps_camera(camera_entry(), TARGET_W)
    zf = 3.0
    X = np.array([0.2, -0.1, zf, 1.0])
    for off in [(0.05, 0.0), (-0.03, 0.04)]:
        w2c, K = lens_camera(cam, off, zf)
        p = K @ (w2c @ X)[:3]
        q = cam.K @ (cam.w2c @ X)[:3]
        assert np.allclose(p[:2] / p[2], q[:2] / q[2], atol=1e-9)
    z = 6.0
    Y = np.array([0.0, 0.0, z, 1.0])
    w2c, K = lens_camera(cam, (0.05, 0.0), zf)
    p = K @ (w2c @ Y)[:3]
    q = cam.K @ (cam.w2c @ Y)[:3]
    assert abs((p[0] / p[2] - q[0] / q[2]) - cam.fx * 0.05 * (1 / zf - 1 / z)) < 1e-9


def _render(scene_dir, job, n=512, sampler="sobol"):
    out = tempfile.mkdtemp()
    with open(os.path.join(scene_dir, "jobs.json"), "w") as f:
        json.dump({"jobs": [job]}, f)
    render_reference.main(["--jobs", os.path.join(scene_dir, "jobs.json"),
                           "--model-path", os.path.join(scene_dir, "pc.ply"),
                           "--camera-path", os.path.join(scene_dir, "cameras.json"),
                           "--width", str(TARGET_W), "--out-dir", out, "--samples", str(n),
                           "--backend", "numpy", "--sampler", sampler])
    return read_pfm(os.path.join(out, job["name"] + ".pfm"))


def _scene_dir(points, **kw):
    d = tempfile.mkdtemp()
    write_3dgs_ply(os.path.join(d, "pc.ply"), make_scene(points, **kw))
    with open(os.path.join(d, "cameras.json"), "w") as f:
        json.dump([camera_entry()], f)
    return d


def test_ply_roundtrip():
    d = _scene_dir([[0, 0, 4.0], [0.1, 0.2, 5.0]])
    s = load_3dgs_ply(os.path.join(d, "pc.ply"))
    assert len(s) == 2 and abs(s.opacities[0] - 0.3) < 1e-5 and abs(s.scales[0, 0] - 0.01) < 1e-7


def test_defocus_matches_coc_formula():
    z, zf, A = 6.0, 3.0, 0.1
    d = _scene_dir([[0.0, 0.0, z]], sigma=0.05, opacity=0.25)
    pin = _render(d, {"name": "pin", "camera_index": 0}, n=1)
    dof = _render(d, {"name": "dof", "camera_index": 0, "dof": {"aperture_radius": A, "focus_distance": zf}}, n=1024)
    cam = gps_camera(camera_entry(), TARGET_W)
    c = cam.fy * A * abs(1 / z - 1 / zf)
    m0, cx0, cy0, vx0, vy0 = moments(pin)
    m1, cx1, cy1, vx1, vy1 = moments(dof)
    print(f"  CoC c = {c:.3f}px; var pinhole {vx0:.3f}, defocus {vx1:.3f}, predicted {vx0 + c * c / 4:.3f}")
    assert abs(cx1 - cx0) < 0.05 and abs(cy1 - cy0) < 0.05
    assert abs(vx1 - (vx0 + c * c / 4)) / (vx0 + c * c / 4) < 0.03
    assert abs(vy1 - (vy0 + c * c / 4)) / (vy0 + c * c / 4) < 0.03
    assert abs(m1 / m0 - 1) < 0.02


def test_focal_plane_is_sharp():
    zf = 4.0
    d = _scene_dir([[0.05, -0.03, zf]], sigma=0.03, opacity=0.6)
    pin = _render(d, {"name": "pin", "camera_index": 0}, n=1)
    dof = _render(d, {"name": "dof", "camera_index": 0, "dof": {"aperture_radius": 0.05, "focus_distance": zf}}, n=256)
    assert np.abs(pin - dof).max() < 2e-3, np.abs(pin - dof).max()


def test_object_motion_moments():
    z = 4.0
    d = _scene_dir([[0.0, 0.0, z]], sigma=0.04, opacity=0.25)
    dx = 0.2
    pin = _render(d, {"name": "pin", "camera_index": 0}, n=1)
    job = {"name": "mb", "camera_index": 0, "motion": {"object": {
        "aabb_min": [-1, -1, 0], "aabb_max": [1, 1, 10], "offset_open": [-dx, 0, 0], "offset_close": [0, 0, 0]}}}
    mb = _render(d, job, n=256)
    cam = gps_camera(camera_entry(), TARGET_W)
    dpx = cam.fx * dx / z
    m0, cx0, cy0, vx0, vy0 = moments(pin)
    m1, cx1, cy1, vx1, vy1 = moments(mb)
    print(f"  motion {dpx:.3f}px; centroid shift {cx0 - cx1:.3f} (pred {dpx / 2:.3f}); var {vx1:.3f} (pred {vx0 + dpx ** 2 / 12:.3f})")
    assert abs((cx0 - cx1) - dpx / 2) < 0.05
    assert abs(vx1 - (vx0 + dpx ** 2 / 12)) / (vx0 + dpx ** 2 / 12) < 0.03
    assert abs(vy1 - vy0) / vy0 < 0.03


def test_camera_motion_runs():
    z = 4.0
    d = _scene_dir([[0.0, 0.0, z]], sigma=0.04, opacity=0.25)
    job = {"name": "cmb", "camera_index": 0,
           "motion": {"shutter_open_camera": {"position": [0.2, 0, 0], "rotation": np.eye(3).tolist()}}}
    pin = _render(d, {"name": "pin", "camera_index": 0}, n=1)
    mb = _render(d, job, n=128)
    cam = gps_camera(camera_entry(), TARGET_W)
    dpx = cam.fx * 0.2 / z
    _, cx0, _, vx0, _ = moments(pin)
    _, cx1, _, vx1, _ = moments(mb)
    assert abs((cx0 - cx1) - dpx / 2) < 0.05, (cx0 - cx1, dpx / 2)
    assert abs(vx1 - (vx0 + dpx ** 2 / 12)) / (vx0 + dpx ** 2 / 12) < 0.04


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print("PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
