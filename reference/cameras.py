"""[Reference] Camera model shared with the GPS renderer.

Loads 3DGS cameras.json, reproduces the GPS camera (resolution, focal length),
thin-lens cameras for one lens sample and shutter-time pose interpolation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np


@dataclass
class PinholeCamera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    c2w: np.ndarray
    name: str = ""

    @property
    def w2c(self) -> np.ndarray:
        R = self.c2w[:3, :3]
        t = self.c2w[:3, 3]
        m = np.eye(4)
        m[:3, :3] = R.T
        m[:3, 3] = -R.T @ t
        return m

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])


def c_roundf(x: float) -> int:
    return int(np.floor(abs(x) + 0.5) * np.sign(x))


def load_cameras_json(path: str):
    with open(path) as f:
        cams = json.load(f)
    return sorted(cams, key=lambda c: c["id"])


def pose_to_c2w(position, rotation) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = np.asarray(rotation, dtype=np.float64)
    m[:3, 3] = np.asarray(position, dtype=np.float64)
    return m


def gps_camera(entry: dict, target_width: int = 1920, size_from: dict | None = None) -> PinholeCamera:
    """The camera GPS renders for a cameras.json entry with --set-target-width."""
    W = int(target_width)
    ref = size_from or entry
    H = c_roundf(np.float32(W) * (np.float32(ref["height"]) / np.float32(ref["width"])))
    fovy = 2.0 * np.arctan(0.5 * entry["height"] / entry["fy"])
    f = H / (2.0 * np.tan(fovy / 2.0))
    return PinholeCamera(W, H, f, f, W / 2.0, H / 2.0,
                         pose_to_c2w(entry["position"], entry["rotation"]), entry.get("img_name", ""))


def with_pose(cam: PinholeCamera, position, rotation) -> PinholeCamera:
    return PinholeCamera(cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy,
                         pose_to_c2w(position, rotation), cam.name)


def lens_camera(cam: PinholeCamera, offset_xy, focus_distance: float):
    """Pinhole camera for one lens sample."""
    ax, ay = float(offset_xy[0]), float(offset_xy[1])
    w2c = cam.w2c.copy()
    w2c[0, 3] -= ax
    w2c[1, 3] -= ay
    K = cam.K.copy()
    K[0, 2] += cam.fx * ax / focus_distance
    K[1, 2] += cam.fy * ay / focus_distance
    return w2c, K


def slerp_rotation(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation, Slerp
    rots = Rotation.from_matrix(np.stack([R0, R1]))
    return Slerp([0.0, 1.0], rots)([t]).as_matrix()[0]


def interpolate_c2w(c2w_open: np.ndarray, c2w_close: np.ndarray, t: float) -> np.ndarray:
    """Camera pose at shutter time t in [0, 1] (0 = open, 1 = close): lerp + slerp, the same interpolation the GPS viewer uses for its shutter-open pose."""
    m = np.eye(4)
    m[:3, :3] = slerp_rotation(c2w_open[:3, :3], c2w_close[:3, :3], t)
    m[:3, 3] = (1 - t) * c2w_open[:3, 3] + t * c2w_close[:3, 3]
    return m


def coc_radius_px(depth, cam: PinholeCamera, aperture_radius: float, focus_distance: float):
    return cam.fy * aperture_radius * np.abs(1.0 / np.asarray(depth) - 1.0 / focus_distance)
