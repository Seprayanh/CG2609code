"""[Baseline: 3DGS pinhole] Sorted 3DGS rasterisation backends.

gsplat (CUDA) for all real images, and a small NumPy implementation for CPU tests.
"""

from __future__ import annotations

import numpy as np

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
SH_C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
         -0.4570457994644658, 1.445305721320277, -0.5900435899266435]

NEAR_PLANE = 0.2
FAR_PLANE = 10000.0


def quat_to_rotmat(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((q.shape[0], 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def eval_sh(sh, dirs, degree):
    """3DGS SH evaluation; returns max(SH(dir) + 0.5, 0)."""
    x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
    res = SH_C0 * sh[:, 0]
    if degree > 0:
        res = res - SH_C1 * y * sh[:, 1] + SH_C1 * z * sh[:, 2] - SH_C1 * x * sh[:, 3]
        if degree > 1:
            xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
            res = (res + SH_C2[0] * xy * sh[:, 4] + SH_C2[1] * yz * sh[:, 5]
                   + SH_C2[2] * (2 * zz - xx - yy) * sh[:, 6] + SH_C2[3] * xz * sh[:, 7]
                   + SH_C2[4] * (xx - yy) * sh[:, 8])
            if degree > 2:
                res = (res + SH_C3[0] * y * (3 * xx - yy) * sh[:, 9] + SH_C3[1] * xy * z * sh[:, 10]
                       + SH_C3[2] * y * (4 * zz - xx - yy) * sh[:, 11]
                       + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
                       + SH_C3[4] * x * (4 * zz - xx - yy) * sh[:, 13] + SH_C3[5] * z * (xx - yy) * sh[:, 14]
                       + SH_C3[6] * x * (xx - 3 * yy) * sh[:, 15])
    return np.maximum(res + 0.5, 0.0)


def project(scene, w2c, K, width, height, means=None):
    """EWA projection as in 3DGS. Returns dict of per-Gaussian 2D quantities (visible only)."""
    means = scene.means if means is None else means
    R, T = w2c[:3, :3], w2c[:3, 3]
    t = means.astype(np.float64) @ R.T + T
    vis = (t[:, 2] > NEAR_PLANE) & (t[:, 2] < FAR_PLANE)
    idx = np.nonzero(vis)[0]
    t = t[idx]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    tan_x = 0.5 * width / fx
    tan_y = 0.5 * height / fy
    lim_x, lim_y = 1.3 * tan_x, 1.3 * tan_y
    z = t[:, 2]
    tx = np.clip(t[:, 0] / z, -lim_x, lim_x) * z
    ty = np.clip(t[:, 1] / z, -lim_y, lim_y) * z
    J = np.zeros((len(idx), 2, 3))
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -fx * tx / (z * z)
    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -fy * ty / (z * z)
    Rg = quat_to_rotmat(scene.quats[idx].astype(np.float64))
    S = scene.scales[idx].astype(np.float64)
    M = Rg * S[:, None, :]
    cov3 = M @ M.transpose(0, 2, 1)
    JW = J @ R
    cov2 = JW @ cov3 @ JW.transpose(0, 2, 1)
    cov2[:, 0, 0] += 0.3
    cov2[:, 1, 1] += 0.3
    mean2 = np.stack([fx * t[:, 0] / z + cx, fy * t[:, 1] / z + cy], -1)
    cam_center = -R.T @ T
    dirs = means[idx].astype(np.float64) - cam_center
    dirs /= np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-12)
    rgb = eval_sh(scene.sh[idx].astype(np.float64), dirs, scene.sh_degree)
    return dict(idx=idx, depth=z, mean2=mean2, cov2=cov2, rgb=rgb, opacity=scene.opacities[idx].astype(np.float64))


def render_numpy(scene, w2c, K, width, height, background=(0.0, 0.0, 0.0), means=None):
    p = project(scene, w2c, K, width, height, means)
    order = np.argsort(p["depth"], kind="stable")
    img = np.zeros((height, width, 3))
    T = np.ones((height, width))
    done = np.zeros((height, width), dtype=bool)
    for i in order:
        c = p["cov2"][i]
        det = c[0, 0] * c[1, 1] - c[0, 1] ** 2
        if det <= 0:
            continue
        inv = np.array([[c[1, 1], -c[0, 1]], [-c[0, 1], c[0, 0]]]) / det
        mu = p["mean2"][i]
        mid = 0.5 * (c[0, 0] + c[1, 1])
        r = np.ceil(3.0 * np.sqrt(mid + np.sqrt(max(0.1, mid * mid - det))))
        x0, x1 = int(max(np.floor(mu[0] - r), 0)), int(min(np.ceil(mu[0] + r) + 1, width))
        y0, y1 = int(max(np.floor(mu[1] - r), 0)), int(min(np.ceil(mu[1] + r) + 1, height))
        if x0 >= x1 or y0 >= y1:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        dx, dy = xs - mu[0], ys - mu[1]
        power = -0.5 * (inv[0, 0] * dx * dx + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy)
        a = np.minimum(0.99, p["opacity"][i] * np.exp(power))
        a = np.where((a >= 1.0 / 255.0) & (power <= 0), a, 0.0)
        Tl = T[y0:y1, x0:x1]
        dl = done[y0:y1, x0:x1]
        test_T = Tl * (1 - a)
        stop = (test_T < 1e-4) & (a > 0) & ~dl
        a = np.where(dl | stop, 0.0, a)
        img[y0:y1, x0:x1] += (Tl * a)[..., None] * p["rgb"][i]
        T[y0:y1, x0:x1] = Tl * (1 - a)
        done[y0:y1, x0:x1] = dl | stop
    img += T[..., None] * np.asarray(background)
    return img


class GsplatBackend:
    """Batched pinhole renders with gsplat (CUDA)."""

    def __init__(self, scene, device="cuda"):
        import torch
        from gsplat import rasterization

        self.torch = torch
        self.device = device
        self.scene = scene
        self.means = torch.tensor(scene.means, device=device, dtype=torch.float32)
        self.quats = torch.tensor(scene.quats, device=device, dtype=torch.float32)
        self.scales = torch.tensor(scene.scales, device=device, dtype=torch.float32)
        self.opacities = torch.tensor(scene.opacities, device=device, dtype=torch.float32)
        self.sh = torch.tensor(scene.sh, device=device, dtype=torch.float32)

    def render(self, views, width, height, background=(0.0, 0.0, 0.0), means=None):
        """views: list of (w2c 4x4, K 3x3). Returns (C, H, W, 3) numpy float32."""
        import torch
        from gsplat import rasterization

        viewmats = torch.tensor(np.stack([v[0] for v in views]), device=self.device, dtype=torch.float32)
        Ks = torch.tensor(np.stack([v[1] for v in views]), device=self.device, dtype=torch.float32)
        bg = torch.tensor(background, device=self.device, dtype=torch.float32)
        m = self.means if means is None else torch.as_tensor(means, device=self.device, dtype=torch.float32)
        with torch.no_grad():
            colors, alphas, _ = rasterization(
                m, self.quats, self.scales, self.opacities, self.sh,
                viewmats, Ks, width, height,
                sh_degree=self.scene.sh_degree,
                near_plane=NEAR_PLANE, far_plane=FAR_PLANE,
                render_mode="RGB",
                eps2d=0.3, rasterize_mode="classic",
            )
            colors = colors + (1.0 - alphas) * bg
        return colors.float().cpu().numpy()


class NumpyBackend:
    def __init__(self, scene, device=None):
        self.scene = scene

    def render(self, views, width, height, background=(0.0, 0.0, 0.0), means=None):
        return np.stack([render_numpy(self.scene, w2c, K, width, height, background, means) for (w2c, K) in views])


def make_backend(name, scene, device="cuda"):
    if name == "gsplat":
        return GsplatBackend(scene, device)
    if name == "numpy":
        return NumpyBackend(scene)
    raise ValueError(name)
