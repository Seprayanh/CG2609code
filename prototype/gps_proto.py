"""[GPS core + SCPS, NumPy prototype] CPU re-implementation of GPS point splatting.

Pinhole GPS: Poisson point count, corrected point sampling, acceptance test and the
64-bit atomicMin depth/colour buffer.
SCPS: the same splatting with subpixel classes and class-consistent candidate
filtering (interleaved lens/shutter samples), used to check unbiasedness on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gps_numerics import (
    box_muller_radius,
    corrected_radius,
    gps_poisson_qn3,
    li2,
)

TILE = 16
TRUNC_STD = 3.0
DEPTH_BITS = 28
COLOR_BITS = 36
DEPTH_MAX = (1 << DEPTH_BITS) - 1


# ------------------------------------------------------------------------------
# GPS core: analytic expectations of one Gaussian (point count, acceptance, coverage)
# ------------------------------------------------------------------------------
@dataclass
class Gaussian2D:
    mean: np.ndarray
    cov: np.ndarray
    alpha: float
    cutoff: float = 1.0 / 255.0

    @property
    def sqrt_det(self) -> float:
        return float(np.sqrt(np.linalg.det(self.cov)))

    def chol_gps(self):
        """(c0, c1, c2) exactly as computed in splatGaussianPoint."""
        a, b, c = self.cov[0, 0], self.cov[0, 1], self.cov[1, 1]
        c0 = np.sqrt(a)
        c1 = b / c0
        c2 = np.sqrt(c - c1 * c1)
        return c0, c1, c2

    def value(self, x, y):
        """alpha * G at continuous positions (broadcast arrays)."""
        inv = np.linalg.inv(self.cov)
        dx = x - self.mean[0]
        dy = y - self.mean[1]
        m = inv[0, 0] * dx * dx + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy
        return self.alpha * np.exp(-0.5 * m)

    def tile_bounds(self, width: int, height: int):
        """Port of compute2DGaussianBounds3DGS; returns (xmin, ymin, xmax, ymax) or None."""
        ext = np.ceil(TRUNC_STD * np.sqrt([self.cov[0, 0], self.cov[1, 1]])).astype(int)
        mn = self.mean - ext
        mx = self.mean + ext
        tmin = np.floor(mn / TILE).astype(int)
        tmax = np.ceil(mx / TILE).astype(int)
        tiles = np.array([(width + TILE - 1) // TILE, (height + TILE - 1) // TILE])
        if tmax[0] <= 0 or tmax[1] <= 0 or tmin[0] >= tiles[0] or tmin[1] >= tiles[1]:
            return None
        tmin = np.maximum(tmin, 0)
        tmax = np.minimum(tmax, tiles)
        return tmin[0] * TILE, tmin[1] * TILE, tmax[0] * TILE, tmax[1] * TILE


def expected_points(g: Gaussian2D, corrected: bool = True) -> float:
    base = 2.0 * np.pi * g.sqrt_det
    return base * (float(li2(g.alpha)) if corrected else g.alpha)


def pixel_subsamples(width: int, height: int, sub: int):
    """Midpoint quadrature nodes: returns X, Y of shape (H, W, sub*sub)."""
    o = (np.arange(sub) + 0.5) / sub
    ox, oy = np.meshgrid(o, o)
    xs = np.arange(width)[None, :, None] + ox.reshape(1, 1, -1)
    ys = np.arange(height)[:, None, None] + oy.reshape(1, 1, -1)
    X = np.broadcast_to(xs, (height, width, sub * sub))
    Y = np.broadcast_to(ys, (height, width, sub * sub))
    return X, Y


def neg_log_transmittance(a):
    """-ln(1 - a), safe at a == 1."""
    return -np.log1p(-np.minimum(a, 1.0 - 1e-12))


def accept_mask(g: Gaussian2D, width: int, height: int, use_bounds=True, use_cutoff=True):
    """Per-pixel acceptance as GPS decides it (bounds rectangle and corner cutoff)."""
    acc = np.ones((height, width), dtype=bool)
    if use_bounds:
        b = g.tile_bounds(width, height)
        acc[:] = False
        if b is not None:
            x0, y0, x1, y1 = b
            acc[max(y0, 0):min(y1, height), max(x0, 0):min(x1, width)] = True
    if use_cutoff:
        xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
        acc &= g.value(xs, ys) >= g.cutoff
    return acc


def expected_intensity(g: Gaussian2D, width, height, corrected=True, sub=8,
                       use_bounds=True, use_cutoff=True):
    """Lambda(px): expected number of accepted points per pixel."""
    X, Y = pixel_subsamples(width, height, sub)
    a = g.value(X, Y)
    if corrected:
        dens = neg_log_transmittance(a)
    else:
        dens = a
    lam = dens.mean(axis=-1)
    return lam * accept_mask(g, width, height, use_bounds, use_cutoff)


def expected_coverage(g: Gaussian2D, width, height, **kw):
    return 1.0 - np.exp(-expected_intensity(g, width, height, **kw))


# ------------------------------------------------------------------------------
# GPS core: Monte Carlo point sampling and acceptance
# ------------------------------------------------------------------------------
def sample_offsets(rng, alpha: float, lam: float, n_spp: int, corrected=True, exact_li2=True,
                   poisson="exact", k_group: int = 1):
    """Poisson point counts and (corrected) standard-normal pairs, as in splatGaussianPoint."""
    if poisson == "exact":
        n = rng.poisson(lam, size=n_spp)
    else:
        n = gps_poisson_qn3(rng, np.full(n_spp, lam))
    if k_group > 1:
        q = n / k_group
        base = np.floor(q)
        n = (base + (rng.random(n_spp) < (q - base))).astype(np.int64) * k_group
    total = int(n.sum())
    spp = np.repeat(np.arange(n_spp), n)
    u0 = rng.random(total)
    u1 = rng.random(total)
    if corrected:
        r = corrected_radius(u0, alpha, exact=exact_li2)
    else:
        r = box_muller_radius(u0)
    th = 2 * np.pi * u1
    return spp, r * np.cos(th), r * np.sin(th)


def sample_points(rng, g: Gaussian2D, n_spp: int, corrected=True, exact_li2=True,
                  poisson="exact", k_group: int = 1):
    """Draw GPS points for n_spp independent frames."""
    lam = expected_points(g, corrected)
    spp, xx, yy = sample_offsets(rng, g.alpha, lam, n_spp, corrected, exact_li2, poisson, k_group)
    c0, c1, c2 = g.chol_gps()
    px = g.mean[0] + c0 * xx
    py = g.mean[1] + c1 * xx + c2 * yy
    ix = np.floor(px).astype(np.int64)
    iy = np.floor(py).astype(np.int64)
    return spp, ix, iy


def filter_points(g: Gaussian2D, width, height, spp, ix, iy, use_bounds=True, use_cutoff=True):
    keep = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    if use_bounds:
        b = g.tile_bounds(width, height)
        if b is None:
            keep[:] = False
        else:
            x0, y0, x1, y1 = b
            keep &= (ix >= x0) & (ix < x1) & (iy >= y0) & (iy < y1)
    if use_cutoff:
        keep &= g.value(ix.astype(np.float64), iy.astype(np.float64)) >= g.cutoff
    return spp[keep], ix[keep], iy[keep]


def sample_coverage(rng, g: Gaussian2D, width, height, n_spp, chunk=2000, **kw):
    """Fraction of frames in which each pixel receives >= 1 point."""
    use_bounds = kw.pop("use_bounds", True)
    use_cutoff = kw.pop("use_cutoff", True)
    hits = np.zeros(height * width, dtype=np.int64)
    done = 0
    while done < n_spp:
        m = min(chunk, n_spp - done)
        spp, ix, iy = sample_points(rng, g, m, **kw)
        spp, ix, iy = filter_points(g, width, height, spp, ix, iy, use_bounds, use_cutoff)
        key = np.unique(spp * (width * height) + iy * width + ix)
        hits += np.bincount(key % (width * height), minlength=width * height)
        done += m
    return (hits / n_spp).reshape(height, width)


# ------------------------------------------------------------------------------
# GPS core: 64-bit depth/colour key and atomicMin visibility buffer
# ------------------------------------------------------------------------------
def pack(depth01, rgb):
    """GPS packing: 28-bit fixed-point depth above 3 x 12-bit colour (value*255)."""
    d = np.clip(np.asarray(depth01) * DEPTH_MAX, 0, DEPTH_MAX).astype(np.uint64)
    rgb = np.asarray(rgb, dtype=np.float64)
    c = np.clip(rgb * 255.0, 0, 4095).astype(np.uint64)
    col = (c[..., 0] << np.uint64(24)) | (c[..., 1] << np.uint64(12)) | c[..., 2]
    return (d << np.uint64(COLOR_BITS)) | col


def unpack_rgb(val):
    val = np.asarray(val, dtype=np.uint64)
    r = ((val >> np.uint64(24)) & np.uint64(0xFFF)).astype(np.float64) / 255.0
    g = ((val >> np.uint64(12)) & np.uint64(0xFFF)).astype(np.float64) / 255.0
    b = (val & np.uint64(0xFFF)).astype(np.float64) / 255.0
    return np.stack([r, g, b], axis=-1)


def splat_atomic_min(buffer, flat_index, keys):
    """np.minimum.at is an exact emulation of a scatter of 64-bit atomicMin."""
    np.minimum.at(buffer, flat_index, keys)
    return buffer


SENTINEL = np.uint64(0xFFFFFFFFFFFFFFFF)
MODES = ("pinhole", "moment", "ours", "per_point_offset", "interleaved", "shared")


# ------------------------------------------------------------------------------
# Frame renderer: pinhole GPS, shared sample, and SCPS class-consistent candidate filtering
# ------------------------------------------------------------------------------
@dataclass
class Splat:
    """A projected Gaussian: pinhole screen mean / covariance (render-buffer px), view depth."""
    mean: np.ndarray
    cov: np.ndarray
    alpha: float
    depth: float
    color: np.ndarray
    cutoff: float = 1.0 / 255.0

    def gaussian(self, mean=None) -> Gaussian2D:
        return Gaussian2D(mean=self.mean if mean is None else mean, cov=self.cov,
                          alpha=self.alpha, cutoff=self.cutoff)


@dataclass
class LensCamera:
    """Thin lens in render-buffer pixels: shift = f_px * a * (1/z_f - 1/z), |a| <= aperture."""
    f_px: tuple = (1000.0, 1000.0)
    focus: float = 1.0
    aperture: float = 0.0
    z_far: float = 100.0

    def coc(self, depth):
        return float(self.f_px[1] * self.aperture * abs(1.0 / depth - 1.0 / self.focus))


def _accept(mx, my, cov, alpha, cutoff, ix, iy, width, height):
    """GPS acceptance (buffer, 16-px tile-aligned 3-sigma rectangle, corner cutoff) for points at integer pixels (ix, iy) of a Gaussian with per-point mean (mx, my)."""
    keep = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    ex = np.ceil(TRUNC_STD * np.sqrt(cov[0, 0]))
    ey = np.ceil(TRUNC_STD * np.sqrt(cov[1, 1]))
    keep &= (ix >= np.floor((mx - ex) / TILE) * TILE) & (ix < np.ceil((mx + ex) / TILE) * TILE)
    keep &= (iy >= np.floor((my - ey) / TILE) * TILE) & (iy < np.ceil((my + ey) / TILE) * TILE)
    inv = np.linalg.inv(cov)
    dx = ix - mx
    dy = iy - my
    m = inv[0, 0] * dx * dx + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy
    keep &= alpha * np.exp(-0.5 * m) >= cutoff
    return keep


def _uniform_disc(rng, n):
    r = np.sqrt(rng.random(n))
    th = 2 * np.pi * rng.random(n)
    return np.stack([r * np.cos(th), r * np.sin(th)], axis=-1)


def render_frame_chunks(splats, width, height, n_frames, mode="pinhole", R=1, cam=None,
                        seed=0, frame_seed0=0, background=(1.0, 1.0, 1.0), chunk=256,
                        corrected=True, exact_li2=True, poisson="exact",
                        sampler="random", run_offsets=(0.0, 0.0, 0.0)):
    """Render n_frames independent GPS frames; yields (rgb (F,H,W,3) float32, hit (F,H,W) bool)."""
    from dof_footprint import blur_footprint
    from interleave import clamp_R, class_of, make_samples_batch, shifted_mean

    if mode not in MODES:
        raise ValueError(mode)
    if mode == "shared":
        mode, R = "interleaved", 1
    if mode == "ours":
        mode = "moment"
    if mode == "interleaved":
        R = clamp_R(R)
    cam = cam or LensCamera()
    rng = np.random.default_rng(seed)
    npix = width * height
    bg = np.asarray(background, dtype=np.float32)
    f_px = np.asarray(cam.f_px, dtype=np.float64)

    prep = []
    for sp in splats:
        g = sp.gaussian()
        if mode == "moment" and cam.aperture > 0:
            # Baseline v1: independent per-Gaussian blur (moment matching)
            fp = blur_footprint(sp.mean, sp.cov, sp.alpha, coc=cam.coc(sp.depth), scale_cutoff=True)
            g = Gaussian2D(mean=fp.mean, cov=fp.cov, alpha=float(fp.alpha), cutoff=float(fp.alpha_cutoff))
        key = pack(sp.depth / cam.z_far, np.asarray(sp.color)[None])[0]
        prep.append((sp, g, expected_points(g, corrected), g.chol_gps(), key))

    done = 0
    while done < n_frames:
        F = min(chunk, n_frames - done)
        if mode == "interleaved":
            # SCPS: R^2 lens/shutter samples of this frame, one per subpixel class
            n = R * R
            seeds = np.arange(frame_seed0 + done, frame_seed0 + done + F, dtype=np.uint64)
            lens, _ = make_samples_batch(R, cam.aperture, seeds,
                                         frame_indices=np.arange(done, done + F), run_offsets=run_offsets,
                                         sampler=sampler)
        all_idx, all_key = [], []
        for sp, g, lam, (c0, c1, c2), key in prep:
            fr, xx, yy = sample_offsets(rng, g.alpha, lam, F, corrected, exact_li2, poisson)
            ox = c0 * xx
            oy = c1 * xx + c2 * yy
            if mode in ("pinhole", "moment"):
                # GPS pinhole (or pre-blurred Gaussian): one position per point
                mx = np.full(fr.shape, g.mean[0])
                my = np.full(fr.shape, g.mean[1])
                ix = np.floor(g.mean[0] + ox).astype(np.int64)
                iy = np.floor(g.mean[1] + oy).astype(np.int64)
            elif mode == "per_point_offset":
                # Ablation: an independent lens sample per point (biased)
                a = _uniform_disc(rng, fr.shape[0]) * cam.aperture
                mu = shifted_mean(g.mean[None], sp.depth, cam.focus, f_px, a)
                mx, my = mu[:, 0], mu[:, 1]
                ix = np.floor(mx + ox).astype(np.int64)
                iy = np.floor(my + oy).astype(np.int64)
            else:
                # SCPS: enumerate R^2 candidates q_s = q0 + delta_s, keep iff s(q_s) = s
                mu_s = shifted_mean(g.mean[None, None], sp.depth, cam.focus, f_px, lens)
                mxs = mu_s[fr, :, 0]
                mys = mu_s[fr, :, 1]
                cx = np.floor(mxs + ox[:, None]).astype(np.int64)
                cy = np.floor(mys + oy[:, None]).astype(np.int64)
                ok = class_of(cx, cy, R) == np.arange(n)[None, :]
                p_i, s_i = np.nonzero(ok)
                fr = fr[p_i]
                mx, my = mxs[p_i, s_i], mys[p_i, s_i]
                ix, iy = cx[p_i, s_i], cy[p_i, s_i]
            keep = _accept(mx, my, g.cov, g.alpha, g.cutoff, ix, iy, width, height)
            all_idx.append(fr[keep] * npix + iy[keep] * width + ix[keep])
            all_key.append(np.full(int(keep.sum()), key, dtype=np.uint64))
        # GPS visibility: 64-bit atomicMin of (depth, colour) keys
        buf = np.full(F * npix, SENTINEL, dtype=np.uint64)
        if all_idx:
            splat_atomic_min(buf, np.concatenate(all_idx), np.concatenate(all_key))
        hit = buf != SENTINEL
        rgb = unpack_rgb(buf).astype(np.float32)
        rgb[~hit] = bg
        yield rgb.reshape(F, height, width, 3), hit.reshape(F, height, width)
        done += F


def render_frames(splats, width, height, n_frames, **kw):
    """All frames at once: (rgb (n,H,W,3), hit (n,H,W))."""
    parts = list(render_frame_chunks(splats, width, height, n_frames, **kw))
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
