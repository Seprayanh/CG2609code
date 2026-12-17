"""[SCPS: Lens & shutter samples / Subpixel classes] Python twin of the CUDA sampler.

make_samples: R^2 stratified lens samples a_s and shutter times t_s per frame.
class_of:     subpixel class s = (x mod R) + R (y mod R).
shifted_mean: candidate position q_s of a Gaussian for the camera sample of class s.
Bit-exact with src/dof/camera_effects.cuh (checked by tests/test_camera_effects_parity.py).
"""

from __future__ import annotations

import math

import numpy as np

M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
INV_2_53 = 1.0 / (1 << 53)


def clamp_R(R) -> int:
    R = int(R)
    return 4 if R >= 4 else (2 if R >= 2 else 1)


# ------------------------------------------------------------------------------
# Random streams and lens mapping (identical to the CUDA code)
# ------------------------------------------------------------------------------
class SplitMix64:
    def __init__(self, frame_seed: int):
        self.state = int(frame_seed) & 0xFFFFFFFF

    def next(self) -> int:
        self.state = (self.state + GOLDEN) & M64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)

    def uniform(self) -> float:
        return (self.next() >> 11) * INV_2_53


def concentric(ux: float, uy: float):
    ox = 2.0 * ux - 1.0
    oy = 2.0 * uy - 1.0
    if ox == 0.0 and oy == 0.0:
        return 0.0, 0.0
    if abs(ox) > abs(oy):
        r = ox
        phi = (math.pi / 4.0) * (oy / ox)
    else:
        r = oy
        phi = math.pi / 2.0 - (math.pi / 4.0) * (ox / oy)
    return r * math.cos(phi), r * math.sin(phi)


def _frac(v: float) -> float:
    return v - math.floor(v)


R2_X = 0.7548776662466927
R2_Y = 0.5698402909980532
GOLDEN_FRAC = 0.6180339887498949
SAMPLERS = ("ld", "random", "ld_fixed_jitter")


def _check_sampler(sampler: str) -> bool:
    """True for the low-discrepancy samplers."""
    if sampler not in SAMPLERS:
        raise ValueError(f"sampler must be one of {SAMPLERS}, got {sampler!r}")
    return sampler != "random"


class _SplitMix64State(SplitMix64):
    """SplitMix64 with a full 64-bit initial state (the frame stream truncates to 32 bits)."""

    def __init__(self, state: int):
        self.state = int(state) & M64


def _jitter_stream(run_offsets):
    """Per-run jitter stream of "ld_fixed_jitter": state = int(ox * 2^53) (C++: uint64(ox * 2^53))."""
    return _SplitMix64State(int(float(run_offsets[0]) * 9007199254740992.0))


# ------------------------------------------------------------------------------
# Lens & shutter samples per frame (R^2 stratified samples, frame-indexed low-discrepancy order)
# ------------------------------------------------------------------------------
def run_offsets(seed: int):
    """Per-run offsets (ox, oy, u_run) of the "ld" sampler: first three uniform() of SplitMix64(seed)."""
    rng = SplitMix64(seed)
    return rng.uniform(), rng.uniform(), rng.uniform()


def ld_shift(frame_index: int, run_offsets=(0.0, 0.0, 0.0)):
    """(sx, sy, o_f) of the "ld" sampler for frame index f (exactly the C++ frac_lattice)."""
    f = float(int(frame_index) & 0xFFFFFFFF)
    ox, oy, ou = (float(v) for v in run_offsets)
    return _frac(f * R2_X + ox), _frac(f * R2_Y + oy), _frac(f * GOLDEN_FRAC + ou)


def make_samples(R: int, aperture: float, frame_seed: int, frame_index: int = 0,
                 run_offsets=(0.0, 0.0, 0.0), sampler: str = "ld_fixed_jitter"):
    """R*R stratified lens samples (radius ``aperture``) and shutter times."""
    ld = _check_sampler(sampler)
    R = clamp_R(R)
    n = R * R
    A = float(np.float32(aperture))
    rng = SplitMix64(frame_seed)
    jrng = _jitter_stream(run_offsets) if sampler == "ld_fixed_jitter" else None
    sx = rng.uniform()
    sy = rng.uniform()
    if ld:
        sx, sy, o_f = ld_shift(frame_index, run_offsets)
    lens = np.zeros((n, 2), dtype=np.float32)
    for s in range(n):
        i, j = s % R, s // R
        jx = rng.uniform()
        jy = rng.uniform()
        if jrng is not None:
            jx = jrng.uniform()
            jy = jrng.uniform()
        ux = _frac((i + jx) / R + sx)
        uy = _frac((j + jy) / R + sy)
        dx, dy = concentric(ux, uy)
        lens[s, 0] = np.float32(A * dx)
        lens[s, 1] = np.float32(A * dy)
    tt = []
    for k in range(n):
        v = rng.uniform()
        tt.append((k + (o_f if ld else v)) / n)
    for k in range(n - 1, 0, -1):
        j = rng.next() % (k + 1)
        tt[k], tt[j] = tt[j], tt[k]
    return lens, np.asarray(tt, dtype=np.float32)


class _SplitMix64Vec:
    def __init__(self, frame_seeds):
        self.state = np.asarray(frame_seeds).astype(np.uint64) & np.uint64(0xFFFFFFFF)

    def next(self):
        with np.errstate(over="ignore"):
            self.state = self.state + np.uint64(GOLDEN)
            z = self.state.copy()
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))

    def uniform(self):
        return (self.next() >> np.uint64(11)).astype(np.float64) * INV_2_53


def _concentric_vec(ux, uy):
    ox = 2.0 * ux - 1.0
    oy = 2.0 * uy - 1.0
    big = np.abs(ox) > np.abs(oy)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(big, (np.pi / 4.0) * (oy / ox), np.pi / 2.0 - (np.pi / 4.0) * (ox / oy))
    r = np.where(big, ox, oy)
    zero = (ox == 0.0) & (oy == 0.0)
    r = np.where(zero, 0.0, r)
    phi = np.where(zero, 0.0, phi)
    return r * np.cos(phi), r * np.sin(phi)


def make_samples_batch(R: int, aperture: float, frame_seeds, frame_indices=None,
                       run_offsets=(0.0, 0.0, 0.0), sampler: str = "ld_fixed_jitter"):
    """``make_samples`` for an array of frame seeds: lens (F, R*R, 2), shutter (F, R*R), float32."""
    ld = _check_sampler(sampler)
    R = clamp_R(R)
    n = R * R
    A = float(np.float32(aperture))
    rng = _SplitMix64Vec(frame_seeds)
    F = rng.state.shape[0]
    sx = rng.uniform()
    sy = rng.uniform()
    if ld:
        fi = np.arange(F, dtype=np.uint64) if frame_indices is None else np.asarray(frame_indices)
        fi = (fi.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.float64).reshape(F)
        ox, oy, ou = (float(v) for v in run_offsets)
        vx = fi * R2_X + ox
        vy = fi * R2_Y + oy
        vt = fi * GOLDEN_FRAC + ou
        sx, sy, o_f = vx - np.floor(vx), vy - np.floor(vy), vt - np.floor(vt)
    lens = np.zeros((F, n, 2), dtype=np.float32)
    jrng = _jitter_stream(run_offsets) if sampler == "ld_fixed_jitter" else None
    for s in range(n):
        i, j = s % R, s // R
        jx = rng.uniform()
        jy = rng.uniform()
        if jrng is not None:
            jx = np.full(F, jrng.uniform())
            jy = np.full(F, jrng.uniform())
        ux = (i + jx) / R + sx
        uy = (j + jy) / R + sy
        ux = ux - np.floor(ux)
        uy = uy - np.floor(uy)
        dx, dy = _concentric_vec(ux, uy)
        lens[:, s, 0] = (A * dx).astype(np.float32)
        lens[:, s, 1] = (A * dy).astype(np.float32)
    tt = []
    for k in range(n):
        v = rng.uniform()
        tt.append((k + (o_f if ld else v)) / n)
    tt = np.stack(tt, axis=1)
    rows = np.arange(F)
    for k in range(n - 1, 0, -1):
        j = (rng.next() % np.uint64(k + 1)).astype(np.int64)
        tk = tt[:, k].copy()
        tt[:, k] = tt[rows, j]
        tt[rows, j] = tk
    return lens, tt.astype(np.float32)


# ------------------------------------------------------------------------------
# Subpixel classes and candidate positions
# ------------------------------------------------------------------------------
def class_of(x, y, R):
    """s = (x mod R) + R (y mod R) with non-negative modulo (scalars or arrays)."""
    if np.isscalar(x) and np.isscalar(y):
        return int(x) % int(R) + int(R) * (int(y) % int(R))
    return np.mod(x, R) + R * np.mod(y, R)


def shifted_mean(mu, depth, z_f, f_px_xy, a):
    """Pinhole mean of a Gaussian seen through lens offset a (world units)."""
    mu = np.asarray(mu, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    f = np.asarray(f_px_xy, dtype=np.float64)
    k = (1.0 / z_f - 1.0 / np.asarray(depth, dtype=np.float64))
    return mu + f * a * np.asarray(k)[..., None]
