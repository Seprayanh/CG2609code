"""[GPS core, NumPy port] Numerical building blocks of Gaussian Point Splatting.

Li2 / inverse-Li2 (Poisson opacity correction), the corrected Box-Muller radius,
GPS's Poisson sampler and the expected point count per Gaussian. Used by the CPU
prototypes to reproduce GPS exactly without a GPU.
"""

from __future__ import annotations

import numpy as np
from scipy.special import spence

LI2_MAX = np.pi ** 2 / 6.0


def li2(x):
    """Dilogarithm Li2(x) = -int_0^x ln(1-t)/t dt for x in [0, 1]."""
    x = np.asarray(x, dtype=np.float64)
    return spence(1.0 - x)


def li2_inv(y, iters: int = 64):
    """Inverse of Li2 on [0, Li2(1)], vectorised bisection (Li2 is increasing)."""
    y = np.asarray(y, dtype=np.float64)
    y = np.clip(y, 0.0, LI2_MAX)
    lo = np.zeros_like(y)
    hi = np.ones_like(y)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f = li2(mid)
        go_right = f < y
        lo = np.where(go_right, mid, lo)
        hi = np.where(go_right, hi, mid)
    return 0.5 * (lo + hi)


_LI2_INV_TABLE = None


def li2_inv_fast(y):
    """Tabulated Li2^{-1} (2^20 nodes, linear interpolation; abs. error < 1e-9)."""
    global _LI2_INV_TABLE
    if _LI2_INV_TABLE is None:
        ys = np.linspace(0.0, LI2_MAX, (1 << 20) + 1)
        _LI2_INV_TABLE = (ys, li2_inv(ys))
    ys, xs = _LI2_INV_TABLE
    return np.interp(np.asarray(y, dtype=np.float64), ys, xs)


_DILOG_COEFFS = [
    -6.09201442e-01, 1.79126616e00, -2.14953223e00, 1.26304372e00,
    -4.59069895e-01, -1.87417414e-01, 1.99603130e00, 5.99669467e-05,
]

_INV_DILOG_COEFFS = [
    -1.27463503e01, 5.88993459e01, -1.16025780e02, 1.26945827e02,
    -8.43108826e01, 3.48799862e01, -8.89606235e00, 1.38640936e00,
    -7.80640876e-01, 1.64841888e00, -2.82836687e-05,
]


def _horner(coeffs, x):
    y = np.full_like(x, coeffs[0])
    for c in coeffs[1:]:
        y = y * x + np.float32(c)
    return y


def gps_dilog_poly(x):
    """Port of ``Random::dilog`` (polynomial + s*log(s) term)."""
    x = np.asarray(x, dtype=np.float32)
    y = _horner(_DILOG_COEFFS, x)
    s = (1.0 - x).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(s > 0, s * np.log(np.maximum(s, np.float32(1e-37))), 0.0)
    return (y + term).astype(np.float32)


def gps_inv_dilog_poly(y):
    """Port of ``Random::inv_dilog``."""
    y = np.asarray(y, dtype=np.float32)
    t = np.minimum(y / np.float32(LI2_MAX), np.float32(1.0))
    return _horner(_INV_DILOG_COEFFS, t).astype(np.float32)


def corrected_radius(u0, alpha, exact: bool = True):
    """Mahalanobis radius r of a sample from the Poisson-corrected density."""
    u0 = np.asarray(u0, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    if exact:
        a = li2_inv_fast((1.0 - u0) * li2(alpha)) / np.maximum(alpha, 1e-37)
    else:
        a = gps_inv_dilog_poly((1.0 - u0) * gps_dilog_poly(alpha)) / np.maximum(alpha, 1e-37)
    a = np.clip(a, 1e-37, 1.0)
    return np.sqrt(np.maximum(-2.0 * np.log(a), 0.0))


def box_muller_radius(u0):
    """Plain Box-Muller radius (uncorrected GPS mode)."""
    u0 = np.clip(np.asarray(u0, dtype=np.float64), 1e-37, 1.0)
    return np.sqrt(np.maximum(-2.0 * np.log(u0), 0.0))


def corrected_box_muller(u0, u1, alpha, exact: bool = True):
    r = corrected_radius(u0, alpha, exact=exact)
    th = 2.0 * np.pi * np.asarray(u1, dtype=np.float64)
    return r * np.cos(th), r * np.sin(th)


def gps_poisson_qn3(rng: np.random.Generator, lam):
    """Port of GPS's Poisson sampler (Giles 2016 QN3 normal asymptotics)."""
    lam = np.asarray(lam, dtype=np.float64)
    u1 = rng.random(lam.shape)
    u2 = rng.random(lam.shape)
    w = np.sqrt(np.maximum(-2.0 * np.log(np.clip(u1, 1e-37, 1.0)), 0.0)) * np.cos(2 * np.pi * u2)
    w2, w3, w4 = w * w, w ** 3, w ** 4
    s = np.sqrt(lam)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_s = 1.0 / s
        inv_l = 1.0 / lam
    kf = lam + s * w + (w2 - 1.0) / 6.0
    kf = kf + inv_s * (-(1.0 / 36.0) * w - (1.0 / 72.0) * w3)
    kf = kf + inv_l * (-(8.0 / 405.0) + (7.0 / 810.0) * w2 + (1.0 / 270.0) * w4)
    k = np.rint(kf)
    k = np.where(np.isfinite(k), k, 0)
    return np.maximum(k, 0).astype(np.int64)


def expected_point_count(alpha, sqrt_det, corrected: bool = True):
    """GPS ``importance`` (expected number of points, sub-pixel area A = 1)."""
    alpha = np.asarray(alpha, dtype=np.float64)
    base = 2.0 * np.pi * np.asarray(sqrt_det, dtype=np.float64)
    return base * (li2(alpha) if corrected else alpha)
