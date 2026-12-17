"""[Reference] Low-discrepancy samples on the lens disc and the shutter interval."""

from __future__ import annotations

import numpy as np
from scipy.stats import qmc


def unit_square(n: int, method: str = "sobol", seed: int = 0) -> np.ndarray:
    """n points in [0,1)^2. 'sobol' (scrambled, best for n = 2^k), 'halton', 'random'."""
    if method == "sobol":
        m = int(np.ceil(np.log2(max(n, 1))))
        pts = qmc.Sobol(d=2, scramble=True, seed=seed).random_base2(m)
        return pts[:n]
    if method == "halton":
        return qmc.Halton(d=2, scramble=True, seed=seed).random(n)
    if method == "random":
        return np.random.default_rng(seed).random((n, 2))
    raise ValueError(f"unknown sampler {method}")


def concentric_disc(u: np.ndarray) -> np.ndarray:
    """Shirley-Chiu concentric mapping [0,1)^2 -> unit disc (area preserving, keeps the stratification of the input points)."""
    a = 2.0 * u[:, 0] - 1.0
    b = 2.0 * u[:, 1] - 1.0
    r = np.where(np.abs(a) > np.abs(b), a, b)
    phi = np.where(
        np.abs(a) > np.abs(b),
        (np.pi / 4.0) * (b / np.where(a == 0, 1, a)),
        (np.pi / 2.0) - (np.pi / 4.0) * (a / np.where(b == 0, 1, b)),
    )
    zero = (a == 0) & (b == 0)
    r = np.where(zero, 0.0, r)
    return np.stack([r * np.cos(phi), r * np.sin(phi)], axis=-1)


def disc_samples(n: int, method: str = "sobol", seed: int = 0) -> np.ndarray:
    """n samples uniformly distributed on the unit disc."""
    return concentric_disc(unit_square(n, method, seed))


def shutter_samples(n: int, method: str = "stratified", seed: int = 0) -> np.ndarray:
    """n samples of the shutter time t in [0, 1]."""
    if method == "stratified":
        rng = np.random.default_rng(seed)
        return (np.arange(n) + rng.random(n)) / n
    if method == "midpoint":
        return (np.arange(n) + 0.5) / n
    if method == "sobol":
        m = int(np.ceil(np.log2(max(n, 1))))
        return qmc.Sobol(d=1, scramble=True, seed=seed).random_base2(m)[:n, 0]
    raise ValueError(method)
