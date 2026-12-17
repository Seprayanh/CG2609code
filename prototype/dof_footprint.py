"""[Baseline: GPS + v1 moment matching] Blurred screen-space footprint of one Gaussian.

Independent per-Gaussian blur: Sigma_b = Sigma + c^2/4 I + d d^T/12,
alpha_b = alpha * sqrt(det Sigma / det Sigma_b). Python twin of the moment-matching
path in renderer src/dof/camera_effects.cuh.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ALPHA_CUTOFF = 1.0 / 255.0


@dataclass
class Footprint:
    mean: np.ndarray
    cov: np.ndarray
    alpha: np.ndarray
    alpha_scale: np.ndarray
    alpha_cutoff: np.ndarray


def coc_radius_px(depth, focal_px, aperture_radius, focus_distance, coc_max=None):
    """Circle-of-confusion radius in pixels (render-buffer pixels if focal_px is)."""
    depth = np.asarray(depth, dtype=np.float64)
    c = focal_px * aperture_radius * np.abs(1.0 / depth - 1.0 / focus_distance)
    if coc_max is not None and coc_max > 0:
        c = np.minimum(c, coc_max)
    return c


def blur_footprint(mean, cov, alpha, coc=None, motion=None, scale_cutoff=True, motion_max=None):
    """Return the moment-matched blurred footprint."""
    mean = np.asarray(mean, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    cov_b = cov.copy()
    mean_b = mean.copy()
    if coc is not None:
        coc = np.asarray(coc, dtype=np.float64)
        add = (coc ** 2 / 4.0)[..., None, None] * np.eye(2)
        cov_b = cov_b + add
    if motion is not None:
        d = np.asarray(motion, dtype=np.float64)
        if motion_max is not None and motion_max > 0:
            ln = np.linalg.norm(d, axis=-1, keepdims=True)
            d = np.where(ln > motion_max, d * (motion_max / np.maximum(ln, 1e-30)), d)
        cov_b = cov_b + np.einsum("...i,...j->...ij", d, d) / 12.0
        mean_b = mean_b - 0.5 * d
    det = np.linalg.det(cov)
    det_b = np.linalg.det(cov_b)
    scale = np.sqrt(det / det_b)
    alpha_b = alpha * scale
    cutoff = ALPHA_CUTOFF * scale if scale_cutoff else np.full_like(scale, ALPHA_CUTOFF)
    return Footprint(mean_b, cov_b, alpha_b, scale, cutoff)


def point_count_ratio(alpha, alpha_scale):
    """lambda_b / lambda for the Poisson-corrected point count."""
    from gps_numerics import li2

    alpha = np.asarray(alpha, dtype=np.float64)
    alpha_b = alpha * np.asarray(alpha_scale, dtype=np.float64)
    return (alpha * li2(alpha_b) / np.maximum(alpha_b, 1e-300)) / li2(alpha)
