"""[GPS core, validation] Checks the NumPy GPS prototype against analytic results.

Li2 polynomial accuracy, Monte Carlo coverage vs. analytic coverage, unbiased
convergence of an alpha = 1 Gaussian and the atomicMin buffer emulation.

Usage:
    python prototype/test_gps_proto.py --spp 200000 --out results/proto
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gps_numerics import (
    LI2_MAX,
    gps_dilog_poly,
    gps_inv_dilog_poly,
    gps_poisson_qn3,
    li2,
    li2_inv,
)
from gps_proto import (
    Gaussian2D,
    expected_coverage,
    pack,
    sample_coverage,
    splat_atomic_min,
    unpack_rgb,
)


def numerics_report():
    x = np.linspace(0.0, 1.0, 20001)
    d_err = np.abs(gps_dilog_poly(x).astype(np.float64) - li2(x))
    y = np.linspace(0.0, LI2_MAX, 20001)
    i_err = np.abs(gps_inv_dilog_poly(y).astype(np.float64) - li2_inv(y))
    rng = np.random.default_rng(0)
    pois = {}
    for lam in [0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0]:
        k = gps_poisson_qn3(rng, np.full(400000, lam))
        pois[str(lam)] = {
            "mean_rel_err": float(k.mean() / lam - 1.0),
            "p0_qn3": float(np.mean(k == 0)),
            "p0_exact": float(np.exp(-lam)),
        }
    return {
        "dilog_poly_max_abs_err": float(d_err.max()),
        "inv_dilog_poly_max_abs_err": float(i_err.max()),
        "poisson_qn3": pois,
    }


def test_numerics():
    r = numerics_report()
    assert r["dilog_poly_max_abs_err"] < 2e-3, r
    assert r["inv_dilog_poly_max_abs_err"] < 2e-2, r


def mc_vs_analytic(n_spp=20000, seed=1, alpha=0.7, sigma=(3.0, 1.5), rho=0.4, size=48):
    sx, sy = sigma
    cov = np.array([[sx * sx, rho * sx * sy], [rho * sx * sy, sy * sy]])
    g = Gaussian2D(mean=np.array([size / 2 + 0.3, size / 2 - 0.2]), cov=cov, alpha=alpha)
    rng = np.random.default_rng(seed)
    mc = sample_coverage(rng, g, size, size, n_spp)
    an = expected_coverage(g, size, size, sub=16)
    std = np.sqrt(np.maximum(an * (1 - an), 1e-12) / n_spp)
    z = np.abs(mc - an) / np.maximum(std, 1.0 / n_spp)
    return {"max_abs": float(np.abs(mc - an).max()), "max_z": float(z.max()),
            "mean_abs": float(np.abs(mc - an).mean())}, mc, an


def test_mc_matches_analytic():
    r, _, _ = mc_vs_analytic(n_spp=20000)
    assert r["max_z"] < 5.5, r


def convergence_alpha1(n_spp=200000, seed=2, sigma=6.0, size=64, exact_li2=True, poisson="exact",
                       k_group=1):
    """C: black alpha=1 Gaussian on white; converged image vs analytic alpha(q)."""
    g = Gaussian2D(mean=np.array([size / 2, size / 2]), cov=np.eye(2) * sigma ** 2, alpha=1.0)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    cov_mc = sample_coverage(rng, g, size, size, n_spp, exact_li2=exact_li2, poisson=poisson,
                             k_group=k_group)
    dt = time.time() - t0
    xs, ys = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    alpha_center = g.value(xs, ys)
    an = expected_coverage(g, size, size, sub=16)
    inside = alpha_center >= 2.0 / 255.0
    img_mc = 1.0 - cov_mc
    img_ref = 1.0 - alpha_center
    err = np.abs(img_mc - img_ref)[inside]
    err_an = np.abs((1.0 - an) - img_ref)[inside]
    return {
        "n_spp": n_spp, "seconds": dt,
        "max_abs_err_mc_vs_alpha": float(err.max()),
        "p99_abs_err_mc_vs_alpha": float(np.percentile(err, 99)),
        "max_abs_err_analytic_vs_alpha": float(err_an.max()),
        "mc_noise_std_max": float(0.5 / np.sqrt(n_spp)),
    }, img_mc, img_ref


def test_alpha1_unbiased_small():
    r, _, _ = convergence_alpha1(n_spp=20000)
    assert r["max_abs_err_analytic_vs_alpha"] < 1.0 / 255.0, r
    assert r["max_abs_err_mc_vs_alpha"] < 1.0 / 255.0 + 5 * r["mc_noise_std_max"], r


def test_atomic_min_buffer():
    buf = np.full(4, np.uint64(0xFFFFFFF000000000), dtype=np.uint64)
    idx = np.array([0, 0, 1, 2, 2, 2])
    depth = np.array([0.5, 0.2, 0.9, 0.3, 0.1, 0.7])
    rgb = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=float)
    splat_atomic_min(buf, idx, pack(depth, rgb))
    out = unpack_rgb(buf)
    assert np.allclose(out[0], [0, 1, 0]) and np.allclose(out[1], [0, 0, 1])
    assert np.allclose(out[2], [0, 1, 1])
    assert buf[3] == np.uint64(0xFFFFFFF000000000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spp", type=int, default=200000)
    ap.add_argument("--out", default="results/proto")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    summary = {"numerics": numerics_report()}
    print("[A] numerics:", json.dumps(summary["numerics"], indent=1)[:600])

    r, mc, an = mc_vs_analytic()
    summary["mc_vs_analytic"] = r
    print("[B] MC vs analytic:", r)

    rC, img_mc, img_ref = convergence_alpha1(n_spp=args.spp)
    summary["alpha1_exact_numerics"] = rC
    print("[C] alpha=1 convergence (exact Li2, exact Poisson):", rC)
    rC2, _, _ = convergence_alpha1(n_spp=max(args.spp // 4, 20000), exact_li2=False, poisson="qn3")
    summary["alpha1_gps_numerics"] = rC2
    print("[C'] alpha=1 convergence (GPS float polynomials + QN3 Poisson):", rC2)
    rC3, _, _ = convergence_alpha1(n_spp=max(args.spp // 4, 20000), k_group=4)
    summary["alpha1_k4_grouping"] = rC3
    print("[C''] alpha=1 convergence with K=4 point grouping (GPS default 2x2 SS):", rC3)

    test_atomic_min_buffer()
    summary["atomic_min"] = "ok"

    passed = (rC["max_abs_err_analytic_vs_alpha"] < 1 / 255
              and rC["max_abs_err_mc_vs_alpha"] < 1 / 255 + 4.5 * rC["mc_noise_std_max"]
              and r["max_z"] < 5.5)
    summary["PASS"] = bool(passed)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
        ax[0].imshow(img_mc, cmap="gray", vmin=0, vmax=1)
        ax[0].set_title(f"GPS sampler, {args.spp} spp")
        ax[1].imshow(img_ref, cmap="gray", vmin=0, vmax=1)
        ax[1].set_title("analytic 1 - alpha(q)")
        im = ax[2].imshow((img_mc - img_ref) * 255, cmap="coolwarm", vmin=-2, vmax=2)
        ax[2].set_title("difference x255")
        fig.colorbar(im, ax=ax[2])
        for a in ax:
            a.set_xticks([]), a.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "alpha1_convergence.png"), dpi=130)
    except Exception as e:
        print("plot skipped:", e)

    with open(os.path.join(args.out, "gps_proto_validation.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
