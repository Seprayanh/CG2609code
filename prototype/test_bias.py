"""[Analysis: bias of independent blurring] Single-Gaussian defocus experiment.

Compares the opacity mass of one defocused Gaussian rendered with moment matching,
fixed 1/255 cutoff, no alpha correction, per-point lens offsets and the exact disc.
Writes results/bias.

Usage:
    python prototype/test_bias.py --lens 2048 --out results/bias
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "reference"))

from dof_footprint import ALPHA_CUTOFF, blur_footprint, point_count_ratio
from gps_proto import (
    Gaussian2D,
    accept_mask,
    expected_coverage,
    expected_intensity,
    neg_log_transmittance,
    pixel_subsamples,
    sample_coverage,
)
from lens_sampling import disc_samples

METHODS = ["ours", "ours_fixed_cutoff", "no_alpha_corr", "per_point_offset", "exact_disc"]


def image_size(sigma, c):
    s = int(np.ceil(2 * (c + 4 * sigma) + 8))
    return max(32, ((s + 15) // 16) * 16)


def run_config(sigma, alpha, c, n_lens=2048, sub=6, seed=0, aniso=1.0):
    size = image_size(sigma * max(aniso, 1.0), c)
    cov = np.diag([sigma ** 2 * aniso ** 2, sigma ** 2])
    mean = np.array([size / 2 + 0.25, size / 2 - 0.15])
    g = Gaussian2D(mean=mean, cov=cov, alpha=alpha)
    lens = disc_samples(n_lens, "sobol", seed) * c

    X, Y = pixel_subsamples(size, size, sub)
    xc, yc = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)

    ref_gps = np.zeros((size, size))
    ref_3dgs = np.zeros((size, size))
    lam_mean = np.zeros((size, size))
    alpha_conv = np.zeros_like(X)
    for s in lens:
        gs = Gaussian2D(mean=mean + s, cov=cov, alpha=alpha)
        lam_k = expected_intensity(gs, size, size, sub=sub)
        ref_gps += 1.0 - np.exp(-lam_k)
        lam_mean += lam_k
        a_c = gs.value(xc, yc)
        a_c = np.where(a_c >= ALPHA_CUTOFF, np.minimum(a_c, 0.99), 0.0)
        ref_3dgs += a_c
        alpha_conv += gs.value(X, Y)
    ref_gps /= n_lens
    ref_3dgs /= n_lens
    lam_mean /= n_lens
    alpha_conv /= n_lens

    out = {}
    fp = blur_footprint(mean, cov, alpha, coc=c, scale_cutoff=True)
    gb = Gaussian2D(mean=fp.mean, cov=fp.cov, alpha=float(fp.alpha), cutoff=float(fp.alpha_cutoff))
    out["ours"] = expected_coverage(gb, size, size, sub=sub)
    gb_fixed = Gaussian2D(mean=fp.mean, cov=fp.cov, alpha=float(fp.alpha), cutoff=ALPHA_CUTOFF)
    out["ours_fixed_cutoff"] = expected_coverage(gb_fixed, size, size, sub=sub)
    g_noc = Gaussian2D(mean=fp.mean, cov=fp.cov, alpha=alpha, cutoff=ALPHA_CUTOFF)
    out["no_alpha_corr"] = expected_coverage(g_noc, size, size, sub=sub)
    out["per_point_offset"] = 1.0 - np.exp(-lam_mean)
    lam_ex = neg_log_transmittance(alpha_conv).mean(axis=-1)
    corner = np.zeros((size, size))
    xs0, ys0 = np.meshgrid(np.arange(size, dtype=float), np.arange(size, dtype=float))
    for s in lens:
        corner += Gaussian2D(mean=mean + s, cov=cov, alpha=alpha).value(xs0, ys0)
    corner /= n_lens
    acc_ex = accept_mask(gb, size, size, use_bounds=True, use_cutoff=False) & (corner >= float(fp.alpha_cutoff))
    out["exact_disc"] = 1.0 - np.exp(-lam_ex * acc_ex)

    analytic_mass = alpha * 2.0 * np.pi * np.sqrt(np.linalg.det(cov))
    rows = []
    for m in METHODS:
        img = out[m]
        for ref_name, ref in [("ref_gps", ref_gps), ("ref_3dgs", ref_3dgs)]:
            diff = img - ref
            support = ref > 1.0 / 255.0
            rows.append({
                "sigma": sigma, "aniso": aniso, "alpha": alpha, "c": c, "method": m, "reference": ref_name,
                "rmse": float(np.sqrt(np.mean(diff ** 2))),
                "rmse_support": float(np.sqrt(np.mean(diff[support] ** 2))) if support.any() else 0.0,
                "max_abs": float(np.abs(diff).max()),
                "mean_signed": float(diff.mean()),
                "mass_ratio": float(img.sum() / max(ref.sum(), 1e-12)),
                "mass_vs_analytic": float(img.sum() / analytic_mass),
            })
    extra = {
        "size": size,
        "alpha_b": float(fp.alpha),
        "alpha_scale": float(fp.alpha_scale),
        "point_count_ratio": float(point_count_ratio(alpha, fp.alpha_scale)),
        "ref_gps_vs_ref_3dgs_rmse": float(np.sqrt(np.mean((ref_gps - ref_3dgs) ** 2))),
        "kappa_ref_gps_mass_vs_analytic": float(ref_gps.sum() / analytic_mass),
        "kappa_ref_3dgs_mass_vs_analytic": float(ref_3dgs.sum() / analytic_mass),
    }
    images = dict(out, ref_gps=ref_gps, ref_3dgs=ref_3dgs)
    return rows, extra, images, gb


def plot_profiles(images, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    size = images["ref_gps"].shape[0]
    y = size // 2
    x = np.arange(size) + 0.5 - size / 2
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    styles = {
        "ref_gps": dict(color="k", lw=2.5, label="reference (lens avg. of pinhole GPS)"),
        "ref_3dgs": dict(color="0.55", lw=1.5, ls=":", label="reference (lens avg. 3DGS alpha)"),
        "ours": dict(color="C0", lw=1.8, label="ours (moment matched + scaled cutoff)"),
        "ours_fixed_cutoff": dict(color="C0", lw=1.0, ls="--", label="ours, fixed 1/255 cutoff"),
        "no_alpha_corr": dict(color="C3", lw=1.4, label="no alpha correction"),
        "per_point_offset": dict(color="C1", lw=1.4, label="per-point lens offset"),
        "exact_disc": dict(color="C2", lw=1.4, ls="-.", label="exact disc (Sec. 5.4)"),
    }
    for k, st in styles.items():
        ax[0].plot(x, images[k][y], **st)
        if k != "ref_gps":
            ax[1].plot(x, images[k][y] - images["ref_gps"][y], **st)
    others = [k for k in styles if k != "no_alpha_corr"]
    top = max(images[k][y].max() for k in others)
    span = max(np.abs(images[k][y] - images["ref_gps"][y]).max() for k in others if k != "ref_gps")
    ax[0].set_ylim(-0.05 * top, 1.35 * top)
    ax[1].set_ylim(-1.3 * span, 1.3 * span)
    ax[0].text(0.02, 0.95, f"no alpha correction peaks at {images['no_alpha_corr'][y].max():.2f} (off scale)",
               transform=ax[0].transAxes, fontsize=7, color="C3", va="top")
    ax[0].set_title(title)
    ax[0].set_xlabel("x offset (render-buffer px)")
    ax[0].set_ylabel("coverage (opacity)")
    ax[1].set_title("difference to reference")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xlabel("x offset (render-buffer px)")
    ax[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_point_count(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cs = np.linspace(0, 32, 129)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for sigma in [1.1, 3.0]:
        for alpha in [0.3, 0.9, 1.0]:
            r = [point_count_ratio(alpha, blur_footprint(np.zeros(2), np.eye(2) * sigma ** 2, alpha, coc=c).alpha_scale)
                 for c in cs]
            ax.plot(cs, r, label=f"sigma={sigma}, alpha={alpha}", ls="-" if sigma < 2 else "--")
    ax.set_xlabel("CoC radius c (render-buffer px)")
    ax.set_ylabel("lambda_b / lambda (expected points)")
    ax.set_title("Blur never increases the point count")
    ax.set_ylim(0.5, 1.02)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", type=int, default=2048)
    ap.add_argument("--sub", type=int, default=6)
    ap.add_argument("--out", default="results/bias")
    ap.add_argument("--mc-spp", type=int, default=20000, help="spp of the Monte-Carlo cross-check")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sigmas = [1.1, 3.0]
    alphas = [0.5, 0.9, 1.0]
    cs = [4, 8, 16]
    configs = [(s_, a_, c_) for s_ in sigmas for a_ in alphas for c_ in cs]
    configs += [(1.1, 0.2, 32), (1.1, 1.0, 32)]
    if args.quick:
        configs = [(1.1, 0.9, 8), (1.1, 1.0, 8), (1.1, 0.2, 32)]

    all_rows, extras = [], {}
    t0 = time.time()
    for (sigma, alpha, c) in configs:
        rows, extra, images, gb = run_config(sigma, alpha, c, n_lens=args.lens, sub=args.sub)
        all_rows += rows
        key = f"sigma{sigma}_alpha{alpha}_c{c}"
        extras[key] = extra
        print(f"{key}: " + ", ".join(
            f"{r['method']}={r['rmse']:.4f}" for r in rows if r["reference"] == "ref_gps"),
            f" ({time.time() - t0:.0f}s)")
        if (sigma, alpha, c) in [(1.1, 1.0, 8), (3.0, 0.9, 8), (1.1, 0.5, 16), (3.0, 1.0, 16), (1.1, 0.2, 32)]:
            plot_profiles(images, f"sigma={sigma}, alpha={alpha}, c={c}",
                          os.path.join(args.out, f"profiles_{key}.png"))
    rows, extra, images, _ = run_config(1.5, 0.9, 8, n_lens=args.lens, sub=args.sub, aniso=3.0)
    all_rows += rows
    extras["aniso3_sigma1.5_alpha0.9_c8"] = extra

    rows_mc, _, images_mc, gb = run_config(1.1, 0.9, 8, n_lens=256, sub=args.sub)
    rng = np.random.default_rng(7)
    size = images_mc["ours"].shape[0]
    mc = sample_coverage(rng, gb, size, size, args.mc_spp)
    an = images_mc["ours"]
    std = np.sqrt(np.maximum(an * (1 - an), 1e-12) / args.mc_spp)
    mc_check = {"max_z": float((np.abs(mc - an) / np.maximum(std, 1.0 / args.mc_spp)).max()),
                "max_abs": float(np.abs(mc - an).max()), "spp": args.mc_spp}
    print("MC cross-check (sampler vs analytic, blurred Gaussian):", mc_check)

    with open(os.path.join(args.out, "bias_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    cfgs = sorted({(r["sigma"], r["aniso"], r["alpha"], r["c"]) for r in all_rows})
    sel_all = {cfg: {r["method"]: r for r in all_rows
                     if (r["sigma"], r["aniso"], r["alpha"], r["c"]) == cfg and r["reference"] == "ref_gps"}
               for cfg in cfgs}

    def table(metric, fmt, best_fn=None, note=""):
        lines = ["| sigma | alpha | c | " + " | ".join(METHODS) + " |",
                 "|---|---|---|" + "---|" * len(METHODS)]
        for cfg in cfgs:
            sel = sel_all[cfg]
            best = best_fn(sel) if best_fn else None
            label = f"{cfg[0]}" + (f" (aniso {cfg[1]})" if cfg[1] != 1.0 else "")
            lines.append(f"| {label} | {cfg[2]} | {cfg[3]} | " + " | ".join(
                (f"**{fmt(sel[m][metric])}**" if m == best else fmt(sel[m][metric])) for m in METHODS) + " |")
        return note + "\n\n" + "\n".join(lines) + "\n"

    three = ["ours", "no_alpha_corr", "per_point_offset"]
    md = table("rmse", lambda v: f"{v:.4f}", lambda sel: min(three, key=lambda m: sel[m]["rmse"]),
               "### RMSE of converged coverage vs. ref_gps (whole image; bold = best of ours / no_alpha_corr / per_point_offset)")
    md += "\n" + table("mass_ratio", lambda v: f"{v:.3f}", None,
                        "### Opacity mass ratio sum(method) / sum(ref_gps)")
    md += "\n" + table("mass_vs_analytic", lambda v: f"{v:.3f}", None,
                        "### Opacity mass ratio sum(method) / (alpha * 2 pi sqrt|Sigma|)  (1.000 = conserves the "
                        "Gaussian's opacity mass; the pinhole references themselves deviate by the factor kappa in "
                        "summary.json because GPS integrates -ln(1-alpha) over each pixel)")
    with open(os.path.join(args.out, "bias_table.md"), "w") as f:
        f.write(md)
    print(md)

    ppo = [r for r in all_rows if r["method"] == "per_point_offset" and r["reference"] == "ref_gps"
           and r["alpha"] == 1.0 and r["c"] == 8]
    ours_rows = [sel_all[c]["ours"] for c in cfgs]
    crit = {
        "A_ours_mass_unbiased_within_3pct": all(abs(r["mass_vs_analytic"] - 1) < 0.03 for r in ours_rows),
        "B_per_point_offset_too_opaque_alpha1_c8": all(r["mean_signed"] > 0 and r["mass_ratio"] > 1.02 for r in ppo),
        "C_ours_beats_no_alpha_corr_everywhere": all(sel_all[c]["ours"]["rmse"] < sel_all[c]["no_alpha_corr"]["rmse"] for c in cfgs),
        "E_mc_cross_check": mc_check["max_z"] < 5.5,
    }
    info = {
        "original_criterion_ours_lowest_rmse_all_configs": all(
            min(three, key=lambda m: sel_all[c][m]["rmse"]) == "ours" for c in cfgs),
        "configs_where_per_point_offset_has_lower_rmse": [
            list(c) for c in cfgs if sel_all[c]["per_point_offset"]["rmse"] < sel_all[c]["ours"]["rmse"]],
        "D_exact_disc_lowest_rmse_all_configs": all(
            min(METHODS, key=lambda m: sel_all[c][m]["rmse"]) == "exact_disc" for c in cfgs),
    }
    summary = {
        "T3_pass": bool(all(crit.values())),
        "criteria": crit,
        "info": info,
        "per_point_offset_alpha1_c8": ppo,
        "mc_cross_check": mc_check,
        "extras": extras,
        "seconds": time.time() - t0,
        "n_lens": args.lens,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    plot_point_count(os.path.join(args.out, "point_count_ratio.png"))
    print("T3", "PASS" if summary["T3_pass"] else "FAIL")
    print(json.dumps({"criteria": crit, "info": info}, indent=1))
    return 0 if summary["T3_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
