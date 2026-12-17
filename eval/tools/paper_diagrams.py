"""[Figures] Explanatory paper figures: 1D bias profile, method sketch, scaling plot.

Usage:
    python eval/tools/paper_diagrams.py --out results/paper_figs
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, Rectangle, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLS = ["#1f5fbf", "#d1495b", "#2e9e6a", "#e0a020"]


def fig_bias_1d(out):
    """Front object = K coincident translucent layers (alpha each), defocused with a uniform lens of radius c."""
    x = np.linspace(-60, 60, 1201)
    K, alpha, half, c = 4, 0.6, 18.0, 14.0
    edge = 3.0
    layer = alpha / (1 + np.exp(-(half - np.abs(x)) / edge))
    def composite(alphas):
        T = np.ones_like(x)
        for a in alphas:
            T = T * (1 - a)
        return 1 - T
    lens = np.linspace(-c, c, 401)
    shift = lambda f, s: np.interp(x - s, x, f, left=0, right=0)
    ref = np.mean([composite([shift(layer, s)] * K) for s in lens], axis=0)
    blur = np.mean([shift(layer, s) for s in lens], axis=0)
    btc = composite([blur] * K)
    rng = np.random.default_rng(3)
    mc = np.mean([composite([shift(layer, s)] * K) for s in rng.uniform(-c, c, 256)], axis=0)
    pin = composite([layer] * K)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.5]})
    a = ax[0]
    a.set_xlim(0, 10); a.set_ylim(-3.2, 3.2); a.axis("off")
    a.plot([1, 1], [-2.2, 2.2], color="#555", lw=3); a.text(1, -2.75, "lens\n(radius A)", ha="center", fontsize=8)
    for i, xx in enumerate((3.3, 3.5, 3.7, 3.9)):
        a.add_patch(Rectangle((xx, -0.9), 0.12, 1.8, color="#7a7a7a", alpha=0.45))
    a.text(3.6, 1.25, f"{K} stacked layers\nα = {alpha} each", ha="center", fontsize=8)
    a.plot([6.5, 6.5], [-2.2, 2.2], color="#bbb", ls="--"); a.text(6.5, 2.4, "focus plane", ha="center", fontsize=8)
    a.add_patch(Rectangle((9.0, -2.4), 0.25, 4.8, color="#9ec5ee")); a.text(9.1, -2.75, "background", ha="center", fontsize=8)
    for y0 in (-2.0, 0.0, 2.0):
        a.plot([1, 6.5], [y0, 0.0], color=CLS[1], lw=0.8, alpha=0.6)
    a.text(5.0, -3.1, "one lens sample moves all layers together", ha="center", fontsize=8, color=CLS[1])
    a.set_title("(a) a defocused foreground made of stacked Gaussians", fontsize=9)

    b = ax[1]
    b.plot(x, pin, color="#999", lw=1, ls=":", label="pinhole (in focus)")
    b.plot(x, ref, color="k", lw=2.2, label="reference: average of composites  E[1 − Π(1 − αₖ)]")
    b.plot(x, btc, color=CLS[1], lw=2, label="blur-then-composite (moment matching, DOF-GS)  1 − Π(1 − E[αₖ])")
    b.plot(x, mc, color=CLS[0], lw=1.2, alpha=0.9, label="ours: one lens sample for the whole stack, averaged (256 samples) = reference", ls="--")
    b.fill_between(x, ref, btc, where=btc > ref, color=CLS[1], alpha=0.12)
    b.set_xlabel("screen position (px)"); b.set_ylabel("foreground opacity")
    b.set_ylim(0, 1.05); b.grid(alpha=0.3)
    b.legend(fontsize=7, loc="upper right", framealpha=0.9)
    b.set_title(f"(b) opacity across the defocused object (CoC radius {c:g} px): blur-then-composite is too opaque",
                fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_bias_1d.png"), dpi=200)
    plt.close(fig)
    i = np.argmin(np.abs(x - (half + 6)))
    print("fig_bias_1d: at the blurred edge ref", round(float(ref[i]), 3), "btc", round(float(btc[i]), 3))


def fig_method_overview(out):
    fig = plt.figure(figsize=(14, 4.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1.05, 1.45, 1.05], wspace=0.25)
    lens = np.array([[-0.45, -0.35], [0.4, -0.5], [-0.3, 0.45], [0.5, 0.38]])

    a = fig.add_subplot(gs[0]); a.set_aspect("equal"); a.axis("off")
    a.add_patch(Circle((0, 0), 1, fill=False, lw=2, color="#555"))
    for k in (-0.5, 0, 0.5):
        a.plot([k, k], [-1, 1], color="#ddd", lw=0.6); a.plot([-1, 1], [k, k], color="#ddd", lw=0.6)
    for s, (u, v) in enumerate(lens):
        a.add_patch(Circle((u, v), 0.09, color=CLS[s])); a.text(u + 0.12, v + 0.1, f"a{s}", fontsize=9, color=CLS[s])
    a.set_xlim(-1.3, 1.3); a.set_ylim(-1.4, 1.3)
    a.set_title("(a) R² = 4 stratified lens samples\n(or shutter times) per frame", fontsize=9)

    b = fig.add_subplot(gs[1]); b.set_aspect("equal"); b.axis("off")
    n = 6
    for i in range(n):
        for j in range(n):
            s = (i % 2) + 2 * (j % 2)
            b.add_patch(Rectangle((i, n - 1 - j), 1, 1, color=CLS[s], alpha=0.35, ec="white", lw=1))
    b.text(n / 2, -0.7, "class s = (x mod 2) + 2 (y mod 2)", ha="center", fontsize=8)
    b.set_xlim(-0.2, n + 0.2); b.set_ylim(-1.1, n + 0.2)
    b.set_title("(b) every pixel belongs to one class;\nclass s shows the pinhole image of camera a_s", fontsize=9)

    c = fig.add_subplot(gs[2]); c.set_aspect("equal"); c.axis("off")
    n = 8
    for i in range(n):
        for j in range(n):
            s = (i % 2) + 2 * (j % 2)
            c.add_patch(Rectangle((i, j), 1, 1, color=CLS[s], alpha=0.16, ec="white", lw=1))
    mu = np.array([3.6, 3.9]); g = 1.35
    xy = np.array([0.55, -0.35])
    L = np.array([[1.3, 0.0], [0.5, 1.0]])
    c.add_patch(Ellipse(mu, 3.0, 2.2, angle=25, fill=False, ls="--", color="#666", lw=1))
    c.plot(*mu, "k+", ms=8); c.text(mu[0] - 1.2, mu[1] - 1.55, "μ (centre camera)", fontsize=7)
    for s, a_s in enumerate(lens):
        m = mu + g * a_s * 1.6
        q = m + L @ xy
        px = np.floor(q).astype(int)
        own = (px[0] % 2) + 2 * (px[1] % 2) == s
        c.add_patch(Ellipse(m, 3.0, 2.2, angle=25, fill=False, color=CLS[s], lw=1.1, alpha=0.75))
        c.plot(*q, "o", color=CLS[s], ms=6, mec="k", mew=0.6)
        if own:
            c.add_patch(Rectangle(px, 1, 1, fill=False, ec=CLS[s], lw=2.5))
        c.text(q[0] + 0.15, q[1] + 0.15, "✓" if own else "×", fontsize=11, color=CLS[s] if own else "#444",
               weight="bold")
    c.set_xlim(-0.2, n + 0.2); c.set_ylim(-0.2, n + 0.2)
    c.set_title("(c) one point sample xy of a Gaussian is tried in every class:\n"
                "candidate q_s = μ_s + L·xy, kept only if its pixel is of class s\n"
                "(μ_s = μ shifted by f·a_s·(1/z_f − 1/z); ~1 kept on average)", fontsize=8.5)

    d = fig.add_subplot(gs[3]); d.set_aspect("equal"); d.axis("off")
    d.add_patch(Circle((0, 0), 1, fill=False, lw=2, color="#555"))
    rng = np.random.default_rng(1)
    phi = 0.7548776662, 0.5698402910
    for f in range(12):
        sx, sy = (f * phi[0]) % 1, (f * phi[1]) % 1
        for s in range(4):
            u = ((s % 2) + (sx + 0.3 * (s == 1))) / 2 % 1
            v = ((s // 2) + sy) / 2 % 1
            r, t = np.sqrt(u), 2 * np.pi * v
            d.add_patch(Circle((r * np.cos(t), r * np.sin(t)), 0.035 + 0.025 * (f == 0), color=CLS[s],
                               alpha=1.0 if f == 0 else 0.45))
    d.set_xlim(-1.3, 1.3); d.set_ylim(-1.4, 1.3)
    d.set_title("(d) next frames: the sample set is shifted\n(R2 sequence, golden-ratio shutter phase);\n"
                "GPS accumulation averages the frames", fontsize=8.5)
    fig.savefig(os.path.join(out, "fig_method_overview.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("fig_method_overview done")


def fig_scaling_ms(out):
    tags = ["truck", "x1", "x4", "x9", "x16"]
    coc = json.load(open(os.path.join(ROOT, "results/e4/coc_stats.json")))
    rows = {}
    for t in tags:
        for r in csv.DictReader(open(os.path.join(ROOT, f"results/e8/speed/{t}/metrics.csv"))):
            if r.get("gpu_ms_median") and r.get("status", "ok") in ("", "ok"):
                rows.setdefault((t, r["effect"], r["method"]), []).append(float(r["gpu_ms_median"]))
    med = {k: statistics.median(v) for k, v in rows.items()}
    ng = {t: coc[t]["n_gaussians"] / 1e6 for t in tags}
    order = sorted(tags, key=lambda t: ng[t])
    series = [("GPS pinhole", lambda t, e: med.get((t, e, "gps_pinhole")), "#8a8a8a", "o--"),
              ("ours (GPS + interleaved R=2)", lambda t, e: med.get((t, e, "r2")), CLS[0], "o-"),
              ("GPS + v1 moment matching", lambda t, e: med.get((t, e, "moment")), "#c8553d", "s-"),
              ("3DGS pinhole (gsplat)", lambda t, e: med.get((t, "pinhole", "gs_pinhole")), "#b0b0b0", "^--"),
              ("3DGS + DOF-GS-style CoC", lambda t, e: med.get((t, "pinhole", "dofgs")) if False else None, "#d99a1e", "D-")]
    def dofgs(t, e):
        for k, v in med.items():
            if k[0] == t and k[2] == "dofgs" and k[1] == e:
                return v
        return None
    series[4] = ("3DGS + DOF-GS-style CoC", dofgs, "#d99a1e", "D-")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, e, title in ((axes[0], "dof16", "depth of field (dof16)"), (axes[1], "mbcam48", "camera motion blur (mbcam48)")):
        for name, fn, col, mk in series:
            xs, ys = [], []
            for t in order:
                v = fn(t, e)
                if v:
                    xs.append(ng[t]); ys.append(v)
            ax.plot(xs, ys, mk, color=col, label=name, lw=2.2 if "ours" in name else 1.3)
        for t in order:
            m = coc[t]["median_over_cameras"]
            y = med.get((t, e, "r2"))
            if y:
                ax.annotate(f"{t}: CoC p95 {m['coc_p95']:.0f} px\n{y / med[(t, e, 'gps_pinhole')]:.2f}× GPS pinhole",
                            (ng[t], y), textcoords="offset points", xytext=(0, -26), fontsize=6.3, ha="center",
                            color=CLS[0])
        ax.axhline(33.3, color="#ccc", ls=":", lw=1); ax.text(2.4, 35, "30 fps", fontsize=7, color="#888")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Gaussians (millions)"); ax.set_title(title, fontsize=10); ax.grid(alpha=0.3, which="both")
        ax.set_ylim(2.5, 400)
    axes[0].set_ylabel("GPU time per frame (ms)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Per-frame time vs scene size (A100, 1920 px, 2×2 SS; GPS rows: one 1-spp frame, gsplat rows: one image)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_scaling_ms.png"), dpi=200)
    plt.close(fig)
    print("fig_scaling_ms done")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/paper_figs")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, fn in (("bias", fig_bias_1d), ("method", fig_method_overview), ("scaling", fig_scaling_ms)):
        if a.only in (None, name):
            fn(a.out)


if __name__ == "__main__":
    main()
