"""[Figures] Full-frame comparison figures of the main quality run.

Usage:
    python eval/tools/paper_figures.py runs/e8_baselines_quality --extra-run runs/e8_quality_frames \
        --out-dir results/paper_figs
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "reference"))
sys.path.insert(0, os.path.join(ROOT, "eval", "tools"))
from image_io import read_image
from ghosting_grid import load_manifest

LABEL = {"r2": "ours (R=2)", "r4": "interleaved R=4", "moment": "v1 moment matching",
         "dofgs": "DOF-GS-style CoC (3DGS)", "postdof": "post-process DoF (GPS)",
         "gps_pinhole": "GPS pinhole", "gs_pinhole": "3DGS pinhole", "default": "GPS pinhole",
         "accum64": "accum. buffer N=64"}
DEFAULT_COLS = {"dof16": ["r2@64", "r2@1024", "moment@64", "dofgs", "postdof"],
                "mbcam48": ["r2@64", "r2@1024", "moment@64", "dofgs"],
                "pinhole": ["default@64", "default@1024"]}
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def find(pairs, method, frames=None):
    c = [p for p in pairs if p["meta"].get("method", "default") == method]
    if frames is not None:
        c = [p for p in c if int(p["meta"]["frames"]) == int(frames)] or (
            c if c and all(p["meta"]["variant"] == "baseline" for p in c) else [])
    return c[0] if c else None


def down(img, k):
    if k <= 1:
        return img
    h, w = (img.shape[0] // k) * k, (img.shape[1] // k) * k
    return img[:h, :w].reshape(h // k, k, w // k, k, -1).mean(axis=(1, 3))


def psnr(a, b):
    mse = float(np.mean((np.clip(a, 0, 1) - np.clip(b, 0, 1)) ** 2))
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def figure(mans, camera, effect, cols, out, downscale=2, err_range=0.2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    pairs = [p for man in mans for p in man["pairs"]
             if int(p["meta"]["camera"]) == int(camera) and p["meta"]["effect"] == effect]
    if not pairs:
        raise SystemExit(f"no pairs for camera {camera} {effect}")
    ref = read_image(pairs[0]["ref"])[..., :3]
    crops = pairs[0].get("crops") or []
    panels = [("reference", ref)]
    for c in cols:
        m, _, fr = c.partition("@")
        p = find(pairs, m, fr or None)
        if p is None or not os.path.exists(p["test"]):
            print(f"  skip {c}: no image")
            continue
        img = read_image(p["test"])[..., :3]
        lab = LABEL.get(m, m) + (f", {fr} fr" if fr and p["meta"]["variant"] != "baseline" else "")
        panels.append((lab, img))
    n = len(panels)
    h, w = ref.shape[:2]
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 2 * 3.2 * h / w + 0.9), dpi=220,
                             gridspec_kw={"hspace": 0.12, "wspace": 0.03})
    for j, (lab, img) in enumerate(panels):
        ax = axes[0][j]
        ax.imshow(np.clip(down(img, downscale), 0, 1), interpolation="none")
        title = lab if j == 0 else f"{lab}\n{psnr(img, ref):.2f} dB"
        ax.set_title(title, fontsize=7)
        ax.axis("off")
        ax = axes[1][j]
        if j == 0:
            for cr in crops:
                x0, y0, x1, y1 = cr["rect"]
                axes[0][0].add_patch(Rectangle((x0 / downscale, y0 / downscale), (x1 - x0) / downscale,
                                               (y1 - y0) / downscale, fill=False, ec="#ffd400", lw=0.8))
                axes[0][0].text(x0 / downscale, y0 / downscale - 4, cr["name"], color="#ffd400", fontsize=4.5)
            ax.axis("off")
            ax.text(0.5, 0.5, f"signed luminance error\n(test − ref), ±{err_range}\nred = too bright / opaque",
                    ha="center", va="center", fontsize=6.5, transform=ax.transAxes)
            continue
        e = down((np.clip(img, 0, 1) - np.clip(ref, 0, 1)) @ LUMA, downscale)
        im = ax.imshow(e[..., 0] if e.ndim == 3 else e, cmap="RdBu_r", vmin=-err_range, vmax=err_range,
                       interpolation="none")
        ax.axis("off")
    fig.colorbar(im, ax=axes[1].tolist(), fraction=0.012, pad=0.01)
    fig.suptitle(f"camera {camera:03d}, {effect}", fontsize=8, y=0.995)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pil_kwargs={"quality": 92} if out.endswith(".jpg") else None)
    plt.close(fig)
    print(f"figure -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--extra-run", action="append", default=[])
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--effect", default=None)
    ap.add_argument("--cols", nargs="+", default=None)
    ap.add_argument("--downscale", type=int, default=2)
    ap.add_argument("--err-range", type=float, default=0.2)
    ap.add_argument("--out-dir", default="results/paper_figs")
    a = ap.parse_args()
    mans = [load_manifest(a.run)] + [load_manifest(r) for r in a.extra_run]
    combos = sorted({(int(p["meta"]["camera"]), p["meta"]["effect"]) for p in mans[0]["pairs"]})
    for cam, eff in combos:
        if (a.camera is not None and cam != a.camera) or (a.effect and eff != a.effect):
            continue
        cols = a.cols or DEFAULT_COLS.get(eff)
        if not cols:
            continue
        figure(mans, cam, eff, cols, os.path.join(a.out_dir, f"fullframe_c{cam:03d}_{eff}.jpg"),
               a.downscale, a.err_range)


if __name__ == "__main__":
    main()
