"""[Evaluation tool] Side-by-side demo sheets: 3DGS, GPS, DOF-GS-style, SCPS, reference.

Usage:
    python eval/tools/demo_sheet.py runs/demo_samples_bicycle runs/demo_samples_truck --out results/demo
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "reference"))
from image_io import read_image

COLS = [("gs_pinhole", "3DGS pinhole"), ("gps_pinhole", "GPS pinhole"), ("dofgs", "3DGS + DOF-GS-style"),
        ("r2", "ours (GPS + interleaved)"), ("ref", "reference (3DGS accumulation)")]
EFFECT_LABEL = {"dof_mid": "depth of field, focus at median depth", "dof_near": "depth of field, near focus",
                "dof_far": "depth of field, far focus", "mbcam48": "camera motion blur", "mbobj32": "object motion blur"}


def load(run):
    man = json.load(open(os.path.join(run, "manifest.json")))
    tag = os.path.basename(os.path.normpath(run)).replace("demo_samples_", "")
    combos = {}
    for p in man["pairs"]:
        m = p["meta"]
        if m["effect"] == "pinhole":
            continue
        key = (tag, int(m["camera"]), m["effect"])
        d = combos.setdefault(key, {"ref": p["ref"]})
        meth = m.get("method", "default")
        if meth in ("gs_pinhole", "gps_pinhole", "dofgs", "r2"):
            if meth not in d or int(m.get("frames") or 1) >= d.get(meth + "_frames", 0):
                d[meth] = p["test"]; d[meth + "_frames"] = int(m.get("frames") or 1)
    return combos


def psnr(a, b):
    return 10 * np.log10(1.0 / max(float(np.mean((a - b) ** 2)), 1e-12))


def to8(img):
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def zoom_window(err, h, w, frac=0.28):
    from scipy.ndimage import uniform_filter
    zh, zw = int(h * frac), int(w * frac)
    e = uniform_filter(err, (zh, zw))
    e[: zh // 2, :] = e[-zh // 2:, :] = 0
    e[:, : zw // 2] = e[:, -zw // 2:] = 0
    y, x = np.unravel_index(np.argmax(e), e.shape)
    return max(0, y - zh // 2), max(0, x - zw // 2), zh, zw


def sheet(key, d, out_dir):
    from PIL import Image, ImageDraw
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    imgs = {c: np.clip(read_image(d[c])[..., :3], 0, 1) for c, _ in COLS if c in d}
    ref = imgs["ref"]
    h, w = ref.shape[:2]
    err = np.abs(imgs.get("dofgs", imgs.get("gps_pinhole")) - ref).mean(-1)
    y0, x0, zh, zw = zoom_window(err, h, w)
    tag, cam, eff = key
    name = f"{tag}_c{cam:03d}_{eff}"
    os.makedirs(os.path.join(out_dir, "full", name), exist_ok=True)
    for c, _ in COLS:
        if c in imgs:
            Image.fromarray(to8(imgs[c])).save(os.path.join(out_dir, "full", name, f"{c}.jpg"), quality=92)
    cols = [(c, lab) for c, lab in COLS if c in imgs]
    fig, ax = plt.subplots(2, len(cols), figsize=(3.3 * len(cols), 2 * 3.3 * h / w + 0.8), dpi=200,
                           gridspec_kw={"hspace": 0.08, "wspace": 0.02})
    for j, (c, lab) in enumerate(cols):
        im = imgs[c]
        sub = "" if c == "ref" else f"\n{psnr(im, ref):.2f} dB"
        if c == "r2":
            lab += f", {d['r2_frames']} fr"
        ax[0][j].imshow(im[::2, ::2]); ax[0][j].set_title(lab + sub, fontsize=7); ax[0][j].axis("off")
        ax[0][j].add_patch(Rectangle((x0 / 2, y0 / 2), zw / 2, zh / 2, fill=False, ec="#ffd400", lw=0.9))
        ax[1][j].imshow(im[y0:y0 + zh, x0:x0 + zw], interpolation="nearest"); ax[1][j].axis("off")
    fig.suptitle(f"{tag}, camera {cam}, {EFFECT_LABEL.get(eff, eff)}", fontsize=8, y=0.995)
    p = os.path.join(out_dir, f"sheet_{name}.jpg")
    fig.savefig(p, bbox_inches="tight", pil_kwargs={"quality": 90})
    plt.close(fig)
    return p, {c: (psnr(imgs[c], ref) if c != "ref" else None) for c, _ in cols}


def gallery(picks, combos, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(picks)
    fig, ax = plt.subplots(n, 4, figsize=(13, 2.25 * n), dpi=150, gridspec_kw={"hspace": 0.18, "wspace": 0.02})
    for i, key in enumerate(picks):
        d = combos[key]
        ref = np.clip(read_image(d["ref"])[..., :3], 0, 1)
        for j, (c, lab) in enumerate((("gs_pinhole", "3DGS pinhole"), ("dofgs", "3DGS + DOF-GS-style"),
                                      ("r2", f"ours ({d.get('r2_frames', '')} fr)"), ("ref", "reference"))):
            a = ax[i][j]
            if c in d:
                im = ref if c == "ref" else np.clip(read_image(d[c])[..., :3], 0, 1)
                a.imshow(im[::3, ::3])
                t = lab if c in ("ref", "gs_pinhole") else f"{lab}  {psnr(im, ref):.1f} dB"
                a.set_title(t, fontsize=7)
            a.axis("off")
        ax[i][0].text(-0.02, 0.5, f"{key[0]} c{key[1]}\n{EFFECT_LABEL.get(key[2], key[2])}", transform=ax[i][0].transAxes,
                      ha="right", va="center", fontsize=7, rotation=90)
    fig.savefig(out, bbox_inches="tight", pil_kwargs={"quality": 88})
    plt.close(fig)


def teaser(combos, scene, cam, out, zoom_effect="dof_far"):
    """Fig. 1: pinhole 3DGS and ours under three effects (top), DOF-GS-style / ours / reference zoomed (bottom)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    rd = lambda p: np.clip(read_image(p)[..., :3], 0, 1)
    z = combos[(scene, cam, zoom_effect)]
    ref = rd(z["ref"]); dg = rd(z["dofgs"]); ours = rd(z["r2"])
    h, w = ref.shape[:2]
    y0, x0, zh, zw = zoom_window(np.abs(dg - ref).mean(-1), h, w, frac=0.30)
    top = [("3DGS (pinhole)", rd(z["gs_pinhole"]), False)]
    for eff, lab in (("dof_near", "ours: near focus"), ("dof_far", "ours: far focus"), ("mbcam48", "ours: camera motion blur")):
        top.append((lab, rd(combos[(scene, cam, eff)]["r2"]), eff == zoom_effect))
    fig = plt.figure(figsize=(16, 7.2), dpi=200)
    gs = fig.add_gridspec(2, 12, height_ratios=[1, 1.02], hspace=0.12, wspace=0.05)
    for j, (lab, im, box) in enumerate(top):
        a = fig.add_subplot(gs[0, 3 * j:3 * j + 3]); a.imshow(im[::2, ::2]); a.set_title(lab, fontsize=10); a.axis("off")
        if box:
            a.add_patch(Rectangle((x0 / 2, y0 / 2), zw / 2, zh / 2, fill=False, ec="#ffd400", lw=1.5))
    for j, (lab, im) in enumerate((("DOF-GS-style per-Gaussian blur", dg), ("ours (interleaved sampling)", ours),
                                   ("reference (accumulation buffer)", ref))):
        a = fig.add_subplot(gs[1, 4 * j:4 * j + 4]); a.imshow(im[y0:y0 + zh, x0:x0 + zw]); a.axis("off")
        a.set_title(lab + ("" if im is ref else f"   {psnr(im, ref):.1f} dB (full frame)"), fontsize=10)
    fig.savefig(out, bbox_inches="tight", pil_kwargs={"quality": 92})
    plt.close(fig)
    print("teaser ->", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results/demo")
    ap.add_argument("--pick", nargs="*", default=[], help="scene:camera:effect for the gallery (and the only sheets made)")
    ap.add_argument("--teaser", default=None, help="scene:camera -> <out>/fig_teaser.jpg (Fig. 1) and nothing else")
    a = ap.parse_args()
    combos = {}
    for r in a.runs:
        combos.update(load(r))
    if a.teaser:
        sc, cam = a.teaser.split(":")
        os.makedirs(a.out, exist_ok=True)
        teaser(combos, sc, int(cam), os.path.join(a.out, "fig_teaser.jpg"))
        return
    picks = [(s, int(c), e) for s, c, e in (p.split(":") for p in a.pick)] or sorted(combos)
    os.makedirs(a.out, exist_ok=True)
    table = ["| sample | 3DGS pinhole | GPS pinhole | DOF-GS-style | ours | (PSNR vs reference, dB) |", "|---|---|---|---|---|---|"]
    for key in picks:
        p, ps = sheet(key, combos[key], a.out)
        f = lambda c: f"{ps[c]:.2f}" if ps.get(c) is not None else "—"
        table.append(f"| {key[0]} c{key[1]} {key[2]} | {f('gs_pinhole')} | {f('gps_pinhole')} | {f('dofgs')} | **{f('r2')}** | |")
        print("sheet ->", p)
    gallery(picks, combos, os.path.join(a.out, "gallery.jpg"))
    open(os.path.join(a.out, "psnr.md"), "w", encoding="utf-8").write("\n".join(table) + "\n")
    print("gallery ->", os.path.join(a.out, "gallery.jpg"))


if __name__ == "__main__":
    main()
