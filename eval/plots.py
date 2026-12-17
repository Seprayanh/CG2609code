"""[Evaluation] Plots and tables for the report, including the main comparison table.

Usage:
    python eval/plots.py curves  runs/<run>/metrics.csv --out runs/<run>/plots
    python eval/plots.py methods runs/<run>/metrics.csv --out runs/<run>/plots
    python eval/plots.py crops   runs/<run>/metrics_crops.csv --out runs/<run>/plots
    python eval/plots.py scaling runs/scaling_* --out results/scaling
    python eval/plots.py e8_table --quality runs/e8_baselines_quality \
        --speed runs/e8_baselines_x1 ... runs/e8_baselines_truck --out results/e8
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "reference"))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


# ------------------------------------------------------------------------------
# Per-run curves: PSNR vs. samples, frame time, stage timings
# ------------------------------------------------------------------------------
def curves(csv_path, out):
    plt = _plt()
    os.makedirs(out, exist_ok=True)
    rows = [r for r in read_rows(csv_path) if r.get("psnr") not in (None, "")]
    if not rows:
        print("curves: no image rows")
        return
    multi = len({r.get("method") or "default" for r in rows}) > 1

    def series(r):
        return f"{r['variant']}/{r.get('method') or 'default'}" if multi else r["variant"]
    g = defaultdict(list)
    for r in rows:
        g[(r["effect"], series(r), int(r["spp"]))].append(r)
    effects = sorted({k[0] for k in g})
    variants = sorted({k[1] for k in g})
    plain = sorted({r["variant"] for r in rows})
    base = "ours" if "ours" in plain else plain[0]
    base_series = [v for v in variants if v == base or v.startswith(base + "/")]
    base_var = base_series[0]

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for e in effects:
        for bs in base_series:
            spps = sorted({k[2] for k in g if k[0] == e and k[1] == bs})
            if not spps:
                continue
            ys = [np.nanmean([fnum(r["psnr"]) for r in g[(e, bs, s)]]) for s in spps]
            ax.plot(spps, ys, marker="o", label=e if len(base_series) == 1 else f"{e} {bs.split('/', 1)[-1]}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("samples per pixel (progressive frames x spp)")
    ax.set_ylabel("PSNR vs reference (dB)")
    ax.set_title(f"Convergence ({base})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "psnr_vs_spp.png"), dpi=150)
    plt.close(fig)

    top = max(k[2] for k in g)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    w = 0.8 / max(len(variants), 1)
    for i, v in enumerate(variants):
        ys = [np.nanmean([fnum(r.get("gpu_ms_median")) for r in g.get((e, v, top), [])] or [np.nan]) for e in effects]
        ax.bar(np.arange(len(effects)) + i * w, ys, w, label=v)
    ax.set_xticks(np.arange(len(effects)) + 0.4 - w / 2, effects, rotation=20, fontsize=8)
    ax.set_ylabel("GPU frame time (ms, median)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "frame_time.png"), dpi=150)
    plt.close(fig)

    stages = ["preprocess", "distribute", "splat", "resolve"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bottom = np.zeros(len(effects))
    for s in stages:
        ys = np.array([np.nanmean([fnum(r.get(f"stage_{s}_ms")) for r in g.get((e, base_var, top), [])] or [np.nan])
                       for e in effects])
        ax.bar(effects, np.nan_to_num(ys), bottom=bottom, label=s)
        bottom += np.nan_to_num(ys)
    ax.set_ylabel("GPU time per frame (ms)")
    ax.set_title(f"Stage breakdown ({base_var}, {top} spp)")
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "stages.png"), dpi=150)
    plt.close(fig)

    if len(variants) > 1:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        for i, v in enumerate(variants):
            ys = [np.nanmean([fnum(r["psnr"]) for r in g.get((e, v, top), [])] or [np.nan]) for e in effects]
            ax.bar(np.arange(len(effects)) + i * w, ys, w, label=v)
        ax.set_xticks(np.arange(len(effects)) + 0.4 - w / 2, effects, rotation=20, fontsize=8)
        ax.set_ylabel(f"PSNR at {top} spp (dB)")
        ax.set_title("Ablations")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "ablation.png"), dpi=150)
        plt.close(fig)
    print(f"plots -> {out}")


SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
METHOD_ORDER = ["r1", "r2", "r4", "moment", "dofgs", "default"]
INK, MUTED = "#0b0b0b", "#52514e"


def method_style(name, known):
    order = [m for m in METHOD_ORDER if m in known] + sorted(m for m in known if m not in METHOD_ORDER)
    i = (METHOD_ORDER.index(name) if name in METHOD_ORDER else len(METHOD_ORDER) + order.index(name)) % len(SERIES)
    return {"color": SERIES[i], "marker": MARKERS[i]}


def method_label(name, rows=()):
    kind = next((r.get("method_kind") for r in rows if r.get("method") == name and r.get("method_kind")), "")
    R = next((r.get("interleave") for r in rows if r.get("method") == name and r.get("interleave")), "")
    if kind == "interleaved" and R:
        return f"interleaved R={R}"
    if kind == "moment":
        return "moment (v1)"
    if kind == "baseline":
        return f"{name} (baseline)"
    return name


def _sorted_methods(ms):
    return [m for m in METHOD_ORDER if m in ms] + sorted(m for m in ms if m not in METHOD_ORDER)


def _style_axes(ax):
    ax.grid(alpha=0.25, color=MUTED, linewidth=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=7)


def _mean_by(rows, keyf, val):
    g = defaultdict(list)
    for r in rows:
        g[keyf(r)].append(fnum(r.get(val)))
    return {k: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan") for k, v in g.items()}


# ------------------------------------------------------------------------------
# Method comparison and foreground crop bias
# ------------------------------------------------------------------------------
def methods_plots(csv_path, out, variant=None, ablation_frames=(4, 64), psnr_target=35.0, time_limit=1.15):
    plt = _plt()
    os.makedirs(out, exist_ok=True)
    rows = read_rows(csv_path)
    for r in rows:
        r["method"] = r.get("method") or "default"
    variants = sorted({r["variant"] for r in rows if r["variant"] != "baseline"})
    var = variant or ("ours" if "ours" in variants else variants[0])
    rows = [r for r in rows if r["variant"] in (var, "baseline")]
    effects = sorted({r["effect"] for r in rows if r["effect"] != "pinhole"})
    methods = _sorted_methods({r["method"] for r in rows if r["effect"] != "pinhole"})
    psnr = _mean_by(rows, lambda r: (r["effect"], r["method"], int(r["frames"])), "psnr")
    ms = _mean_by(rows, lambda r: (r["effect"], r["method"], int(r["frames"])), "gpu_ms_median")
    written = []

    nc = min(3, max(1, len(effects)))
    nr = (len(effects) + nc - 1) // nc
    fig, axs = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.7 * nr), squeeze=False, sharey=True)
    for ax, e in zip(axs.flat, effects):
        for m in methods:
            fr = sorted(k[2] for k in psnr if k[0] == e and k[1] == m)
            if len(fr) < 2:
                continue
            st = method_style(m, methods)
            ax.plot(fr, [psnr[(e, m, f)] for f in fr], color=st["color"], marker=st["marker"], markersize=4,
                    linewidth=1.5, label=method_label(m, rows))
        pf = sorted(k[2] for k in psnr if k[0] == "pinhole")
        if pf:
            ax.plot(pf, [psnr[("pinhole", "default", f)] for f in pf if ("pinhole", "default", f) in psnr],
                    color=MUTED, linestyle="--", linewidth=1, label="pinhole")
        ax.axhline(psnr_target, color=MUTED, linewidth=0.6, linestyle=":")
        ax.set_xscale("log", base=2)
        ax.set_title(e, fontsize=9, color=INK)
        ax.set_xlabel("frames", fontsize=8, color=MUTED)
        _style_axes(ax)
    for ax in axs.flat[len(effects):]:
        ax.axis("off")
    for ax in axs[:, 0]:
        ax.set_ylabel("PSNR vs reference (dB)", fontsize=8, color=MUTED)
    h, lab = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 6), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    p = os.path.join(out, "psnr_vs_frames_by_method.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    fr_avail = sorted({k[2] for k in psnr})
    panels = [f for f in ablation_frames if f in fr_avail] or fr_avail[-1:]
    fig, axs = plt.subplots(1, len(panels), figsize=(max(5.0, 0.9 * len(effects) + 2) * len(panels) / 1.4, 3.4),
                            squeeze=False, sharey=True)
    bm = [m for m in methods if any((e, m, panels[0]) in psnr for e in effects)] or methods
    w = 0.8 / max(len(bm), 1)
    x = np.arange(len(effects))
    for ax, f in zip(axs[0], panels):
        for i, m in enumerate(bm):
            st = method_style(m, methods)
            ys = [psnr.get((e, m, f), np.nan) for e in effects]
            ax.bar(x + (i - (len(bm) - 1) / 2) * w, ys, w * 0.9, color=st["color"], label=method_label(m, rows))
        ax.axhline(psnr_target, color=MUTED, linewidth=0.6, linestyle=":")
        ax.set_xticks(x, effects, fontsize=7, rotation=20)
        ax.set_title(f"{f} frames", fontsize=9, color=INK)
        _style_axes(ax)
    vals = [psnr.get((e, m, f), np.nan) for e in effects for m in bm for f in panels] + [psnr_target]
    axs[0, 0].set_ylim(max(0.0, np.floor(np.nanmin(vals)) - 3), np.ceil(np.nanmax(vals)) + 1)
    axs[0, 0].set_ylabel("PSNR vs reference (dB)", fontsize=8, color=MUTED)
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 6), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    p = os.path.join(out, "r_ablation.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    top = fr_avail[-1]
    pin = ms.get(("pinhole", "default", top))
    if pin and pin == pin:
        fig, ax = plt.subplots(figsize=(max(5.0, 0.9 * len(effects) + 2), 3.2))
        for i, m in enumerate(bm):
            st = method_style(m, methods)
            ys = [ms.get((e, m, top), np.nan) / pin for e in effects]
            ax.bar(x + (i - (len(bm) - 1) / 2) * w, ys, w * 0.9, color=st["color"], label=method_label(m, rows))
        ax.axhline(1.0, color=MUTED, linewidth=0.8)
        ax.axhline(time_limit, color=MUTED, linewidth=0.6, linestyle=":")
        ax.set_xticks(x, effects, fontsize=7, rotation=20)
        ax.set_ylabel(f"GPU time / pinhole ({top} frames)", fontsize=8, color=MUTED)
        _style_axes(ax)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        p = os.path.join(out, "time_ratio_by_method.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)
    print("methods plots ->", ", ".join(os.path.basename(p) for p in written))
    return written


def crops_plots(crops_csv, out, frames=None):
    plt = _plt()
    os.makedirs(out, exist_ok=True)
    rows = read_rows(crops_csv)
    for r in rows:
        r["method"] = r.get("method") or "default"
    methods = _sorted_methods({r["method"] for r in rows})
    groups = sorted({(r["effect"], r["crop"]) for r in rows})
    sel = {}
    for m in methods:
        fr = sorted({int(r["frames"]) for r in rows if r["method"] == m})
        sel[m] = frames if (frames in fr) else fr[-1]
    rs = [r for r in rows if int(r["frames"]) == sel[r["method"]]]
    bias = _mean_by(rs, lambda r: (r["effect"], r["crop"], r["method"]), "bias")
    rmse = _mean_by(rs, lambda r: (r["effect"], r["crop"], r["method"]), "rmse")
    lumb = _mean_by(rs, lambda r: (r["effect"], r["crop"], r["method"]), "lum_bias")
    x = np.arange(len(groups))
    w = 0.8 / max(len(methods), 1)
    fig, axs = plt.subplots(1, 3, figsize=(max(9.0, 1.3 * len(groups) * 3), 3.4))
    for ax, (d, title) in zip(axs, [(bias, "signed bias  mean(test - ref)"), (rmse, "RMSE"),
                                    (lumb, "luminance bias (opacity-mass proxy)")]):
        for i, m in enumerate(methods):
            st = method_style(m, methods)
            ys = [d.get((e, c, m), np.nan) for e, c in groups]
            ax.bar(x + (i - (len(methods) - 1) / 2) * w, ys, w * 0.9, color=st["color"],
                   label=f"{method_label(m, rows)} ({sel[m]} fr)")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(x, [f"{e}\n{c}" for e, c in groups], fontsize=7)
        ax.set_title(title, fontsize=9, color=INK)
        _style_axes(ax)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 5), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    p = os.path.join(out, "crop_bias.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    with open(os.path.join(out, "crop_bias.json"), "w") as f:
        json.dump([{"effect": e, "crop": c, "method": m, "frames": sel[m], "bias": bias.get((e, c, m)),
                    "rmse": rmse.get((e, c, m)), "lum_bias": lumb.get((e, c, m))}
                   for e, c in groups for m in methods if (e, c, m) in bias], f, indent=1)
    print(f"crop plots -> {p}")
    return p


# ------------------------------------------------------------------------------
# Scaling study: frame time vs. number of Gaussians
# ------------------------------------------------------------------------------
def ply_count(path):
    from ply_io import _parse_header, resolve_model_path
    if os.path.isdir(path):
        path = resolve_model_path(path)
    with open(path, "rb") as f:
        return _parse_header(f)[1]


def _series_key(meta):
    m = meta.get("method")
    if m is None:
        return meta["effect"] + "/" + meta["variant"]
    if meta["effect"] == "pinhole" and m == "default":
        return "pinhole" + ("" if meta["variant"] == "ours" else "/" + meta["variant"])
    return meta["effect"] + "/" + m + ("" if meta["variant"] == "ours" else "/" + meta["variant"])


def scaling(run_dirs, out):
    plt = _plt()
    os.makedirs(out, exist_ok=True)
    pts = defaultdict(list)
    for d in run_dirs:
        for man_path in glob.glob(os.path.join(d, "manifest.json")):
            with open(man_path) as f:
                man = json.load(f)
            n = ply_count(man["scene"]["model_path"])
            by_eff = defaultdict(list)
            for p in man["pairs"]:
                j = os.path.splitext(p["test"])[0] + ".json"
                if os.path.exists(j) and p["meta"].get("variant") != "baseline":
                    with open(j) as f:
                        by_eff[_series_key(p["meta"])].append(json.load(f)["gpu_ms_median"])
            for e, v in by_eff.items():
                pts[e].append((n, float(np.median(v))))
    keys = sorted(pts)
    methods = sorted({k.split("/")[1] for k in keys if "/" in k})
    effects = sorted({k.split("/")[0] for k in keys})
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for k in keys:
        v = sorted(pts[k])
        parts = k.split("/")
        if parts[0] == "pinhole":
            sty = {"color": MUTED, "marker": "o", "linestyle": "--"}
        else:
            st = method_style(parts[1], methods) if len(parts) > 1 else {"color": SERIES[0], "marker": "o"}
            ls = ["-", "-.", ":", (0, (5, 1))][effects.index(parts[0]) % 4]
            sty = {"color": st["color"], "marker": st["marker"], "linestyle": ls}
        ax.plot([x for x, _ in v], [y for _, y in v], markersize=4, linewidth=1.5, label=k, **sty)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of Gaussians")
    ax.set_ylabel("GPU frame time (ms)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "scaling.png"), dpi=150)
    plt.close(fig)
    pin_key = next((k for k in keys if k == "pinhole"), None) or next((k for k in keys if k.startswith("pinhole")), None)
    ratios = {}
    if pin_key:
        pin = dict(pts[pin_key])
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for k in keys:
            if k.startswith("pinhole"):
                continue
            v = sorted((n, ms / pin[n]) for n, ms in pts[k] if n in pin)
            ratios[k] = v
            parts = k.split("/")
            st = method_style(parts[1], methods) if len(parts) > 1 else {"color": SERIES[0], "marker": "o"}
            ls = ["-", "-.", ":", (0, (5, 1))][effects.index(parts[0]) % 4]
            ax.plot([x for x, _ in v], [y for _, y in v], color=st["color"], marker=st["marker"], linestyle=ls,
                    markersize=4, linewidth=1.5, label=k)
        ax.axhline(1.0, color=MUTED, linewidth=0.8)
        ax.axhline(1.15, color=MUTED, linewidth=0.6, linestyle=":")
        ax.set_xscale("log")
        ax.set_xlabel("number of Gaussians")
        ax.set_ylabel(f"GPU time / {pin_key}")
        _style_axes(ax)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "scaling_ratio.png"), dpi=150)
        plt.close(fig)
    with open(os.path.join(out, "scaling.json"), "w") as f:
        json.dump(pts, f, indent=1)
    if ratios:
        with open(os.path.join(out, "scaling_ratio.json"), "w") as f:
            json.dump(ratios, f, indent=1)
    print(f"scaling -> {out}")


E8_ROWS = [
    ("gs_pinhole", "3DGS pinhole (gsplat)", ""),
    ("gps_pinhole", "GPS pinhole", ""),
    ("accum16", "3DGS accumulation buffer N=16", "ref"),
    ("accum64", "3DGS accumulation buffer N=64", "ref"),
    ("dofgs", "3DGS + DOF-GS-style CoC", ""),
    ("postdof", "GPS + post-process DoF", "dof_only"),
    ("moment", "GPS + v1 moment matching", ""),
    ("r2", "GPS + interleaved R=2 (ours)", ""),
    ("r4", "GPS + interleaved R=4", ""),
]
E8_STYLE = {
    "gs_pinhole": {"color": MUTED, "marker": "o", "linestyle": ":"},
    "gps_pinhole": {"color": "#9a9893", "marker": "s", "linestyle": "--"},
    "accum16": {"color": SERIES[6], "marker": "^", "linestyle": "-"},
    "accum64": {"color": SERIES[7], "marker": "v", "linestyle": "-"},
    "dofgs": {"color": SERIES[4], "marker": "D", "linestyle": "-"},
    "postdof": {"color": SERIES[5], "marker": "P", "linestyle": "-"},
    "moment": {"color": SERIES[3], "marker": "s", "linestyle": "-"},
    "r2": {"color": SERIES[1], "marker": "o", "linestyle": "-"},
    "r4": {"color": SERIES[2], "marker": "X", "linestyle": "-"},
}
GPS_KINDS = ("pinhole", "moment", "interleaved", "")
E8_QUALITY = ("psnr", "ssim", "lpips", "flip")


# ------------------------------------------------------------------------------
# Main comparison table (E8) and its figure
# ------------------------------------------------------------------------------
def _read_run_csv(d, fn="metrics.csv"):
    p = d if d.endswith(".csv") else os.path.join(d, fn)
    return read_rows(p) if os.path.exists(p) else []


def _speed_tag(spec):
    """'TAG=dir' or a run dir whose basename ends in _<tag> (e8_baselines_x4 -> x4)."""
    if "=" in spec and not os.path.exists(spec):
        t, d = spec.split("=", 1)
        return t, d
    return os.path.basename(os.path.normpath(spec)).rsplit("_", 1)[-1], spec


def _fmt_n(n):
    n = fnum(n)
    return "?" if n != n else (f"{n / 1e6:.1f}M" if n >= 1e5 else f"{int(n)}")


def e8_collect(quality_dirs, speed_specs, frames=64, effects=("dof16", "mbcam48"),
               speed_effects=("pinhole", "dof16", "mbcam48")):
    q = [r for d in quality_dirs for r in _read_run_csv(d) if r.get("psnr") not in (None, "")]
    cr = [r for d in quality_dirs for r in _read_run_csv(d, "metrics_crops.csv")]
    for r in q + cr:
        r["method"] = r.get("method") or "default"

    def pick_frames(rows):
        """GPS methods at `frames` (else their largest count); baselines have one image."""
        out = []
        by = defaultdict(list)
        for r in rows:
            by[(r["method"], r["effect"])].append(r)
        for (m, e), rs in by.items():
            if rs[0].get("variant") == "baseline":
                out += rs
                continue
            fr = sorted({int(r["frames"]) for r in rs})
            f = frames if frames in fr else fr[-1]
            out += [r for r in rs if int(r["frames"]) == f]
        return out
    q, cr = pick_frames(q), pick_frames(cr)
    quality = {}
    for (m, e), rs in _group(q, lambda r: (r["method"], r["effect"])).items():
        rec = {k: float(np.nanmean([fnum(r.get(k)) for r in rs])) if any(r.get(k) not in (None, "") for r in rs)
               else float("nan") for k in E8_QUALITY}
        rec.update({"n": len(rs), "frames": sorted({int(r["frames"]) for r in rs}),
                    "variant": rs[0].get("variant", "")})
        quality[(m, e)] = rec
    crops = {k: float(np.nanmean([fnum(r["bias"]) for r in rs]))
             for k, rs in _group(cr, lambda r: (r["method"], r["effect"], r["crop"])).items()}
    crop_names = []
    for r in cr:
        if r["crop"] not in crop_names:
            crop_names.append(r["crop"])

    speed, scenes = {}, []
    gps_methods = {r["method"] for r in q if r.get("variant") != "baseline"}
    for spec in speed_specs:
        tag, d = _speed_tag(spec)
        rows = _read_run_csv(d)
        for r in rows:
            r["method"] = r.get("method") or "default"
        ns = [fnum(r.get("n_gaussians")) for r in rows if r.get("n_gaussians") not in (None, "")]
        scenes.append({"tag": tag, "dir": d, "n_gaussians": max(ns) if ns else float("nan")})
        g = _group(rows, lambda r: (r["method"], r["effect"]))
        gps_methods |= {r["method"] for r in rows if r.get("variant") != "timing"}
        for (m, e), rs in g.items():
            if e not in speed_effects:
                continue
            speed[(tag, m, e)] = _speed_cell(rs)
        for m in {r["method"] for r in rows if r.get("variant") != "timing" and r.get("method_kind") in GPS_KINDS[:3]}:
            if (tag, "default", "pinhole") in speed and (tag, m, "pinhole") not in speed:
                speed[(tag, m, "pinhole")] = dict(speed[(tag, "default", "pinhole")], inherited=True)
    known = [k for k, _, _ in E8_ROWS]
    seen = {m for m, _ in quality} | {m for _, m, _ in speed}
    seen.discard("default")
    methods = [k for k in known if k in seen or k in ("accum16", "accum64")] + sorted(seen - set(known))
    cams = sorted({int(fnum(r["camera"])) for r in q if fnum(r.get("camera")) == fnum(r.get("camera"))})
    return {"methods": methods, "quality": quality, "crops": crops, "cameras": cams, "crop_names": crop_names, "speed": speed,
            "scenes": scenes, "effects": list(effects), "speed_effects": list(speed_effects),
            "gps_methods": gps_methods, "frames": frames}


def _group(rows, keyf):
    g = defaultdict(list)
    for r in rows:
        g[keyf(r)].append(r)
    return g


def _speed_cell(rs):
    """Median over cameras of the per-camera median frame time; VRAM = max over cameras. Any OOM / error camera makes the cell OOM / error."""
    st = [r.get("status") or "ok" for r in rs]
    vram = [fnum(r.get("peak_mem_mb")) if r.get("variant") == "timing" else fnum(r.get("gpu_mem_used_mb")) for r in rs]
    vram = [v for v in vram if v == v]
    out = {"n": len(rs), "vram_mb": max(vram) if vram else float("nan"),
           "vram_kind": "torch_peak" if rs[0].get("variant") == "timing" else "device_used",
           "renders_per_frame": rs[0].get("renders_per_frame", "")}
    if "OOM" in st:
        out.update({"status": "OOM", "ms": float("nan")})
    elif "error" in st:
        out.update({"status": "error", "ms": float("nan")})
    else:
        ms = [fnum(r.get("gpu_ms_median")) for r in rs]
        ms = [v for v in ms if v == v]
        out.update({"status": "ok" if ms else "missing", "ms": float(np.median(ms)) if ms else float("nan")})
    return out


def _row_label(m):
    return next((lab for k, lab, _ in E8_ROWS if k == m), m)


def _row_note(m):
    return next((n for k, _, n in E8_ROWS if k == m), "")


def _qcell(agg, m, e, k):
    rec = agg["quality"].get((m, e))
    note = _row_note(m)
    if rec is None or rec[k] != rec[k]:
        if note == "ref":
            return "= ref"
        if note == "dof_only" and not e.startswith("dof"):
            return "n.a. (DoF only)"
        return "n.a."
    v = rec[k]
    s = f"{v:.2f}" if k == "psnr" else f"{v:.4f}"
    return s + ("†" if note == "ref" else "")


def _tcell(agg, tag, m, e):
    c = agg["speed"].get((tag, m, e))
    if c is None:
        return "n.a."
    if c["status"] != "ok":
        return c["status"]
    return f"{c['ms']:.2f}"


def _vram_gb(agg, tag, m):
    cs = [agg["speed"].get((tag, m, e)) for e in agg["speed_effects"]]
    cs = [c for c in cs if c is not None]
    if not cs:
        return "n.a."
    if any(c["status"] == "OOM" for c in cs):
        v = [c["vram_mb"] for c in cs if c["status"] == "ok" and c["vram_mb"] == c["vram_mb"]]
        return "OOM" + (f" ({max(v) / 1024:.1f})" if v else "")
    v = [c["vram_mb"] for c in cs if c["vram_mb"] == c["vram_mb"]]
    return f"{max(v) / 1024:.1f}" if v else "n.a."


def e8_table(quality_dirs, speed_specs, out, frames=64, effects=("dof16", "mbcam48"),
             speed_effects=("pinhole", "dof16", "mbcam48"), figure=True):
    os.makedirs(out, exist_ok=True)
    agg = e8_collect(quality_dirs, speed_specs, frames, effects, speed_effects)
    methods, crops_n, scenes = agg["methods"], agg["crop_names"], agg["scenes"]
    blur_fx = [e for e in speed_effects if e != "pinhole"]
    head = ["method"]
    for e in effects:
        head += [f"{e} PSNR", f"{e} SSIM", f"{e} LPIPS", f"{e} FLIP"]
    if crops_n:
        head += [f"{e} crop bias ({' / '.join(crops_n)})" for e in effects]
    for s in scenes:
        head.append(f"{s['tag']} ({_fmt_n(s['n_gaussians'])}) ms {' / '.join(blur_fx)}")
    for s in scenes:
        head.append(f"{s['tag']} VRAM GB")
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    csv_rows = []
    for m in methods:
        cells = [_row_label(m)]
        rec = {"method": m, "label": _row_label(m)}
        for e in effects:
            for k in E8_QUALITY:
                cells.append(_qcell(agg, m, e, k))
                q = agg["quality"].get((m, e))
                rec[f"{e}_{k}"] = "" if q is None or q[k] != q[k] else q[k]
            q = agg["quality"].get((m, e))
            rec[f"{e}_n_cameras"] = q["n"] if q else 0
        if crops_n:
            for e in effects:
                vs = [agg["crops"].get((m, e, c)) for c in crops_n]
                if any(v is not None for v in vs):
                    cells.append(" / ".join("n.a." if v is None else f"{v:+.4f}" for v in vs))
                elif _row_note(m) == "ref":
                    cells.append("= ref")
                elif _row_note(m) == "dof_only" and not e.startswith("dof"):
                    cells.append("n.a. (DoF only)")
                else:
                    cells.append("n.a.")
                for c, v in zip(crops_n, vs):
                    rec[f"{e}_crop_{c}_bias"] = "" if v is None else v
        for s in scenes:
            if m == "postdof":
                cells.append("n.a. (CPU filter)")
            else:
                cells.append(" / ".join(_tcell(agg, s["tag"], m, e) for e in blur_fx))
            for e in speed_effects:
                c = agg["speed"].get((s["tag"], m, e))
                rec[f"{s['tag']}_{e}_ms"] = ("" if c is None else (c["ms"] if c["status"] == "ok" else c["status"]))
                rec[f"{s['tag']}_{e}_vram_mb"] = "" if c is None or c["vram_mb"] != c["vram_mb"] else c["vram_mb"]
            rec[f"{s['tag']}_n_gaussians"] = s["n_gaussians"]
        for s in scenes:
            cells.append("n.a." if m == "postdof" else _vram_gb(agg, s["tag"], m))
        lines.append("| " + " | ".join(cells) + " |")
        csv_rows.append(rec)

    det = ["| method | scene | Gaussians | " + " | ".join(f"{e} ms" for e in speed_effects)
           + " | " + " | ".join(f"{e} / GPS pinhole" for e in blur_fx) + " | renders / frame | VRAM GB |",
           "|" + "---|" * (5 + len(speed_effects) + len(blur_fx))]
    for m in methods:
        if m == "postdof":
            continue
        for s in scenes:
            t = s["tag"]
            if not any((t, m, e) in agg["speed"] for e in speed_effects):
                continue
            ratios = []
            for e in blur_fx:
                c, p = agg["speed"].get((t, m, e)), agg["speed"].get((t, "gps_pinhole", e)) or agg["speed"].get((t, "default", "pinhole"))
                ratios.append(f"{c['ms'] / p['ms']:.2f}" if c and p and c["status"] == "ok" and p["status"] == "ok"
                              and p["ms"] > 0 else "n.a.")
            def rp(c):
                if c is None:
                    return "-"
                v = c.get("renders_per_frame")
                return str(v) if v not in (None, "") else ("?" if c["vram_kind"] == "torch_peak" else "1")
            rpf = "/".join(rp(agg["speed"].get((t, m, e))) for e in speed_effects)
            det.append(f"| {_row_label(m)} | {t} | {_fmt_n(s['n_gaussians'])} | "
                       + " | ".join(_tcell(agg, t, m, e) for e in speed_effects) + " | " + " | ".join(ratios)
                       + f" | {rpf} | {_vram_gb(agg, t, m)} |")

    notes = [
        f"Quality: mean over the cameras {', '.join(f'c{int(c):03d}' for c in agg['cameras']) or '?'} per effect, GPS methods at {frames} frames (1 spp each, 2x2 SS), baselines one "
        "deterministic image; PSNR/SSIM/LPIPS/FLIP against the accumulation-buffer reference "
        "(dof16: 256 samples, mbcam48: 128 samples), 3DGS colour space.",
        "Crop bias: signed mean(test - ref) inside the E3 foreground crops (backrest, white_object: c050; "
        "bike_frame: c000); > 0 = too bright.",
        "= ref: the accumulation buffer is the reference estimator itself (unbiased; the reference uses N = 256 / "
        "128 Sobol samples), so its quality is the reference by construction; only its speed is measured. "
        "†: the reference's own N-sample checkpoint against the full reference (Monte Carlo noise of N samples), "
        "where that checkpoint exists.",
        "Speed: width 1920 (height from the camera aspect: bicycle 1920x1276, i.e. 3840x2552 internal), 2x2 "
        "supersampling (gsplat renders at the internal resolution and box-downsamples), occlusion culling off, "
        "8 cameras of the E4 path, 32 timed frames after 8 warm-up frames; cell = median over cameras of the "
        "per-camera median GPU ms per frame. Frame definitions: docs/headless_jobs.md 'E8 timing protocol' "
        "(GPS: one 1-spp frame of the progressive estimate; accumulation buffer: N renders = one finished image; "
        "DOF-GS / 3DGS pinhole: one render = one finished image).",
        "VRAM: GPS = device memory in use after the job (cudaMemGetInfo, incl. the CUDA context); gsplat rows = "
        "torch.cuda.max_memory_allocated (scene + peak transient, excl. context); OOM = the job ran out of memory.",
        "Post-process DoF: DoF only, the layered gather filter is a CPU reference implementation, so no speed.",
    ]
    md = (f"# E8 main table\n\n" + "\n".join(lines) + "\n\n## Speed detail\n\n" + "\n".join(det) + "\n\n## Notes\n\n"
          + "\n".join(f"- {n}" for n in notes) + "\n")
    with open(os.path.join(out, "main_table.md"), "w") as f:
        f.write(md)
    keys = []
    for r in csv_rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(out, "main_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(csv_rows)
    written = [os.path.join(out, "main_table.md"), os.path.join(out, "main_table.csv")]
    if figure:
        written.append(e8_figure(agg, out))
    print("e8 table ->", ", ".join(os.path.basename(p) for p in written))
    return written, agg


def e8_figure(agg, out):
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    effects, methods = agg["effects"], agg["methods"]
    qm = [m for m in methods if any((m, e) in agg["quality"] for e in effects)]
    w = 0.8 / max(len(qm), 1)
    x = np.arange(len(effects))
    for i, m in enumerate(qm):
        st = E8_STYLE.get(m, method_style(m, methods))
        ys = [agg["quality"].get((m, e), {}).get("psnr", np.nan) for e in effects]
        ys = [y if np.isfinite(y) else np.nan for y in ys]
        ax.bar(x + (i - (len(qm) - 1) / 2) * w, ys, w * 0.9, color=st["color"], label=_row_label(m))
    ax.set_xticks(x, effects, fontsize=8)
    vals = [v for m in qm for e in effects for v in [agg["quality"].get((m, e), {}).get("psnr", np.nan)] if np.isfinite(v)]
    if vals:
        ax.set_ylim(max(0.0, np.floor(min(vals)) - 2), np.ceil(max(vals)) + 1)
    ax.set_ylabel(f"PSNR vs reference (dB), {agg['frames']} frames", fontsize=8, color=MUTED)
    ax.set_title("(a) quality", fontsize=9, color=INK)
    _style_axes(ax)

    tiles = [s for s in agg["scenes"] if s["tag"].startswith("x") and s["n_gaussians"] == s["n_gaussians"]]
    other = [s for s in agg["scenes"] if s not in tiles and s["n_gaussians"] == s["n_gaussians"]]
    ymax = max([c["ms"] for c in agg["speed"].values() if c["status"] == "ok"] or [1.0]) * 1.5
    oom_drawn = False
    for m in methods:
        if m == "postdof":
            continue
        st = E8_STYLE.get(m, method_style(m, methods))
        for e, ls in (("dof16", "-"), ("mbcam48", "--")):
            pts = [(s["n_gaussians"], agg["speed"].get((s["tag"], m, e))) for s in sorted(tiles, key=lambda s: s["n_gaussians"])]
            ok = [(n, c["ms"]) for n, c in pts if c and c["status"] == "ok"]
            if ok:
                bx.plot([p[0] for p in ok], [p[1] for p in ok], color=st["color"], marker=st["marker"], markersize=4,
                        linewidth=1.4, linestyle=ls, label=_row_label(m) if e == "dof16" else None)
            for n, c in pts:
                if c and c["status"] == "OOM":
                    bx.plot([n], [ymax], marker="x", color=st["color"], markersize=7, linestyle="none",
                            label=None)
                    oom_drawn = True
            for s in other:
                c = agg["speed"].get((s["tag"], m, e))
                if c and c["status"] == "ok":
                    bx.plot([s["n_gaussians"]], [c["ms"]], marker=st["marker"], markersize=5, linestyle="none",
                            markerfacecolor="none", color=st["color"])
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xlabel("number of Gaussians (tiled bicycle; hollow: " + (", ".join(s["tag"] for s in other) or "-") + ")",
                  fontsize=8, color=MUTED)
    bx.set_ylabel("GPU ms per frame (median)", fontsize=8, color=MUTED)
    bx.set_title("(b) speed: dof16 solid, mbcam48 dashed" + (", x = OOM" if oom_drawn else ""), fontsize=9, color=INK)
    _style_axes(bx)
    hl = {}
    for a_ in (ax, bx):
        for h, lab in zip(*a_.get_legend_handles_labels()):
            hl.setdefault(lab, h)
    fig.legend(list(hl.values()), list(hl.keys()), loc="lower center", ncol=min(len(hl), 5), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    p = os.path.join(out, "main_figure.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# ------------------------------------------------------------------------------
# Command line
# ------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curves")
    c.add_argument("csv")
    c.add_argument("--out", required=True)
    m = sub.add_parser("methods")
    m.add_argument("csv")
    m.add_argument("--out", required=True)
    m.add_argument("--variant", default=None)
    m.add_argument("--ablation-frames", type=int, nargs="+", default=[4, 64])
    k = sub.add_parser("crops")
    k.add_argument("csv", help="metrics_crops.csv")
    k.add_argument("--out", required=True)
    k.add_argument("--frames", type=int, default=None)
    s = sub.add_parser("scaling")
    s.add_argument("runs", nargs="+")
    s.add_argument("--out", required=True)
    t = sub.add_parser("e8_table")
    t.add_argument("--quality", nargs="*", default=[], help="quality run dir(s) (metrics.csv, metrics_crops.csv)")
    t.add_argument("--speed", nargs="*", default=[], help="speed run dirs (<name>_<tag>) or TAG=DIR, in column order")
    t.add_argument("--out", required=True)
    t.add_argument("--frames", type=int, default=64)
    t.add_argument("--no-figure", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "e8_table":
        e8_table(a.quality, a.speed, a.out, a.frames, figure=not a.no_figure)
    elif a.cmd == "curves":
        curves(a.csv, a.out)
    elif a.cmd == "methods":
        methods_plots(a.csv, a.out, a.variant, a.ablation_frames)
    elif a.cmd == "crops":
        crops_plots(a.csv, a.out, a.frames)
    else:
        scaling(a.runs, a.out)


if __name__ == "__main__":
    main()
