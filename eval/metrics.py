"""[Evaluation] Image metrics against the reference: PSNR, SSIM, LPIPS, FLIP, crop bias.

Usage:
    python eval/metrics.py --ref ref.pfm --test test.pfm [--crop x0,y0,x1,y1]
    python eval/metrics.py --manifest runs/<run>/manifest.json --out runs/<run>/metrics.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "reference"))
from image_io import read_image, srgb_to_linear

_LPIPS = None
DEFAULT_METHOD = "default"


def psnr(a, b, data_range=1.0):
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(data_range ** 2 / mse)


def ssim(a, b):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, channel_axis=-1, data_range=1.0))


def lpips_vgg(a, b):
    """LPIPS (VGG). Needs `pip install lpips torch`; returns None if unavailable."""
    global _LPIPS
    try:
        import torch
        import lpips
    except ImportError:
        return None
    if _LPIPS is None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _LPIPS = (lpips.LPIPS(net="vgg", verbose=False).to(dev).eval(), dev)
    net, dev = _LPIPS
    ta = torch.tensor(a, dtype=torch.float32).permute(2, 0, 1)[None].to(dev) * 2 - 1
    tb = torch.tensor(b, dtype=torch.float32).permute(2, 0, 1)[None].to(dev) * 2 - 1
    with torch.no_grad():
        return float(net(ta, tb).item())


def flip(a, b):
    """NVIDIA FLIP (LDR). Needs `pip install flip-evaluator`; returns None if unavailable."""
    try:
        import flip_evaluator as fe
    except ImportError:
        return None
    _, mean_err, _ = fe.evaluate(np.ascontiguousarray(b, np.float32), np.ascontiguousarray(a, np.float32), "LDR")
    return float(mean_err)


# ------------------------------------------------------------------------------
# Whole-image and crop metrics of one image pair
# ------------------------------------------------------------------------------
def compare(test, ref, space="display", use_lpips=True, use_flip=True):
    if test.shape != ref.shape:
        raise ValueError(f"shape mismatch {test.shape} vs {ref.shape}")
    if space == "linear":
        test, ref = srgb_to_linear(test), srgb_to_linear(ref)
    t = np.clip(np.asarray(test, np.float64), 0, 1)
    r = np.clip(np.asarray(ref, np.float64), 0, 1)
    out = {"psnr": psnr(t, r), "ssim": ssim(t, r), "rmse": float(np.sqrt(np.mean((t - r) ** 2))),
           "mean_signed": float(np.mean(t - r))}
    if use_lpips:
        out["lpips"] = lpips_vgg(t.astype(np.float32), r.astype(np.float32))
    if use_flip:
        out["flip"] = flip(t.astype(np.float32), r.astype(np.float32))
    return out


LUMA = np.array([0.2126, 0.7152, 0.0722])


def crop_metrics(test, ref, rect, space="display"):
    """Error statistics inside rect = [x0, y0, x1, y1) (output pixels, top-down rows)."""
    if test.shape != ref.shape:
        raise ValueError(f"shape mismatch {test.shape} vs {ref.shape}")
    h, w = ref.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in rect]
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"crop {rect} outside the {w}x{h} image")
    if space == "linear":
        test, ref = srgb_to_linear(test), srgb_to_linear(ref)
    t = np.clip(np.asarray(test[y0:y1, x0:x1, :3], np.float64), 0, 1)
    r = np.clip(np.asarray(ref[y0:y1, x0:x1, :3], np.float64), 0, 1)
    d = t - r
    return {"bias": float(d.mean()), "rmse": float(np.sqrt(np.mean(d ** 2))), "psnr": float(psnr(t, r)),
            "lum_bias": float((d @ LUMA).mean()), "lum_test": float((t @ LUMA).mean()),
            "lum_ref": float((r @ LUMA).mean()), "n_px": int((x1 - x0) * (y1 - y0)),
            "rect": f"{x0},{y0},{x1},{y1}"}


def _echo(g, key):
    """A job field echoed by gps_headless into its per-job JSON (top level or under 'settings')."""
    if key in g:
        return g[key]
    s = g.get("settings")
    return s.get(key) if isinstance(s, dict) else None


# ------------------------------------------------------------------------------
# Batch evaluation of a run (manifest -> metrics.csv)
# ------------------------------------------------------------------------------
def evaluate_manifest(manifest_path, space="display", use_lpips=True, use_flip=True, crop_rows=None):
    """One row per manifest pair with both images present."""
    with open(manifest_path) as f:
        man = json.load(f)
    rows = []
    warned = set()
    for e in man["pairs"]:
        tp, rp = e["test"], e["ref"]
        if not (os.path.exists(tp) and os.path.exists(rp)):
            gj = os.path.splitext(tp)[0] + ".json"
            if man.get("timing_rows") and os.path.exists(gj):
                row = dict(e.get("meta", {}))
                row.setdefault("method", DEFAULT_METHOD)
                row.update({"test": os.path.basename(tp), "ref": "", "status": "ok"})
                with open(gj) as f:
                    _gps_timing(row, json.load(f))
                rows.append(row)
            continue
        timg, rimg = read_image(tp), read_image(rp)
        m = compare(timg, rimg, space, use_lpips, use_flip)
        row = dict(e.get("meta", {}))
        row.setdefault("method", DEFAULT_METHOD)
        row.update({"test": os.path.basename(tp), "ref": os.path.basename(rp)})
        row.update(m)
        for c in e.get("crops") or []:
            cm = crop_metrics(timg, rimg, c["rect"], space)
            for k in ("bias", "rmse", "psnr", "lum_bias"):
                row[f"crop_{c['name']}_{k}"] = cm[k]
            if crop_rows is not None:
                crow = dict(e.get("meta", {}))
                crow.setdefault("method", DEFAULT_METHOD)
                crow.update({"crop": c["name"], "test": os.path.basename(tp)})
                crow.update(cm)
                crop_rows.append(crow)
        gps_json = os.path.splitext(tp)[0] + ".json"
        if os.path.exists(gps_json):
            with open(gps_json) as f:
                g = json.load(f)
            _gps_timing(row, g)
            if _echo(g, "frame_sampler") is not None:
                row["frame_sampler"] = _echo(g, "frame_sampler")
            exp = e.get("expect")
            if exp:
                row["method_echo"] = _echo(g, "method")
                row["interleave_echo"] = _echo(g, "interleave")
                bad = [k for k, v in exp.items() if _echo(g, k) is not None and _echo(g, k) != v]
                missing = [k for k in exp if _echo(g, k) is None]
                if bad and "bad" not in warned:
                    warned.add("bad")
                    print(f"WARNING: {os.path.basename(gps_json)}: GPS echoed {[(k, _echo(g, k)) for k in bad]}, "
                          f"job asked for {exp}")
                if missing and "missing" not in warned:
                    warned.add("missing")
                    print(f"WARNING: {os.path.basename(gps_json)} does not echo {missing}: is gps_headless "
                          "built from the current renderer patches? "
                          "(methods may all have rendered the default)")
        rows.append(row)
    for t in man.get("timings") or []:
        if not os.path.exists(t["json"]):
            continue
        with open(t["json"]) as f:
            g = json.load(f)
        row = dict(t.get("meta", {}))
        row.setdefault("method", DEFAULT_METHOD)
        row.update({"test": os.path.basename(t["json"]), "ref": "", "status": g.get("status", "ok")})
        for k in ("gpu_ms_median", "wall_ms_median", "peak_mem_mb", "peak_reserved_mb", "device_used_mb",
                  "renders_per_frame", "n_gaussians"):
            if g.get(k) is not None:
                row[k] = g[k]
        if g.get("error"):
            row["error"] = g["error"]
        rows.append(row)
    return rows


def _gps_timing(row, g):
    """Copy the timing fields of a gps_headless per-job JSON into a metrics row."""
    row.update({"gpu_ms_median": g.get("gpu_ms_median"), "wall_ms_median": g.get("wall_ms_median"),
                "points_mean": g.get("points_mean")})
    if g.get("gpu_mem_used_mb") is not None:
        row["gpu_mem_used_mb"] = g["gpu_mem_used_mb"]
    for k, v in (g.get("stage_ms_mean") or {}).items():
        row[f"stage_{k}_ms"] = v


def write_csv(rows, path):
    if not rows:
        print("no rows (missing images?)")
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref")
    ap.add_argument("--test")
    ap.add_argument("--manifest")
    ap.add_argument("--out", default=None)
    ap.add_argument("--space", default="display", choices=["display", "linear"])
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--crop", default=None, help="x0,y0,x1,y1: with --ref/--test, crop statistics only")
    a = ap.parse_args()
    if a.manifest:
        crop_rows = []
        rows = evaluate_manifest(a.manifest, a.space, not a.no_lpips, not a.no_flip, crop_rows=crop_rows)
        out = a.out or os.path.join(os.path.dirname(a.manifest), "metrics.csv")
        write_csv(rows, out)
        print(f"{len(rows)} rows -> {out}")
        if crop_rows:
            cout = os.path.splitext(out)[0] + "_crops.csv"
            write_csv(crop_rows, cout)
            print(f"{len(crop_rows)} crop rows -> {cout}")
    elif a.ref and a.test and a.crop:
        print(json.dumps(crop_metrics(read_image(a.test), read_image(a.ref), [int(v) for v in a.crop.split(",")],
                                      a.space), indent=2))
    elif a.ref and a.test:
        print(json.dumps(compare(read_image(a.test), read_image(a.ref), a.space, not a.no_lpips, not a.no_flip), indent=2))
    else:
        ap.error("give --ref and --test, or --manifest")


if __name__ == "__main__":
    main()
