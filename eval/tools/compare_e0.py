"""[Evaluation tool] Parity check: SCPS with R = 1 vs. the shared-sample estimator.

Usage:
    python eval/tools/compare_e0.py runs/e0_interleave_parity --out results/e0
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "reference"))
sys.path.insert(0, os.path.join(ROOT, "eval"))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def load_shared(paths):
    out = {}
    for p in paths:
        with open(p) as f:
            out.update(json.load(f))
    return out


def find_shared(shared, camera, effect, frames):
    suffix = f"_c{int(camera):03d}_{effect}_f{int(frames)}"
    hits = [k for k in shared if k.endswith(suffix)]
    return (hits[0], shared[hits[0]]) if hits else (None, None)


def find_shared_pfm(dirs, ref_key_prefix, frames):
    for d in dirs or []:
        for p in glob.glob(os.path.join(d, "**", f"{ref_key_prefix}_shared_f{int(frames)}.pfm"), recursive=True):
            return p
    return None


def compare(run, method="r1", tol=0.3, shared_paths=None, shared_dirs=None, time_band=(0.9, 1.1)):
    with open(os.path.join(run, "metrics.csv")) as f:
        rows = list(csv.DictReader(f))
    shared = load_shared(shared_paths)
    pin = {(r["camera"], r["frames"]): fnum(r.get("gpu_ms_median")) for r in rows if r["effect"] == "pinhole"}
    cases = []
    for r in rows:
        if r["effect"] == "pinhole" or (r.get("method") or "default") != method:
            continue
        key, entry = find_shared(shared, r["camera"], r["effect"], r["frames"])
        c = {"effect": r["effect"], "camera": int(r["camera"]), "frames": int(r["frames"]), "method": method,
             "psnr_interleaved": fnum(r["psnr"]), "shared_key": key}
        if entry is not None:
            s = entry.get("shared", entry)
            c["psnr_shared"] = fnum(s.get("psnr"))
            c["psnr_diff"] = c["psnr_interleaved"] - c["psnr_shared"]
            c["pass"] = bool(abs(c["psnr_diff"]) <= tol)
            if "current" in entry:
                c["psnr_v1_moment_w1"] = fnum(entry["current"].get("psnr"))
        else:
            c["pass"] = False
            c["note"] = "no shared-sample entry"
        p = pin.get((r["camera"], r["frames"]))
        if p and p == p:
            c["time_ratio_vs_pinhole"] = fnum(r.get("gpu_ms_median")) / p
            c["time_ok"] = bool(time_band[0] <= c["time_ratio_vs_pinhole"] <= time_band[1])
        if shared_dirs and key:
            sp = find_shared_pfm(shared_dirs, key.rsplit("_f", 1)[0], r["frames"])
            tp = os.path.join(run, "gps", r["test"])
            if sp and os.path.exists(tp):
                from image_io import read_image
                import metrics
                c["psnr_interleaved_vs_shared_image"] = metrics.psnr(
                    np.clip(read_image(tp), 0, 1).astype(np.float64), np.clip(read_image(sp), 0, 1).astype(np.float64))
        cases.append(c)
    ok = bool(cases) and all(c["pass"] for c in cases)
    return {"method": method, "tol_db": tol, "time_band": list(time_band), "pass": ok, "cases": cases}


def to_markdown(res):
    lines = [f"# E0: interleaved {res['method']} vs shared sample (tol {res['tol_db']} dB)", "",
             "| effect | cam | frames | PSNR R=1 | PSNR shared | diff | pass | time / pinhole |",
             "|---|---|---|---|---|---|---|---|"]
    for c in res["cases"]:
        tr = c.get("time_ratio_vs_pinhole")
        lines.append(f"| {c['effect']} | {c['camera']} | {c['frames']} | {c['psnr_interleaved']:.2f} | "
                     f"{c.get('psnr_shared', float('nan')):.2f} | {c.get('psnr_diff', float('nan')):+.2f} | "
                     f"{'PASS' if c['pass'] else 'FAIL'} | "
                     + (f"{tr:.2f} ({'ok' if c.get('time_ok') else 'outside ' + str(res['time_band'])})" if tr else "n/a")
                     + " |")
    lines += ["", f"**E0 PSNR check: {'PASS' if res['pass'] else 'FAIL'}**", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--method", default="r1")
    ap.add_argument("--tol", type=float, default=0.3)
    ap.add_argument("--shared", nargs="+", default=sorted(glob.glob(os.path.join(ROOT, "results", "shared_sample", "*.json"))))
    ap.add_argument("--shared-dir", nargs="*", default=None)
    ap.add_argument("--out", default=None, help="default <run>")
    a = ap.parse_args(argv)
    res = compare(a.run, a.method, a.tol, a.shared, a.shared_dir)
    out = a.out or a.run
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "e0_compare.json"), "w") as f:
        json.dump(res, f, indent=1)
    md = to_markdown(res)
    with open(os.path.join(out, "e0_compare.md"), "w") as f:
        f.write(md)
    print(md)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
