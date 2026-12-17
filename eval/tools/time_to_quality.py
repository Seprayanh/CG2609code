"""[Evaluation tool] Time-to-quality curves (PSNR vs. GPU time) for SCPS and the accumulation buffer.

Usage:
    python eval/tools/time_to_quality.py collect --runs runs --accum <dir> --out results/e9/points.csv
    python eval/tools/time_to_quality.py plot results/e9/points.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCALES = {"6M": ("q6m", "t6m", "6.1 M Gaussians (bicycle)"), "98M": ("q98m", "t98m", "98.1 M Gaussians (bicycle x16)")}
EFFECTS = ["dof16", "mbcam48", "dof16nc", "mbcam48nc"]
ACCUM_OF = {"dof16nc": "dof16", "mbcam48nc": "mbcam48"}


def _rows(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def collect(a):
    sys.path.insert(0, os.path.join(ROOT, "reference"))
    sys.path.insert(0, os.path.join(ROOT, "eval"))
    import numpy as np
    from image_io import read_image
    import metrics as M

    out = []
    for scale, (q, t, _) in SCALES.items():
        qrun = os.path.join(a.runs, f"e9_time_to_quality_{q}")
        trun = os.path.join(a.runs, f"e9_time_to_quality_{t}")
        tm = collections.defaultdict(list)
        for r in _rows(os.path.join(trun, "metrics.csv")):
            if r.get("gpu_ms_median") and r.get("status", "ok") in ("", "ok"):
                key = (r["effect"], r["method"]) if r["variant"] != "timing" else ("*", r["method"])
                tm[key].append(float(r["gpu_ms_median"]))
        ms = {k: statistics.median(v) for k, v in tm.items()}
        g = collections.defaultdict(list)
        for r in _rows(os.path.join(qrun, "metrics.csv")):
            if r["effect"] not in EFFECTS or not r["psnr"]:
                continue
            m = r["method"]
            n = int(float(r["frames"])) if r["variant"] != "baseline" else 1
            g[(r["effect"], m, n)].append((float(r["psnr"]), float(r["flip"]) if r["flip"] else float("nan")))
        for (e, m, n), v in g.items():
            if m in ("r2", "moment"):
                per = ms.get((e, m))
                t_ms = n * per if per else float("nan")
            else:
                t_ms = ms.get(("*", m), float("nan"))
            out.append(dict(scale=scale, effect=e, method=m, n=n, ms=t_ms,
                            psnr=statistics.mean(x[0] for x in v), flip=statistics.mean(x[1] for x in v),
                            count=len(v)))
        acc = collections.defaultdict(list)
        refdir = os.path.join(qrun, "ref")
        for f in glob.glob(os.path.join(a.accum, f"accum_e9_{q}", "seed*", "*_n*.pfm")):
            base, nn = os.path.basename(f)[:-4].rsplit("_n", 1)
            eff = base.split("_")[-1]
            ref = np.clip(read_image(os.path.join(refdir, base + ".pfm"))[..., :3], 0, 1)
            img = np.clip(read_image(f)[..., :3], 0, 1)
            fl = M.flip(img, ref)
            acc[(eff, int(nn))].append((M.psnr(img, ref), fl if fl is not None else float("nan")))
        for e, src in ACCUM_OF.items():
            for (ee, n), v in list(acc.items()):
                if ee == src:
                    acc[(e, n)] = v
        pin = ms.get(("*", "gs_pinhole"))
        for (e, n), v in acc.items():
            out.append(dict(scale=scale, effect=e, method="accum", n=n, ms=n * pin if pin else float("nan"),
                            psnr=statistics.mean(x[0] for x in v), flip=statistics.mean(x[1] for x in v),
                            count=len(v)))
        out.append(dict(scale=scale, effect="*", method="accum16_measured", n=16, ms=ms.get(("*", "accum16"), float("nan")),
                        psnr=float("nan"), flip=float("nan"), count=0))
        out.append(dict(scale=scale, effect="*", method="gs_pinhole_measured", n=1, ms=pin or float("nan"),
                        psnr=float("nan"), flip=float("nan"), count=0))
        for e in EFFECTS:
            for m in ("r2", "moment", "gps_pinhole"):
                if (e, m) in ms:
                    out.append(dict(scale=scale, effect=e, method=f"{m}_per_frame", n=1, ms=ms[(e, m)],
                                    psnr=float("nan"), flip=float("nan"), count=0))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scale", "effect", "method", "n", "ms", "psnr", "flip", "count"])
        w.writeheader()
        w.writerows(sorted(out, key=lambda r: (r["scale"], r["effect"], r["method"], r["n"])))
    print(f"{len(out)} points -> {a.out}")


STYLE = {"r2": ("ours: GPS + interleaved R=2 (frames)", "#1f5fbf", "o-", 2.4),
         "moment": ("GPS + v1 moment matching (frames)", "#c8553d", "s-", 1.4),
         "accum": ("3DGS accumulation buffer (N samples)", "#6a6a6a", "^-", 1.6),
         "dofgs": ("3DGS + DOF-GS-style CoC (1 image)", "#d99a1e", "D", 0)}


def plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = _rows(a.csv)
    for r in pts:
        for k in ("n", "ms", "psnr", "flip"):
            r[k] = float(r[k])
    post = [float(x) for x in a.extra_postdof.split(",")] if a.extra_postdof else None
    md = ["# E9 time to quality", "",
          "GPU time on an A100 (E8 timing protocol, median over the 3 quality cameras) against quality "
          "(mean over the same cameras; accumulation buffer also over 2 seeds). GPS methods: frames x per-frame "
          "time. Accumulation buffer: N x the 3DGS pinhole time (N rasterisations). Points from "
          "`eval/configs/e9_time_to_quality.yaml`, `eval/tools/time_to_quality.py`.", ""]
    os.makedirs(a.fig_dir, exist_ok=True)
    for scale, (_, _, title) in SCALES.items():
        sp = [r for r in pts if r["scale"] == scale]
        if not sp:
            continue
        effs = a.effects.split(",")
        fig, axes = plt.subplots(2, len(effs), figsize=(5.5 * len(effs), 7.6), constrained_layout=True, squeeze=False)
        md += [f"## {title}", "", "| effect | method | N / frames | time ms | PSNR | FLIP |", "|---|---|---|---|---|---|"]
        for i, e in enumerate(effs):
            for j, (key, lab) in enumerate((("psnr", "PSNR (dB) ↑"), ("flip", "FLIP ↓"))):
                ax = axes[j][i]
                for m, (name, col, mk, lw) in STYLE.items():
                    q = sorted((r for r in sp if r["effect"] == e and r["method"] == m), key=lambda r: r["n"])
                    if not q:
                        continue
                    ax.plot([r["ms"] for r in q], [r[key] for r in q], mk, color=col, lw=lw, ms=6 if lw else 8,
                            label=name)
                    if m in ("r2", "accum"):
                        for r in q:
                            ax.annotate(f"{int(r['n'])}", (r["ms"], r[key]), textcoords="offset points",
                                        xytext=(4, -10 if m == "accum" else 5), fontsize=7, color=col)
                if post and e.startswith("dof16") and scale == "6M":
                    ax.axhline(post[0 if key == "psnr" else 1], ls=":", color="#2e9e6a", lw=1.3,
                               label="GPS + post-process DoF (CPU impl., no time)")
                for frame_ms, txt in ((33.3, "30 fps"), (1000, "1 s")):
                    ax.axvline(frame_ms, color="#bbbbbb", lw=0.8, ls="--")
                    ax.text(frame_ms, ax.get_ylim()[0], f" {txt}", fontsize=7, color="#888888", va="bottom")
                ax.set_xscale("log")
                ax.set_xlabel("GPU time to this image (ms, log)")
                ax.set_title(f"{e}: {lab}", fontsize=10)
                ax.grid(alpha=0.3, which="both")
            for m in ("r2", "moment", "accum", "dofgs"):
                for r in sorted((r for r in sp if r["effect"] == e and r["method"] == m), key=lambda r: r["n"]):
                    md.append(f"| {e} | {m} | {int(r['n'])} | {r['ms']:.1f} | {r['psnr']:.2f} | {r['flip']:.4f} |")
        h, l = axes[0][0].get_legend_handles_labels()
        for ax in axes.flat:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in l:
                    h.append(hh); l.append(ll)
        fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07), frameon=False, fontsize=8)
        fig.suptitle(f"Time to quality, {title}" + (" (GPS without CoC / motion clamps, as the reference)"
                                                     if all(e.endswith("nc") for e in effs) else ""), fontsize=11)
        out = os.path.join(a.fig_dir, f"time_to_quality_{scale}{a.suffix}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("->", out)
        meas = {r["method"]: r["ms"] for r in sp if r["effect"] == "*"}
        md += ["", f"Measured per image: 3DGS pinhole {meas.get('gs_pinhole_measured', float('nan')):.2f} ms, "
                   f"accumulation N=16 {meas.get('accum16_measured', float('nan')):.1f} ms "
                   f"(the curve uses 16 x pinhole = {16 * meas.get('gs_pinhole_measured', float('nan')):.1f} ms). "
                   "GPS per frame: " + ", ".join(f"{r['effect']} {r['method'].replace('_per_frame', '')} {r['ms']:.2f}"
                                                 for r in sp if r["method"].endswith("_per_frame")) + " ms.", ""]
    os.makedirs(os.path.dirname(os.path.abspath(a.md)), exist_ok=True)
    open(a.md, "w", encoding="utf-8").write("\n".join(md))
    print("->", a.md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--runs", required=True)
    c.add_argument("--accum", required=True, help="dir holding accum_e9_<q6m|q98m>/seed*/")
    c.add_argument("--out", default="results/e9/points.csv")
    p = sub.add_parser("plot")
    p.add_argument("csv")
    p.add_argument("--extra-postdof", default=None, help="PSNR,FLIP of the post-process DoF (dof16, 6M) for a reference line")
    p.add_argument("--fig-dir", default="results/paper_figs")
    p.add_argument("--md", default="results/e9/time_to_quality.md")
    p.add_argument("--effects", default="dof16nc,mbcam48nc", help="columns of the figure (comma separated)")
    p.add_argument("--suffix", default="", help="appended to the figure file names")
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else plot(a)


if __name__ == "__main__":
    main()
