"""[SCPS: Frame accumulation] Quality vs. number of accumulated frames (64 / 256 / 1024).

Usage:
    python eval/tools/quality_vs_frames.py results/e8/quality_vs_frames_raw.csv --out results/e8
"""

import argparse
import collections
import csv
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GPS = {"r2": "GPS + interleaved R=2 (ours)", "r4": "GPS + interleaved R=4",
       "moment": "GPS + v1 moment matching", "gps_pinhole": "GPS pinhole"}
BASE = {"postdof": "GPS + post-process DoF", "dofgs": "3DGS + DOF-GS-style CoC",
        "gs_pinhole": "3DGS pinhole"}
COLOR = {"r2": "#1f5fbf", "r4": "#6fa0e8", "moment": "#c8553d", "gps_pinhole": "#8a8a8a",
         "postdof": "#2e9e6a", "dofgs": "#d99a1e", "gs_pinhole": "#b0b0b0"}
METRICS = [("psnr", "PSNR (dB) ↑"), ("ssim", "SSIM ↑"), ("lpips", "LPIPS ↓"), ("flip", "FLIP ↓")]
EFFECTS = ["dof16", "mbcam48"]


def load(path):
    g = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        g[(r["effect"], r["method"], int(float(r["frames"])))].append(
            {m: float(r[m]) if r[m] not in ("", "nan") else float("nan") for m, _ in METRICS})
    return {k: {m: statistics.mean(x[m] for x in v) for m, _ in METRICS} | {"n": len(v)} for k, v in g.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="results/e8")
    a = ap.parse_args()
    d = load(a.csv)
    os.makedirs(a.out, exist_ok=True)

    lines = ["# E8 quality vs frames", "",
             "Mean over cameras c000, c050, c100. GPS rows at 64 (E8 quality run), 256 and 1024 frames "
             "(`eval/configs/e8_quality_frames.yaml`); baselines are one deterministic image (frame count "
             "does not apply). Reference: accumulation buffer, 256 (dof16) / 128 (mbcam48) samples.", ""]
    for e in EFFECTS:
        lines += [f"## {e}", "", "| method | frames | PSNR | SSIM | LPIPS | FLIP |", "|---|---|---|---|---|---|"]
        for m, name in GPS.items():
            for f in sorted(fr for (ee, mm, fr) in d if ee == e and mm == m):
                v = d[(e, m, f)]
                lines.append(f"| {name} | {f} | {v['psnr']:.2f} | {v['ssim']:.4f} | {v['lpips']:.4f} | {v['flip']:.4f} |")
        for m, name in BASE.items():
            for (ee, mm, fr), v in d.items():
                if ee == e and mm == m:
                    lines.append(f"| {name} | – | {v['psnr']:.2f} | {v['ssim']:.4f} | {v['lpips']:.4f} | {v['flip']:.4f} |")
        lines.append("")
    open(os.path.join(a.out, "quality_vs_frames.md"), "w", encoding="utf-8").write("\n".join(lines))

    fig, axes = plt.subplots(len(EFFECTS), len(METRICS), figsize=(16, 7.5), constrained_layout=True)
    for i, e in enumerate(EFFECTS):
        for j, (m, label) in enumerate(METRICS):
            ax = axes[i][j]
            for k, name in GPS.items():
                pts = sorted((fr, v[m]) for (ee, mm, fr), v in d.items() if ee == e and mm == k)
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=COLOR[k], label=name,
                            lw=2.2 if k == "r2" else 1.4)
            for k, name in BASE.items():
                v = [vv[m] for (ee, mm, _), vv in d.items() if ee == e and mm == k]
                if v:
                    ax.axhline(v[0], ls="--", color=COLOR[k], lw=1.3, label=name)
            ax.set_xscale("log", base=2)
            ax.set_xticks([64, 256, 1024], ["64", "256", "1024"])
            ax.set_title(f"{e}: {label}", fontsize=10)
            ax.grid(alpha=0.3)
            if i == len(EFFECTS) - 1:
                ax.set_xlabel("GPS frames accumulated")
    h, lab = axes[0][0].get_legend_handles_labels()
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh); lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08), frameon=False)
    fig.savefig(os.path.join(a.out, "quality_vs_frames.png"), dpi=130, bbox_inches="tight")
    print("->", os.path.join(a.out, "quality_vs_frames.md"), os.path.join(a.out, "quality_vs_frames.png"))


if __name__ == "__main__":
    main()
