"""[Evaluation] Summary of the first feasibility checks (build, reference convergence, v1 DoF).

Usage:
    python eval/week1_report.py --runs runs --out results/week1
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "week1"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lines = ["# Week-1 go/no-go report", ""]
    verdict = {}

    t1 = os.path.join(a.runs, "t1_bicycle_pinhole")
    js = [load(p) for p in glob.glob(os.path.join(t1, "gps", "*.json")) if not p.endswith("run_summary.json")]
    if js:
        ms = statistics.median(j["gpu_ms_median"] for j in js)
        wall = statistics.median(j["wall_ms_median"] for j in js)
        pts = statistics.median(j["points_mean"] for j in js)
        res = js[0]["resolution"]
        lines += ["## T1 - GPS builds and renders bicycle", "",
                  f"- resolution {res[0]}x{res[1]}, 2x2 SS, {len(js)} cameras",
                  f"- median GPU frame time **{ms:.2f} ms** (wall {wall:.2f} ms), {pts / 1e6:.1f} M points/frame",
                  f"- VRAM used {js[0].get('gpu_mem_used_mb', 0):.0f} MB"]
        summ = os.path.join(t1, "summary.json")
        if os.path.exists(summ):
            s = load(summ)
            ps = [r["psnr"] for r in s if r["effect"] == "pinhole"]
            if ps:
                lines.append(f"- GPS pinhole vs gsplat pinhole (64 frames): PSNR {ps[0]:.2f} dB (GPS's own bias + noise)")
        verdict["T1"] = ms < 40.0
        lines += [f"- verdict: {'PASS' if verdict['T1'] else 'CHECK'} (threshold used here: < 40 ms; compare with the paper's 8-13 ms on a 4070)", ""]
    else:
        lines += ["## T1", "", "no results (runs/t1_bicycle_pinhole/gps/*.json missing)", ""]

    t2 = os.path.join(a.runs, "t2_reference_convergence")
    refs = [load(p) for p in glob.glob(os.path.join(t2, "ref", "*_ref.json"))]
    if refs:
        vals = [(r["name"], r.get("psnr_n64_vs_n256")) for r in refs]
        ok = all(v is not None and v > 40.0 for _, v in vals)
        verdict["T2"] = ok
        lines += ["## T2 - reference renderer converges", "", "| image | PSNR(64 vs 256) |", "|---|---|"]
        lines += [f"| {n} | {v:.2f} |" if v is not None else f"| {n} | n/a |" for n, v in vals]
        lines += ["", f"- verdict: {'PASS' if ok else 'FAIL'} (all > 40 dB)", ""]
    else:
        lines += ["## T2", "", "no results", ""]

    b = os.path.join(ROOT, "results", "bias", "summary.json")
    if os.path.exists(b):
        s = load(b)
        verdict["T3"] = bool(s["T3_pass"])
        lines += ["## T3 - prototype bias experiment (CPU)", ""]
        lines += [f"- {k}: {v}" for k, v in s["criteria"].items()]
        lines += [f"- info: original criterion (ours lowest RMSE everywhere) = "
                  f"{s['info']['original_criterion_ours_lowest_rmse_all_configs']}; exact disc best everywhere = "
                  f"{s['info']['D_exact_disc_lowest_rmse_all_configs']}",
                  "- table: results/bias/bias_table.md", f"- verdict: {'PASS' if verdict['T3'] else 'FAIL'}", ""]

    t4 = os.path.join(a.runs, "t4_dof_bicycle")
    if os.path.exists(os.path.join(t4, "summary.json")):
        s = load(os.path.join(t4, "summary.json"))
        pin = {(r["variant"], r["frames"]): r["gpu_ms"] for r in s if r["effect"] == "pinhole"}
        ratios = [r["gpu_ms"] / pin[(r["variant"], r["frames"])] for r in s
                  if r["effect"] != "pinhole" and (r["variant"], r["frames"]) in pin]
        verdict["T4"] = bool(ratios) and max(ratios) < 2.0
        lines += ["## T4 - CUDA depth of field", "",
                  f"- max frame-time ratio DoF / pinhole: **{max(ratios):.2f}** (needs < 2)" if ratios else "- no ratios",
                  "- quality table: runs/t4_dof_bicycle/summary.md; plots in runs/t4_dof_bicycle/plots/",
                  "- visual check: compare runs/t4_dof_bicycle/gps/*_f64.png with runs/t4_dof_bicycle/ref/*.png",
                  f"- verdict (timing part): {'PASS' if verdict['T4'] else 'FAIL'}", ""]
        with open(os.path.join(t4, "summary.md")) as f:
            lines += [f.read()]
        if os.path.isdir(os.path.join(t4, "plots")):
            shutil.copytree(os.path.join(t4, "plots"), os.path.join(a.out, "t4_plots"), dirs_exist_ok=True)
    lines.insert(2, "**Summary:** " + ", ".join(f"{k} {'PASS' if v else 'FAIL/CHECK'}" for k, v in sorted(verdict.items())) + "\n")
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "verdict.json"), "w") as f:
        json.dump(verdict, f, indent=1)
    print("\n".join(lines[:4]))
    print(f"-> {a.out}/report.md")


if __name__ == "__main__":
    main()
