"""[Verification] Compares re-run (or uploaded) results with the committed main-table numbers.

Matches rows of a metrics.csv (re-run) with results/e8/quality/metrics.csv by
(camera, effect, method, frames) and reports PSNR / SSIM / LPIPS / FLIP side by side,
per camera and as the camera mean that the main table shows.

Usage:
    python eval/tools/verify_table.py --metrics runs_verify/e8_baselines_quality/metrics.csv
    python eval/tools/verify_table.py --run <run dir with manifest.json and images> --recompute
"""

import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "eval"))
sys.path.insert(0, os.path.join(ROOT, "reference"))

LABELS = {"r2": "SCPS R=2 (ours)", "r4": "SCPS R=4", "moment": "GPS + v1 moment matching",
          "gps_pinhole": "GPS pinhole", "gs_pinhole": "3DGS pinhole", "dofgs": "3DGS + DOF-GS-style CoC",
          "postdof": "GPS + post-process DoF", "accum64": "Accumulation buffer N=64", "default": "GPS pinhole (no blur)"}
KEYS = ("psnr", "ssim", "lpips", "flip")


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return (int(r["camera"]), r["effect"], r["method"], int(r["frames"]))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", help="metrics.csv of the re-run")
    ap.add_argument("--run", help="run dir; with --recompute the metrics are computed from its images")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--expected", default=os.path.join(ROOT, "results", "e8", "quality", "metrics.csv"))
    ap.add_argument("--methods", default="r2,r4,moment,gps_pinhole",
                    help="comma list, or 'all'")
    ap.add_argument("--tol-db", type=float, default=0.2, help="allowed |PSNR difference| per image")
    ap.add_argument("--out", default=None, help="write the comparison as Markdown")
    a = ap.parse_args(argv)

    if a.run and (a.recompute or not os.path.exists(os.path.join(a.run, "metrics.csv"))):
        import json
        import tempfile
        import metrics
        with open(os.path.join(a.run, "manifest.json")) as f:
            man = json.load(f)
        for e in man["pairs"]:
            for k, sub in (("test", ("gps", "baseline_dofgs", "baseline_postdof", "baseline_gs_pinhole", "baseline_accum64", ".")), ("ref", ("ref", "."))):
                if not os.path.exists(e[k]):
                    for d in sub:
                        cand = os.path.join(a.run, d, os.path.basename(e[k]))
                        if os.path.exists(cand):
                            e[k] = cand
                            break
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(man, f)
        rows = metrics.evaluate_manifest(f.name)
        new = [{k: ("" if v is None else v) for k, v in r.items()} for r in rows]
    else:
        path = a.metrics or os.path.join(a.run, "metrics.csv")
        new = read(path)
    exp = {key(r): r for r in read(a.expected)}
    want = None if a.methods == "all" else set(a.methods.split(","))

    lines = ["| camera | effect | method | frames | PSNR table | PSNR re-run | dPSNR | SSIM table | SSIM re-run |",
             "|---|---|---|---|---|---|---|---|---|"]
    per_method, worst, n = {}, 0.0, 0
    for r in sorted(new, key=key):
        k = key(r)
        if want is not None and k[2] not in want:
            continue
        e = exp.get(k)
        if e is None:
            continue
        p_new, p_exp = num(r["psnr"]), num(e["psnr"])
        if p_new is None or p_exp is None:
            continue
        d = p_new - p_exp
        worst = max(worst, abs(d))
        n += 1
        per_method.setdefault((k[1], k[2], k[3]), []).append((r, e))
        lines.append(f"| c{k[0]:03d} | {k[1]} | {LABELS.get(k[2], k[2])} | {k[3]} | {p_exp:.2f} | {p_new:.2f} | "
                     f"{d:+.2f} | {num(e['ssim']):.4f} | {num(r['ssim']):.4f} |")
    if n == 0:
        print("no matching rows (check --methods and that the run used eval/configs/e8_baselines.yaml --scene quality)")
        return 1

    lines += ["", "Camera mean (the main-table cell):", "",
              "| effect | method | frames | cams | " + " | ".join(f"{m.upper()} table | {m.upper()} re-run" for m in KEYS) + " |",
              "|---|---|---|---|" + "---|---|" * len(KEYS)]
    for (eff, meth, fr), pairs in sorted(per_method.items()):
        cells = []
        for m in KEYS:
            ve = [num(e[m]) for _, e in pairs if num(e.get(m)) is not None]
            vn = [num(r[m]) for r, _ in pairs if num(r.get(m)) is not None]
            fmt = "{:.2f}" if m == "psnr" else "{:.4f}"
            cells.append((fmt.format(sum(ve) / len(ve)) if ve else "-") + " | " + (fmt.format(sum(vn) / len(vn)) if vn else "-"))
        lines.append(f"| {eff} | {LABELS.get(meth, meth)} | {fr} | {len(pairs)} | " + " | ".join(cells) + " |")
    verdict = "PASS" if worst <= a.tol_db else "CHECK"
    lines += ["", f"{n} images compared, max |dPSNR| = {worst:.3f} dB (tolerance {a.tol_db} dB): {verdict}"]
    text = "\n".join(lines)
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write("# Re-run vs. main table\n\n" + text + "\n")
    return 0 if verdict == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
