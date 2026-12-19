#!/usr/bin/env python3
"""[Experiments] Re-runs the sample cases of release samples-v1 and compares them with the recorded numbers.

A case folder holds cameras.json, point_cloud/iteration_30000/point_cloud.ply (or
generate_tiled_ply.sh for the tiled scaling scenes), one jobs_*.json and recorded_metrics.json.
For every case this script
  1. renders the jobs with gps_headless (SCPS),
  2. renders the reference with reference/render_reference.py (jobs that save images),
  3. computes PSNR / SSIM / LPIPS / FLIP per view and averages them per configuration,
  4. prints the result next to recorded_metrics.json and writes <out>/<case>/results.json.
Timing-only jobs (save_pfm = false, Fig. 4) report the median GPU time per frame instead.

Usage:
    python scripts/run_samples.py <folder> [<folder> ...] --out runs/samples
      <folder> is a case folder or any folder above case folders (searched recursively)
    --g3                 also run every job with interleave_compaction = false (Fig. 3, variant G3)
                         and check that its images are byte-identical to G0
    --ablation-bin PATH  gps_headless_ablation built by experiments/gpu_ablation/build_ablation.py:
                         also run variants G1 (GPS_GPU_ABLATION=G1, no kernel specialization) and
                         G2 (GPS_GPU_ABLATION=G2, no early class testing) and compare them with G0
    --generate-tiled     build missing tiled scenes (x4 / x9 / x16) with eval/tools/replicate_scene.py
    --only-gps           skip reference rendering and metrics (timing only)
    --no-lpips --no-flip skip these metrics
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))
DEFAULT_GPS_BIN = os.path.join(ROOT, "build", "gps", "build", "gps_headless")
METRIC_KEYS = ("psnr", "ssim", "lpips", "flip")


def find_cases(paths):
    cases = []
    for p in paths:
        for cams in sorted(glob.glob(os.path.join(p, "**", "cameras.json"), recursive=True)):
            d = os.path.dirname(cams)
            if glob.glob(os.path.join(d, "jobs_*.json")):
                cases.append(os.path.abspath(d))
    return sorted(set(cases))


def load_json(path):
    with open(path, encoding="utf-8-sig") as f:  # some sample files were written with a BOM
        return json.load(f)


def has_model(case):
    return bool(glob.glob(os.path.join(case, "point_cloud", "*", "point_cloud.ply")))


def generate_tiled(case):
    """Tiled scaling scene: same grid as the case's generate_tiled_ply.sh, built with the repository tool."""
    script = os.path.join(case, "generate_tiled_ply.sh")
    m = re.search(r"--grid\s+(\d+)\s+(\d+)", open(script, encoding="utf-8").read())
    src = glob.glob(os.path.join(os.path.dirname(case), "*_x1_*"))
    if not (m and src):
        sys.exit(f"{case}: cannot read the grid from generate_tiled_ply.sh or find the x1 source scene")
    cmd = [sys.executable, os.path.join(ROOT, "eval", "tools", "replicate_scene.py"), src[0],
           "--grid", m.group(1), m.group(2), "--drop-sh", "--out", case]
    print("  generating tiled scene:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def run(cmd, log_path, env=None):
    print("  $", " ".join(f"{k}={v}" for k, v in (env or {}).items()), " ".join(cmd))
    with open(log_path, "w") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, **env) if env else None)
    if r.returncode != 0:
        sys.exit(f"command failed (exit {r.returncode}), see {log_path}")


def render_gps(a, case, jobs_path, scene, out_dir, log_path, binary=None, env=None):
    os.makedirs(out_dir, exist_ok=True)
    ss = next((j.get("supersampling_factor") for j in load_json(jobs_path)["jobs"]
               if j.get("supersampling_factor")), 2)
    run([binary or a.gps_bin, "--model-path", case, "--camera-path", os.path.join(case, "cameras.json"),
         "--set-target-width", str(scene.get("width", 1920)),
         "--samples-per-pixel", str(scene.get("samples_per_pixel", 1)),
         "--supersampling-factor", str(ss), "--jobs", jobs_path, "--out-dir", out_dir], log_path, env)


def config_key(name):
    """Job name without the camera token: views of one configuration are averaged together."""
    return re.sub(r"_c\d{3}(?=_|$)", "", name)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gpu_ms(report_path):
    if not os.path.exists(report_path):
        return None
    return load_json(report_path).get("gpu_ms_median")


def mean_rows(rows, keys):
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        if vals:
            out[k] = statistics.fmean(vals)
    return out


def process_case(a, case):
    name = os.path.basename(case)
    out = os.path.join(os.path.abspath(a.out), name)
    os.makedirs(out, exist_ok=True)
    print(f"\n=== {name}")
    if not has_model(case):
        if a.generate_tiled and os.path.exists(os.path.join(case, "generate_tiled_ply.sh")):
            generate_tiled(case)
        else:
            print("  no point_cloud.ply (tiled scene: rerun with --generate-tiled); skipped")
            return None

    jobs_path = sorted(glob.glob(os.path.join(case, "jobs_*.json")))[0]
    spec = load_json(jobs_path)
    scene, jobs = spec["scene"], spec["jobs"]
    # write a BOM-free copy: the C++ JSON reader does not accept a BOM
    clean_jobs = os.path.join(out, "jobs.json")
    with open(clean_jobs, "w") as f:
        json.dump(spec, f, indent=1)

    render_gps(a, case, clean_jobs, scene, os.path.join(out, "gps"), os.path.join(out, "gps.log"))

    # Fig. 3 variants: G3 = same binary without warp compaction; G1 / G2 = ablation binary
    variant_dirs = {}
    scps_jobs = [j for j in jobs if j.get("save_pfm", True)
                 and j.get("method") == "interleaved" and (j.get("interleave") or 1) >= 2]
    variants = []
    if a.g3:
        variants.append(("G3", None, None, [dict(j, interleave_compaction=False) for j in scps_jobs]))
    if a.ablation_bin:
        for v in ("G1", "G2"):
            variants.append((v, a.ablation_bin, {"GPS_GPU_ABLATION": v}, scps_jobs))
    for v, binary, env, vjobs in variants:
        if not vjobs:
            continue
        vjobs_path = os.path.join(out, f"jobs_{v}.json")
        with open(vjobs_path, "w") as f:
            json.dump({"scene": scene, "jobs": vjobs}, f, indent=1)
        variant_dirs[v] = os.path.join(out, f"gps_{v}")
        render_gps(a, case, vjobs_path, scene, variant_dirs[v], os.path.join(out, f"gps_{v}.log"), binary, env)

    image_jobs = [j for j in jobs if j.get("save_pfm", True) and (j.get("dof") or j.get("motion"))]
    rows = []
    if image_jobs and not a.only_gps:
        ref_dir = os.path.join(out, "ref")
        run([sys.executable, os.path.join(ROOT, "reference", "render_reference.py"),
             "--jobs", clean_jobs, "--model-path", case, "--camera-path", os.path.join(case, "cameras.json"),
             "--width", str(scene.get("width", 1920)), "--out-dir", ref_dir, "--skip-existing",
             "--backend", a.ref_backend,
             "--only", ",".join(j["name"] for j in image_jobs)], os.path.join(out, "ref.log"))
        import metrics  # noqa: E402  (loads torch / lpips only when needed)
        for j in image_jobs:
            t = os.path.join(out, "gps", j["name"] + ".pfm")
            r = os.path.join(ref_dir, j["name"] + ".pfm")
            if not (os.path.exists(t) and os.path.exists(r)):
                print(f"  missing image for {j['name']}")
                continue
            m = metrics.compare(metrics.read_image(t), metrics.read_image(r),
                                use_lpips=not a.no_lpips, use_flip=not a.no_flip)
            rows.append(dict(job=j["name"], config=config_key(j["name"]), **{k: m.get(k) for k in METRIC_KEYS},
                             gpu_ms=gpu_ms(os.path.splitext(t)[0] + ".json")))
    else:
        for j in jobs:
            rows.append(dict(job=j["name"], config=config_key(j["name"]),
                             gpu_ms=gpu_ms(os.path.join(out, "gps", j["name"] + ".json"))))

    for v, vdir in variant_dirs.items():
        for r in rows:
            g0 = os.path.join(out, "gps", r["job"] + ".pfm")
            gv = os.path.join(vdir, r["job"] + ".pfm")
            if os.path.exists(g0) and os.path.exists(gv):
                r[f"{v}_identical"] = sha256(g0) == sha256(gv)
                r[f"{v}_gpu_ms"] = gpu_ms(os.path.splitext(gv)[0] + ".json")

    configs = {}
    for r in rows:
        configs.setdefault(r["config"], []).append(r)
    timing_keys = ("gpu_ms",) + tuple(f"{v}_gpu_ms" for v in variant_dirs)
    summary = {c: dict(views=len(rs), **mean_rows(rs, METRIC_KEYS + timing_keys))
               for c, rs in configs.items()}
    for c, s in summary.items():
        for v in variant_dirs:
            if f"{v}_gpu_ms" in s:
                s[f"{v}_identical_all"] = all(r.get(f"{v}_identical") for r in configs[c])
                s[f"speedup_G0_vs_{v}"] = s[f"{v}_gpu_ms"] / s["gpu_ms"] if s.get("gpu_ms") else None

    recorded_path = os.path.join(case, "recorded_metrics.json")
    recorded = load_json(recorded_path) if os.path.exists(recorded_path) else {}
    result = {"case": name, "jobs_file": os.path.basename(jobs_path), "per_view": rows,
              "per_config": summary, "recorded": recorded}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)

    for c, s in summary.items():
        vals = "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items())
        print(f"  {c}: {vals}")
    shown = {k: v for k, v in recorded.items() if re.search(r"PSNR|SSIM|LPIPS|FLIP|_ms$", k)}
    if shown:
        print("  recorded:", ", ".join(f"{k}={v}" for k, v in shown.items()))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "samples"))
    ap.add_argument("--gps-bin", default=DEFAULT_GPS_BIN)
    ap.add_argument("--ref-backend", default="gsplat", choices=["gsplat", "numpy"],
                    help="reference rasterizer (numpy: CPU, only for tiny test scenes)")
    ap.add_argument("--g3", action="store_true")
    ap.add_argument("--ablation-bin", default=None)
    ap.add_argument("--generate-tiled", action="store_true")
    ap.add_argument("--only-gps", action="store_true")
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--no-flip", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(a.gps_bin):
        sys.exit(f"{a.gps_bin} not found: build it with scripts/build_gps.sh")
    if a.ablation_bin and not os.path.exists(a.ablation_bin):
        sys.exit(f"{a.ablation_bin} not found: build it with experiments/gpu_ablation/build_ablation.py")
    cases = find_cases(a.paths)
    if not cases:
        sys.exit("no case folders (cameras.json + jobs_*.json) found")
    print(f"{len(cases)} case(s)")
    results = [r for r in (process_case(a, c) for c in cases) if r]
    with open(os.path.join(os.path.abspath(a.out), "summary.json"), "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print(f"\nsummary -> {os.path.join(os.path.abspath(a.out), 'summary.json')}")


if __name__ == "__main__":
    main()
