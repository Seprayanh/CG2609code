"""[Evaluation pipeline] Experiment driver.

Runs one experiment config end to end:
jobs -> reference -> GPS/SCPS renders -> baselines -> metrics -> summary and plots.

Usage:
    python eval/run_eval.py eval/configs/e8_baselines.yaml --scene quality
    python eval/run_eval.py CONFIG --steps gps,metrics
    python eval/run_eval.py CONFIG --reference-from runs/<earlier run>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gpu_pick
import make_jobs
import metrics

DEFAULT_GPS_BIN = os.path.join(ROOT, "build", "gps", "build", "gps_headless")


def choose_gpu(explicit, need_gb, exclude=()):
    if explicit not in (None, "auto"):
        return str(explicit)
    sel = gpu_pick.pick(need_gb, 1, exclude=exclude)
    if not sel:
        print(f"waiting for a GPU with {need_gb} GB free ...", flush=True)
        while not sel:
            time.sleep(60)
            sel = gpu_pick.pick(need_gb, 1, exclude=exclude)
    return str(sel[0]["index"])


def launch(cmd, gpu, log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    print(f"[GPU {gpu}] {' '.join(cmd)}\n  log: {log_path}", flush=True)
    log = open(log_path, "w")
    return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log


def _mean(vals):
    vals = [float(v) for v in vals if v not in (None, "", "None")]
    return sum(vals) / len(vals) if vals else float("nan")


def summarize(rows, run, crop_rows=None):
    """Mean over cameras per (effect, variant, method, frames) + frame-time ratio vs pinhole."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["effect"], r["variant"], r.get("method") or metrics.DEFAULT_METHOD, int(r["frames"]))].append(r)
    multi = len({k[2] for k in groups}) > 1

    lines = ["| effect | variant | method | spp | PSNR | SSIM | LPIPS | FLIP | GPU ms | points |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    table = []
    for (eff, var, meth, fr), rs in sorted(groups.items()):
        rec = {"effect": eff, "variant": var, "method": meth, "frames": fr, "spp": rs[0]["spp"],
               "psnr": _mean(r.get("psnr") for r in rs), "ssim": _mean(r.get("ssim") for r in rs),
               "lpips": _mean(r.get("lpips") for r in rs), "flip": _mean(r.get("flip") for r in rs),
               "gpu_ms": _mean(r.get("gpu_ms_median") for r in rs), "points": _mean(r.get("points_mean") for r in rs),
               "n": len(rs)}
        table.append(rec)
        lines.append(f"| {eff} | {var} | {meth} | {rec['spp']} | {rec['psnr']:.2f} | {rec['ssim']:.4f} | "
                     f"{rec['lpips']:.4f} | {rec['flip']:.4f} | {rec['gpu_ms']:.2f} | {rec['points']:.3g} |")
    pin = {(t["variant"], t["method"], t["frames"]): t["gpu_ms"] for t in table if t["effect"] == "pinhole"}
    ratios = []
    for t in table:
        p = pin.get((t["variant"], t["method"], t["frames"])) or pin.get((t["variant"], metrics.DEFAULT_METHOD, t["frames"]))
        if p and t["effect"] != "pinhole" and t["gpu_ms"] == t["gpu_ms"]:
            t["time_ratio_vs_pinhole"] = t["gpu_ms"] / p
            ratios.append(f"| {t['effect']} | {t['variant']} | {t['method']} | {t['spp']} | {t['gpu_ms'] / p:.2f} |")
    md = "## Mean over cameras\n\n" + "\n".join(lines) + "\n"
    if ratios:
        md += ("\n## Frame time relative to pinhole\n\n"
               "| effect | variant | method | spp | ratio |\n|---|---|---|---|---|\n" + "\n".join(ratios) + "\n")
    crop_table = []
    if crop_rows:
        cg = defaultdict(list)
        for r in crop_rows:
            cg[(r["effect"], r["crop"], r.get("method") or metrics.DEFAULT_METHOD, r["variant"], int(r["frames"]))].append(r)
        cl = ["| effect | crop | method | variant | frames | cams | signed bias | RMSE | PSNR | lum. bias |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for (eff, crop, meth, var, fr), rs in sorted(cg.items()):
            rec = {"effect": eff, "crop": crop, "method": meth, "variant": var, "frames": fr, "n": len(rs),
                   "bias": _mean(r["bias"] for r in rs), "rmse": _mean(r["rmse"] for r in rs),
                   "psnr": _mean(r["psnr"] for r in rs), "lum_bias": _mean(r["lum_bias"] for r in rs)}
            crop_table.append(rec)
            cl.append(f"| {eff} | {crop} | {meth} | {var} | {fr} | {len(rs)} | {rec['bias']:+.4f} | {rec['rmse']:.4f} | "
                      f"{rec['psnr']:.2f} | {rec['lum_bias']:+.4f} |")
        md += ("\n## Crop regions (signed bias = mean(test - ref); lum. bias = opacity-mass proxy, "
               "mean Rec.709 luminance difference)\n\n" + "\n".join(cl) + "\n")
        with open(os.path.join(run, "summary_crops.json"), "w") as f:
            json.dump(crop_table, f, indent=1)
    if multi:
        md = f"Methods: {', '.join(sorted({k[2] for k in groups}))}\n\n" + md
    with open(os.path.join(run, "summary.md"), "w") as f:
        f.write(md)
    with open(os.path.join(run, "summary.json"), "w") as f:
        json.dump(table, f, indent=1)
    print(md)
    return table


def run_config(a, cfg_raw, tag=None):
    cfg = make_jobs.select_scene(cfg_raw, tag)
    run = a.out or os.path.join(ROOT, "runs", cfg["name"])
    if tag is not None and a.out:
        run = os.path.join(a.out, cfg["name"])
    steps = set(a.steps.split(","))
    res = cfg.get("resources") or {}
    need_ref = a.need_gb_ref or float(res.get("ref_gb", 8))
    need_gps = a.need_gb_gps or float(res.get("gps_gb", 10))

    if "jobs" in steps or not os.path.exists(os.path.join(run, "manifest.json")):
        argv = [a.config, "--out", run]
        if tag is not None:
            argv += ["--scene", tag]
        if a.reference_from:
            argv += ["--reference-from", a.reference_from]
        make_jobs.main(argv)
    with open(os.path.join(run, "manifest.json")) as f:
        man = json.load(f)
    scene = man["scene"]

    procs = []
    used = []
    if "ref" in steps:
        make_jobs.reuse_references(run, a.reference_from.split(",") if a.reference_from else man.get("reference_from"),
                                   verbose=False)
        with open(os.path.join(run, "jobs_ref.json")) as f:
            missing = [j["name"] for j in json.load(f)["jobs"]
                       if not os.path.exists(os.path.join(run, "ref", j["name"] + ".pfm"))]
        if not missing:
            print("reference: all images present (rendered or reused), nothing to render")
            steps.discard("ref")
    if "ref" in steps:
        gpu = choose_gpu(a.ref_gpu, need_ref)
        used.append(int(gpu))
        ck = ",".join(str(c) for c in (cfg.get("reference") or {}).get("checkpoints", []))
        cmd = [sys.executable, os.path.join(ROOT, "reference", "render_reference.py"),
               "--jobs", os.path.join(run, "jobs_ref.json"), "--model-path", scene["model_path"],
               "--camera-path", scene["camera_path"], "--width", str(scene["width"]),
               "--out-dir", os.path.join(run, "ref"), "--backend", a.ref_backend, "--skip-existing"]
        if ck:
            cmd += ["--checkpoints", ck]
        p, log = launch(cmd, gpu, os.path.join(run, "logs", "ref.log"))
        procs.append(("ref", p, log))
        if not a.parallel:
            p.wait()
            log.close()
            if p.returncode != 0:
                sys.exit(f"reference failed, see {run}/logs/ref.log")
            procs.clear()
    if "gps" in steps:
        if not os.path.exists(a.gps_bin):
            sys.exit(f"{a.gps_bin} not found: build it with scripts/build_gps.sh")
        gpu = choose_gpu(a.gps_gpu, need_gps, exclude=used if a.parallel else ())
        g = cfg.get("gps") or {}
        cmd = [a.gps_bin, "--model-path", scene["model_path"], "--camera-path", scene["camera_path"],
               "--set-target-width", str(scene["width"]), "--samples-per-pixel", str(scene["samples_per_pixel"]),
               "--supersampling-factor", str(g.get("supersampling_factor", 2)),
               "--jobs", os.path.join(run, "jobs_gps.json"), "--out-dir", os.path.join(run, "gps")]
        cmd += [str(x) for x in g.get("extra_args", [])]
        p, log = launch(cmd, gpu, os.path.join(run, "logs", "gps.log"))
        procs.append(("gps", p, log))
    for name, p, log in procs:
        p.wait()
        log.close()
        if p.returncode != 0:
            sys.exit(f"{name} failed (exit {p.returncode}), see {run}/logs/{name}.log")

    if "baseline" in steps:
        for b in man.get("baselines") or []:
            gpu = choose_gpu(a.ref_gpu, b["need_gb"])
            cmd = [sys.executable, b["script"], "--jobs", b["jobs"], "--model-path", scene["model_path"],
                   "--camera-path", scene["camera_path"], "--width", str(scene["width"]), "--out-dir", b["out_dir"]]
            cmd += [str(x) for x in b.get("args") or []]
            p, log = launch(cmd, gpu, os.path.join(run, "logs", f"baseline_{b['name']}.log"))
            p.wait()
            log.close()
            if p.returncode != 0:
                sys.exit(f"baseline {b['name']} failed, see {run}/logs/baseline_{b['name']}.log")

    if "gsplat_time" in steps and man.get("gsplat_time"):
        gt = man["gsplat_time"]
        gpu = choose_gpu(a.ref_gpu, gt["need_gb"])
        cmd = [sys.executable, os.path.join(HERE, "tools", "time_gsplat.py"), "--jobs", gt["jobs"],
               "--model-path", scene["model_path"], "--camera-path", scene["camera_path"],
               "--width", str(scene["width"]), "--out-dir", gt["out_dir"], "--backend", a.gsplat_time_backend]
        if a.fake_oom_gaussians is not None:
            cmd += ["--fake-oom-gaussians", str(a.fake_oom_gaussians)]
        p, log = launch(cmd, gpu, os.path.join(run, "logs", "gsplat_time.log"))
        p.wait()
        log.close()
        if p.returncode != 0:
            sys.exit(f"gsplat_time failed, see {run}/logs/gsplat_time.log")

    if "metrics" in steps:
        crop_rows = []
        rows = metrics.evaluate_manifest(os.path.join(run, "manifest.json"), use_lpips=not a.no_lpips,
                                         use_flip=not a.no_flip, crop_rows=crop_rows)
        metrics.write_csv(rows, os.path.join(run, "metrics.csv"))
        if crop_rows:
            metrics.write_csv(crop_rows, os.path.join(run, "metrics_crops.csv"))
        if rows:
            summarize(rows, run, crop_rows)
    if "plots" in steps and os.path.exists(os.path.join(run, "metrics.csv")):
        out = os.path.join(run, "plots")
        subprocess.run([sys.executable, os.path.join(HERE, "plots.py"), "curves", os.path.join(run, "metrics.csv"),
                        "--out", out], check=False)
        if man.get("methods"):
            subprocess.run([sys.executable, os.path.join(HERE, "plots.py"), "methods",
                            os.path.join(run, "metrics.csv"), "--out", out], check=False)
        if os.path.exists(os.path.join(run, "metrics_crops.csv")):
            subprocess.run([sys.executable, os.path.join(HERE, "plots.py"), "crops",
                            os.path.join(run, "metrics_crops.csv"), "--out", out], check=False)
    return run


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--out", default=None, help="run dir (with 'scenes:': parent dir of the per-scene runs)")
    ap.add_argument("--steps", default="jobs,ref,gps,baseline,gsplat_time,metrics,plots")
    ap.add_argument("--scene", default=None,
                    help="only these tags (comma separated) of a config with 'scenes:' (default: all)")
    ap.add_argument("--reference-from", default=None,
                    help="comma separated run dirs whose identical references are reused (replaces the config's)")
    ap.add_argument("--gps-bin", default=DEFAULT_GPS_BIN)
    ap.add_argument("--ref-gpu", default="auto")
    ap.add_argument("--gps-gpu", default="auto")
    ap.add_argument("--need-gb-ref", type=float, default=None)
    ap.add_argument("--need-gb-gps", type=float, default=None)
    ap.add_argument("--parallel", action="store_true", help="run reference and GPS at the same time (2 GPUs)")
    ap.add_argument("--ref-backend", default="gsplat")
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--gsplat-time-backend", default="gsplat", choices=["gsplat", "fake"],
                    help="fake = CPU stand-in for tests/test_pipeline_cpu.py only")
    ap.add_argument("--fake-oom-gaussians", type=float, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    tags = make_jobs.scene_tags(cfg)
    if a.scene is not None:
        tags = [t for t in a.scene.split(",") if t]
    if not tags:
        return [run_config(a, cfg)]
    return [run_config(a, cfg, t) for t in tags]


if __name__ == "__main__":
    main()
