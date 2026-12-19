"""[Test: sample re-run] scripts/run_samples.py on CPU with a fake gps_headless.

Builds case folders laid out like release samples-v1 (jobs file with a UTF-8 BOM,
recorded_metrics.json, a timing-only case, a tiled case without a model), renders the
reference with the numpy backend and checks the per-view rows, the per-configuration
averages, the G1 / G2 / G3 byte-identity checks and the skip of the tiled case.
"""

import json
import os
import stat
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from test_pipeline_cpu import synthetic_scene  # noqa: E402

FAKE_GPS = r'''#!/usr/bin/env python3
import json, os, sys
import numpy as np
a = sys.argv[1:]
arg = lambda k: a[a.index(k) + 1]
jobs = json.load(open(arg("--jobs")))["jobs"]
cams = json.load(open(arg("--camera-path")))
W = int(arg("--set-target-width")); H = int(round(W * cams[0]["height"] / cams[0]["width"]))
out = arg("--out-dir"); os.makedirs(out, exist_ok=True)
for j in jobs:
    rng = np.random.default_rng(abs(hash(j["name"])) % 2**32)   # same image with or without compaction
    img = np.clip(np.linspace(0, 1, W)[None, :, None] * np.ones((H, 1, 3)) + rng.normal(0, 0.01, (H, W, 3)), 0, 1)
    if j.get("save_pfm", True):
        with open(os.path.join(out, j["name"] + ".pfm"), "wb") as f:
            f.write(b"PF\n%d %d\n-1.0\n" % (W, H)); f.write(img[::-1].astype("<f4").tobytes())
    ms = {"G1": 17.5, "G2": 15.0}.get(os.environ.get("GPS_GPU_ABLATION"), 10.0 if j.get("interleave_compaction", True) else 12.5)
    json.dump({"name": j["name"], "gpu_ms_median": ms}, open(os.path.join(out, j["name"] + ".json"), "w"))
'''


def write_bom_json(path, obj):
    with open(path, "w", encoding="utf-8-sig") as f:
        json.dump(obj, f)


def job(name, cam, **kw):
    j = {"name": name, "camera_index": cam, "frames": 4, "warmup_frames": 1, "seed": 17,
         "method": "interleaved", "interleave": 2, "frame_sampler": "ld_fixed_jitter",
         "interleave_compaction": True, "background": [1, 1, 1], "save_pfm": True,
         "reference": {"samples": 8, "seed": 0, "sampler": "sobol"}}
    j.update(kw)
    return j


def main():
    tmp = tempfile.mkdtemp()
    os.environ["PYTHONHASHSEED"] = "0"
    gps = os.path.join(tmp, "gps_headless")
    with open(gps, "w") as f:
        f.write(FAKE_GPS)
    os.chmod(gps, os.stat(gps).st_mode | stat.S_IEXEC)
    scene = {"model_path": "point_cloud/iteration_30000/point_cloud.ply", "camera_path": "cameras.json",
             "width": 48, "samples_per_pixel": 1}
    dof = {"focus_distance": 5.0, "aperture_radius": 0.05, "coc_max_px": 0}

    root = os.path.join(tmp, "samples", "图1A_DoF16_景深优秀样例")
    c1 = os.path.join(root, "objA")
    synthetic_scene(c1)
    write_bom_json(os.path.join(c1, "jobs_scps_ours.json"),
                   {"scene": scene, "jobs": [job("objA_c000_dof16", 0, dof=dof), job("objA_c001_dof16", 1, dof=dof)]})
    write_bom_json(os.path.join(c1, "recorded_metrics.json"), {"case_id": "objA", "Ours_PSNR": "40.0"})

    c2 = os.path.join(tmp, "samples", "图4", "1_Tiny_c000")
    synthetic_scene(c2)
    write_bom_json(os.path.join(c2, "jobs_speed_c000.json"), {"scene": scene, "jobs": [
        job("tiny_c000_gps_pinhole", 0, method=None, interleave=None, save_pfm=False),
        job("tiny_c000_scps_R2_dof16", 0, dof=dof, save_pfm=False)]})
    write_bom_json(os.path.join(c2, "recorded_metrics.json"), {"GPS_Pinhole_ms": 6.91})

    c3 = os.path.join(tmp, "samples", "图4", "3_Tiny_x4_c000")
    os.makedirs(c3)
    with open(os.path.join(c3, "cameras.json"), "w") as f:
        json.dump([], f)
    write_bom_json(os.path.join(c3, "jobs_speed_c000.json"), {"scene": scene, "jobs": []})

    out = os.path.join(tmp, "out")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_samples.py"), os.path.join(tmp, "samples"),
                        "--out", out, "--gps-bin", gps, "--ablation-bin", gps, "--ref-backend", "numpy", "--g3",
                        "--no-lpips", "--no-flip"],
                       capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    assert r.returncode == 0, "run_samples.py failed"

    res = json.load(open(os.path.join(out, "objA", "results.json")))
    assert len(res["per_view"]) == 2 and all(np.isfinite(v["psnr"]) for v in res["per_view"])
    cfg = res["per_config"]["objA_dof16"]
    assert cfg["views"] == 2 and abs(cfg["psnr"] - np.mean([v["psnr"] for v in res["per_view"]])) < 1e-9
    assert cfg["G3_identical_all"] is True and abs(cfg["speedup_G0_vs_G3"] - 1.25) < 1e-9
    assert cfg["G1_identical_all"] is True and abs(cfg["speedup_G0_vs_G1"] - 1.75) < 1e-9
    assert cfg["G2_identical_all"] is True and abs(cfg["speedup_G0_vs_G2"] - 1.5) < 1e-9
    assert "GPS_GPU_ABLATION=G1" in r.stdout
    assert res["recorded"]["Ours_PSNR"] == "40.0"

    t = json.load(open(os.path.join(out, "1_Tiny_c000", "results.json")))
    assert t["per_config"]["tiny_gps_pinhole"]["gpu_ms"] == 10.0 and "psnr" not in t["per_config"]["tiny_gps_pinhole"]
    assert "no point_cloud.ply" in r.stdout and not os.path.exists(os.path.join(out, "3_Tiny_x4_c000", "results.json"))
    assert len(json.load(open(os.path.join(out, "summary.json")))) == 2
    print("RUN_SAMPLES CPU TEST PASSED")


if __name__ == "__main__":
    main()
