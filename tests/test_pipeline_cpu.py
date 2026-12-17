"""[Test: evaluation pipeline] End-to-end plumbing test on CPU with a fake renderer.

make_jobs -> reference (numpy) -> fake GPS output -> metrics -> summary -> tables.

Usage:
    python tests/test_pipeline_cpu.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "reference"))
sys.path.insert(0, os.path.join(ROOT, "eval"))

from image_io import read_pfm, write_pfm
from ply_io import GaussianScene, write_3dgs_ply
import make_jobs
import metrics
import render_reference
import run_eval


def synthetic_scene(d, n=150, seed=0):
    rng = np.random.default_rng(seed)
    means = np.stack([rng.uniform(-1, 1, n), rng.uniform(-0.7, 0.7, n), rng.uniform(2.5, 9, n)], -1)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    sh = np.zeros((n, 4, 3), np.float32)
    sh[:, 0] = rng.uniform(-1.5, 1.5, (n, 3))
    sh[:, 1:] = rng.normal(0, 0.1, (n, 3, 3))
    s = GaussianScene(means.astype(np.float32), q.astype(np.float32),
                      rng.uniform(0.02, 0.12, (n, 3)).astype(np.float32),
                      rng.uniform(0.3, 1.0, n).astype(np.float32), sh, 1)
    os.makedirs(os.path.join(d, "point_cloud", "iteration_30000"), exist_ok=True)
    write_3dgs_ply(os.path.join(d, "point_cloud", "iteration_30000", "point_cloud.ply"), s)
    cams = []
    for i, x in enumerate([0.0, 0.15]):
        cams.append({"id": i, "img_name": f"c{i}", "width": 800, "height": 600, "position": [x, 0, 0],
                     "rotation": np.eye(3).tolist(), "fx": 700.0, "fy": 700.0})
    with open(os.path.join(d, "cameras.json"), "w") as f:
        json.dump(cams, f)


def main():
    tmp = tempfile.mkdtemp()
    scene_dir = os.path.join(tmp, "scene")
    synthetic_scene(scene_dir)
    cfg = {
        "name": "cpu_pipeline",
        "scene": {"model_path": scene_dir, "width": 96},
        "cameras": [0, 1],
        "gps": {"frames": [1, 4], "samples_per_pixel": 1, "occlusion_culling": False},
        "reference": {"samples": 32, "checkpoints": [8, 32]},
        "effects": [{"name": "pinhole"},
                    {"name": "dof4", "dof": {"focus": "auto", "coc_px": 4, "at_depth_factor": 3.0}},
                    {"name": "mbcam", "motion": {"camera_shift_px": 6}},
                    {"name": "mbobj", "motion": {"object": {"auto_center": True, "half_size_frac": 0.4, "shift_px": 6}}}],
        "variants": [{"name": "ours"}, {"name": "fixedcut", "scale_alpha_cutoff": False}],
    }
    cfg_path = os.path.join(tmp, "cfg.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f)
    run = os.path.join(tmp, "run")
    make_jobs.main([cfg_path, "--out", run])
    jobs_gps = json.load(open(os.path.join(run, "jobs_gps.json")))["jobs"]
    jobs_ref = json.load(open(os.path.join(run, "jobs_ref.json")))["jobs"]
    resolved = json.load(open(os.path.join(run, "resolved.json")))
    assert len(jobs_ref) == 8 and len(jobs_gps) == 8 * 2 * 2, (len(jobs_ref), len(jobs_gps))
    r = resolved["cpu_pipeline_c000_dof4"]
    assert abs(r["coc_px_at_2zf"] - 3.0) < 1e-6, r
    j = next(j for j in jobs_gps if j["name"].endswith("mbobj_ours_f1"))
    assert "object" in j["motion"] and len(j["motion"]["object"]["aabb_min"]) == 3

    render_reference.main(["--jobs", os.path.join(run, "jobs_ref.json"), "--model-path", scene_dir,
                           "--width", "96", "--out-dir", os.path.join(run, "ref"), "--backend", "numpy",
                           "--checkpoints", "8,32"])
    rep = json.load(open(os.path.join(run, "ref", "cpu_pipeline_c000_dof4_ref.json")))
    assert "psnr_n8_vs_n32" in rep
    rng = np.random.default_rng(1)
    os.makedirs(os.path.join(run, "gps"))
    for jg in jobs_gps:
        ref_name = jg["name"].rsplit("_", 2)[0]
        ref = read_pfm(os.path.join(run, "ref", ref_name + ".pfm"))
        img = ref + rng.normal(0, 0.05 / np.sqrt(jg["frames"]), ref.shape).astype(np.float32)
        write_pfm(os.path.join(run, "gps", jg["name"] + ".pfm"), img)
        with open(os.path.join(run, "gps", jg["name"] + ".json"), "w") as f:
            json.dump({"gpu_ms_median": 10.0 + (3.0 if "dof" in jg else 0.0), "wall_ms_median": 11.0,
                       "points_mean": 1e6, "stage_ms_mean": {"preprocess": 2, "distribute": 1, "splat": 6, "resolve": 1}}, f)
    rows = metrics.evaluate_manifest(os.path.join(run, "manifest.json"), use_lpips=False, use_flip=False)
    assert len(rows) == len(jobs_gps), len(rows)
    metrics.write_csv(rows, os.path.join(run, "metrics.csv"))
    run_eval.summarize(rows, run)
    import plots
    plots.curves(os.path.join(run, "metrics.csv"), os.path.join(run, "plots"))
    by = {}
    for r_ in rows:
        by.setdefault((r_["effect"], r_["frames"]), []).append(r_["psnr"])
    assert np.mean(by[("dof4", 4)]) > np.mean(by[("dof4", 1)]) + 4, by
    assert os.path.exists(os.path.join(run, "plots", "psnr_vs_spp.png"))
    assert all("method" not in j and "interleave" not in j for j in jobs_gps)
    assert {r_["method"] for r_ in rows} == {"default"}

    methods_and_crops(tmp, scene_dir, run, cfg)
    blur_model_motion()
    e8_pipeline(tmp, scene_dir, run, cfg)
    repo_configs_parse()
    if os.environ.get("KEEP_TMP"):
        print(f"outputs kept in {tmp}")
    else:
        shutil.rmtree(tmp)
    print("PASS")
    return 0


CROP = [20, 16, 70, 46]
MOMENT_BIAS = 0.08


def fake_gps(run, jobs, rng, gpu_ms=lambda j: 10.0):
    os.makedirs(os.path.join(run, "gps"), exist_ok=True)
    for jg in jobs:
        ref_name = jg["name"].split("_ours")[0]
        ref = read_pfm(os.path.join(run, "ref", ref_name + ".pfm"))
        img = ref + rng.normal(0, 0.05 / np.sqrt(jg["frames"]), ref.shape).astype(np.float32)
        if jg.get("method") == "moment" and jg["camera_index"] == 0:
            img[CROP[1]:CROP[3], CROP[0]:CROP[2]] += MOMENT_BIAS
        write_pfm(os.path.join(run, "gps", jg["name"] + ".pfm"), img)
        rep = {"gpu_ms_median": gpu_ms(jg), "wall_ms_median": 11.0, "points_mean": 1e6,
               "stage_ms_mean": {"preprocess": 2, "distribute": 1, "splat": 6, "resolve": 1}}
        if "dof" in jg or "motion" in jg:
            rep.update({"method": jg.get("method", "interleaved"),
                        "interleave": jg.get("interleave", 2 if jg.get("method", "interleaved") == "interleaved" else 0),
                        "frame_sampler": jg.get("frame_sampler", "ld_fixed_jitter")})
        with open(os.path.join(run, "gps", jg["name"] + ".json"), "w") as f:
            json.dump(rep, f)


def methods_and_crops(tmp, scene_dir, run1, cfg1):
    import plots
    sys.path.insert(0, os.path.join(ROOT, "eval", "tools"))
    import compare_e0
    import ghosting_grid

    eff = {e["name"]: e for e in cfg1["effects"]}
    cfg = {
        "name": "cpu_methods",
        "scene": {"model_path": scene_dir, "width": 96},
        "cameras": [0, 1],
        "gps": {"frames": [1, 4, 16], "samples_per_pixel": 1, "occlusion_culling": False},
        "reference": {"samples": 32, "checkpoints": [8, 32]},
        "reference_from": [run1],
        "effects": [eff["pinhole"], eff["dof4"], dict(eff["mbcam"], cameras=[1])],
        "methods": [{"name": "r1", "method": "interleaved", "interleave": 1, "frame_sampler": "random"},
                    {"name": "r4", "method": "interleaved", "interleave": 4},
                    {"name": "moment", "method": "moment"}],
        "baselines": [{"name": "dofgs", "script": "dofgs_gsplat", "effects": ["dof4"]}],
        "crops": [{"name": "fg", "camera": 0, "rect": CROP}],
    }
    cfg_path = os.path.join(tmp, "cfg_methods.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f)
    run = os.path.join(tmp, "run_methods")
    make_jobs.main([cfg_path, "--out", run])
    jobs = json.load(open(os.path.join(run, "jobs_gps.json")))["jobs"]
    jref = json.load(open(os.path.join(run, "jobs_ref.json")))["jobs"]
    man = json.load(open(os.path.join(run, "manifest.json")))
    assert len(jref) == 5 and len(jobs) == 6 + 18 + 9, (len(jref), len(jobs))
    for j in jobs:
        if "dof" in j or "motion" in j:
            assert j["method"] in ("interleaved", "moment"), j
            assert j.get("interleave") == {"r1": 1, "r4": 4}.get(j["name"].split("_")[-2]), j
            assert j.get("frame_sampler") == {"r1": "random"}.get(j["name"].split("_")[-2]), j
        else:
            assert "method" not in j and "interleave" not in j and "frame_sampler" not in j, j
    assert any(j["name"] == "cpu_methods_c000_dof4_ours_r4_f16" for j in jobs)
    reused = json.load(open(os.path.join(run, "ref", "reused.json")))
    assert len(reused) == 5, reused
    assert all(os.path.exists(os.path.join(run, "ref", j["name"] + ".pfm")) for j in jref)
    assert os.path.islink(os.path.join(run, "ref", "cpu_methods_c001_mbcam.pfm"))
    assert os.path.exists(os.path.join(run, "ref", "cpu_methods_c000_dof4_n8.pfm"))
    cfg_b = dict(cfg, name="cpu_methods_b", effects=[{"name": "dof4", "dof": {"focus": "auto", "coc_px": 5}}])
    with open(os.path.join(tmp, "cfg_b.yaml"), "w") as f:
        yaml.safe_dump(cfg_b, f)
    make_jobs.main([os.path.join(tmp, "cfg_b.yaml"), "--out", os.path.join(tmp, "run_b")])
    assert not os.path.exists(os.path.join(tmp, "run_b", "ref", "reused.json"))
    assert all((p["meta"]["camera"] == 0) == bool(p.get("crops")) for p in man["pairs"])
    base = [p for p in man["pairs"] if p["meta"]["variant"] == "baseline"]
    assert len(base) == 2 and {p["meta"]["method"] for p in base} == {"dofgs"}
    assert len(json.load(open(os.path.join(run, "jobs_baseline_dofgs.json")))["jobs"]) == 2

    rng = np.random.default_rng(2)
    fake_gps(run, jobs, rng, gpu_ms=lambda j: 10.0 + (0.5 if j.get("interleave") == 4 else 0.0))
    os.makedirs(os.path.join(run, "baseline_dofgs"))
    for p in base:
        img = read_pfm(p["ref"]).copy()
        if p["meta"]["camera"] == 0:
            img[CROP[1]:CROP[3], CROP[0]:CROP[2]] += 0.05
        write_pfm(p["test"], img)

    crop_rows = []
    rows = metrics.evaluate_manifest(os.path.join(run, "manifest.json"), use_lpips=False, use_flip=False,
                                     crop_rows=crop_rows)
    assert len(rows) == len(jobs) + 2, len(rows)
    assert {r["method"] for r in rows} == {"default", "r1", "r4", "moment", "dofgs"}
    assert all(r["method_echo"] == {"r1": "interleaved", "r4": "interleaved", "moment": "moment"}[r["method"]]
               for r in rows if r["method"] in ("r1", "r4", "moment"))
    assert all(r["frame_sampler"] == ("random" if r["method"] == "r1" else "ld_fixed_jitter")
               for r in rows if r["method"] in ("r1", "r4", "moment"))
    assert all("frame_sampler" not in r for r in rows if r["method"] in ("default", "dofgs"))
    metrics.write_csv(rows, os.path.join(run, "metrics.csv"))
    metrics.write_csv(crop_rows, os.path.join(run, "metrics_crops.csv"))
    assert len(crop_rows) == 3 + 9 + 1, len(crop_rows)
    cb = {(c["effect"], c["method"], c["frames"]): c for c in crop_rows}
    assert abs(cb[("dof4", "moment", 16)]["bias"] - MOMENT_BIAS) < 0.01, cb[("dof4", "moment", 16)]
    assert abs(cb[("dof4", "r4", 16)]["bias"]) < 0.01
    assert abs(cb[("dof4", "dofgs", 1)]["lum_bias"] - 0.05) < 1e-4
    assert cb[("dof4", "moment", 16)]["rmse"] > 3 * cb[("dof4", "r4", 16)]["rmse"]
    mrow = next(r for r in rows if r["test"] == "cpu_methods_c000_dof4_ours_moment_f16.pfm")
    assert abs(mrow["crop_fg_bias"] - MOMENT_BIAS) < 0.01 and "crop_fg_rmse" in mrow
    assert "crop_fg_bias" not in next(r for r in rows if r["camera"] == 1)

    table = run_eval.summarize(rows, run, crop_rows)
    md = open(os.path.join(run, "summary.md")).read()
    assert "| dof4 | ours | moment |" in md and "## Crop regions" in md
    t = {(x["effect"], x["method"], x["frames"]): x for x in table}
    assert abs(t[("dof4", "r4", 16)]["time_ratio_vs_pinhole"] - 1.05) < 1e-9
    assert abs(t[("dof4", "moment", 16)]["time_ratio_vs_pinhole"] - 1.0) < 1e-9

    pdir = os.path.join(run, "plots")
    plots.curves(os.path.join(run, "metrics.csv"), pdir)
    written = plots.methods_plots(os.path.join(run, "metrics.csv"), pdir, ablation_frames=(4, 16))
    plots.crops_plots(os.path.join(run, "metrics_crops.csv"), pdir)
    for fn in ["psnr_vs_frames_by_method.png", "r_ablation.png", "time_ratio_by_method.png", "crop_bias.png"]:
        assert os.path.exists(os.path.join(pdir, fn)), fn
    assert len(written) == 3
    cbj = json.load(open(os.path.join(pdir, "crop_bias.json")))
    assert {(c["method"], c["frames"]) for c in cbj} >= {("moment", 16), ("r4", 16), ("dofgs", 1)}

    outs = ghosting_grid.main([run, "--auto", "--out-dir", os.path.join(run, "grids")])
    assert len(outs) == 2 and all(os.path.exists(o) for o in outs)
    man2 = ghosting_grid.load_manifest(run)
    grid, cell, cells = ghosting_grid.build_grid(man2, 0, "dof4", CROP, ["moment", "r4", "dofgs", "ref"],
                                                 [1, 4, 16], scale=1)
    assert grid.shape == (3 * 30 + 2 * 4, 4 * 50 + 3 * 4, 3) and cell == (50, 30)
    assert cells[(4, "dofgs")] is not None and cells[(16, "ref")] is not None
    assert cells[(16, "moment")].mean() > cells[(16, "ref")].mean() + 0.05

    r1 = {(r["camera"], r["effect"], r["frames"]): r["psnr"] for r in rows if r["method"] == "r1"}
    shared = {f"other_config_c{c:03d}_{e}_f{fr}": {"shared": {"psnr": v + 0.1}} for (c, e, fr), v in r1.items()}
    sp = os.path.join(tmp, "shared.json")
    with open(sp, "w") as f:
        json.dump(shared, f)
    res = compare_e0.compare(run, "r1", 0.3, [sp])
    assert res["pass"] and len(res["cases"]) == len(r1), res
    assert all(abs(c["psnr_diff"] + 0.1) < 1e-9 for c in res["cases"])
    assert all(abs(c["time_ratio_vs_pinhole"] - 1.0) < 1e-9 for c in res["cases"])
    assert not compare_e0.compare(run, "r1", 0.05, [sp])["pass"]

    cfg_s = {"name": "cpu_scal", "scene": {"model_path": scene_dir, "width": 96},
             "scenes": [{"tag": "a", "model_path": scene_dir}, {"tag": "b", "model_path": scene_dir}],
             "cameras": [0], "gps": {"frames": [2]}, "reference": {"samples": 1},
             "effects": [eff["pinhole"], eff["dof4"]],
             "methods": [{"name": "r4", "method": "interleaved", "interleave": 4}, {"name": "moment", "method": "moment"}],
             "frame_sampler": "ld"}
    with open(os.path.join(tmp, "cfg_s.yaml"), "w") as f:
        yaml.safe_dump(cfg_s, f)
    runs = run_eval.main([os.path.join(tmp, "cfg_s.yaml"), "--out", os.path.join(tmp, "scal"), "--steps", "jobs"])
    assert [os.path.basename(r_) for r_ in runs] == ["cpu_scal_a", "cpu_scal_b"], runs
    for r_ in runs:
        for j in json.load(open(os.path.join(r_, "jobs_gps.json")))["jobs"]:
            assert j["frame_sampler"] == "ld", j
            os.makedirs(os.path.join(r_, "gps"), exist_ok=True)
            with open(os.path.join(r_, "gps", j["name"] + ".json"), "w") as f:
                json.dump({"gpu_ms_median": 10.0 if "dof" not in j else 11.0}, f)
    plots.scaling(runs, os.path.join(tmp, "scal", "plots"))
    sj = json.load(open(os.path.join(tmp, "scal", "plots", "scaling.json")))
    assert set(sj) == {"pinhole", "dof4/r4", "dof4/moment"}, sj
    rj = json.load(open(os.path.join(tmp, "scal", "plots", "scaling_ratio.json")))
    assert abs(rj["dof4/r4"][0][1] - 1.1) < 1e-9
    print("plan-v2 methods / crops / reuse / baselines / scenes: OK")


def blur_model_motion():
    sys.path.insert(0, os.path.join(ROOT, "eval", "baselines"))
    import blur_model as bm
    import dofgs_gsplat
    from cameras import pose_to_c2w
    rng = np.random.default_rng(7)
    f, n, eps = 900.0, 64, 0.3
    w2c = np.eye(4)
    d = np.zeros((n, 3))
    d[:, :2] = rng.uniform(-0.05, 0.05, (n, 2))
    z = rng.uniform(2.0, 9.0, n)
    mu_b = np.stack([np.zeros(n), np.zeros(n), z], -1)
    x_close = mu_b + 0.5 * d
    q = rng.normal(size=(n, 4))
    cov3 = bm.covariances(q, rng.uniform(0.01, 0.08, (n, 3)))
    op = rng.uniform(0.2, 1.0, n)
    dof = {"aperture_radius": 0.03, "focus_distance": 4.0, "coc_max_px": 64}
    for use_dof in (False, True):
        mu, cov, ob, info = bm.blurred_gaussians(x_close, cov3, op, w2c, f, dof if use_dof else None, d)
        assert np.allclose(mu, x_close - 0.5 * d) and np.allclose(mu, mu_b)
        a, b = info["cov2"], info["cov2b"]
        d2 = f * d[:, :2] / z[:, None]
        c2 = (info["c"] ** 2 / 4.0) if use_dof else 0.0
        if use_dof:
            assert np.allclose(info["c"], np.minimum(f * 0.03 * np.abs(1 / z - 1 / 4.0), 64))
        assert np.allclose(b[0] - a[0], c2 + d2[:, 0] ** 2 / 12, rtol=1e-9, atol=1e-9)
        assert np.allclose(b[2] - a[2], c2 + d2[:, 1] ** 2 / 12, rtol=1e-9, atol=1e-9)
        assert np.allclose(b[1] - a[1], d2[:, 0] * d2[:, 1] / 12, rtol=1e-9, atol=1e-9)
        det = (a[0] + eps) * (a[2] + eps) - a[1] ** 2
        detb = (b[0] + eps) * (b[2] + eps) - b[1] ** 2
        assert np.allclose(ob, op * np.sqrt(det / detb)) and np.all(ob <= op + 1e-12)
        assert np.allclose(ob * np.sqrt(detb), op * np.sqrt(det))
        assert np.allclose(cov - cov3, np.einsum("ni,nj->nij", d, d) / 12
                           + (((info["c"] * z / f) ** 2 / 4)[:, None, None] * np.eye(3) if use_dof else 0))
    mu, cov, ob, _ = bm.blurred_gaussians(x_close, cov3, op, w2c, f)
    assert mu is x_close and cov is cov3 and ob is op
    c2w_close = pose_to_c2w([0.2, -0.1, 0.0], np.eye(3))
    ang = 0.05
    Rz = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    c2w_open = pose_to_c2w([0.35, -0.1, 0.05], Rz)
    M = bm.open_to_close(c2w_close, np.linalg.inv(c2w_open))
    xs = rng.uniform(-1, 1, (20, 3)) + [0, 0, 5]
    dd, xc = bm.motion_displacement(xs, M)
    proj = lambda c2w, p: (np.linalg.inv(c2w)[:3, :3] @ p.T).T + np.linalg.inv(c2w)[:3, 3]
    assert np.allclose(proj(c2w_open, xs), proj(c2w_close, xs - dd)) and xc is xs
    sel = (np.arange(20) % 2).astype(float)
    dd, xc = bm.motion_displacement(xs, None, sel, np.array([0.1, 0, 0]), np.zeros(3))
    assert np.allclose(dd[1::2], [-0.1, 0, 0]) and np.allclose(dd[::2], 0) and np.allclose(xc, xs)
    print("blur model (DOF-GS-style motion): OK")


def e8_pipeline(tmp, scene_dir, run1, cfg1):
    import copy
    import plots
    sys.path.insert(0, os.path.join(ROOT, "eval", "tools"))
    import time_gsplat
    e8 = yaml.safe_load(open(os.path.join(ROOT, "eval", "configs", "e8_baselines.yaml")))
    eff1 = {e["name"]: e for e in cfg1["effects"]}
    fx = [{"name": "pinhole"}, {"name": "dof16", "dof": eff1["dof4"]["dof"]},
          {"name": "mbcam48", "motion": eff1["mbcam"]["motion"]}]
    big = os.path.join(tmp, "scene_big")
    huge = os.path.join(tmp, "scene_huge")
    synthetic_scene(big, n=300, seed=3)
    synthetic_scene(huge, n=500, seed=4)
    cfg = copy.deepcopy(e8)
    cfg.update({"scene": {"model_path": scene_dir, "width": 96}, "cameras": [0, 1], "effects": copy.deepcopy(fx),
                "gps": dict(cfg["gps"], frames=[4], warmup_frames=1)})
    cfg["gsplat_time"]["warmup_frames"] = 1
    qual = next(s for s in cfg["scenes"] if s["tag"] == "quality")
    qual["model_path"] = scene_dir
    qc = qual["config"]
    qc.update({"cameras": [0, 1], "effects": copy.deepcopy(fx), "reference": {"samples": 32, "checkpoints": [8, 32]},
               "reference_from": [run1], "crops": [{"name": "fg", "camera": 0, "rect": CROP}]})
    for b in qc["baselines"]:
        if b["name"] == "accum64":
            b["from_reference"] = {"checkpoint": 8}
    cfg["scenes"] = [qual, {"tag": "x1", "model_path": scene_dir}, {"tag": "x4", "model_path": big},
                     {"tag": "x9", "model_path": huge}]
    cp = os.path.join(tmp, "cfg_e8.yaml")
    with open(cp, "w") as f:
        yaml.safe_dump(cfg, f)
    out = os.path.join(tmp, "e8")
    runs = run_eval.main([cp, "--out", out, "--steps", "jobs"])
    assert [os.path.basename(r) for r in runs] == [f"e8_baselines_{t}" for t in ("quality", "x1", "x4", "x9")], runs
    rq, rx1, rx4, rx9 = runs

    man = json.load(open(os.path.join(rq, "manifest.json")))
    jobs = json.load(open(os.path.join(rq, "jobs_gps.json")))["jobs"]
    assert len(jobs) == 2 * (1 + 2 * 4) and all(j["frames"] == 64 for j in jobs), len(jobs)
    for j in jobs:
        tag = j["name"].rsplit("_f", 1)[0].split("_ours")[-1].lstrip("_") or "default"
        if tag in ("gps_pinhole", "default"):
            assert not any(k in j for k in ("dof", "motion", "method", "interleave")), j
        else:
            assert j["method"] == {"moment": "moment", "r2": "interleaved", "r4": "interleaved"}[tag], j
            assert ("dof" in j) != ("motion" in j)
    assert {p["meta"]["method"] for p in man["pairs"]} == {"default", "gps_pinhole", "moment", "r2", "r4",
                                                           "gs_pinhole", "accum64", "dofgs", "postdof"}
    assert not any("expect" in p for p in man["pairs"] if p["meta"]["method"] == "gps_pinhole")
    assert len(json.load(open(os.path.join(rq, "ref", "reused.json")))) == 6
    assert sorted(b["name"] for b in man["baselines"]) == ["dofgs", "postdof"]
    pp = json.load(open(os.path.join(rq, "jobs_baseline_postdof.json")))["jobs"]
    assert len(pp) == 2 and all(j["color_from"].endswith("_dof16_ours_gps_pinhole_f64.pfm") for j in pp)
    assert all("dof" in j for j in pp)
    dg = json.load(open(os.path.join(rq, "jobs_baseline_dofgs.json")))["jobs"]
    assert sorted(("dof" in j, "motion" in j) for j in dg) == [(False, True)] * 2 + [(True, False)] * 2
    gsp = [p for p in man["pairs"] if p["meta"]["method"] == "gs_pinhole"]
    assert len(gsp) == 4 and all(p["test"].endswith(f"_c00{p['meta']['camera']}_pinhole.pfm") for p in gsp)
    acc = [p for p in man["pairs"] if p["meta"]["method"] == "accum64"]
    assert len(acc) == 4 and all(p["test"].endswith("_n8.pfm") and p["meta"]["frames"] == 8 for p in acc)
    assert "gsplat_time" not in man and "timing_rows" not in man
    rng = np.random.default_rng(5)
    fake_gps(rq, jobs, rng, gpu_ms=lambda j: 10.0)
    for p in man["pairs"]:
        if p["meta"]["method"] in ("dofgs", "postdof"):
            os.makedirs(os.path.dirname(p["test"]), exist_ok=True)
            img = read_pfm(p["ref"]).copy()
            if p["meta"]["method"] == "dofgs" and p["meta"]["camera"] == 0:
                img[CROP[1]:CROP[3], CROP[0]:CROP[2]] += 0.05
            write_pfm(p["test"], img + (0.02 if p["meta"]["method"] == "postdof" else 0.0))
    run_eval.main([cp, "--out", out, "--scene", "quality", "--steps", "metrics", "--no-lpips", "--no-flip"])
    qrows = plots.read_rows(os.path.join(rq, "metrics.csv"))
    qm = {r["method"] for r in qrows}
    assert qm == {"default", "gps_pinhole", "moment", "r2", "r4", "gs_pinhole", "accum64", "dofgs", "postdof"}, qm

    for r_, n_ in ((rx1, 150), (rx4, 300), (rx9, 500)):
        m_ = json.load(open(os.path.join(r_, "manifest.json")))
        assert m_["timing_rows"] is True and m_["n_gaussians"] == n_
        tj = json.load(open(m_["gsplat_time"]["jobs"]))["jobs"]
        assert len(tj) == 2 * 3 * 4 and len(m_["timings"]) == len(tj)
        t0 = next(j for j in tj if j["name"].endswith("_c000_dof16_accum64_time"))
        assert t0["timer"] == {"mode": "accum", "samples": 64, "batch": 1, "frames": 4, "warmup_frames": 1,
                               "supersampling_factor": 2}, t0["timer"]
        assert "reference" not in t0 and "dof" in t0
        assert all(j["timer"]["samples"] == 1 for j in tj if j["timer"]["mode"] != "accum")
        for j in json.load(open(os.path.join(r_, "jobs_gps.json")))["jobs"]:
            os.makedirs(os.path.join(r_, "gps"), exist_ok=True)
            ms = {"moment": 11.0, "interleaved": 12.0 + (6.0 if j.get("interleave") == 4 else 0.0)}.get(j.get("method"), 10.0)
            with open(os.path.join(r_, "gps", j["name"] + ".json"), "w") as f:
                json.dump({"gpu_ms_median": ms * n_ / 150, "wall_ms_median": ms, "points_mean": 1e5,
                           "gpu_mem_used_mb": 1000.0 + n_, "method": j.get("method", "interleaved"),
                           "interleave": j.get("interleave", 2)}, f)
    run_eval.main([cp, "--out", out, "--scene", "x1,x4,x9", "--steps", "gsplat_time,metrics", "--ref-gpu", "0",
                   "--gsplat-time-backend", "fake", "--fake-oom-gaussians", "400", "--no-lpips", "--no-flip"])
    rep = json.load(open(os.path.join(rx4, "gsplat_time", "e8_baselines_x4_c000_dof16_dofgs_time.json")))
    assert rep["status"] == "OOM" and rep["gpu_ms_median"] is None and rep["n_gaussians"] == 300
    s1 = plots.read_rows(os.path.join(rx1, "metrics.csv"))
    tr = [r for r in s1 if r["variant"] == "timing"]
    assert len(tr) == 24 and {r["status"] for r in tr} == {"ok"}
    a64 = next(r for r in tr if r["method"] == "accum64" and r["effect"] == "dof16" and r["camera"] == "0")
    assert int(a64["renders_per_frame"]) == 64 and abs(float(a64["gpu_ms_median"]) - 64 * 1.15) < 1e-9
    pa = next(r for r in tr if r["method"] == "accum64" and r["effect"] == "pinhole")
    assert int(pa["renders_per_frame"]) == 1
    gr = [r for r in s1 if r["variant"] == "ours"]
    assert len(gr) == 2 * (1 + 2 * 4) and all(not r.get("psnr") and float(r["gpu_ms_median"]) > 0 for r in gr)
    assert all(float(r["gpu_mem_used_mb"]) == 1150.0 for r in gr)
    s9 = plots.read_rows(os.path.join(rx9, "metrics.csv"))
    assert {r["status"] for r in s9 if r["variant"] == "timing"} == {"OOM"}
    bad = time_gsplat.time_job(time_gsplat.FakeTimer(time_gsplat_scene(scene_dir)),
                               {"name": "bad", "timer": {"mode": "bogus"}}, [], 96)
    assert bad["status"] == "error" and "bogus" in bad["error"]

    written, agg = plots.e8_table([rq], [rx1, rx4, f"x9={rx9}"], os.path.join(tmp, "e8_results"))
    md = open(written[0]).read()
    assert all(os.path.exists(p) for p in written) and written[2].endswith("main_figure.png")
    tab = plots.read_rows(written[1])
    order = [r["method"] for r in tab]
    assert order == ["gs_pinhole", "gps_pinhole", "accum16", "accum64", "dofgs", "postdof", "moment", "r2", "r4"], order
    row = {r["method"]: r for r in tab}
    ref_ps = [metrics.psnr(np.clip(read_pfm(p["test"]), 0, 1).astype(np.float64),
                           np.clip(read_pfm(p["ref"]), 0, 1).astype(np.float64))
              for p in gsp if p["meta"]["effect"] == "dof16"]
    assert abs(float(row["gs_pinhole"]["dof16_psnr"]) - np.mean(ref_ps)) < 1e-6
    assert row["postdof"]["mbcam48_psnr"] == "" and row["accum16"]["dof16_psnr"] == ""
    assert abs(float(row["dofgs"]["dof16_crop_fg_bias"]) - 0.05) < 1e-4
    assert abs(float(row["moment"]["dof16_crop_fg_bias"]) - MOMENT_BIAS) < 0.01
    assert abs(float(row["r2"]["x1_dof16_ms"]) - 12.0) < 1e-9 and abs(float(row["r4"]["x4_mbcam48_ms"]) - 36.0) < 1e-9
    assert float(row["moment"]["x1_pinhole_ms"]) == 10.0
    assert row["dofgs"]["x4_dof16_ms"] == "OOM" and row["gs_pinhole"]["x4_dof16_ms"] != "OOM"
    assert row["accum64"]["x9_dof16_ms"] == "OOM" and float(row["r2"]["x9_dof16_ms"]) > 0
    assert float(row["gs_pinhole"]["x4_n_gaussians"]) == 300
    for s in ("= ref", "OOM", "n.a. (DoF only)", "n.a. (CPU filter)", "x4 (300) ms dof16 / mbcam48", "†",
              "## Speed detail", "GPS + interleaved R=2 (ours)"):
        assert s in md, s
    line = next(l_ for l_ in md.splitlines() if l_.startswith("| 3DGS + DOF-GS-style CoC |"))
    assert "OOM / OOM" in line
    print("E8 config / gsplat_time / timing rows / e8_table: OK")


def time_gsplat_scene(scene_dir):
    from ply_io import load_3dgs_ply
    return load_3dgs_ply(scene_dir)


def _no_clamp(d):
    """Effect definition without the CoC / motion clamp (the early configs used a clamp)."""
    return None if d is None else {k: v for k, v in d.items() if k not in ("coc_max_px", "motion_max_px")}


def repo_configs_parse():
    """Every committed config parses (methods, crops, baselines, scenes)."""
    import glob
    for p in sorted(glob.glob(os.path.join(ROOT, "eval", "configs", "*.yaml"))):
        cfg = yaml.safe_load(open(p))
        for tag in make_jobs.scene_tags(cfg) or [None]:
            c = make_jobs.select_scene(cfg, tag)
            make_jobs.parse_methods(c)
            make_jobs.parse_crops(c)
            for b in make_jobs.parse_baselines(c):
                assert b["script"] is None or os.path.exists(b["script"]), b
            make_jobs.parse_gsplat_time(c, dict(make_jobs.GPS_DEFAULTS, **(c.get("gps") or {})))
    e1 = yaml.safe_load(open(os.path.join(ROOT, "eval", "configs", "e1_interleave_bicycle.yaml")))
    rnd = {"frame_sampler": "random"}
    assert [(m["name"], m["fields"]) for m in make_jobs.parse_methods(e1)] == [
        ("r1", {"method": "interleaved", "interleave": 1, **rnd}), ("r2", {"method": "interleaved", "interleave": 2, **rnd}),
        ("r4", {"method": "interleaved", "interleave": 4, **rnd}), ("moment", {"method": "moment"}),
        ("r2_ld", {"method": "interleaved", "interleave": 2})]
    t4 = {e["name"]: e for e in yaml.safe_load(open(os.path.join(ROOT, "eval", "configs", "t4_dof_bicycle.yaml")))["effects"]}
    mb = {e["name"]: e for e in yaml.safe_load(open(os.path.join(ROOT, "eval", "configs", "mb_ablation_bicycle.yaml")))["effects"]}
    e0 = yaml.safe_load(open(os.path.join(ROOT, "eval", "configs", "e0_interleave_parity.yaml")))
    assert make_jobs.top_frame_sampler(e0) == "random"
    assert make_jobs.top_frame_sampler(e1) is None
    for fn in ["e0_interleave_parity", "e1_interleave_bicycle", "e3_multilayer_bias"]:
        c = yaml.safe_load(open(os.path.join(ROOT, "eval", "configs", fn + ".yaml")))
        for e in c["effects"]:
            src = t4.get(e["name"]) or mb[e["name"]]
            for k in ("dof", "motion"):
                assert _no_clamp(e.get(k)) == _no_clamp(src.get(k)), (fn, e["name"], k)
            samples = e.get("reference_samples", c["reference"]["samples"])
            assert samples == (256 if e["name"] in t4 else 128), (fn, e["name"], samples)
    e8 = yaml.safe_load(open(os.path.join(ROOT, "eval", "configs", "e8_baselines.yaml")))
    assert make_jobs.scene_tags(e8) == ["quality", "x1", "x4", "x9", "x16", "truck"]
    q8 = make_jobs.select_scene(e8, "quality")
    assert q8["cameras"] == [0, 50, 100] and q8["gps"]["frames"] == [64] and not q8.get("gsplat_time")
    assert q8["scene"]["model_path"] == "data/models/bicycle" and not q8.get("timing_rows")
    for e in q8["effects"]:
        src = t4.get(e["name"]) or mb[e["name"]]
        assert all(_no_clamp(e.get(k)) == _no_clamp(src.get(k)) for k in ("dof", "motion")), e
        assert e.get("reference_samples", q8["reference"]["samples"]) == (256 if e["name"] in t4 else 128), e
    e3c = yaml.safe_load(open(os.path.join(ROOT, "eval", "configs", "e3_multilayer_bias.yaml")))
    assert q8["crops"] == e3c["crops"]
    assert {b["name"]: (b["script"] is None) for b in make_jobs.parse_baselines(q8)} == {
        "gs_pinhole": True, "accum64": True, "dofgs": False, "postdof": False}
    e4 = yaml.safe_load(open(os.path.join(ROOT, "eval", "configs", "e4_scaling_v2.yaml")))
    s8 = make_jobs.select_scene(e8, "x16")
    assert s8["cameras"] == e4["cameras"] and s8["timing_rows"] and s8["resources"]["gsplat_gb"] == 55
    assert [e["name"] for e in s8["effects"]] == [e["name"] for e in e4["effects"]]
    assert all(a_.get("dof") == b_.get("dof") and a_.get("motion") == b_.get("motion")
               for a_, b_ in zip(s8["effects"], e4["effects"]))
    gt = make_jobs.parse_gsplat_time(s8, dict(make_jobs.GPS_DEFAULTS, **s8["gps"]))
    assert [(r["name"], r["mode"], r["samples"]) for r in gt["rows"]] == [
        ("gs_pinhole", "pinhole", 1), ("accum16", "accum", 16), ("accum64", "accum", 64), ("dofgs", "dofgs", 1)]
    assert (gt["frames"], gt["warmup_frames"], gt["supersampling_factor"], gt["need_gb"]) == (32, 8, 2, 55.0)
    assert [(m["name"], m["fields"]) for m in make_jobs.parse_methods(s8)] == [
        ("gps_pinhole", {}), ("moment", {"method": "moment"}), ("r2", {"method": "interleaved", "interleave": 2}),
        ("r4", {"method": "interleaved", "interleave": 4})]
    for bad in [{"gsplat_time": {"rows": [{"name": "x", "mode": "bogus"}]}},
                {"gsplat_time": {"rows": [{"name": "x"}, {"name": "x"}]}}]:
        try:
            make_jobs.parse_gsplat_time(bad, make_jobs.GPS_DEFAULTS)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    for bad in [{"baselines": [{"name": "x", "from_effect": "pinhole", "script": "dofgs_gsplat"}]},
                {"baselines": [{"name": "x", "from_effect": "pinhole", "from_reference": 64}]}]:
        try:
            make_jobs.parse_baselines(bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    for bad in [{"methods": [{"name": "x", "method": "pinhole", "interleave": 2}]},
                {"methods": [{"name": "x", "method": "pinhole", "frame_sampler": "ld"}]},
                {"methods": [{"name": "x", "method": "moment", "interleave": 2}]},
                {"methods": [{"name": "x", "interleave": 3}]},
                {"methods": [{"name": "x", "method": "bogus"}]},
                {"methods": [{"name": "default"}]},
                {"methods": [{"name": "x", "frame_sampler": "sobol"}]}]:
        try:
            make_jobs.parse_methods(bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    try:
        make_jobs.top_frame_sampler({"frame_sampler": "sobol"})
        raise AssertionError("accepted frame_sampler sobol")
    except ValueError:
        pass
    print("repo configs parse: OK")


if __name__ == "__main__":
    sys.exit(main())
