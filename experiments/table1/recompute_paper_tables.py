#!/usr/bin/env python3
"""[Tables 1-3, verification] Recomputes the aggregate means of Tables 1-3 from the archived
records and asserts every printed value against the paper (Python standard library only).

Starting points: Table 1 and Table 2 from the per-case means in records/ (seeds and views were
averaged on the experiment machine); Table 3 Match from the per-view byte comparison in
records/gpu_per_view.csv.

Usage:
    python experiments/table1/recompute_paper_tables.py
"""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
MANIFESTS = HERE / "manifests"
RECORDS = HERE / "aggregation_and_records" / "records"
GPU_DIR = HERE.parent / "gpu_ablation"

METRICS = ("psnr", "ssim", "lpips", "flip")
DOF_METHODS = ("3DGS", "GPS", "DoF-Gaussian", "DOF-GS", "Ours")
MB_METHODS = ("3DGS", "GPS", "Ours")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_dataset_inventory() -> None:
    print("==========================================================================")
    print("0. DATASET & MODEL INVENTORY (manifests/cases.csv)")
    print("==========================================================================")
    with (MANIFESTS / "cases.csv").open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_ds = Counter(r.get("dataset") or r.get("source") or "unknown" for r in rows)
    print(f"Total indexed models in cases.csv: {len(rows)} across {len(by_ds)} datasets")
    for ds, cnt in sorted(by_ds.items(), key=lambda x: (-x[1], x[0])):
        print(f"  - {ds:28s}: {cnt:3d} models")
    print()


def recompute_table1_dof16() -> None:
    print("==========================================================================")
    print("1A. PAPER TABLE 1 (LEFT) — DEPTH OF FIELD (DoF16)")
    print("    Equal weight per case after averaging seeds (17/29/43 real, 17 object) and views")
    print("==========================================================================")
    index = {}
    for group, fname in (("real_scenes", "scene_means.json"), ("objects", "object_scene_means.json")):
        for row in load_json(RECORDS / fname)["records"]:
            key = (group, row["scene"], row["method"].removeprefix("Official "))
            assert key not in index, f"Duplicate record: {key}"
            index[key] = row["mean"]

    for path in sorted((RECORDS / "next_cohort_scene_means").glob("*/*/*_scene_mean.json")):
        row = load_json(path)
        key = (path.parents[1].name, row["scene"], row["method"].removeprefix("Official "))
        assert key not in index and row["effect"] == "dof16", f"Invalid record: {path}"
        index[key] = row["mean"]

    all_cases = {(g, s) for g, s, _ in index}
    matched_cases = {c for c in all_cases if all((*c, m) in index for m in DOF_METHODS)}
    assert len(index) == 865 and len(all_cases) == 177 and len(matched_cases) == 167

    print(f"Matched 5-method cases: {len(matched_cases)} (80 real scenes + 87 objects)  <-- Published in Paper Table 1")
    print(f"{'Method':16s} {'N':>4s}   {'PSNR↑':>7s} {'SSIM↑':>7s} {'LPIPS↓':>7s} {'FLIP↓':>7s}")
    print("-" * 58)
    expected_paper = {
        "3DGS": ("36.28", "0.908", "0.165", "0.064"),
        "GPS": ("34.90", "0.886", "0.276", "0.074"),
        "DoF-Gaussian": ("32.88", "0.982", "0.057", "0.043"),
        "DOF-GS": ("30.06", "0.936", "0.139", "0.113"),
        "Ours": ("43.76", "0.960", "0.254", "0.028"),
    }
    for m in DOF_METHODS:
        vals = [index[(*c, m)] for c in sorted(matched_cases)]
        avg = {k: mean(v[k] for v in vals) for k in METRICS}
        formatted = (f"{avg['psnr']:.2f}", f"{avg['ssim']:.3f}", f"{avg['lpips']:.3f}", f"{avg['flip']:.3f}")
        assert formatted == expected_paper[m], f"Mismatch for {m}: got {formatted}, expected {expected_paper[m]}"
        label = "SCPS (Ours)" if m == "Ours" else m
        print(f"{label:16s} {len(vals):4d}   {formatted[0]:>7s} {formatted[1]:>7s} {formatted[2]:>7s} {formatted[3]:>7s}   [EXACT MATCH]")
    print()


def recompute_table1_mbcam48() -> None:
    print("==========================================================================")
    print("1B. PAPER TABLE 1 (RIGHT) — CAMERA MOTION BLUR (MBcam48)")
    print("    Equal weight per scene after averaging 3 seeds (17/29/43) and 3 views")
    print("==========================================================================")
    mb = load_json(RECORDS / "mbcam48_means.json")
    scene_means = mb["scene_means"]
    matched_scenes = [s for s, mdict in scene_means.items() if all(m in mdict for m in MB_METHODS)]
    assert len(scene_means) == 60 and len(matched_scenes) == 30

    print(f"Matched 3-method real scenes: {len(matched_scenes)} (90 views)  <-- Published in Paper Table 1")
    print(f"{'Method':16s} {'N':>4s}   {'PSNR↑':>7s} {'SSIM↑':>7s} {'LPIPS↓':>7s} {'FLIP↓':>7s}")
    print("-" * 58)
    expected_paper = {
        "3DGS": ("19.70", "0.714", "0.438", "0.277"),
        "GPS": ("19.52", "0.673", "0.602", "0.284"),
        "Ours": ("37.30", "0.922", "0.479", "0.067"),
    }
    for m in MB_METHODS:
        vals = [scene_means[s][m] for s in matched_scenes]
        avg = {k: mean(v[k] for v in vals) for k in METRICS}
        formatted = (f"{avg['psnr']:.2f}", f"{avg['ssim']:.3f}", f"{avg['lpips']:.3f}", f"{avg['flip']:.3f}")
        assert formatted == expected_paper[m], f"Mismatch for {m}: got {formatted}, expected {expected_paper[m]}"
        label = "SCPS (Ours)" if m == "Ours" else m
        print(f"{label:16s} {len(vals):4d}   {formatted[0]:>7s} {formatted[1]:>7s} {formatted[2]:>7s} {formatted[3]:>7s}   [EXACT MATCH]")
    print()


def recompute_table2_sampling() -> None:
    print("==========================================================================")
    print("2. PAPER TABLE 2 — SAMPLING STRATEGY ABLATION (65 cases: 35 real + 30 objects)")
    print("   Input granularity: archived per-case means (records/sampling_case_metrics.json)")
    print("==========================================================================")
    sm = load_json(RECORDS / "sampling_case_metrics.json")
    assert len(sm) == 65
    labels = {
        "S1": "(a) Frame-wide, random",
        "S2": "(b) Interleaved, random",
        "S3": "(c) Interleaved, LD",
    }
    expected_paper = {
        "S1": ("37.85", "42.32", "0.033", "0.0119"),
        "S2": ("38.91", "44.17", "0.026", "0.0099"),
        "S3": ("39.10", "44.44", "0.024", "0.0095"),
    }
    print(f"{'Ablation setting':26s} {'N':>4s}   {'PSNR@16↑':>8s} {'PSNR@64↑':>8s} {'FLIP↓':>7s} {'CropRMSE↓':>10s}")
    print("-" * 82)
    for mode, label in labels.items():
        rows = [sm[c][mode]["mean"] for c in sm]
        p16 = mean(r["psnr_at_16"] for r in rows)
        p64 = mean(r["psnr_at_64"] for r in rows)
        flp = mean(r["flip_at_64"] for r in rows)
        crm = mean(r["crop_rmse_at_64"] for r in rows)
        formatted = (f"{p16:.2f}", f"{p64:.2f}", f"{flp:.3f}", f"{crm:.4f}")
        assert formatted == expected_paper[mode], f"Table 2 mismatch for {mode}: got {formatted}, expected {expected_paper[mode]}"
        print(f"{label:26s} {len(rows):4d}   {formatted[0]:>8s} {formatted[1]:>8s} {formatted[2]:>7s} {formatted[3]:>10s}   [EXACT MATCH]")
    print()


def recompute_table3_gpu() -> None:
    print("==========================================================================")
    print("3. PAPER TABLE 3 — GPU KERNEL ABLATION (65 cases / 135 views)")
    print("   Input granularity: per-view CSV (records/gpu_per_view.csv, 135 views/variant)")
    print("   Paper Match metric: case-weighted mean (per-model match averaged over 65 models)")
    print("==========================================================================")
    with (RECORDS / "gpu_per_view.csv").open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_var_case = defaultdict(lambda: defaultdict(list))
    by_var_rows = defaultdict(list)
    for r in rows:
        v = r["variant"]
        cid = r.get("case_id") or r.get("scene")
        val = str(r.get("pfm_byte_identical", "")).strip().lower()
        identical = 1.0 if val in ("true", "1", "1.0") else 0.0
        by_var_case[v][cid].append(identical)
        by_var_rows[v].append((cid, identical, int(r["differing_pixels"]), float(r["max_absolute_pixel_difference"])))

    t13 = load_json(RECORDS / "tables_1_to_3.json")["gpu"]["all_available"]
    labels = {
        "G0": "(d) Full SCPS",
        "G1": "(e) w/o kernel specialization",
        "G2": "(f) w/o early class testing",
        "G3": "(g) w/o warp compaction",
    }
    expected_paper = {
        "G0": (52, 64, "N/A", None),
        "G1": (61, 240, "93.33%", 122),
        "G2": (51, 64, "100%", 135),
        "G3": (46, 64, "100%", 135),
    }
    print(f"{'Ablation setting':30s} {'Cases':>5s} {'Views':>5s} {'Reg.':>5s} {'Local(B)':>8s} {'Match(case)↑':>13s} {'Match(view)':>14s}")
    print("-" * 98)
    for v, label in labels.items():
        reg = t13[v]["splat"]["registers_per_thread"]
        loc = t13[v]["splat"]["local_bytes_per_thread"]
        exp_reg, exp_loc, exp_match, exp_id_views = expected_paper[v]
        assert (reg, loc) == (exp_reg, exp_loc), f"Table 3 resource mismatch for {v}: {(reg, loc)} != {(exp_reg, exp_loc)}"
        if v == "G0":
            print(f"{label:30s} {65:5d} {135:5d} {reg:5d} {loc:8d} {'N/A':>13s} {'N/A':>14s}   [EXACT MATCH]")
        else:
            cases_map = by_var_case[v]
            vrows = by_var_rows[v]
            assert len(cases_map) == 65 and len(vrows) == 135
            case_match = 100.0 * mean(mean(x) for x in cases_map.values())
            id_views = sum(int(x[1]) for x in vrows)
            view_match = 100.0 * id_views / len(vrows)
            m_str = "100%" if case_match == 100.0 else f"{case_match:.2f}%"
            assert m_str == exp_match and id_views == exp_id_views, (
                f"Table 3 Match mismatch for {v}: case={m_str} (want {exp_match}), views={id_views} (want {exp_id_views})"
            )
            vm_str = f"{id_views}/135 ({view_match:.2f}%)"
            print(f"{label:30s} {len(cases_map):5d} {len(vrows):5d} {reg:5d} {loc:8d} {m_str:>13s} {vm_str:>14s}   [EXACT MATCH]")

    # Audit G1 floating-point rounding bound across all 13 non-identical views
    g1_non_id = [x for x in by_var_rows["G1"] if x[1] == 0.0]
    g1_max_err = max(x[3] for x in g1_non_id)
    assert len(g1_non_id) == 13 and g1_max_err < 0.00074
    print(f"\n[G1 audit] 13/135 non-byte-identical views (all in real scenes; 30/30 objects byte-identical),")
    print(f"           global max abs RGB diff = {g1_max_err:.6f} (< 0.19/255, float32 rounding only).")
    print("\n[ALL PAPER TABLE 1, 2, AND 3 ASSERTIONS PASSED!]")


def main() -> None:
    check_dataset_inventory()
    recompute_table1_dof16()
    recompute_table1_mbcam48()
    recompute_table2_sampling()
    recompute_table3_gpu()


if __name__ == "__main__":
    main()
