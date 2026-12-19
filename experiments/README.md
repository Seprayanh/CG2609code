# Experiments of Tables 1–3

This folder holds everything behind the three result tables of the report: the model list, the
per-view optical parameters, the batch scripts that rendered and scored the models, the baseline
adapters, every recorded score, and the GPU-ablation build of Table 3.
A Chinese description of the same material is in [README_zh.md](README_zh.md).

```
experiments/
├── table1/                      Tables 1–3: manifests, batch scripts, baselines, records
│   ├── recompute_paper_tables.py    recompute and assert every number of Tables 1–3
│   ├── manifests/                   237 models, cohort plans, per-view optics (focus, aperture, shutter)
│   ├── batch_runners/               scripts that rendered and scored the cohorts (archived, see below)
│   ├── baselines/                   adapters for the official DOF-GS and DoF-Gaussian renderers
│   └── aggregation_and_records/     aggregation scripts, experiment_details.md, records/
└── gpu_ablation/                Table 3: G1 / G2 build, resources, verification on the current code
```

## Paper tables → code → records

| Table | Content | Code | Records |
|---|---|---|---|
| 1 left, DoF16 | 167 models (80 real scenes + 87 objects), 5 methods | SCPS: `patches/` → `gps_headless`; reference: `reference/render_reference.py` (256-sample Sobol thin lens); 3DGS: gsplat 1.5.3 pinhole; GPS: `gps_headless` without `dof`; DOF-GS / DoF-Gaussian: `table1/baselines/`; batch: `table1/batch_runners/dof16_cohort/run_cohort.py`, `dof16_extension_and_ablations/` | `records/dof16_case_metrics.csv`, `scene_means.json`, `object_scene_means.json`, `next_cohort_scene_means/` |
| 1 right, MBcam48 | 30 real scenes / 90 views, 3 methods (60 scenes rendered) | `table1/batch_runners/mbcam48_motion_blur/` (128-sample shutter reference) | `records/mbcam48_means.json` |
| 2, sampling | 65 models (35 real + 30 objects), (a) S1 / (b) S2 / (c) S3 | job fields `interleave`, `frame_sampler` ([docs/samples.md](../docs/samples.md)); batch: `dof16_extension_and_ablations/ablations.py`, `historical_protocols/run_sampling.py`, `score_sampling.py` | `records/sampling_case_metrics.json` |
| 3, GPU ablation | 65 models / 135 views, G0–G3 | G1 / G2: `gpu_ablation/build_ablation.py` (`GPS_GPU_ABLATION=G1/G2`); G3: job field `interleave_compaction: false` | `records/gpu_per_view.csv`, `gpu_timings.csv`, `gpu_ablation/compiler_resources.json` |

Models come from 7 datasets (`manifests/cases.csv`): Wanderland 105, Met Splats 80, Tanks and
Temples 25, Mip-NeRF 360 15, NeRF Synthetic 7, SeaThru-NeRF 3, Deep Blending 2.
Seeds: 17, 29 and 43 for real scenes, 17 for objects; the reported value of a model is the mean
over its seeds and views, and every table weights the models equally.
The full protocol (focus and aperture rules, shutter paths, crops) is in
[`table1/aggregation_and_records/experiment_details.md`](table1/aggregation_and_records/experiment_details.md).

## Verifying the tables (any computer, standard library only)

```bash
python experiments/table1/recompute_paper_tables.py
```

It recomputes every number of Tables 1–3 and asserts it against the report; the last line is
`[ALL PAPER TABLE ASSERTIONS PASSED!]`. Starting points:

- Tables 1 and 2: the per-model means in `records/` (seeds and views were averaged on the
  experiment machine); the script averages the models.
- Table 3: the Match column from the per-view byte comparison in `records/gpu_per_view.csv`;
  registers and local memory from `records/tables_1_to_3.json`.

**Match in Table 3** is the mean over the 65 models of each model's fraction of views whose PFM
is byte-identical to G0 (equal weight per model, as in Tables 1 and 2). Counted per view it is
122 / 135 = 90.37 % for G1 and 135 / 135 for G2 and G3; the script prints both. All 13 G1 views
that differ do so by at most 7.4e-4 (below one 8-bit level, 1/255), and a rerun reproduces the
same differences (`gpu_ablation/repeatability.json`): merging the specialised kernels into one
generic kernel changes the order of floating-point operations, so the rounding differs.

## GPU ablation build (Table 3)

```bash
# after scripts/build_gps.sh (Ninja generator), in the environment that built gps_headless
python experiments/gpu_ablation/build_ablation.py --graphics-dir . --out-dir build/ablation
GPS_GPU_ABLATION=G1 build/ablation/gps_headless_ablation <gps_headless arguments>
```

`build_ablation.py` generates the G1 / G2 source from `build/gps` and reuses the exact compile
commands of `gps_headless`; with `GPS_GPU_ABLATION` unset the binary is G0. `gpu_ablation.patch` and
`gaussian_point_splatting.cu` show the generated change on the current code (`gpu_ablation_cbccd83.patch`
is the same change on the code before the clean-up). `scripts/run_samples.py --ablation-bin` runs
G0–G3 on the sample cases.

Verified on 2026-12-19 on the current code (commit `a77c000` of the group repository, identical
sources to this repository) with an RTX 3060 (`gpu_ablation/verification_a77c000.json`,
`ptxas_a77c000.log`):

- `gps_headless`, G0, G1, G2 and G3 give byte-identical images on `column_base` and on the three
  `auditorium` views; `gps_headless` built from the code before the clean-up (`cbccd83`) gives the
  same bytes, so the clean-up did not change any rendered value;
- splat-kernel registers / local memory: G0 52 / 64 B, G1 61 / 240 B, G2 51 / 64 B, G3 46 / 64 B,
  as in Table 3;
- GPU time on `column_base`: G0 7.98 ms, G3 9.73 ms, G2 12.92 ms, G1 13.98 ms.

## Re-running the batch scripts

`table1/batch_runners/`, `table1/aggregation_and_records/*.py` and `gpu_ablation/run_gpu_ablation.py`
are the scripts that produced the records, kept as they ran; only machine-specific paths were made
configurable. A full re-run needs the 237 models of `manifests/cases.csv` (hundreds of GB), checkouts
of the official baselines (DOF-GS `cfd635c7d215eec1cbb104c6f6d139b29278ece7`, DoF-Gaussian
`a33dda66b4824121eac4127aa86452ebcd2f5771` with `baselines/dof-gaussian-cupy-compat.patch`, their
environments from `baselines/requirements_*.txt`) and the folder layout of the experiment machine:

| Folder here | Location on the experiment machine |
|---|---|
| `table1/baselines/*.py` | `<project>/eval/baselines/` |
| `table1/batch_runners/dof16_cohort/` | `<project>/results/dof16/next_cohort_protocol/` |
| `table1/batch_runners/dof16_extension_and_ablations/`, `aggregation_and_records/aggregate.py` | `<project>/results/dof16/extension_experiment/` |
| `table1/batch_runners/mbcam48_motion_blur/`, `aggregation_and_records/publish_motion.py` | `<project>/results/motion_blur/` |
| `table1/batch_runners/historical_protocols/`, `gpu_ablation/run_gpu_ablation.py` | `$SCPS_RUNS/<dated run>/protocol/` |

| Environment variable | Meaning | Default (experiment machine) |
|---|---|---|
| `SCPS_PROJECT` | project checkout (this repository) | `/mnt/c/Users/rex/Desktop/CG/Graphics` |
| `SCPS_PROJECT_WIN` | the same checkout as a Windows path (`update_dof_table.py`) | `C:/Users/rex/Desktop/CG/Graphics` |
| `SCPS_RUNS` | folder of the dated experiment runs | `/mnt/d/CG-Experiments/runs` |
| `SCPS_TOOLS` | folder with `tools/bin/cg-env`, the GPS build and the baseline sources | `/home/rex/cg-experiments` (`~/cg-experiments` in `run_cohort.py` and the shell scripts) |
| `SCPS_ABLATION_BIN` | `gps_headless_ablation` for `run_gpu_ablation.py` | `$SCPS_TOOLS/gpu-ablation-2026-12-10/gps_headless_ablation` |
| `SCPS_FONT_DIR` | fonts for the comparison plates | `/mnt/c/Windows/Fonts` |
| `PLAN_FONT_REGULAR`, `PLAN_FONT_BOLD` | fonts for the published plan PDF | `C:/Windows/Fonts/msyh.ttc`, `msyhbd.ttc` |

`tools/bin/cg-env <env> <command>` was the experiment machine's wrapper that runs a command in one
of its conda environments (`gps`, `gpsref`, one per baseline).
