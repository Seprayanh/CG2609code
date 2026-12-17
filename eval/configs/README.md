# Experiment configs

Each YAML expands (via `eval/make_jobs.py`) into job files for `gps_headless` and the
reference renderer plus a manifest pairing every GPS image with its reference.
`eval/run_eval.py CONFIG` runs everything; results land in `runs/<name>/`.

| config | purpose | steps that matter |
|---|---|---|
| `t1_bicycle_pinhole.yaml` | go/no-go T1: plain GPS frame time on bicycle, 1080p, 2x2 SS | `gps` |
| `t2_reference_convergence.yaml` | go/no-go T2: reference N=64 vs N=256 PSNR > 40 dB | `ref` |
| `t4_dof_bicycle.yaml` | go/no-go T4: DoF quality vs reference and frame time vs pinhole | all |
| `mb_bicycle.yaml` | camera and object motion blur, and DoF + motion | all |
| `ablation_bicycle.yaml` | scaled vs fixed cutoff, occlusion culling, CoC clamp, K=1, 1x1 SS | all |
| `scaling_*.yaml` | frame time vs scene size (truck ... Jastrzebia Gora) | `gps` |
| `mb_ablation_bicycle.yaml` | camera/object motion blur + GPS ablations (v1 kernel) | all |
| `e0_interleave_parity.yaml` | E0: interleaved R=1 (`frame_sampler: random`) vs `eval/tools/shared_sample.py --sampler random` (c050 dof16, c000 mbcam48, 64 frames); then `eval/tools/compare_e0.py` (+-0.3 dB) | all (refs reused) |
| `e1_interleave_bicycle.yaml` | E1: dof4/8/16, mbcam16/48, mbobj32 x {R=1, 2, 4 (frame_sampler random), moment, r2_ld (R=2, default sampler)} x 1/4/16/64 frames, 3 cameras; also the source of the E2 grids (`eval/tools/ghosting_grid.py`) | all (refs reused) |
| `e3_multilayer_bias.yaml` | E3: foreground-crop bias of moment / R=4 / DOF-GS-style baseline (dof16, mbcam48, T4 cameras) | all + `baseline` (refs reused) |
| `e4_scaling_v2.yaml` | E4: pinhole / dof16 / mbcam48 with R=4 (and moment) over bicycle_dc_x1/4/9/16 + truck, occlusion culling off (`scenes:`) | `jobs,gps` |
| `e8_baselines.yaml` | E8 (Sec. 5.1), the report's main table: every row (3DGS / GPS pinhole, accumulation buffer N=16/64, DOF-GS-style, post-process DoF, moment, interleaved R=2 / R=4) on quality (scene `quality`: bicycle, 3 cameras, dof16 + mbcam48, 64 frames, E3 crops) and speed (scenes `x1 x4 x9 x16 truck`: 8 cameras, 32 frames, pinhole / dof16 / mbcam48); then `plots.py e8_table` | quality: all (refs reused); speed: `jobs,gps,gsplat_time,metrics` |

The E0/E1/E3 effect definitions are copied verbatim from `t4_dof_bicycle.yaml` and
`mb_ablation_bicycle.yaml`, so with `reference_from` (or `run_eval.py --reference-from`)
no reference is re-rendered. Server command sequences: `scripts/run_e0_e1.sh`, `scripts/run_e3_e4.sh`,
`scripts/run_e8.sh [--quality-only | --speed-only | --table-only]`.

## Schema (abridged)

```yaml
name: run_name                       # -> runs/run_name
scene: {model_path: data/models/bicycle, camera_path: null, width: 1920}
cameras: [0, 40, 80]                 # or {every: 20, max: 5}
resources: {gps_gb: 10, ref_gb: 8}   # free GPU memory needed (gpu_pick adds 20 %)
gps:                                 # defaults for every GPS job
  samples_per_pixel: 1               # GPS --samples-per-pixel (fixed per run)
  supersampling_factor: 2
  frames: [1, 4, 16, 64]             # progressive frames per job (spp = frames * samples_per_pixel)
  warmup_frames: 4
  occlusion_culling: false           # see docs/math.md: biased under strong blur, ablated separately
  hierarchical_culling: true
  extra_args: []                     # appended to the gps_headless command line
reference: {samples: 256, checkpoints: [64, 256]}
effects:                             # one reference per camera and effect
  - {name: pinhole}
  - name: dof8
    dof: {focus: auto, coc_px: 8, at_depth_factor: 3.0, coc_max_px: 64}
  - name: dofA
    dof: {aperture_radius: 0.05, focus_distance: 4.0}
  - name: mbcam
    motion: {camera_shift_px: 24}
  - name: mbobj
    motion: {object: {auto_center: true, half_size_frac: 0.15, shift_px: 32}}
variants:                            # GPS-only ablations against the same reference
  - {name: ours}
  - {name: fixedcut, scale_alpha_cutoff: false}
  - {name: occl, occlusion_culling: true}
  - {name: cocmax16, coc_max_px: 16}
  - {name: k1, reduce_point_count: false}
```

`focus: auto` is the opacity-weighted median view depth of the Gaussians visible from that
camera; `coc_px: c, at_depth_factor: k` sets the aperture so that a point at depth `k * z_f`
has a CoC radius of `c` output pixels. The resolved numbers are written to `runs/<name>/resolved.json`.

## Plan-v2 fields (all optional; configs without them expand exactly as before)

```yaml
methods:                             # GPS rendering method per job
  - {name: r1, method: interleaved, interleave: 1}   # = shared sample per frame
  - {name: r2, method: interleaved, interleave: 2}
  - {name: r4, method: interleaved, interleave: 4}
  - {name: moment, method: moment}                   # v1 per-Gaussian moment matching (baseline)
effects:
  - name: dof16
    dof: {focus: auto, coc_px: 16, at_depth_factor: 3.0, coc_max_px: 64}
    reference_samples: 256           # per-effect reference sample count (already supported)
    cameras: [50]                    # only for these camera indices (default: all `cameras`)
reference_from: [runs/t4_dof_bicycle, runs/mb_ablation_bicycle]
crops:                               # output pixels, top-down rows, [x0, y0, x1, y1), 1920x1276 frame
  - {name: backrest, camera: 50, rect: [390, 900, 1620, 1260], effects: [dof16]}
baselines:                           # non-GPS renderers paired with the same references
  - {name: dofgs, script: dofgs_gsplat, effects: [dof16]}
scenes:                              # several scenes in one config (run_eval loops; --scene picks one)
  - {tag: x1, model_path: data/synthetic/bicycle_dc_x1}
  - {tag: x4, model_path: data/synthetic/bicycle_dc_x4, resources: {gps_gb: 20}}
```

| field | effect |
|---|---|
| `methods[].name` | label; job names become `<ref>_<variant>_<name>_f<frames>`, the `method` column of metrics.csv / summary |
| `methods[].method` | `interleaved` (default) or `moment` -> job field `"method"` |
| `methods[].interleave` | 1, 2 or 4 -> job field `"interleave"`; omitted = headless default (R = 2); not allowed with `moment` |
| `methods[].frame_sampler` | `ld_fixed_jitter`, `ld` or `random` -> job field `"frame_sampler"`; overrides the top-level key |
| `frame_sampler:` (top level) | written into every GPS job; omitted (and no method sets it) = no field, headless default `ld_fixed_jitter`; `metrics.csv` gets the echoed `frame_sampler` column |
| no `methods:` | no `method` / `interleave` fields in the jobs (headless default applies); `method` column = `default` |
| pinhole effects | not fanned out (method has no effect without dof/motion): one job, method `default`; it is the frame-time denominator for every method |
| `effects[].cameras` | restrict an effect to some cameras (E0: c000 mbcam48 + c050 dof16 only) |
| `reference_from` | run dirs whose reference job is *identical* (scene, camera, resolved dof/motion to 7 digits, `reference.samples`, background) are reused: files symlinked into `<run>/ref`, listed in `ref/reused.json`; the ref step then renders only what is missing (nothing at all if every image is reused). `run_eval.py --reference-from a,b` replaces the list (server paths) |
| `crops` | rectangles in the output image of camera `camera` (optionally only for `effects`); `metrics.py` adds per crop `crop_<name>_{bias,rmse,psnr,lum_bias}` to metrics.csv and one row per crop to `metrics_crops.csv` |
| `baselines` | `script` in {`dofgs_gsplat`, `postprocess_dof`} or a path; run with `--jobs <run>/jobs_baseline_<name>.json` in step `baseline`; default `effects` = every effect with `dof`; rows get method = `name`, variant `baseline`, frames 1 |
| `scenes` | `run_eval.py` runs `<name>_<tag>` for every tag (or `--scene TAG`); entries override `scene` keys, `resources` are merged |

## E8 fields (all optional; used by `e8_baselines.yaml`)

```yaml
methods:
  - {name: gps_pinhole, method: pinhole}       # GPS job WITHOUT the effect's dof/motion, paired with the blurred reference
baselines:
  - {name: gs_pinhole, from_effect: pinhole, effects: [dof16, mbcam48]}       # test = pinhole reference of the camera
  - {name: accum64, from_reference: {checkpoint: 64}, effects: [dof16, mbcam48]}   # test = <ref>_n64.pfm (if it exists)
  - {name: dofgs, script: dofgs_gsplat, effects: [dof16, mbcam48]}            # DoF + motion (covariance += d d^T/12)
  - {name: postdof, script: postprocess_dof, effects: [dof16], color_from_method: gps_pinhole, args: []}
gsplat_time:                                   # gsplat timing jobs -> step gsplat_time (eval/tools/time_gsplat.py)
  frames: 32                                   # default: gps.frames (max) / gps.warmup_frames / gps.supersampling_factor
  warmup_frames: 8
  supersampling_factor: 2
  need_gb: 10                                  # free GPU memory; resources.gsplat_gb (per scene) wins
  effects: [pinhole, dof16, mbcam48]           # default: every effect
  rows:
    - {name: gs_pinhole, mode: pinhole}
    - {name: accum16, mode: accum, samples: 16, batch: 1}
    - {name: dofgs, mode: dofgs}
timing_rows: true                              # speed runs: GPS rows in metrics.csv without a reference
scenes:
  - tag: quality
    model_path: data/models/bicycle
    config: {cameras: [0, 50, 100], gsplat_time: null, ...}   # top-level keys replaced for this scene
```

| field | effect |
|---|---|
| `methods[].method: pinhole` | the GPS job gets no `dof` / `motion` / `method` / `interleave` / `frame_sampler`; `interleave` / `frame_sampler` are rejected; no echo check |
| `baselines[].from_effect` | nothing is run; the pair's test image is `ref/<name>_c<cam>_<effect>.pfm` (the 3DGS pinhole render when the effect is `pinhole`); method_kind `from_effect`, frames 1 |
| `baselines[].from_reference` | nothing is run; test = the reference's own checkpoint `ref/<ref>_n<k>.pfm` vs the full reference (the accumulation buffer with N = k; a missing checkpoint = no row); frames = k |
| `baselines[].args` | appended to the baseline script's command line |
| `baselines[].color_from_method` | job field `color_from` = `gps/<ref>_<variant>_<method>_f<max frames>.pfm`; `postprocess_dof.py` blurs that colour (GPS pinhole) with the gsplat depth |
| `gsplat_time` | `jobs_gsplat_time.json` (one job per camera x effect x row, field `timer`), manifest `gsplat_time` + `timings`; metrics.csv rows: variant `timing`, method = row name, method_kind `gsplat_<mode>`, `status` ok / OOM / error, `gpu_ms_median`, `peak_mem_mb`, `device_used_mb`, `renders_per_frame`, `n_gaussians`. Modes and what a frame is: `docs/headless_jobs.md` "E8 timing protocol" |
| `timing_rows` | pairs whose reference image is absent but whose GPS JSON exists still give a row (timing columns, `gpu_mem_used_mb`, no image metrics); manifest and rows also get `n_gaussians` |
| `scenes[].config` | dict of top-level keys (not `name` / `scenes`) that replace the config's for this scene, applied before the scene's own `model_path` etc. |

run_eval: step `gsplat_time` (default step list now `jobs,ref,gps,baseline,gsplat_time,metrics,plots`;
a no-op without `gsplat_time:`), `--scene a,b,c`, `--gsplat-time-backend fake` (CPU test only).
`eval/plots.py e8_table --quality RUN --speed RUN... --out results/e8` writes `main_table.md` /
`main_table.csv` / `main_figure.png`.

Seeds are assigned in job order, so adding `methods:` changes the seeds of a config's jobs
(not of configs without it).
