# Experiment configs

Each YAML is expanded by `eval/make_jobs.py` into job files for `gps_headless` and the reference
renderer, plus a manifest that pairs every rendered image with its reference.
`python eval/run_eval.py CONFIG` runs everything; results go to `runs/<name>/`.

| Config | Experiment | Run |
|---|---|---|
| `e8_main_table.yaml` | Bicycle comparison table: SCPS R=2 / R=4, GPS pinhole, v1 moment matching, 3DGS pinhole, accumulation buffer; quality (scene `quality`: bicycle, cameras 0/50/100, dof16 + mbcam48, 64 frames) and speed (scenes `x1 x4 x9 x16 truck`) | `scripts/run_e8.sh` |
| `e8_quality_frames.yaml` | Same quality setting at 256 and 1024 accumulated frames (frame accumulation) | `python eval/run_eval.py eval/configs/e8_quality_frames.yaml` |
| `e1_interleave_bicycle.yaml` | Ablation of R (1, 2, 4), frame sampler and v1 moment matching at 1/4/16/64 frames; dof4/8/16, mbcam16/48, mbobj32 | `scripts/run_ablation.sh` |
| `e4_scaling_v2.yaml` | Scaling: frame time of pinhole / dof16 / mbcam48 from 6.1 M to 98.1 M Gaussians (bicycle tiled 1×–16×) and truck | `scripts/run_scaling.sh` |
| `e9_time_to_quality.yaml` | Time to quality: SCPS vs. the accumulation buffer at 6.1 M and 98.1 M Gaussians | `scripts/run_ablation.sh` |

## Schema

```yaml
name: run_name                       # -> runs/run_name
scene: {model_path: data/models/bicycle, camera_path: null, width: 1920}
cameras: [0, 50, 100]                # or {every: 20, max: 5}
resources: {gps_gb: 10, ref_gb: 8}   # free GPU memory needed per step
gps:                                 # defaults for every GPS job
  samples_per_pixel: 1
  supersampling_factor: 2
  frames: [1, 4, 16, 64]             # accumulated frames per job
  warmup_frames: 4
  occlusion_culling: false
  hierarchical_culling: true
reference: {samples: 256, checkpoints: [64, 256]}   # accumulation-buffer reference
effects:                             # one reference image per camera and effect
  - {name: pinhole}
  - name: dof16
    dof: {focus: auto, coc_px: 16, at_depth_factor: 3.0, coc_max_px: 0}
  - name: mbcam48
    motion: {camera_shift_px: 48, motion_max_px: 0}
methods:                             # renderer method per job
  - {name: gps_pinhole, method: pinhole}             # GPS without blur, compared with the blurred reference
  - {name: moment, method: moment}                   # v1 per-Gaussian moment matching
  - {name: r2, method: interleaved, interleave: 2}   # SCPS, R = 2 (default)
  - {name: r4, method: interleaved, interleave: 4}   # SCPS, R = 4
frame_sampler: ld_fixed_jitter       # or ld / random (order of camera samples across frames)
crops:                               # output pixels [x0, y0, x1, y1), metrics per crop
  - {name: backrest, camera: 50, rect: [390, 900, 1620, 1260]}
baselines:                           # rows taken from the reference renderer (nothing extra is rendered)
  - {name: gs_pinhole, from_effect: pinhole}                # 3DGS pinhole image
  - {name: accum64, from_reference: {checkpoint: 64}}       # accumulation buffer after 64 samples
gsplat_time:                         # GPU timing of the gsplat rows (eval/tools/time_gsplat.py)
  rows:
    - {name: gs_pinhole, mode: pinhole}
    - {name: accum16, mode: accum, samples: 16}
reference_from: [runs/e1_interleave_bicycle]   # reuse identical references from earlier runs
scenes:                              # several scenes in one config; run_eval --scene TAG picks one
  - {tag: x1, model_path: data/synthetic/bicycle_dc_x1}
```

`focus: auto` is the opacity-weighted median view depth of the visible Gaussians;
`coc_px: c, at_depth_factor: k` sets the aperture so that a point at depth `k · z_f` has a
circle of confusion of radius `c` output pixels. Resolved values are written to `runs/<name>/resolved.json`.
Seeds are assigned in job order, so a run with the same config reproduces the same images.
Job file format: `docs/headless_jobs.md`.
