# Demo samples: 10 views, side by side (2026-10-28)

Rendered on 0414 (A100) with patch 0010 (unclamped).
- Config: `eval/configs/demo_samples.yaml`.
- Sheets: `eval/tools/demo_sheet.py`.
- Raw PFMs: on the server under `/dev/shm/gpsdof/runs/demo_samples_{bicycle,truck}`.

Every sample shows the same view rendered five ways:

| column | what it is |
|---|---|
| 3DGS pinhole | gsplat, no effect |
| GPS pinhole | GPS, 256 frames, no effect |
| 3DGS + DOF-GS-style | per-Gaussian CoC / motion blur, sorted gsplat rasteriser (`eval/baselines/dofgs_gsplat.py`) |
| **ours** | GPS + interleaved lens / shutter sampling, R = 2, 256 accumulated frames |
| reference | 3DGS accumulation buffer, 256 lens samples (DoF) or 128 shutter samples (motion) |

The effects are:
- **dof_mid**: focus at the median depth, CoC radius 16 px at 3 z_f.
- **dof_near**: focus at the 15 % depth quantile, 24 px at 3 z_f.
- **dof_far**: focus at the 85 % quantile, 12 px at 3 z_f.
- **mbcam48**: camera moves 48 px at z_f during the exposure.
- **mbobj32**: the box around the centre of the view moves 32 px.

## Files

- `sheet_<scene>_c<camera>_<effect>.jpg`: top row is the five full frames, each with its PSNR against the reference. The bottom row zooms into the window where the DOF-GS-style image differs most from the reference (yellow box).
- `full/<sample>/{gs_pinhole,gps_pinhole,dofgs,r2,ref}.jpg`: the full-resolution images (1920 × 1276 for bicycle, 1920 × 1070 for truck), JPEG quality 92.
- `gallery.jpg`: all 10 samples, four columns (3DGS pinhole, DOF-GS-style, ours, reference).
- `psnr.md`: the PSNR table below.
- `../paper_figs/fig_teaser.jpg` (paper Fig. 1): bicycle camera 0 with near focus, far focus and camera motion blur, plus the far-focus foreground zoomed for DOF-GS-style, ours and reference.

## PSNR against the reference (dB)

| sample | 3DGS pinhole | GPS pinhole | DOF-GS-style | **ours** |
|---|---|---|---|---|
| bicycle c0 near focus | 22.96 | 23.14 | 27.76 | **41.25** |
| bicycle c60 far focus | 19.44 | 19.50 | 23.04 | **40.14** |
| bicycle c120 mid focus | 19.78 | 19.84 | 22.01 | **43.16** |
| bicycle c170 camera motion | 19.52 | 19.64 | 25.99 | **44.18** |
| bicycle c170 object motion | 26.23 | 26.23 | 34.30 | **41.85** |
| truck c0 camera motion | 18.67 | 18.66 | 25.38 | **37.87** |
| truck c80 far focus | 16.49 | 16.46 | 20.13 | **41.46** |
| truck c80 camera motion | 16.07 | 16.05 | 21.57 | **42.25** |
| truck c160 near focus | 20.65 | 20.61 | 23.99 | **43.75** |
| truck c230 mid focus | 19.91 | 19.81 | 22.45 | **40.21** |

## How the samples were picked

All 40 combinations were rendered: 2 scenes × 4 cameras × 5 effects.

- Ours has the highest PSNR in every DoF and camera-motion combination: bicycle 40.1–44.2 dB, truck 37.7–43.8 dB. DOF-GS-style gets 17.9–33.2 dB.
- Object motion is the exception. The automatic moving box (`auto_center`) is centred at the median depth on the view axis. In most views it contains little visible content, so the image hardly changes: the 3DGS pinhole is already 41–100 dB from the reference. There a noise-free deterministic baseline scores higher than our 256-frame estimate (whose noise floor is about 40 dB).
- Only views with visible object motion are meaningful, so the only object-motion sample is bicycle c170 (3DGS pinhole 26.2 dB). Truck has no usable object-motion view.
- The other nine samples cover near, mid and far focus and camera motion on both scenes.
