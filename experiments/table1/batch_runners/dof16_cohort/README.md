# DoF16 extension cohort

This round adds 20 real scenes and 21 objects. Ten real scenes use 3DGS, GPS, Official DOF-GS, Official DoF-Gaussian, and Ours. The other ten use Official DOF-GS, Official DoF-Gaussian, and Ours. Each object uses all five methods. The thin-lens reference appears in every plate as the common target.

- [Run plan](cohort_plan.json) and [real scene cameras](real_selection.json)
- [Object selections and groups](object_selection.json)
- [Per-scene means](../next_cohort_scene_means) for full-image PSNR, SSIM, LPIPS and FLIP
- [Real scene plates](../real_scene_comparisons), one three-view plate per scene
- [Object plates](../blender_qualitative/method_comparison), seven objects per plate

Every method uses the same camera, the same 1920-pixel output width, the same background, and the same target image for a view. The focus plane comes from the visible surface at the selected image anchor. Each reference accumulates 256 Sobol aperture samples. DoF is set to a 16-pixel circle of confusion at three times the focus depth. The 3DGS and GPS baselines render pinhole images. GPS and Ours use 64 frames and seeds 17, 29, and 43 for real scenes. The object plates use one selected orbit camera and seed 17. A mean is saved per scene and method. Real-scene means give each selected camera and seed equal weight.

The objects use Met Open Access photo-derived 3D Gaussian splats with virtual orbital cameras. The real-scene selection manifest distinguishes the calibrated Tanks and Temples checkpoints from the Wanderland capture poses evaluated using the centered 90-degree camera projection. Native output and render logs are under `D:/CG-Experiments/runs/13_next_cohort_dof16_2026-12-11`.

For wide-depth views, the focus selection checks the visible-depth distribution. If a distant anchor defocuses most of the frame, the common focus plane moves to a visible mid-depth or foreground surface. All methods and the reference use the resulting settings. The optics remain unclamped. The glass skybridge was restarted from its shared input stage after applying this refinement.

## Remaining 59 cases

The [remaining run plan](remaining_cohort_plan.json) covers the final 30 real scenes and 29 objects in the 50 + 50 local collection. All 59 use the five methods and the existing DoF16 settings. The [real views](remaining_real.json) use three cameras per scene. The [object views](remaining_objects.json) use a single camera per object, with seven rows per plate for groups 4–7 and one row for group 8.

All three SeaThru scenes use the same centered principal point and square-pixel projection as the other renderers in this protocol. The official adapters omit optional supersampled diagnostics in this run to save storage. Scored renders, thin-lens references, full-resolution PNGs, per-method scene means, and optics reports are retained. Native outputs and render logs are under `D:/CG-Experiments/runs/14_remaining_cohort_dof16_2026-12-11`.
