# Camera motion blur

This batch uses 60 real scenes, three fixed views per scene, and a shared 1920-pixel output width. The camera translates along its local horizontal axis. At the opacity-weighted median depth of visible Gaussians, the projected end-to-end displacement is 48 pixels. Aperture is zero. The shutter reference uses at least 128 Sobol samples and checks convergence against its first half. GPS and Ours accumulate 64 frames per seed, using seeds 17, 29, and 43. Means weight seeds within views, views within scenes, and scenes within each method equally.

The first 30 scenes in [the manifest](cases.json) receive 3DGS pinhole, GPS pinhole, and Ours. The other 30 receive Ours. Each comparison includes its common shutter reference. DOF-GS and DoF-Gaussian are listed as N/A for camera motion blur.

[Comparison plates](comparisons/) contain three views each. Per-scene metrics, shutter trajectories, full-resolution PNGs, and convergence records are under [scenes](scenes/). The publisher validates the whole cohort before updating Table 1 and saving the per-method means for all available scenes and for the common set of 30 scenes. The original bicycle result remains archived under `results/e8`.

