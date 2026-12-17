# E0 diagnosis (0414, 2026-10-26 PDT ~19:40–20:20)

`scripts/run_e0_e1.sh e0` reported **FAIL** (`e0_compare.md`): interleaved R=1 at 64 frames was
1.69 dB (c050 dof16) and 2.41 dB (c000 mbcam48) below `shared_sample.py`. The cause is the
**sampler across frames**, not the kernel: `shared_sample.py` used scrambled Sobol lens samples
(and stratified/Sobol shutter times) over the 64 frames, while patch 0007 at R=1 draws one
independent uniform lens sample / shutter time per frame (1×1 jittered grid + CP shift =
plain Monte Carlo across frames). With the same sampler on both sides the two agree.

| case (64 frames) | interleaved R=1 | shared_sample.py, same sampler | diff |
|---|---|---|---|
| c050 dof16 | 32.74 ± 0.47 dB (6 seeds) | 32.80 ± 0.43 dB (3 seeds, `--sampler random`) | **−0.07 dB** |
| c000 mbcam48 | 34.78 ± 0.90 dB (6 seeds) | 34.79 ± 0.54 dB (4 seeds, uniform random shutter time) | **−0.01 dB** |
| c050 dof16, Sobol (original E0) | 32.73 (1 seed) | 34.43 | −1.69 |
| c000 mbcam48, Sobol/stratified (original E0) | 34.29 (1 seed) | 36.70 | −2.41 |

Other checks
- Convergence: R=1 at 16 / 64 / 256 frames = 26.4 / 33.4 / **37.3 dB** (dof16) and
  29.1 / 35.6 / **39.6 dB** (mbcam48) — keeps converging past the shared-sample 64-frame value,
  no bias floor.
- Mean signed error −0.0066 (dof16) / −0.0016 (mbcam48), the same as GPS pinhole's own colour
  truncation bias at these cameras (−0.006); nothing new.
- Seed-to-seed spread of a single 64-frame image is 0.5–0.9 dB, larger than the 0.3 dB tolerance;
  a single-seed E0 cannot resolve 0.3 dB.
- Frame time R=1 / pinhole: 1.02 (dof16), 1.03 (mbcam48) — pass. (Absolute times are higher than
  week 1 because E0 runs with hierarchical culling off.)
- The approximation of Sec. 11.5 (centre-camera Σ and SH colour) is invisible at this level.

Verdict: **implementation equivalence PASS** (matched samplers: −0.07 / −0.01 dB); the original
criterion compares two different sampling designs.

For the plan (decision for the planner): at R=1 (and for the cross-frame part of R=2/4) the
kernel's per-frame samples are i.i.d.; Sobol / stratified samples over frames are worth
1–2 dB at 64 frames here (dof16 34.4 vs 32.8, mbcam48 36.7 vs 34.8). Indexing a low-discrepancy
sequence by the frame counter (e.g. a scrambled Sobol / R2 point per frame for the CP shift,
shutter strata permuted over frames) should give that back at no cost.

Reproduce: `python eval/tools/shared_sample.py <run> <ref job> --frames 64 --sampler random --seed S`;
the random-shutter variant monkey-patches `render_reference.shutter_samples` to
`rng.random(n)` (script kept on the server, `/dev/shm/gpsdof/e0diag/shr_rand_t.py`).
