# Patch 0008 on the GPU (0414, A100, 2026-10-26 PDT ~22:20–23:00)

## 1. Registers (`cuobjdump --dump-resource-usage`, sm_80)

| kernel | REG | LOCAL |
|---|---|---|
| `splatGaussianPointsKernel` patch 0006 binary | 51 | 0 |
| `splatGaussianPointsKernel` patch 0008 (pinhole / moment) | **51** | 0 |
| `...Interleaved<1,false>` / `<1,true>` | 46 / 47 | 0 |
| `...Interleaved<2,false>` / `<2,true>` | 47 / 55 | 0 |
| `...Interleaved<4,false>` / `<4,true>` | 47 / 51 | 0 |

All within 64, no spills; `__launch_bounds__(256,4)` not needed.

## 2. Frame time, A/B on one GPU (`ab_frame_time.py`, `ab0008_raw.json`)

E1 jobs at 64 frames (warm-up 8), three repetitions, binaries alternated, `gpu_ms_median`.

| | c000 | c050 | c100 | criterion |
|---|---|---|---|---|
| pinhole 0008 / 0006 | 1.000 | 1.000 | 1.000 | ≤ 1.03, pass |
| moment dof16 / mbcam48 / mbobj32, 0008 / 0006 | 0.999–1.000 | 1.000 | 1.000 | ≤ 1.03, pass |
| R=2 dof16 / pinhole | 1.79 | 2.02 | 1.67 | ≤ 1.3, fail |
| R=2 mbcam48 / pinhole | 1.61 | 1.73 | 1.53 | ≤ 1.3, fail |
| R=2 (ld) mbobj32 / pinhole | 1.15 | 1.15 | 1.14 | ≤ 1.3, pass |
| R=4 dof16 / pinhole | 2.45 | 2.91 | 2.25 | report |
| R=4 mbcam48 / pinhole | 2.15 | 2.38 | 2.00 | report |

The whole difference is in the splat stage (c050 dof16: 4.70 → 10.72 ms for R=2, 15.93 ms for R=4).
Distribute, preprocess, and resolve are unchanged, and points per frame are only +7%.
Compared with patch 0007, R=4 dropped from 3.6–3.9× to 2.0–2.9×, and pinhole no longer regresses.

## 3. Cause: warp divergence in the accept loop

Each normal pair xy is tested against all R² classes. The number of accepted classes
per xy is roughly Binomial(R², 1/R²): mean 1, but 0–4 in practice. For R=2, the probabilities
of 0/1/2/3 accepted are 32/42/21/5 %.

The `while (accepted)` loop runs the full splat once per accepted class, so each warp
executes it E[max over 32 lanes] times per xy:
- about **2.9×** for R=2;
- about **3.4×** for R=4;
- 1× for pinhole.

The measured splat-stage ratios are 2.3× and 3.4×. They come out a bit lower than the estimate because in-focus
Gaussians have all class offsets about 0 and always accept exactly one class. Object motion only diverges
inside the AABB, which explains its 1.15×.

**Diag 1** (`diag1_ab_raw.json`): `while (accepted)` replaced by `if (accepted)`, so only the
first accepted class is splatted. This is biased and for timing only.
- R=2 dof16 / pinhole: 1.03 / 1.09 / 1.00;
- R=2 mbcam48: 1.08 / 1.12 / 1.06;
- R=4 dof16: 1.14 / 1.26 / 1.09;
- R=4 mbcam48: 1.19 / 1.26 / 1.15.

The class test itself is therefore cheap, and the remaining overhead is serialisation of the
second, third, ... accepted class across the warp. Total work is not the problem: the
expected number of accepted classes is about 1.0007 per xy, the same as pinhole.

**Diag 2** (`diag2_per_lane_queue.py`, `diag2_ab_raw.json`) is a per-lane work queue: draw xy until
a class is accepted, then do one full splat per iteration. It uses the same RNG stream and
the same splats. It was **slower**: 0008 took only 0.71–0.86 of diag 2's time, and mbobj32 slowed as well.
With K = 4 draws per thread the per-lane totals barely even out, and the irregular nested
loop costs more than it saves.

Untested option for the kernel author: warp-cooperative compaction.
- Ballot or prefix-popc the accepted (lane, class) pairs of the warp.
- Process them 32 at a time, so rounds are about ceil(Σ accepted / 32), roughly 1–2 per xy instead of about 2.9.
- The per-Gaussian splat inputs (mean or base, conic, opacity, colour, depth, extent) have to reach the
  consuming lane, by shuffles or staged in shared memory.

Diag 1 bounds what this can reach: about 1.0–1.1× for R=2.

## 4. `frame_sampler: random` vs patch 0007

The same four E1 jobs (4 frames) were rendered with both binaries:
- Each binary is deterministic run to run (identical PFMs).
- 0007 vs 0008 differ in 0.002–0.09 % of pixels (max |Δ| 0.06–0.17).
- So the images are not bit-identical.

Likely cause: patch 0008 disables immediate splatting for interleaved jobs, so small Gaussians are
splatted by the splat kernel with a different RNG seed (point index instead of Gaussian index).
This is unbiased but not bitwise. I did not verify it further, because the threshold is not exposed
on the command line.
