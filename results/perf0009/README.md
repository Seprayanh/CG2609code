# Patch 0009 (warp-cooperative compaction) on the GPU (0414, A100, 2026-10-27 PDT ~01:00–02:30)

## 1. Registers (`cuobjdump --dump-resource-usage`, sm_80): pass

| kernel `splatGaussianPointsKernelInterleaved<R, MOTION, COMPACT>` | REG | SHARED (static) | LOCAL |
|---|---|---|---|
| `<2,false,true>` / `<2,true,true>` | 54 / 59 | 13312 / 15360 B | 0 |
| `<4,false,true>` / `<4,true,true>` | 54 / 60 | 13312 / 15360 B | 0 |
| non-compacted instances (= 0008) | 46–55 | 0 | 0 |
| pinhole / moment `splatGaussianPointsKernel` | 51 | 0 | 0 |

`GPSDOF_COMPACT_BATCH 1`: compacted 49 / 56 registers, the same shared memory.

## 2. PFM compaction on vs off: NOT bit-identical; cause found (FMA contraction)

18 E1 jobs (4 frames): dof16 r2 / r4, dof4 r2_ld, mbcam48 r2 / r4, mbobj32 r2_ld × c000 / c050 / c100.
The checker is `bench_compaction.py pfm`.

- On vs off: **7 identical, 11 differ**. Each differing image has a handful of pixels (< 0.0001 %), max |Δ| 0.002–0.06.
- Each mode run twice: byte-identical, so there is no race.
- Compaction off vs the patch-0008 binary: byte-identical.
- The same tree rebuilt with `-DCMAKE_CUDA_FLAGS=-fmad=false`: **all 18 on/off pairs are byte-identical**.

So the splat set differs only through floating-point contraction. nvcc fuses some multiply-add
differently in the compacted body (constants read from shared memory, q₀ via shuffles) than in
the per-lane loop. A sample that lands within one ulp of a pixel or class boundary then changes pixel, or
passes or fails the 1/255 test.

The exact expression was not located; that needs a SASS diff. Two possible fixes:
- write `class_point`, the q₀ / μ_s products and `gaussian_value`'s argument with explicit `__fmaf_rn` /
  `__fmul_rn` / `__fadd_rn`, so both paths are pinned to the same rounding;
- compile the file with `-fmad=false`. This costs about 5 % everywhere: pinhole 5.17 → 5.44 ms, see §3.

## 3. Frame time, compaction on vs off, same binary (`bench_compaction.py time`, `c0009_time_raw.json`)

64-frame E1 jobs, warm-up 8, three repetitions, alternated, `gpu_ms_median`. Ratios are to the pinhole job
of the same camera.

| job | off (= 0008) | **on (0009, B=2)** | on, B=1 | on, `-fmad=false` |
|---|---|---|---|---|
| R=2 dof16 c000 / c050 / c100 | 1.79 / 2.02 / 1.67 | **1.23 / 1.31 / 1.19** | 1.30 / 1.39 / 1.25 | 1.22 / 1.29 / 1.18 |
| R=2 dof4 (ld) | 1.78 / 1.92 / 1.67 | **1.19 / 1.24 / 1.15** | 1.26 / 1.31 / 1.21 | 1.18 / 1.22 / 1.14 |
| R=2 mbcam48 | 1.61 / 1.73 / 1.53 | **1.32 / 1.37 / 1.28** | 1.32 / 1.37 / 1.28 | 1.30 / 1.35 / 1.27 |
| R=2 mbobj32 (ld) | 1.15 / 1.15 / 1.14 | **1.19 / 1.21 / 1.16** | 1.15 / 1.17 / 1.12 | 1.18 / 1.20 / 1.15 |
| R=4 dof16 | 2.45 / 2.91 / 2.25 | **1.39 / 1.54 / 1.31** | 1.46 / 1.62 / 1.38 | 1.36 / 1.51 / 1.29 |
| R=4 mbcam48 | 2.15 / 2.38 / 2.00 | **1.46 / 1.56 / 1.41** | 1.46 / 1.56 / 1.40 | 1.44 / 1.53 / 1.39 |
| pinhole (ms) | 5.17 / 5.88 / 4.14 | = | = | 5.44 / 6.26 / 4.36 |

(`-fmad=false` ratios are to its own, 5 % slower, pinhole.)

- R=2 on vs off: 0.65–0.71 for DoF and 0.79–0.84 for camera motion. Object motion gets 1.01–1.06, slightly slower:
  only the AABB diverges there, so compaction is pure overhead for the other Gaussians.
- B=2 beats B=1 for DoF. For camera motion they are equal, and B=1 is better for object motion.
- **Against the criterion ≤ 1.3**: DoF passes on average (dof16 1.25, dof4 1.19); camera motion is at 1.32;
  c050 is 1.31–1.37. All are well inside the acceptable 2.0.

## 4. E4 scaling with 0009 (`results/e4/`, 8 cameras, 32 frames)

| Gaussians | 2.5 M (truck) | 6.1 M (x1) | 24.5 M (x4) | 55.2 M (x9) | 98.1 M (x16) |
|---|---|---|---|---|---|
| R=2 dof16 / pinhole | 1.26 | 1.19 | 1.25 | 1.21 | 1.23 |
| R=2 mbcam48 / pinhole | 1.34 | 1.28 | 1.29 | 1.26 | 1.26 |
| R=4 dof16 / mbcam48 | 1.45 / 1.52 | 1.32 / 1.40 | 1.42 / 1.44 | 1.34 / 1.38 | 1.38 / 1.39 |
| moment dof16 / mbcam48 | 0.95 / 0.92 | 1.00 / 0.98 | 1.03 / 1.01 | 1.01 / 0.98 | 1.02 / 0.99 |

The overhead is a constant factor, independent of the Gaussian count. The criterion R=2 ≤ 1.30 holds
everywhere except mbcam48 on truck (1.34).

## 5. Nsight Compute: not available

`ncu` 2025.2.1 is installed, but the container has no access to the GPU performance counters
(`ERR_NVGPUCTRPERM`). Enabling it needs a host driver setting, which is not ours to change, so lane utilisation,
bank conflicts and occupancy were not measured.

## 6. Other

- The 0414 root overlay (shared with other containers) is full, so builds failed writing to `/tmp`. `env.sh` now sets
  `TMPDIR=/dev/shm/gpsdof/tmp`.
- Binaries kept on the server: `/dev/shm/gpsdof/perf/{old (0006), b0007, b0008}`, `batch1`, `nofma`.
