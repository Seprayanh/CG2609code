"""[Test: CUDA vs. Python] Parity of the renderer formulas with the Python prototypes.

Compiles tests/cpp/test_camera_effects.cpp against the patched renderer and checks the
moment-matching footprint, the SplitMix64 stream, make_samples, run_offsets, subpixel
classes and candidate shifts bit for bit.

Usage:
    python tests/test_camera_effects_parity.py --gps-src build/gps/src
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "prototype"))
from dof_footprint import blur_footprint, coc_radius_px

MASK64 = (1 << 64) - 1


class SplitMix64:
    def __init__(self, seed: int):
        self.state = seed & MASK64

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def uniform(self) -> float:
        return (self.next() >> 11) * (1.0 / 9007199254740992.0)


def concentric(ux: float, uy: float):
    ox, oy = 2.0 * ux - 1.0, 2.0 * uy - 1.0
    if ox == 0.0 and oy == 0.0:
        return 0.0, 0.0
    if abs(ox) > abs(oy):
        r, phi = ox, (math.pi / 4.0) * (oy / ox)
    else:
        r, phi = oy, math.pi / 2.0 - (math.pi / 4.0) * (ox / oy)
    return r * math.cos(phi), r * math.sin(phi)


def spec_frac(v: float) -> float:
    return v - math.floor(v)


def spec_run_offsets(seed: int):
    rng = SplitMix64(seed & 0xFFFFFFFF)
    return rng.uniform(), rng.uniform(), rng.uniform()


def spec_make_samples(R: int, aperture: float, frame_seed: int, frame_index: int = 0,
                      run_offsets=(0.0, 0.0, 0.0), sampler: str = "random"):
    R = 4 if R >= 4 else (2 if R >= 2 else 1)
    n = R * R
    rng = SplitMix64(frame_seed & 0xFFFFFFFF)
    sx, sy = rng.uniform(), rng.uniform()
    f = float(frame_index & 0xFFFFFFFF)
    ld = sampler in ("ld", "ld_fixed_jitter")
    if ld:
        sx = spec_frac(f * 0.7548776662466927 + run_offsets[0])
        sy = spec_frac(f * 0.5698402909980532 + run_offsets[1])
    jrng = None
    if sampler == "ld_fixed_jitter":
        jrng = SplitMix64(0)
        jrng.state = int(run_offsets[0] * 2.0 ** 53) & MASK64
    lens = np.zeros((n, 2), np.float32)
    A = float(np.float32(aperture))
    for s in range(n):
        i, j = s % R, s // R
        jx, jy = rng.uniform(), rng.uniform()
        if jrng is not None:
            jx, jy = jrng.uniform(), jrng.uniform()
        ux = (i + jx) / R + sx
        ux -= math.floor(ux)
        uy = (j + jy) / R + sy
        uy -= math.floor(uy)
        dx, dy = concentric(ux, uy)
        lens[s] = (A * dx, A * dy)
    o_f = spec_frac(f * 0.6180339887498949 + run_offsets[2])
    tt = []
    for k in range(n):
        v = rng.uniform()
        tt.append((k + (o_f if ld else v)) / n)
    for k in range(n - 1, 0, -1):
        j = rng.next() % (k + 1)
        tt[k], tt[j] = tt[j], tt[k]
    return lens, np.array(tt, np.float32)


def spec_class_of(x: int, y: int, R: int) -> int:
    return (x % R) + R * (y % R)


def spec_shifted_mean(mu, depth, z_f, f_px_xy, a):
    return np.asarray(mu, np.float64) + np.asarray(f_px_xy, np.float64) * np.asarray(a, np.float64) * (1.0 / z_f - 1.0 / depth)


def build(gps_src, cxx):
    glm = os.path.join(gps_src, "..", "packages", "glm")
    exe = os.path.join(tempfile.mkdtemp(), "tce")
    cmd = [cxx, "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", f"-I{gps_src}", f"-I{glm}",
           os.path.join(ROOT, "tests", "cpp", "test_camera_effects.cpp"), "-o", exe]
    subprocess.run(cmd, check=True)
    return exe


def call(exe, mode, inp):
    return subprocess.run([exe, mode], input=inp, capture_output=True, text=True, check=True).stdout


def check_footprint(exe, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        depth = float(rng.uniform(0.3, 50))
        f = float(rng.uniform(300, 3000))
        A = float(rng.choice([0.0, rng.uniform(0.001, 0.2)]))
        zf = float(rng.uniform(0.5, 30))
        cocmax = float(rng.choice([0.0, rng.uniform(4, 64)]))
        mmax = float(rng.choice([0.0, rng.uniform(4, 64)]))
        m = rng.normal(0, 20, 2) * rng.choice([0, 1])
        mu = rng.uniform(0, 2000, 2)
        sx, sy = rng.uniform(0.6, 30, 2)
        rho = rng.uniform(-0.9, 0.9)
        cxx, cyy, cxy = sx * sx, sy * sy, rho * sx * sy
        sc = int(rng.integers(0, 2))
        dof = int(rng.integers(0, 2))
        rows.append([depth, f, f, A, zf, cocmax, mmax, m[0], m[1], mu[0], mu[1], cxx, cxy, cyy, sc, dof])
    inp = "\n".join(" ".join(f"{v:.9g}" for v in r) for r in rows) + "\n"
    out = call(exe, "footprint", inp)
    got = np.array([[float(x) for x in ln.split()] for ln in out.strip().splitlines()])
    worst = 0.0
    for r, g in zip(rows, got):
        depth, f, _, A, zf, cocmax, mmax, mx, my, ux, uy, cxx, cxy, cyy, sc, dof = r
        dof_on = dof and A > 0 and zf > 0
        coc = coc_radius_px(depth, f, A, zf, cocmax if cocmax > 0 else None) if dof_on else None
        fp = blur_footprint(np.array([ux, uy]), np.array([[cxx, cxy], [cxy, cyy]]), 1.0, coc=coc,
                            motion=np.array([mx, my]), scale_cutoff=bool(sc), motion_max=mmax if mmax > 0 else None)
        exp = np.array([fp.mean[0], fp.mean[1], fp.cov[0, 0], fp.cov[0, 1], fp.cov[1, 1],
                        np.linalg.det(fp.cov), float(fp.alpha_scale), float(fp.alpha_cutoff)])
        rel = np.abs(g - exp) / np.maximum(np.abs(exp), 1.0)
        rel[6:] = np.abs(g[6:] - exp[6:]) / np.maximum(np.abs(exp[6:]), 1e-6)
        worst = max(worst, float(rel.max()))
    return worst


SAMPLER_ID = {"ld": 0, "random": 1, "ld_fixed_jitter": 2}


def cpp_samples(exe, cases):
    """cases: (R, A, frame_seed, frame_index, sampler, (ox, oy, u)); values come back as float32."""
    inp = "".join(f"{R} {A:.9g} {seed} {fi} {SAMPLER_ID[smp]} {o[0]:.17g} {o[1]:.17g} {o[2]:.17g}\n"
                  for R, A, seed, fi, smp, o in cases)
    out = call(exe, "samples", inp).split("end\n")
    res = []
    for blk in out[:len(cases)]:
        arr = np.array([[float(v) for v in ln.split()] for ln in blk.strip().splitlines()], np.float64).astype(np.float32)
        res.append((arr[:, :2], arr[:, 2]))
    return res


FRAME_INDICES = [0, 1, 2, 3, 17, 63, 64, 1000, 4099, 2 ** 31 + 5, 2 ** 32 - 1]


def sample_cases(seed=1):
    rng = np.random.default_rng(seed)
    cases = []
    for k in range(1200):
        R = [1, 2, 4, 3, 8][k % 5]
        A = 0.0 if k % 7 == 0 else float(np.float32(rng.uniform(1e-3, 0.5)))
        s = int(rng.integers(0, 2 ** 32)) if k > 9 else k // 2
        sampler = ("ld", "random", "ld_fixed_jitter")[k % 3]
        fi = FRAME_INDICES[(k // 2) % len(FRAME_INDICES)] if k % 3 else int(rng.integers(0, 2 ** 32))
        if k % 13 == 0:
            off = (0.0, 0.0, 0.0)
        elif k % 13 == 1:
            off = (float(np.nextafter(1.0, 0.0)),) * 3
        else:
            off = tuple(float(v) for v in rng.random(3))
        cases.append((R, A, s, fi, sampler, off))
    return cases


def check_prng(exe):
    seeds = [0, 1, 2, 12345, 4099, 2 ** 32 - 1]
    out = call(exe, "prng", "".join(f"{s} 64\n" for s in seeds)).strip().splitlines()
    for s, ln in zip(seeds, out):
        rng = SplitMix64(s)
        exp = [rng.next() for _ in range(64)]
        if [int(v) for v in ln.split()] != exp:
            return False
    return SplitMix64(0).next() == 0xE220A8397B1DCDAF


def compare_samples(got, exp, A):
    (gl, gt), (el, et) = got, exp
    if gl.shape != el.shape or gt.shape != et.shape:
        return float("inf"), False, False
    gl64, el64 = gl.astype(np.float64), el.astype(np.float64)
    lens_err = float(np.max(np.abs(gl64 - el64))) / max(A, 1e-30) if A > 0 else float(np.max(np.abs(gl64)))
    t_err = float(np.max(np.abs(gt.astype(np.float64) - et.astype(np.float64))))
    n = len(gt)
    same_perm = np.array_equal(np.floor(gt.astype(np.float64) * n).astype(int), np.floor(et.astype(np.float64) * n).astype(int))
    bitwise = np.array_equal(gl.view(np.uint32), el.view(np.uint32)) and np.array_equal(gt.view(np.uint32), et.view(np.uint32))
    return max(lens_err, t_err), same_perm, bitwise


def check_samples_vs(exe, make, label):
    cases = sample_cases()
    got = cpp_samples(exe, cases)
    worst, perm_ok, n_bit = 0.0, True, 0
    per_sampler = {"ld": 0, "random": 0, "ld_fixed_jitter": 0}
    for (R, A, s, fi, smp, off), g in zip(cases, got):
        e = make(R, A, s, fi, off, smp)
        e = (np.asarray(e[0], np.float32).reshape(-1, 2), np.asarray(e[1], np.float32).reshape(-1))
        err, same, bit = compare_samples(g, e, A)
        worst = max(worst, err)
        perm_ok &= same
        n_bit += bit
        per_sampler[smp] += 1
    ok = worst < 1e-6 and perm_ok and n_bit == len(cases)
    print(f"make_samples C++ vs {label}: {len(cases)} cases ({per_sampler['ld']} ld, {per_sampler['random']} random, "
          f"{per_sampler['ld_fixed_jitter']} ld_fixed_jitter, "
          f"{len(FRAME_INDICES)}+ frame indices), bit-exact {n_bit}/{len(cases)}, max error {worst:.2e} "
          f"(rel. to aperture), shutter permutation {'identical' if perm_ok else 'DIFFERENT'} -> {'PASS' if ok else 'FAIL'}")
    return ok


def check_random_sampler(make, label):
    ok = True
    for k, (R, A, s, fi, _, off) in enumerate(sample_cases(seed=5)[:300]):
        a = make(R, A, s, fi, off, "random")
        b = spec_make_samples(R, A, s)
        ok &= np.array_equal(np.asarray(a[0], np.float32), b[0]) and np.array_equal(np.asarray(a[1], np.float32), b[1])
    print(f"{label} sampler 'random' == independent-frame make_samples (frame index / offsets ignored): {'PASS' if ok else 'FAIL'}")
    return ok


def check_offsets_vs(exe, run_offsets, label):
    seeds = [0, 1, 2, 7, 4099, 12345, 2 ** 31, 2 ** 32 - 1]
    out = call(exe, "offsets", "".join(f"{s}\n" for s in seeds)).strip().splitlines()
    ok = True
    for sd, ln in zip(seeds, out):
        got = tuple(float(v) for v in ln.split())
        ok &= got == tuple(run_offsets(sd))
    print(f"run_offsets C++ vs {label}: {'identical' if ok else 'DIFFERENT'} -> {'PASS' if ok else 'FAIL'}")
    return ok


def check_sample_statistics(exe):
    """Stratification / marginal uniformity of the C++ samples (spec-independent sanity), both samplers."""
    ok = True
    for R, smp in ((2, "random"), (4, "random"), (2, "ld"), (4, "ld"), (2, "ld_fixed_jitter"), (4, "ld_fixed_jitter")):
        n = R * R
        off = spec_run_offsets(77)
        cases = [(R, 1.0, 1000 + k, k, smp, off) for k in range(400)]
        got = cpp_samples(exe, cases)
        lens = np.stack([g[0] for g in got])
        t = np.stack([g[1] for g in got])
        in_disc = np.all(np.hypot(lens[..., 0], lens[..., 1]) <= 1.0 + 1e-6)
        strata = np.all(np.sort(np.floor(t * n), axis=1) == np.arange(n))
        r2 = np.mean(np.sum(lens ** 2, -1))
        mean_t = float(np.mean(t))
        per_class_r2 = np.mean(np.sum(lens ** 2, -1), axis=0)
        cls_ok = np.all(np.abs(per_class_r2 - 0.5) < 0.06)
        this = bool(in_disc and strata and abs(r2 - 0.5) < 0.02 and abs(mean_t - 0.5) < 0.02 and cls_ok)
        print(f"  R={R} {smp:15s}: in disc {in_disc}, shutter strata {strata}, E|a|^2 {r2:.3f} (0.5), "
              f"per-class E|a|^2 in [{per_class_r2.min():.3f}, {per_class_r2.max():.3f}], E t {mean_t:.3f} (0.5) "
              f"-> {'PASS' if this else 'FAIL'}")
        ok &= this
    return ok


def check_ld_convergence(exe, R=2, frames=64, runs=48):
    """64-frame RMS error of smooth lens-only and shutter-only integrands, per frame sampler."""
    def h_lens(a):
        return (a[..., 0] + 0.3) ** 2 + np.cos(3.0 * a[..., 1]) + (np.hypot(a[..., 0] - 0.3, a[..., 1]) < 0.4)

    def h_t(t):
        return np.sin(2.0 * np.pi * t) + (t < 0.37)

    nr = nt = 2048
    r = np.sqrt((np.arange(nr) + 0.5) / nr)
    th = 2.0 * np.pi * (np.arange(nt) + 0.5) / nt
    exact_lens = float(np.mean(h_lens(np.stack([np.outer(r, np.cos(th)), np.outer(r, np.sin(th))], -1))))
    exact_t = 0.37
    err = {}
    for smp in ("random", "ld", "ld_fixed_jitter"):
        cases = []
        for run in range(runs):
            off = spec_run_offsets(run)
            cases += [(R, 1.0, (run * 100000 + 4099 * 7 + f + 1) & 0xFFFFFFFF, f, smp, off) for f in range(frames)]
        got = cpp_samples(exe, cases)
        lens = np.stack([g[0].astype(np.float64) for g in got]).reshape(runs, frames, R * R, 2)
        t = np.stack([g[1].astype(np.float64) for g in got]).reshape(runs, frames, R * R)
        err[smp] = (float(np.sqrt(np.mean((h_lens(lens).mean(axis=(1, 2)) - exact_lens) ** 2))),
                    float(np.sqrt(np.mean((h_t(t).mean(axis=(1, 2)) - exact_t) ** 2))))
    rl = {k: v[0] / err["random"][0] for k, v in err.items()}
    rt = {k: v[1] / err["random"][1] for k, v in err.items()}
    ok = rt["ld"] < 0.5 and rl["ld"] < 1.35 and rt["ld_fixed_jitter"] < 0.5 and rl["ld_fixed_jitter"] < 0.7
    print(f"  {frames}-frame RMS error, R={R}, {runs} runs (ratio to random):")
    for k, v in err.items():
        print(f"    {k:15s} lens {v[0]:.2e} ({rl[k]:.2f})   shutter {v[1]:.2e} ({rt[k]:.2f})")
    print(f"    -> {'PASS' if ok else 'FAIL'} (ld: shutter < 0.5, lens < 1.35; ld_fixed_jitter: shutter < 0.5, lens < 0.7)")
    return ok


def check_class_shift(exe, class_of, shifted_mean, label, seed=2):
    rng = np.random.default_rng(seed)
    pts = [(int(rng.integers(-300, 3000)), int(rng.integers(-300, 3000)), int(rng.choice([1, 2, 4]))) for _ in range(3000)]
    got = [int(v) for v in call(exe, "class", "".join(f"{x} {y} {R}\n" for x, y, R in pts)).split()]
    exp = [int(class_of(x, y, R)) for x, y, R in pts]
    cls_ok = got == exp
    rows = []
    for _ in range(3000):
        mu = rng.uniform(-100, 4000, 2)
        depth = float(rng.uniform(0.3, 60))
        zf = float(rng.uniform(0.5, 30))
        f = rng.uniform(300, 4000, 2)
        a = rng.uniform(-0.3, 0.3, 2)
        rows.append([mu[0], mu[1], depth, zf, f[0], f[1], a[0], a[1]])
    inp = "\n".join(" ".join(f"{v:.9g}" for v in r) for r in rows) + "\n"
    g = np.array([[float(v) for v in ln.split()] for ln in call(exe, "shifted", inp).strip().splitlines()])
    worst = 0.0
    for r, gm in zip(rows, g):
        r = [float(np.float32(v)) for v in r]
        e = np.asarray(shifted_mean(np.array(r[0:2]), r[2], r[3], np.array(r[4:6]), np.array(r[6:8])), np.float64)
        worst = max(worst, float(np.max(np.abs(gm - e))))
    ok = cls_ok and worst < 5e-3
    print(f"class_of / shifted_mean C++ vs {label}: class_of {'identical' if cls_ok else 'DIFFERENT'}, "
          f"shifted_mean max abs. error {worst:.2e} px -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gps-src", default=os.path.join(ROOT, "build", "gps", "src"))
    ap.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    ap.add_argument("--require-twin", action="store_true", help="fail (instead of skip) if prototype/interleave.py is missing")
    args = ap.parse_args()
    exe = build(args.gps_src, args.cxx)
    ok = True

    worst = check_footprint(exe)
    fp_ok = worst < 2e-4
    print(f"v1 footprint: max relative deviation CUDA-header vs Python: {worst:.2e} -> {'PASS' if fp_ok else 'FAIL'}")
    ok &= fp_ok

    prng_ok = check_prng(exe)
    print(f"splitmix64 stream C++ vs specification: {'identical' if prng_ok else 'DIFFERENT'} -> {'PASS' if prng_ok else 'FAIL'}")
    ok &= prng_ok
    ok &= check_samples_vs(exe, spec_make_samples, "specification")
    ok &= check_random_sampler(spec_make_samples, "specification")
    ok &= check_offsets_vs(exe, spec_run_offsets, "specification")
    print("sample statistics (C++):")
    ok &= check_sample_statistics(exe)
    ok &= check_ld_convergence(exe)
    ok &= check_class_shift(exe, spec_class_of, spec_shifted_mean, "specification")

    try:
        import interleave
        twin = (interleave.make_samples, interleave.class_of, interleave.shifted_mean, interleave.run_offsets)
    except (ImportError, AttributeError) as ex:
        twin = None
        msg = (f"SKIP twin parity: prototype/interleave.py with make_samples / class_of / shifted_mean / "
               f"run_offsets is not available ({ex.__class__.__name__}: {ex}).")
        print(msg)
        if args.require_twin:
            ok = False
    if twin is not None:
        ok &= check_samples_vs(exe, twin[0], "prototype/interleave.py")
        ok &= check_random_sampler(twin[0], "prototype/interleave.py")
        ok &= check_offsets_vs(exe, twin[3], "prototype/interleave.py")
        ok &= check_class_shift(exe, twin[1], twin[2], "prototype/interleave.py")

    out = subprocess.run([exe, "selfcheck"], capture_output=True, text=True)
    print("kernel candidate-loop self-check (host emulation):")
    print("  " + out.stdout.strip().replace("\n", "\n  "))
    ok &= out.returncode == 0

    out = subprocess.run([exe, "compaction"], capture_output=True, text=True)
    print("warp-compaction schedule check (host emulation):")
    print("  " + out.stdout.strip().replace("\n", "\n  "))
    ok &= out.returncode == 0

    print("ALL PARITY CHECKS PASSED" if ok else "SOME PARITY CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
