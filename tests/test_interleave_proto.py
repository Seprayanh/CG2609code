"""[Test: SCPS sampler and candidate filtering] Unit tests of prototype/interleave.py and gps_proto.py.

Usage:
    python tests/test_interleave_proto.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "prototype"))
sys.path.insert(0, os.path.join(ROOT, "reference"))

from cameras import PinholeCamera, lens_camera
from gps_proto import LensCamera, Splat, render_frames
from interleave import (
    SAMPLERS,
    SplitMix64,
    clamp_R,
    class_of,
    ld_shift,
    make_samples,
    make_samples_batch,
    run_offsets,
    shifted_mean,
)

SEEDS = [0, 1, 7, 12345, 2 ** 31 + 5, 2 ** 32 - 1, 2 ** 40 + 3]
FRAME_INDICES = [0, 1, 2, 5, 63, 1000, 2 ** 31 + 1, 2 ** 32 - 1]
OFFSETS = [(0.0, 0.0, 0.0), run_offsets(1), run_offsets(4099)]


def _inverse_concentric(x, y):
    """Inverse of the Shirley-Chiu map (unit disc -> [0,1)^2)."""
    r = math.hypot(x, y)
    th = math.atan2(y, x)
    q = math.pi / 4
    if -q <= th <= q:
        a = r
        b = a * th / q
    elif q < th <= 3 * q:
        b = r
        a = (2 * q - th) / q * b
    elif th > 3 * q or th < -3 * q:
        ph = th - math.pi if th > 0 else th + math.pi
        a = -r
        b = a * ph / q
    else:
        ph = th + math.pi
        b = -r
        a = (2 * q - ph) / q * b
    return (a + 1) / 2, (b + 1) / 2


def test_known_answer_vectors():
    sm = SplitMix64(0)
    assert sm.next() == 0xE220A8397B1DCDAF
    assert SplitMix64(2 ** 32 + 7).state == 7
    u = SplitMix64(0).uniform()
    assert u == (0xE220A8397B1DCDAF >> 11) * 2.0 ** -53
    for smp in SAMPLERS:
        l0, t0 = make_samples(4, 0.3, 5, 3, run_offsets(9), smp)
        l1, t1 = make_samples(4, 0.3, 2 ** 32 + 5, 3, run_offsets(9), smp)
        assert np.array_equal(l0, l1) and np.array_equal(t0, t1)
    lens, t = make_samples(2, 0.37, 5, frame_index=11, run_offsets=(0.5, 0.25, 0.75), sampler="random")
    assert [hex(v) for v in lens.ravel().view(np.uint32)] == [
        '0x3aeddfc4', '0x3e64d17f', '0x3e8890e5', '0x3e710dff', '0x3e8fc8ea', '0x3b95a426', '0xbe96b3d4', '0x3d005ff6']
    assert [hex(v) for v in t.view(np.uint32)] == ['0x3de6a4ac', '0x3f37f3b9', '0x3e917f76', '0x3f5cf928']
    rng = SplitMix64(4099)
    assert run_offsets(4099) == (rng.uniform(), rng.uniform(), rng.uniform())


def test_ld_shift_is_r2_and_golden_ratio():
    off = run_offsets(3)
    for f in FRAME_INDICES:
        sx, sy, o = ld_shift(f, off)
        assert sx == (f * 0.7548776662466927 + off[0]) % 1.0
        assert sy == (f * 0.5698402909980532 + off[1]) % 1.0
        assert o == (f * 0.6180339887498949 + off[2]) % 1.0
        assert 0.0 <= sx < 1.0 and 0.0 <= sy < 1.0 and 0.0 <= o < 1.0
    assert ld_shift(2 ** 32 + 5, off) == ld_shift(5, off)
    for R in (1, 2, 4):
        n = R * R
        _, t = make_samples(R, 1.0, 77, 9, off, "ld")
        o = ld_shift(9, off)[2]
        assert np.array_equal(np.sort(t), np.sort(np.array([(k + o) / n for k in range(n)], np.float32)))


def test_samplers_share_jitter_stream_and_permutation():
    """ld / ld_fixed_jitter draw the same frame stream as random: identical shutter permutation."""
    for R in (2, 4):
        n = R * R
        for seed in SEEDS:
            perm = {}
            for smp in SAMPLERS:
                _, t = make_samples(R, 1.0, seed, 17, run_offsets(seed + 1), smp)
                perm[smp] = np.floor(t.astype(np.float64) * n).astype(int).tolist()
            assert perm["ld"] == perm["random"] == perm["ld_fixed_jitter"], (R, seed, perm)


def test_ld_fixed_jitter_lens_depends_on_frame_index_only():
    off = run_offsets(21)
    for R in (1, 2, 4):
        for f in FRAME_INDICES:
            a, _ = make_samples(R, 0.2, 123, f, off, "ld_fixed_jitter")
            b, _ = make_samples(R, 0.2, 98765, f, off, "ld_fixed_jitter")
            assert np.array_equal(a, b)
        c, _ = make_samples(R, 0.2, 123, 1, off, "ld")
        d, _ = make_samples(R, 0.2, 98765, 1, off, "ld")
        assert R == 1 or not np.array_equal(c, d)


def test_random_sampler_ignores_frame_index_and_offsets():
    for R in (1, 2, 4):
        for seed in SEEDS:
            ref = make_samples(R, 0.3, seed, sampler="random")
            for f, off in zip(FRAME_INDICES, OFFSETS * 3):
                got = make_samples(R, 0.3, seed, f, off, "random")
                assert np.array_equal(got[0], ref[0]) and np.array_equal(got[1], ref[1])


def test_default_sampler_is_ld_fixed_jitter():
    off = run_offsets(8)
    for R in (1, 2, 4):
        a = make_samples(R, 0.2, 31, 6, off)
        b = make_samples(R, 0.2, 31, 6, off, "ld_fixed_jitter")
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        A = make_samples_batch(R, 0.2, np.array([31, 32], dtype=np.uint64), run_offsets=off)
        B = make_samples_batch(R, 0.2, np.array([31, 32], dtype=np.uint64), run_offsets=off, sampler="ld_fixed_jitter")
        assert np.array_equal(A[0], B[0]) and np.array_equal(A[1], B[1])


def test_unknown_sampler_rejected():
    try:
        make_samples(2, 0.1, 1, sampler="sobol")
    except ValueError:
        return
    raise AssertionError("unknown sampler accepted")


def test_R_clamp_and_dtypes():
    assert [clamp_R(r) for r in (-1, 0, 1, 2, 3, 4, 5, 16)] == [1, 1, 1, 2, 2, 4, 4, 4]
    for smp in SAMPLERS:
        lens, t = make_samples(3, 1.0, 9, sampler=smp)
        assert lens.shape == (4, 2) and t.shape == (4,)
        assert lens.dtype == np.float32 and t.dtype == np.float32
        lens0, t0 = make_samples(4, 0.0, 9, 4, OFFSETS[1], smp)
        assert np.all(lens0 == 0) and np.array_equal(t0, make_samples(4, 1.0, 9, 4, OFFSETS[1], smp)[1])


def test_lens_stratified_one_per_cell_inside_disc():
    for R in (1, 2, 4):
        for k_f, seed in enumerate(SEEDS):
            for smp in SAMPLERS:
                A = 0.37
                f, off = FRAME_INDICES[k_f % len(FRAME_INDICES)], OFFSETS[k_f % len(OFFSETS)]
                lens, _ = make_samples(R, A, seed, f, off, smp)
                assert lens.shape == (R * R, 2)
                r = np.hypot(lens[:, 0].astype(np.float64), lens[:, 1].astype(np.float64))
                assert np.all(r <= A * (1 + 1e-6))
                if smp == "random":
                    rng = SplitMix64(seed)
                    sx, sy = rng.uniform(), rng.uniform()
                else:
                    sx, sy, _ = ld_shift(f, off)
                for k in range(R * R):
                    u, v = _inverse_concentric(float(lens[k, 0]) / A, float(lens[k, 1]) / A)
                    fu = ((u - sx) % 1.0) * R
                    fv = ((v - sy) % 1.0) * R
                    ok_i = any(int(math.floor(fu + e)) % R == k % R for e in (-1e-5, 0, 1e-5))
                    ok_j = any(int(math.floor(fv + e)) % R == k // R for e in (-1e-5, 0, 1e-5))
                    assert ok_i and ok_j, (R, seed, smp, k, fu, fv)


def test_shutter_one_per_interval_and_permuted():
    perms = set()
    for R in (1, 2, 4):
        n = R * R
        for k, seed in enumerate(SEEDS + list(range(100, 140))):
            _, t = make_samples(R, 1.0, seed, k, OFFSETS[k % 3], SAMPLERS[k % 3])
            assert t.shape == (n,)
            t = t.astype(np.float64)
            assert np.all((t >= 0) & (t <= 1))
            cells = np.minimum(np.floor(t * n), n - 1).astype(int)
            assert sorted(cells.tolist()) == list(range(n))
            if R == 4:
                perms.add(tuple(cells))
    assert len(perms) > 40


def test_lens_and_shutter_uncorrelated_marginally_uniform():
    for smp in SAMPLERS:
        lens, t = make_samples_batch(4, 1.0, np.arange(4000, dtype=np.uint64), run_offsets=OFFSETS[1], sampler=smp)
        lens, t = lens.astype(np.float64), t.astype(np.float64)
        r2 = (lens ** 2).sum(-1)
        for s in (0, 5, 15):
            assert abs(r2[:, s].mean() - 0.5) < 0.02, smp
            assert abs(lens[:, s, 0].mean()) < 0.03 and abs(lens[:, s, 1].mean()) < 0.03, smp
            assert abs(t[:, s].mean() - 0.5) < 0.02, smp
        c = np.corrcoef(lens[..., 0].ravel(), t.ravel())[0, 1]
        assert abs(c) < 0.03, (smp, c)


def test_scalar_and_batch_bit_identical():
    seeds = np.array(SEEDS, dtype=np.uint64)
    for smp in SAMPLERS:
        for off in OFFSETS:
            for R in (1, 2, 3, 4):
                L, T = make_samples_batch(R, 0.05, seeds, run_offsets=off, sampler=smp)
                for f, sd in enumerate(SEEDS):
                    l1, t1 = make_samples(R, 0.05, sd, f, off, smp)
                    assert np.array_equal(l1, L[f]) and np.array_equal(t1, T[f]), (smp, R, f)
                fi = FRAME_INDICES[:len(SEEDS)]
                L, T = make_samples_batch(R, 0.05, seeds, frame_indices=fi, run_offsets=off, sampler=smp)
                for k, sd in enumerate(SEEDS):
                    l1, t1 = make_samples(R, 0.05, sd, fi[k], off, smp)
                    assert np.array_equal(l1, L[k]) and np.array_equal(t1, T[k]), (smp, R, fi[k])


def test_class_of():
    assert class_of(0, 0, 1) == 0 and class_of(17, -5, 1) == 0
    assert class_of(1, 0, 2) == 1 and class_of(0, 1, 2) == 2 and class_of(3, 3, 2) == 3
    assert class_of(-1, -1, 4) == 15 and class_of(-4, 5, 4) == 4
    for R in (2, 4):
        ys, xs = np.mgrid[-R:3 * R, -R:3 * R]
        s = class_of(xs, ys, R)
        assert s.min() == 0 and s.max() == R * R - 1
        assert all(int(class_of(int(x), int(y), R)) == int(v) for x, y, v in zip(xs.ravel(), ys.ravel(), s.ravel()))
        blk = s[R:2 * R, 2 * R:3 * R]
        assert sorted(blk.ravel().tolist()) == list(range(R * R))


def test_shifted_mean_matches_lens_camera():
    rng = np.random.default_rng(3)
    from scipy.spatial.transform import Rotation
    for _ in range(20):
        c2w = np.eye(4)
        c2w[:3, :3] = Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix()
        c2w[:3, 3] = rng.normal(0, 2, 3)
        cam = PinholeCamera(1280, 720, 900.0, 900.0, 640.0, 360.0, c2w)
        depth = float(rng.uniform(0.5, 20))
        p_cam = np.array([rng.uniform(-1, 1) * depth * 0.5, rng.uniform(-1, 1) * depth * 0.3, depth])
        X = c2w[:3, :3] @ p_cam + c2w[:3, 3]
        z_f = float(rng.uniform(1, 10))
        a = rng.normal(0, 0.07, 2)

        def project(w2c, K):
            pc = w2c[:3, :3] @ X + w2c[:3, 3]
            return (K @ pc)[:2] / pc[2], pc[2]

        mu0, z0 = project(cam.w2c, cam.K)
        mu1, _ = project(*lens_camera(cam, a, z_f))
        pred = shifted_mean(mu0, z0, z_f, (cam.fx, cam.fy), a)
        assert np.allclose(pred, mu1, atol=1e-8, rtol=0), (pred, mu1)
        if depth < z_f:
            assert np.all(np.sign(mu1 - mu0) == -np.sign(a))


def _scene():
    sp = []
    for k in range(3):
        sp.append(Splat(mean=np.array([23.3 + 1.5 * k, 24.8]), cov=np.array([[4.0, 0.8], [0.8, 2.5]]),
                        alpha=[1.0, 0.9, 0.5][k], depth=0.5 + 0.01 * k,
                        color=np.array([[0.9, 0.1, 0.1], [0.1, 0.3, 0.9], [0.2, 0.7, 0.2]][k])))
    return sp


def test_interleaved_aperture0_equals_pinhole_bitwise():
    cam = LensCamera(f_px=(1000.0, 1000.0), focus=1.0, aperture=0.0)
    ref, hit_ref = render_frames(_scene(), 48, 48, 300, mode="pinhole", cam=cam, seed=11, chunk=128)
    for R in (1, 2, 4):
        img, hit = render_frames(_scene(), 48, 48, 300, mode="interleaved", R=R, cam=cam, seed=11, chunk=128)
        assert np.array_equal(img, ref) and np.array_equal(hit, hit_ref), R
    img, _ = render_frames(_scene(), 48, 48, 300, mode="shared", cam=cam, seed=11, chunk=128)
    assert np.array_equal(img, ref)


def test_shared_alias_is_interleaved_R1():
    cam = LensCamera(f_px=(1000.0, 1000.0), focus=1.0, aperture=0.01)
    a, _ = render_frames(_scene(), 48, 48, 64, mode="shared", cam=cam, seed=5, frame_seed0=9)
    b, _ = render_frames(_scene(), 48, 48, 64, mode="interleaved", R=1, cam=cam, seed=5, frame_seed0=9)
    assert np.array_equal(a, b)


def test_interleaved_classes_see_their_own_lens_sample():
    from interleave import make_samples as ms
    cam = LensCamera(f_px=(1000.0, 1000.0), focus=1.0, aperture=0.01)
    sp = [Splat(mean=np.array([40.2, 40.7]), cov=np.eye(2) * 0.36, alpha=1.0, depth=0.4,
                color=np.array([0.0, 0.0, 0.0]))]
    R = 2
    off = run_offsets(5)
    for smp in SAMPLERS:
        kw = {} if smp == "random" else dict(sampler=smp, run_offsets=off)
        _, hit = render_frames(sp, 80, 80, 40, mode="interleaved", R=R, cam=cam, seed=2, frame_seed0=77, **kw)
        for f in range(40):
            lens, _ = ms(R, cam.aperture, 77 + f, f, off, smp)
            mus = shifted_mean(sp[0].mean[None], 0.4, 1.0, cam.f_px, lens)
            ys, xs = np.nonzero(hit[f])
            for x, y in zip(xs, ys):
                s = class_of(int(x), int(y), R)
                assert np.hypot(x + 0.5 - mus[s, 0], y + 0.5 - mus[s, 1]) < 3.5, (smp, f, x, y, s)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
