# Depth of field and motion blur for Gaussian Point Splatting — the math

This note is the reference for the method section of the report. Every formula
here is implemented twice — in CUDA (`build/gps/src/dof/camera_effects.cuh`, shipped
as `patches/0001` and `patches/0002`) and in Python (`prototype/dof_footprint.py`,
`prototype/interleave.py`) — and `tests/test_camera_effects_parity.py` checks that
the two agree. Numbers quoted below come from `results/bias/` (CPU experiment,
`prototype/test_bias.py`).

**Status.** The method is *interleaved lens/shutter sampling*
(Sec. 11). The per-Gaussian moment matching of Sec. 3–7 is the **v1 baseline**: it
has a systematic bias on stacked Gaussians (Sec. 11.1) and is kept in the renderer
behind `--no-interleave` / `"method": "moment"` for comparison.

Notation: all screen quantities are in *render-buffer pixels*, i.e. the
supersampled buffer GPS splats into (`up_width = width * ss`). A Gaussian has
screen mean μ, covariance Σ (after GPS's `+0.3·ss²·I` dilation), peak opacity
α and opacity profile α(q) = α·G(q), G(q) = exp(-½ (q-μ)ᵀ Σ⁻¹ (q-μ)).

## 1. What GPS needs from a Gaussian

GPS (Rijsdijk et al. 2026, Sec. 3.3–3.4) splats i.i.d. opaque points. With a
Poisson number of points of mean λ and sampling density p(q), a pixel stays
empty with probability exp(-λ A p(q)). Requiring this to equal 1 − α(q) gives

    λ A p(q) = −ln(1 − α(q)),     λ = (1/A) ∫ −ln(1 − α(q)) dq = 2π √|Σ| Li₂(α) / A,

with the inverse-CDF sampler r = sqrt(−2 ln(Li₂⁻¹((1−u)Li₂(α))/α)) in Mahalanobis
units (`Random::correctedBoxMuller`). Crucially, **nothing in this argument needs α(q)
to be a Gaussian** — only that GPS can evaluate it and sample from −ln(1 − α(q)).

Our NumPy re-implementation (`prototype/gps_proto.py`) reproduces this: a black
α = 1 Gaussian on white converges to 1 − α(q) with max error 0.0005 (closed form)
and 0.0032 (2·10⁵ spp Monte Carlo, noise σ ≈ 0.0011) — `results/proto/`.

## 2. Image formation

Thin lens with aperture radius A (world units) focused at view depth z_f. One lens
sample a = (a_x, a_y), |a| ≤ A, is a pinhole camera whose centre is moved by a in
its own image plane and whose principal point is shifted by f·a/z_f so that the
plane z = z_f projects unchanged. A point at depth z then moves on screen by

    Δ(a) = f · a · (1/z_f − 1/z)            (f = focal length in pixels)

so averaging over the disc blurs it with a **uniform disc of radius**

    c(z) = f · A · |1/z − 1/z_f|.

The planning document writes K·|1/z − 1/z_f|·z_f; that is the same with K = f·A/z_f.
We expose A and z_f because they are physical, and the reference renderer
(`reference/cameras.py::lens_camera`) integrates exactly this camera family.
`tests/test_reference_cpu.py` confirms on the reference that a defocused Gaussian's
second moment grows by exactly c²/4 with this c (6.546 vs 6.511 predicted px²).

Shutter: the image is the time average over t ∈ [0, 1] (0 = shutter open,
1 = shutter close = the rendered state). A point that moves on screen from p₀ to
p₁ is blurred by the segment [p₀, p₁].

Both effects are averages of pinhole images, so **the reference is exact and
computable** with any pinhole 3DGS rasteriser (we use gsplat).

## 3. v1 baseline: moment-matched blurred footprint

Under defocus a Gaussian's opacity profile becomes α·(G ⊛ U_disc(c)); under motion
α·(G ⊛ U_segment). Neither is Gaussian. We replace it by the Gaussian with the same
mean, covariance and integral:

    Σ_b = Σ + (c²/4)·I + (1/12)·d dᵀ          (disc: c²/4 I; segment of vector d: d dᵀ/12)
    μ_b = μ − d/2                              (d = p_close − p_open; μ is the shutter-close position)
    α_b = α · sqrt(det Σ / det Σ_b)            (∫ α_b G_b = ∫ α G: opacity mass conservation)

and hand (μ_b, Σ_b, α_b) to GPS's unchanged point count, Poisson correction and sampler.
Depth of field and motion blur compose by adding the covariance increments.

**Implementation detail that the plan missed.** GPS computes the screen footprint
in `loadAndTransformGaussian`, which runs in the preprocessing kernel *and again in
every point thread* of the splat kernel, and `splatGaussianPoint` reads the opacity
from the scene. Changing only the preprocessing kernel would make the point count
use (Σ_b, α_b) but the sampler use (Σ, α). The patch therefore modifies
`loadAndTransformGaussian` (both kernels call it, so they stay consistent) and passes
α_b/α and the cutoff (Sec. 5) into `splatGaussianPoint`. Splatting, work
distribution, culling and temporal accumulation are untouched.

## 4. v1 baseline: why per-point lens offsets are biased (Jensen)

Classic stochastic rasterisation (McGuire 2010, Laine 2011) gives every sample its
own lens position. Transplanted to GPS: sample a point from the pinhole Gaussian,
then move it by its own Δ(a). The moved points still form a Poisson process, with
intensity E_a[λ p(q − Δ(a))], so

    P(pixel empty) = exp( E_a[ ln(1 − α(q − Δ(a))) ] )  ≤  E_a[ 1 − α(q − Δ(a)) ]

(Jensen, exp convex). The right side is the correct thin-lens value (each lens
position is a pinhole image; average the coverage), so per-point offsets make
defocused content **systematically too opaque**, independently of spp. The gap is
large where α is close to 1 (−ln(1−α) is strongly nonlinear) and vanishes for
small α (then −ln(1−α) ≈ α is linear).

Measured (`results/bias/bias_table.md`, opacity mass relative to the Gaussian's
α·2π√|Σ|): per-point offsets give 1.01–1.14 at α ≤ 0.5 but **1.14–1.63 at
α ≥ 0.9** (1.59 at α = 1, c = 8); ours gives 0.980–0.997 everywhere; "blow up Σ but keep α" gives
1.4–211 (it multiplies the opacity mass by det Σ_b/det Σ).

**Honest caveat.** Per-point offsets convolve with the *true* disc, while
moment matching replaces the disc by a Gaussian. In 7 of 21 configurations (mostly
α ≤ 0.5, where Jensen's gap is small) per-point offsets have the lower whole-image
RMSE. So the claim to make is: *moment matching is unbiased in opacity mass but has
a shape error; per-point offsets have the right shape but a mass (opacity) bias that
grows with α*. The **exact-disc** variant below has neither and is the best method
in all 21 configurations (RMSE ≤ 0.0010, versus 0.0001–0.0093 for ours and up to
0.029 for per-point offsets).

## 5. v1 baseline: the 1/255 cutoff must scale with the blur

GPS rejects a point when α(q) < 1/255 at its pixel (like 3DGS skips such
fragments). Under blur α_b = α·√(det Σ/det Σ_b) can be tiny — in 2D the ratio is
roughly σ²/(σ² + c²/4) — and with a fixed cutoff most of the blurred Gaussian is
discarded: for σ² = 1.21 (the smallest footprint at 2×2 SS) and c = 16, α_b ≤ 0.018,
a fixed cutoff keeps only 58 % of the opacity mass at α = 0.5; at c = 32 and
α = 0.2 it keeps **0 %** (the Gaussian vanishes). Blurry foreground made of small
Gaussians would turn transparent.

The reference applies the cutoff per lens sample to the *unblurred* Gaussian, which
removes a fraction 1/(255 α) of the mass (for a 2D Gaussian, the mass above level τ
is a fraction 1 − τ/α). Using

    τ_b = (1/255) · α_b / α

removes the same fraction from the blurred Gaussian. It equals 1/255 without blur,
so pinhole rendering is bit-identical to GPS. Measured mass with the scaled cutoff:
0.980 at α = 0.2, c = 32 (the expected 1 − 1/(255·0.2) = 0.980).

## 6. v1 baseline: blur does not increase the point count

The plan expected the number of points to grow with c² and proposed the CoC clamp
c_max mainly against point explosion. With mass conservation,

    λ_b = 2π √|Σ_b| Li₂(α_b) = 2π √|Σ| α · Li₂(α_b)/α_b,

and since Li₂(x)/x is increasing, **λ_b ≤ λ**: blur removes the Li₂ "saturation"
overhead of opaque Gaussians (up to π²/6 − 1 = 64.5 %) and never adds points
(`results/bias/point_count_ratio.png`: λ_b/λ between 0.61 and 1). The costs that do
grow are elsewhere: larger tile rectangles (more rejected samples near the
3σ bounds), less effective occlusion culling (blurred foreground no longer occludes),
and scattered memory writes. c_max is still useful to bound the Gaussian
approximation error and the tile rectangles, but it is not needed against point
explosion. The CUDA frame-time measurements (T4, scaling) will show which of these
dominates.

## 7. v1 baseline: exact disc

Because GPS only needs α_b(q) and samples from −ln(1−α_b(q)), we can use the true
convolution α_b(q) = α·(G ⊛ U_disc(c))(q) and sample it by rejection from the
moment-matched proposal (accept with probability ∝ true/proposal density;
λ_b = (1/A)∫ −ln(1 − α_b) from a table in (α, c/σ)). The CPU experiment computes
this variant in closed form and it is the best method everywhere (Sec. 4), which
makes it the strongest candidate for the "first exact stochastic-rasterisation
DoF for Gaussian splats" claim. Not implemented in CUDA yet (W4 in the plan).

## 8. Colour space (correction to the plan)

The plan says to average the reference in linear light and convert to sRGB.
GPS — like 3DGS — blends in the 3DGS colour space (the SH output, trained against
sRGB images) and its stochastic transparency converges to the average of 3DGS
renders *in that space*. To measure the error of our *method*, the reference must
average in the same space (`render_reference.py` default; metrics in the same space).
A linear-light average is the more physical camera model; it is available as
`--linear-average` and the difference between the two is itself a (small) result,
but it is not what GPS computes.

## 9. Interaction with GPS's culling

* **Occlusion culling** tests Gaussians against a max-reduced depth pyramid built
  from the per-pixel *nearest* point depth. Blurred foreground is semi-transparent,
  yet a pixel's nearest depth is the foreground as soon as one of its 2×2 sub-samples
  received a foreground point, so small background Gaussians behind blur can be culled
  (bias: too little background behind bokeh). Quality experiments therefore run with
  occlusion culling off and an `occl` ablation measures the effect.
* **Hierarchical (BVH) culling** uses node bounds of the static scene and the
  shutter-close frustum. The patch bypasses it under object *and* camera motion blur;
  for DoF only Gaussians just outside the frustum whose blur would reach inside are
  lost (a border of width ≤ c_max). The per-Gaussian near-plane / NDC-depth rejection
  also uses the shutter-close camera, so a Gaussian that is behind the near plane at
  shutter close contributes no streak, and one whose shutter-open position is behind
  the camera gets no motion blur.
* **SCPS** (Sec. 11): occlusion culling still defaults to off
  whenever a blur is on (headless jobs without an explicit `occlusion_culling`); BVH
  culling is bypassed under motion blur as before **and under interleaved DoF**, so the
  border loss described above no longer exists for the interleaved method (it remains
  for the v1 baseline). Per-Gaussian culling uses the union bounding box of Sec. 11.6.

## 10. Known approximations (discussion section)

1. Moment matching (Sec. 3/4): soft instead of hard bokeh; fixed by Sec. 7.
2. Mean depth: GPS gives every point of a Gaussian the depth of its mean
   (billboard behaviour, GPS paper Sec. 4.3), so the CoC is constant within a
   Gaussian. Large Gaussians spanning a depth range get one blur radius.
3. Motion is linear in screen space (Σ uses the shutter-close projection), while the
   reference interpolates poses (lerp/slerp); differences are second order in the
   rotation per exposure.
4. CoC and motion clamps (c_max, motion_max) truncate extreme blur; measured by the
   `cocmax*` ablations.
5. GPS's own approximations stay: the QN3 Poisson sampler overestimates the
   probability of ≥ 1 point for λ ≲ 0.5 (P(k ≥ 1) = 0.15 instead of 0.049 at
   λ = 0.05 — `results/proto/gps_proto_validation.json`), K = ss² point grouping makes
   the point count non-Poisson, opacities are quantised to 8 bit, positions are
   quantised (USE_COMPRESSED_GAUSSIANS; `GPS_DOF_NO_COMPRESSION=ON` turns it off).
   These shift GPS's pinhole image away from 3DGS and are measured as the
   "GPS pinhole vs gsplat pinhole" baseline error.
6. Interleaved method (Sec. 11): items 1, 2 and the moment-matching parts of 4 do not
   apply; item 3 applies in the form of Sec. 11.5 (centre-camera Σ and colour, screen-space
   linear motion).

## 11. Interleaved lens/shutter sampling (SCPS)

SCPS as implemented in `patches/0001` (sampler) and `patches/0002` (kernels).
Python twin: `prototype/interleave.py`.

### 11.1 Why per-Gaussian blur is biased on stacked Gaussians

The thin-lens image is an expectation over the lens sample a of pinhole images. In
front-to-back order, with Δ_i(a) = f·a·(1/z_f − 1/z_i) the screen shift of Gaussian i,

    I(q) = E_a[ Σ_i c_i α_i(q − Δ_i(a)) Π_{j<i} (1 − α_j(q − Δ_j(a))) ]   (+ background · Π_j (1 − α_j)).

The **same** a moves all Gaussians, so the coverages of different layers are correlated.
The v1 method (Sec. 3) first takes the expectation per Gaussian, ᾱ_i(q) = E_a[α_i(q − Δ_i(a))]
(which the moment-matched, mass-conserving footprint approximates), and then composites
1 − Π_i (1 − ᾱ_i): it replaces the *expectation of a product* by the *product of
expectations*. For two coincident layers with random coverage α at q,

    physical:  E[1 − (1 − α)²]        v1:  1 − (1 − E α)²,

and since x ↦ (1 − x)² is convex, E[(1 − α)²] ≥ (1 − E α)²: **v1 is too opaque** wherever
several defocused layers overlap, with equality only if α is deterministic (in focus).
This is a bias of the per-frame expectation, so it does not average out over frames —
which is what the W1 T4 experiment showed for the off-focus foreground. GPS's stochastic
transparency is not at fault: its estimate P(q empty) = Π_i P(no point of i lands on q) is
exact *conditionally on one camera*, because the point processes of different Gaussians
are independent given the camera. If every Gaussian of a frame uses the same a, the frame
is an exact GPS render of camera C(a) and the frame average is unbiased (the shared-sample
estimator, validated with `frame_cameras`: 64 frames ≈ 36 dB, independent of blur size).
Per-CoC splatting methods (DOF-GS, DoF-Gaussian, Cinematic Gaussians: blur each Gaussian
by its CoC, then sort and alpha-blend) compute the same product of expectations and share
the bias; E3 quantifies it against the exact reference.

### 11.2 The fixed-point problem and class enumeration

The shared-sample estimator needs many frames: one lens sample per frame. Stochastic
rasterisation of triangles (McGuire 2010, Laine 2011) gives every *pixel sample* its own
lens position and tests coverage there. GPS splats the other way, from a point to a pixel,
and the pixel a point lands in depends on the lens sample:

    pixel = floor(μ_i + Δ_i(a) + L·xy)          (L Lᵀ = Σ_i, xy from GPS's corrected normal sampler)

If the lens sample is a property of the pixel, a = a(pixel), this is a fixed-point
equation in the pixel (a problem triangle rasterisation does not have); giving every
*point* its own a instead is the biased per-point offset of Sec. 4. We solve the
fixed-point equation exactly by enumeration. Render-buffer sub-pixel (x, y) belongs to

    s(x, y) = (x mod R) + R · (y mod R) ∈ {0, …, R² − 1},     R ∈ {1, 2, 4},

and each class has one lens sample a_s and one shutter time t_s per frame. For every
standard-normal pair xy that GPS draws for Gaussian i, all classes are tried:

    μ_{i,s} = p_open,i + t_s (p_close,i − p_open,i) + f · a_s · (1/z_f − 1/z_{i,s})
    z_{i,s} = z_open,i + t_s (z_close,i − z_open,i)
    pixel_s = floor(μ_{i,s} + L·xy);   splat into pixel_s  iff  s(pixel_s) = s,

where every test of the candidate — GPS's tile-aligned 3σ bounds, the opacity
α_i·G(μ_{i,s} − pixel_s), the 1/255 cutoff, the depth z_{i,s} — is that of the
**pinhole** Gaussian with mean μ_{i,s}. Σ_i, α_i, the point count λ_i and the cutoff are
the pinhole values: no moment matching, no α scaling, no cutoff scaling. The accepted
candidates are exactly the solutions of the fixed-point equation (0, 1 or several per xy).

### 11.3 Unbiasedness, class by class

Fix a class s. Its candidates over all of GPS's samples of Gaussian i are precisely the
points GPS would splat for the pinhole Gaussian with mean μ_{i,s}, i.e. for the camera
moved by a_s to time t_s: same Poisson count λ_i, same xy, same tests. Restricting them to
the class-s pixels keeps exactly that pinhole render's values on those pixels. All
Gaussians use the same (a_s, t_s) in class s, so **the class-s pixels of a frame hold a
GPS render of camera C(a_s, t_s)** — the shared-sample estimator — and the R² classes are
R² such estimators interleaved in one frame. (Classes share the xy draws, so they are
correlated with each other, but each one is marginally exact.) GPS's Li₂ correction,
Poisson counts, K = ss² grouping and stochastic transparency hold unchanged, because
inside a class this is an ordinary GPS render.

Per class and frame, (a_s, t_s) has the distribution the reference integrates: the
Cranley–Patterson shift makes each jittered cell sample uniform on [0, 1)², the concentric
map is area preserving (uniform on the disc of radius A), the permuted shutter value at
position s is a uniformly chosen stratum with a uniform jitter (uniform on [0, 1)), and
the permutation is drawn independently of the lens samples (a_s ⟂ t_s). Hence for every
render-buffer pixel q, E[frame(q)] = E_{a,t}[GPS_pinhole(C(a, t))(q)]; the resolve's box
filter and temporal accumulation converge to the thin-lens / shutter integral of GPS
pinhole renders. With R ≤ ss an output pixel sees all classes in one frame (R = 2 at
ss = 2: 4 samples per output pixel per frame). With R = 4 at ss = 2 the 4×4 pattern spans
2×2 output pixels: each output pixel gets 4 of the 16 samples per frame (still unbiased
per pixel; the CP shift changes which ones every frame) and a 2×2 neighbourhood sees all 16.

Sample generation (host, `GpsDof::make_samples`; the bit-exact algorithm is in the header
comment of `camera_effects.cuh`): splitmix64 seeded with the frame counter; one CP shift; a
jittered R×R grid mapped by Shirley–Chiu to the disc and scaled by A; one jittered time in
each of the R² shutter strata; an independent Fisher–Yates permutation of the shutter array.
`tests/test_camera_effects_parity.py` checks the C++ samples against that specification and
against the Python twin. Axes: a is in the reference's OpenCV camera axes
(`reference/cameras.py::lens_camera`: camera centre moved by +a, principal point by
+f·a/z_f, so a point at depth z moves by f·a·(1/z_f − 1/z)); GPS's render buffer has row 0
at the bottom, so the kernel uses (a_x, −a_y).

### 11.4 The expected number of splats stays one

Per xy the number of accepted candidates is Σ_s 1[s(pixel_s) = s]. When the footprint
L·xy spreads over ≳ R pixels, pixel_s mod R is close to uniform for every s, each candidate
is accepted with probability ≈ 1/R², and the **expected number of splats per sample is 1**,
as for pinhole GPS. In focus (all μ_{i,s} equal) exactly one class matches — the class of
the common pixel — and the method is pinhole GPS (R = 1 always has the single candidate of
class 0). The host emulation of the kernel loop measures 1.0007 accepted candidates per
sample over random footprints, defocus and motion (`tests/cpp/test_camera_effects.cpp
selfcheck`; 0.995–1.000 with the extended test set, which adds motion-only cases and
counts the tile-box rejections). λ, the K grouping, the workload distributor and the
expected number of atomics are unchanged. Rejections at the tile rectangle grow only
through the larger union bounds (Sec. 11.6).

**Cost, class test first.** The candidates differ only by the per-class offset
off_s = a_s · c_i (lens part; c_i = f·g(z_i) is per Gaussian) plus t_s·(p_close − p_open)
under motion, so the kernel orders the work by cost:

1. once per xy: q₀ = μ_base + L·xy (2 FMA; μ_base = p_close, or p_open under motion);
2. per class s: q_s = q₀ + off_s (2 FMA from the `__constant__` table, 2 more under motion;
   under motion *and* DoF also g(z_s) = clamp(1/z_f − 1/z_s), one reciprocal), then only
   floor(q_s) mod R is needed: 2 round-down adds (`v + 1.5·2²³`, whose low mantissa bits are
   floor(v) mod 2²²) and a mask compare — the class test;
3. only for accepted classes (≈ 1 per xy): recompute q_s bit-identically, μ_s, the
   tile-aligned 3σ bounds at μ_s, δ, `gaussian_value`, the 1/255 test, the depth (under
   motion) and the `atomicMin` — exactly pinhole GPS's per-sample work.

So the extra work per sample is ≈ R² × 6–7 instructions (R² × 10–12 with motion and DoF)
plus one bounds computation, with no extra memory traffic: the expected number of image
reads and atomics stays one. Per-class values stay out of registers (constant-bank operands,
explicit fmaf that cannot be hoisted, a run-time class index in the accept loop) and every
mode has its own kernel.

**Warp compaction does not change the estimator.** A frame is a deterministic
function of the random inputs: the Poisson counts drawn in preprocessing, and each splat thread's
pcg2d stream (seeded by its point index and the frame seed). Given those, the frame depends only on
the *set* of accepted candidates (i, xy, s) that pass the tests of Sec. 11.2 and on their words
(pixel, pass, depth | colour). Warp compaction leaves all of this alone:
- the counts, the seeds and each thread's draw order are untouched;
- the class test is the same;
- the consumer lane recomputes q_s, μ_s, the bounds, α, the 1/255 test and the depth from
  bit-identical inputs (q₀ arrives by shuffle, the Gaussian's constants as raw 32-bit words).

What changes is which lane executes a candidate and when. That only reorders the writes to the
image buffer, and the combine is order-independent: `atomicMin` (and the integer CAS of
`atomicAddColor`) is commutative, associative and idempotent, and the early-out read only skips
writes that could not lower the stored word. So for every realisation of the random inputs the
compacted frame equals the per-lane-loop frame bit for bit. A fortiori its expectation is unchanged,
and so are the class-by-class unbiasedness of Sec. 11.3 and the expected number of splats of this
section. The host emulation (`tests/cpp/test_camera_effects.cpp compaction`) checks that the multisets
of (lane, draw, class, pixel, pass, depth | colour) agree. This contrasts with the diagnostic "first
hit only" variant: it drops the second and later accepted classes of an xy, so lower-numbered
classes systematically keep their candidates and higher-numbered ones lose theirs. That changes the
set, and with it the per-class point process, so it is biased.

### 11.5 The one approximation: covariance and colour of the centre camera

Moving the camera by a changes the perspective Jacobian at the Gaussian by a relative
O(|a|/z) and the SH view direction by an angle O(|a|/z); the kernel moves only the mean and
keeps Σ_i and the colour of the centre (shutter-close) camera. Under motion blur the mean
moves linearly in screen space between the exactly reprojected shutter-open and
shutter-close positions (depth interpolated the same way), while the reference interpolates
poses (lerp/slerp): second order in the rotation per exposure, as in v1 (Sec. 10.3). The
shared-sample runs of `eval/tools/shared_sample.py` re-render with the moved camera and so
do *not* make this approximation; they reach 35.6–35.8 dB against the reference versus
35.7 dB for the pinhole GPS-vs-reference baseline, i.e. GPS's own error dominates and the
first-order covariance term is expected to be negligible. E0 (interleaved R = 1 vs
`shared_sample.py`, ±0.3 dB) measures exactly this difference.

### 11.6 Implementation notes

* `loadAndTransformGaussian` (run by the preprocess kernel and again by every point thread)
  skips `blur_footprint` when interleaved and returns the pinhole μ, Σ, det, α_scale = 1,
  cutoff 1/255, plus p_open and the shutter-open view depth (clip w of `vp_open`, clamped to
  the 0.2 near limit). Its bounds are the **union over all classes**: the box of the motion
  segment, expanded per axis by f · max_s|a_s| · max(|g(z_open)|, |g(z_close)|) with
  g = 1/z_f − 1/z (monotone in z, so |g| peaks at an end point), 1 px float slack, and the
  pinhole extent ceil(3√Σ). Frustum culling and (if enabled) occlusion culling use this
  box; the host self-check verifies that every class's tile bounds lie inside it
  (0 violations in 22 670 cases).
* `splatGaussianPoint` dispatches to `splatGaussianPointInterleaved<R, MOTION>`; the class
  loop is fully unrolled, so `lens[s]` / `shutter[s]` are constant-offset reads of the
  kernel parameter block. Per accepted candidate it recomputes the tile-aligned bounds of
  the pinhole Gaussian at μ_{i,s} (same rounding as `compute2DGaussianBounds3DGS`), δ, the
  1/255 test and, under motion, the depth. R = 1 hoists mean, bounds and depth out of the
  sample loop.
* Clamps carried over from v1: the CoC clamp `coc_max_px` becomes |1/z_f − 1/z| ≤
  coc_max / (max(f)·A), identical to v1's clamp of c; the motion clamp `motion_max_px`
  shortens the 3D segment towards the shutter-close end (screen motion and depth change
  scaled together). Set both to 0 for the unclamped integral the reference computes; that is the default for every method.
* Classes live on (x, y) of the supersampled buffer only; the `numPasses` layers
  (`--samples-per-pixel`) of a pixel share its class. Using the pass index as an extra
  class dimension is a possible extension.
* The v1 baseline (Sec. 3–7) is unchanged behind `interleaved = false`.
* The interleaved path has separate kernels (`preprocessGaussiansKernel<true>`,
  `splatGaussianPointsKernelInterleaved<R, MOTION>`, picked on the host) with its own
  `loadAndTransformGaussianInterleaved`; the pinhole / moment kernels are the GPS kernels. The per-frame samples live in `__constant__` memory (`InterleaveSamples`: f·(a_x, −a_y)
  and t_s), and the splat loop is the class-test-first loop of Sec. 11.4. Under
  `ENABLE_IMMEDIATE_SPLATTING` the interleaved preprocess kernel never splats immediately;
  small Gaussians go through the interleaved splat kernel.

### 11.7 Frame-indexed stratification across frames

Sec. 11.3 stratifies the R² samples *within* a frame; with independent frames (`random`) the 64-frame average is plain Monte Carlo across frames,
RMSE ∝ F^(−1/2). The default samplers index the per-frame randomisation by the frame number f = 0, 1, …
Three samplers (`frame_sampler`), all with the same per-frame splitmix64(frame_seed) stream
for the shutter permutation:

| sampler | CP shift (s_x, s_y) | within-cell lens jitter | shutter strata t_k |
|---|---|---|---|
| `random`  | uniform() per frame | uniform() per frame | (k + uniform())/n |
| `ld` | frac(f·α + o) | uniform() per frame | (k + o_f)/n |
| `ld_fixed_jitter` (**default**) | frac(f·α + o) | fixed per run | (k + o_f)/n |

with α = (1/φ₂, 1/φ₂²) = (0.7548776662466927, 0.5698402909980532), φ₂ = 1.32471… the
plastic number (the R2 sequence; Roberts 2018), o_f = frac(f/φ + u), φ the golden ratio, and
the per-run random offsets (o, u) and per-run jitter drawn from the run seed (headless: the
job seed; viewer: a start-up seed).

**Why the jitter has to be fixed per run.** A jittered cell sample is uniform in its cell
whatever the shift. If the jitter is redrawn independently every frame (`ld`), then,
conditional on any sequence of shifts, the lens samples of different frames are independent
and each is uniform: the lens samples stay i.i.d. across frames (for R = 1 exactly i.i.d.
uniform on the disc) and the frame errors average like plain Monte Carlo — the R2 shift buys
nothing in the lens dimension. Stratification *across* frames requires the jitter to be
fixed per run while the R2 shift moves it: then class s's lens samples over the frames are
the shifted R2 sequence frac(c_s + f·α + o), c_s = (i_s + j_s)/R, and the concentric map,
which is area preserving and piecewise smooth, carries the low discrepancy to the disc. The
shutter phase needs no jitter: frame f contributes (k + o_f)/n, so the union over frames is n
interleaved copies of the golden-ratio sequence. This is what `ld_fixed_jitter` does; `ld`
(per-frame jitter) improves the shutter only.

**Unbiasedness and consistency.** For every fixed f the offsets o, u and the per-run jitter
are uniform, so each frame, taken alone and averaged over runs, has exactly the distribution
of Sec. 11.3 (each class: a uniform on the disc, t uniform, a ⟂ t through the independent
permutation); E[frame] and hence the expectation of every frame average are those of `random` —
the estimator is unbiased over runs. Within one run the frames are deterministic functions of
the fixed jitter and offsets, but the per-class sequences are uniformly distributed modulo 1
(Weyl), so the frame average of a Riemann-integrable integrand converges to the integral: the
estimator is consistent within a run. Within a frame the samples remain stratified (one per
shifted cell, one per shutter stratum).

**Why it reduces the 64-frame error.** Kronecker sequences {f·α} with badly approximable α
have star discrepancy D*_F = O(log F / F) in 1D (golden ratio: by the three-distance theorem
the F points split [0, 1) into gaps of at most three lengths) and, for the R2 α, close to the
best known Kronecker discrepancy in 2D. By Koksma–Hlawka the error of an F-frame average of a
bounded-variation integrand is ≤ V · D*_F, i.e. O(log F / F) (2D: O(log² F / F)) instead of
the O(F^(−1/2)) of independent frames — the frames' errors become negatively correlated.

**Measured** (`python prototype/ld_study.py`: 64 frames, 96 runs, headless conventions;
64-frame RMS error as a ratio to `random`, min–max over the lens integrands
(a_x + 0.3)², cos 3a_y, [a_x > 0.2], [|a − (0.3, 0)| < 0.4] and the shutter integrands
sin 2πt, [t < 0.37]):

| R | sampler | lens | shutter |
|---|---|---|---|
| 1 | `ld` | 0.84–1.16 | 0.15–0.17 |
| 1 | `ld_fixed_jitter` | 0.17–0.42 | 0.15–0.17 |
| 2 | `ld` | 0.85–1.14 | 0.00–0.18 |
| 2 | `ld_fixed_jitter` | 0.15–0.43 | 0.00–0.18 |
| 4 | `ld` | 1.03–1.24 | 0.00–0.30 |
| 4 | `ld_fixed_jitter` | 0.18–0.79 | 0.00–0.30 |

(The 0.00 is sin 2πt, which n ≥ 2 equally spaced strata integrate exactly in every frame.)
`ld` is within noise of `random` on the lens; `ld_fixed_jitter` gains on both dimensions.
`tests/test_camera_effects_parity.py` (`check_ld_convergence`) re-checks the R = 2 case on
the C++ generator. What E1-style runs should show: mbcam* jobs (shutter) gain with both
`ld` samplers, dof* jobs (lens) only with `ld_fixed_jitter`. `frame_sampler: "random"`
is the independent-frame variant (E0 cross-check against `shared_sample.py --sampler random`).

Interaction with the interleaving: all R² classes of a frame share the shift, so the classes
stay stratified against each other within each frame. The viewer uses f = `settings.frame`
(any window of consecutive frames of a Kronecker sequence is again low-discrepancy, so
restarting the accumulation does not need f = 0); the headless runner uses f = index of the
averaged frame and o, u, jitter from run_offsets(job seed) (echoed in the report).
