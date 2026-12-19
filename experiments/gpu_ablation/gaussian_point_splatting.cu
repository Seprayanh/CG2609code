#include "gaussian_point_splatting.cuh"
#include "core/random/random.cuh"
#include "core/random/poisson.cuh"
#include "utils/utils.cuh"
#include <random>
#include <timings/stochastic_timings.cuh>
#include <cstdint>
#include <limits>
#include <tuple>
#include <stdexcept>

#include <cstdio>
#include <cstdlib>
#include <cstring>

// Experiment-only switch. The standard dispatcher and kernels stay the default.
static int gpuAblationMode() {
    const char* mode = std::getenv("GPS_GPU_ABLATION");
    if (mode && std::strcmp(mode, "G1") == 0) return 1;
    if (mode && std::strcmp(mode, "G2") == 0) return 2;
    return 0;
}

template<typename Kernel>
static void logAblationResources(const char* label, Kernel kernel) {
    cudaFuncAttributes info{};
    cudaError_t status = cudaFuncGetAttributes(&info, kernel);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    std::fprintf(stderr, "GPU_ABLATION %s registers=%d local_bytes=%zu shared_bytes=%zu\n",
        label, info.numRegs, info.localSizeBytes, info.sharedSizeBytes);
}



// --------------------------------------
// Common Device Inline Functions
// --------------------------------------

__device__ __forceinline__ bool loadAndTransformGaussian(
	const GPUGaussianScene& scene,
	const uint32_t g_i,
	const glm::mat4& vpMatrix,
	const glm::mat4& vMatrix,
	const glm::vec2& tan_fov,
	const glm::vec2& focal,
	const int up_width,
	const int up_height,
	const int supersampling_factor,
	// [Baseline v1 moment matching] extra inputs/outputs: camera-effect parameters, opacity scale and cutoff
	const CameraEffectsParams& camFx,
	GaussianGeometry& gaussianGeometry,
	glm::vec4& proj_mean,
	glm::vec2& pixel_mean,
	glm::vec3& cov2d,
	glm::ivec2& p_min_bounds,
	glm::ivec2& p_max_bounds,
	float& det,
	float& view_z,
	float& alpha_scale,
	float& alpha_cutoff
) {
	gaussianGeometry = scene.get_gaussian_transform(g_i);
	alpha_scale = 1.0f;
	alpha_cutoff = GPSDOF_ALPHA_CUTOFF;

	// [Motion blur] object motion: Gaussians inside the moving AABB get their shutter-open / close positions
	glm::vec3 mean_open = gaussianGeometry.mean;
	const bool moving = camFx.object_motion_enabled &&
		GpsDof::in_aabb(gaussianGeometry.mean, camFx.object_aabb_min, camFx.object_aabb_max);
	if (moving) {
		mean_open = gaussianGeometry.mean + camFx.object_offset_open;
		gaussianGeometry.mean += camFx.object_offset_close;
	}

	glm::vec3 view_mean = CudaMath::transformPoint4x3(gaussianGeometry.mean, vMatrix);
	view_z = view_mean.z;
	if (-view_z <= 0.2f) {
		return false;
	}

	proj_mean = vpMatrix * glm::vec4(gaussianGeometry.mean, 1.0f);
	proj_mean *= 1.0f / proj_mean.w;

	if (proj_mean.z < -1.0f || proj_mean.z > 1.0f) return false;

	glm::mat3 cov = CudaMath::scale_rot_to_cov(gaussianGeometry.scale, gaussianGeometry.quat);
	cov2d = CudaMath::computeCov2D(vMatrix, cov, gaussianGeometry.mean, tan_fov, focal);
	cov2d += glm::vec3{ 0.3f * supersampling_factor * supersampling_factor, 0.0f, 0.3f * supersampling_factor * supersampling_factor };

	det = cov2d.x * cov2d.z - cov2d.y * cov2d.y;
	if (det <= 0.0f) {
		return false;
	}

	pixel_mean = (glm::vec2(proj_mean.x, proj_mean.y) * 0.5f + glm::vec2(0.5f))
		* glm::vec2(up_width, up_height);

	// [Baseline v1 moment matching] replace the footprint by the blurred one (independent per-Gaussian blur)
	if (camFx.dof_enabled || camFx.camera_motion_enabled || moving) {
		glm::vec2 motion(0.0f);
		if (camFx.camera_motion_enabled || moving) {
			glm::vec2 p_open;
			const glm::mat4& vp_open = camFx.camera_motion_enabled ? camFx.vp_open : vpMatrix;
			if (GpsDof::project_to_pixel(vp_open, mean_open, up_width, up_height, p_open))
				motion = pixel_mean - p_open;
		}
		GpsDof::blur_footprint(camFx, -view_z, motion, pixel_mean, cov2d, det, alpha_scale, alpha_cutoff);
	}

	if (!CudaMath::compute2DGaussianBounds3DGS(p_min_bounds, p_max_bounds, { up_width, up_height }, cov2d, pixel_mean))
		return false;

	return true;
}

// [SCPS] Preprocess of one Gaussian for interleaved sampling.
// Keeps the pinhole covariance and opacity (no blur), computes the shutter-open position/depth and a
// screen box that contains every candidate position q_s of all R^2 subpixel classes.
__device__ __forceinline__ bool loadAndTransformGaussianInterleaved(
	const GPUGaussianScene& scene,
	const uint32_t g_i,
	const glm::mat4& vpMatrix,
	const glm::mat4& vMatrix,
	const glm::vec2& tan_fov,
	const glm::vec2& focal,
	const int up_width,
	const int up_height,
	const int supersampling_factor,
	const CameraEffectsParams& camFx,
	GaussianGeometry& gaussianGeometry,
	glm::vec4& proj_mean,
	glm::vec2& pixel_mean,
	glm::vec3& cov2d,
	glm::ivec2& p_min_bounds,
	glm::ivec2& p_max_bounds,
	float& det,
	float& view_z,
	glm::vec2& p_open,
	float& depth_open
) {
	gaussianGeometry = scene.get_gaussian_transform(g_i);

	// [Motion blur] object motion: shutter-open / close positions of moving Gaussians
	glm::vec3 mean_open = gaussianGeometry.mean;
	const bool moving = camFx.object_motion_enabled &&
		GpsDof::in_aabb(gaussianGeometry.mean, camFx.object_aabb_min, camFx.object_aabb_max);
	if (moving) {
		mean_open = gaussianGeometry.mean + camFx.object_offset_open;
		gaussianGeometry.mean += camFx.object_offset_close;
	}

	glm::vec3 view_mean = CudaMath::transformPoint4x3(gaussianGeometry.mean, vMatrix);
	view_z = view_mean.z;
	if (-view_z <= 0.2f) {
		return false;
	}

	proj_mean = vpMatrix * glm::vec4(gaussianGeometry.mean, 1.0f);
	proj_mean *= 1.0f / proj_mean.w;

	if (proj_mean.z < -1.0f || proj_mean.z > 1.0f) return false;

	glm::mat3 cov = CudaMath::scale_rot_to_cov(gaussianGeometry.scale, gaussianGeometry.quat);
	cov2d = CudaMath::computeCov2D(vMatrix, cov, gaussianGeometry.mean, tan_fov, focal);
	cov2d += glm::vec3{ 0.3f * supersampling_factor * supersampling_factor, 0.0f, 0.3f * supersampling_factor * supersampling_factor };

	det = cov2d.x * cov2d.z - cov2d.y * cov2d.y;
	if (det <= 0.0f) {
		return false;
	}

	pixel_mean = GpsDof::ndc_to_pixel(proj_mean.x, proj_mean.y, up_width, up_height);
	p_open = pixel_mean;
	depth_open = -view_z;

	if (!(camFx.dof_enabled || camFx.camera_motion_enabled || moving))
		return CudaMath::compute2DGaussianBounds3DGS(p_min_bounds, p_max_bounds, { up_width, up_height }, cov2d, pixel_mean);

	if (camFx.camera_motion_enabled || moving) {
		const glm::mat4& vp_open = camFx.camera_motion_enabled ? camFx.vp_open : vpMatrix;
		const glm::vec4 c = vp_open * glm::vec4(mean_open, 1.0f);
		if (c.w > 1e-6f) {
			GpsDof::open_state(c, pixel_mean, -view_z, camFx.motion_max, up_width, up_height, p_open, depth_open);
		}
	}
	const glm::vec2 ext = GpsDof::splat_extent(cov2d, GAUSSIAN_TRUNCATION_STD);
	glm::vec2 lo, hi;
	GpsDof::interleaved_union_box(camFx, p_open, pixel_mean, depth_open, -view_z, ext, lo, hi);
	return GpsDof::tile_bounds(lo, hi, up_width, up_height, p_min_bounds, p_max_bounds);
}

__device__ __forceinline__ void splatGaussianPoint(
	const uint32_t g_i,
	const uint32_t num_points,
	const GPUGaussianScene& scene,
	uint64_t* __restrict__ imageBuffer,
	uint2& seed,
	const glm::vec2& pixel_mean,
	const glm::vec3& cov2d,
	const glm::ivec2& p_min_bounds,
	const glm::ivec2& p_max_bounds,
	const float det,
	const float view_z,
	const int up_width,
	const int up_height,
	const int numPasses,
	const float near_plane,
	const float far_plane,
	const bool use_unbiased_2d_splatting,
	const bool reduce_point_count,
	const int supersampling_factor,
	// [Baseline v1 moment matching] blurred opacity alpha_b = alpha * scale and the scaled 1/255 cutoff
	const float opacity_scale,
	const float alpha_cutoff
) {
	uint64_t color = scene.get_color(g_i);
	float opacity = scene.get_opacity(g_i) * opacity_scale;

	const uint64_t view_depth_bits = CudaMath::convert_view_depth(view_z, near_plane, far_plane) << DEPTH_SHIFT;

	glm::vec3 conic = CudaMath::conic(glm::vec3{ cov2d.x, cov2d.y, cov2d.z }, 1.0f / det);
	const float c0 = __fsqrt_rn(cov2d.x);
	const float c1 = cov2d.y / c0;
	const float c2 = __fsqrt_rn(cov2d.z - c1 * c1);

	int K = supersampling_factor * supersampling_factor * POINTS_PER_KERNEL;
	if (!reduce_point_count) K = 1;

	for (uint32_t pt = 0; pt < num_points; ++pt) {
#pragma unroll
		for (size_t p = 0; p < numPasses * K; ++p) {
			float2 u = Random::pcg2d(seed);
			float2 xy;
			if (use_unbiased_2d_splatting) {
				xy = Random::correctedBoxMuller(u.x, u.y, opacity);
			}
			else {
				xy = Random::boxMuller(u.x, u.y);
			}

			glm::vec2 pixel(pixel_mean.x + c0 * xy.x, pixel_mean.y + c1 * xy.x + c2 * xy.y);
			pixel = glm::floor(pixel);
			int x = static_cast<int>(pixel.x);
			int y = static_cast<int>(pixel.y);

			glm::vec2 delta(pixel_mean - pixel);

			// reject if outside of screen/tile grid aligned bounds of gaussian
			if (x < p_min_bounds.x || x >= p_max_bounds.x || y < p_min_bounds.y || y >= p_max_bounds.y) continue;

			// rejection mahalanobis sampling
			float gaussian_weight = CudaMath::gaussian_value(conic, delta);
			float alpha = opacity * gaussian_weight;
			if (alpha < alpha_cutoff) continue;

			int index = posToMemory(x, y, p / K, numPasses, up_width, up_height);

			if (imageBuffer[index] <= view_depth_bits) continue;

			if (use_unbiased_2d_splatting) {
				atomicMin(reinterpret_cast<unsigned long long*>(&imageBuffer[index]),
					static_cast<unsigned long long>(view_depth_bits | color));
			}
			else {
				atomicAddColor(&imageBuffer[index], view_depth_bits | color, true);
			}
		}
	}
}

// --------------------------------------

// =====================================================================================
// [SCPS] Subpixel-Consistent Point Splatting kernels
//   c_interleaveSamples : lens sample a_s and shutter time t_s of each subpixel class s (this frame)
//   splatGaussianPointInterleaved        : class-consistent candidate filtering (per-lane loop)
//   splatGaussianPointInterleavedCompact : same splats with multi-draw warp compaction
// =====================================================================================
__constant__ InterleaveSamples c_interleaveSamples;

// [GPS core] Poisson-corrected point sampling (GPS inverse-dilog radius), with explicit rounding
__device__ __forceinline__ float interleavedDilog(const float x) {
	float y = -6.09201442e-01f;
	y = fmaf(y, x, 1.79126616e+00f);
	y = fmaf(y, x, -2.14953223e+00f);
	y = fmaf(y, x, 1.26304372e+00f);
	y = fmaf(y, x, -4.59069895e-01f);
	y = fmaf(y, x, -1.87417414e-01f);
	y = fmaf(y, x, 1.99603130e+00f);
	y = fmaf(y, x, 5.99669467e-05f);
	const float s = __fsub_rn(1.0f, x);
	if (s > 0.0f) y = __fmaf_rn(s, __logf(fmaxf(s, 1e-37f)), y);
	return y;
}

__device__ __forceinline__ float2 interleavedNormalPair(uint2& seed, const float opacity, const bool unbiased) {
	seed = Random::pcg2d_uint(seed);
	const float sx = static_cast<float>(seed.x);
	const float u2 = __fmul_rn(static_cast<float>(seed.y), RECIPROCAL_2e32);
	float a;
	if (unbiased) {
		const float one_minus_u1 = __fmaf_rn(-sx, RECIPROCAL_2e32, 1.0f);
		a = __fmul_rn(1.0f / fmaxf(opacity, 1.e-37f), Random::inv_dilog(__fmul_rn(one_minus_u1, interleavedDilog(opacity))));
	}
	else {
		a = __fmul_rn(sx, RECIPROCAL_2e32);
	}
	a = fminf(fmaxf(a, 1.e-37f), 1.0f);
	const float R = __fsqrt_rn(fmaxf(__fmul_rn(-2.0f, __logf(a)), 0.0f));
	float s, c;
	__sincosf(__fmul_rn(2.0f * CUDART_PI_F, u2), &s, &c);
	return make_float2(__fmul_rn(R, c), __fmul_rn(R, s));
}

// [SCPS: Class-consistent candidate filtering]
// For every point draw q0 of a Gaussian: enumerate the R^2 candidates q_s = q0 + delta_s (lens/shutter
// shift of class s) and keep candidate s only if it lands on a subpixel of class s (s(q_s) = s).
template<int R, bool MOTION, bool DOF>
__device__ __forceinline__ void splatGaussianPointInterleaved(
	const uint64_t color,
	const float opacity,
	const uint32_t num_points,
	uint64_t* __restrict__ imageBuffer,
	uint2& seed,
	const glm::vec2& p_close,
	const glm::vec2& p_open,
	const float depth_close,
	const float depth_open,
	const glm::vec3& cov2d,
	const float det,
	const int up_width,
	const int up_height,
	const int numPasses,
	const float near_plane,
	const float far_plane,
	const bool use_unbiased_2d_splatting,
	const int K,
	const CameraEffectsParams& camFx
) {
	static_assert(R == 1 || R == 2 || R == 4, "R must be 1, 2 or 4");
	static_assert(MOTION || DOF, "without motion the interleaved path needs DoF");
	constexpr int N = R * R;
	constexpr int CLASS_TEST_UNROLL = (MOTION && DOF && R == 4) ? 1 : N;

	const glm::vec3 conic = GpsDof::splat_conic(cov2d, det);
	const GpsDof::SampleFactor L = GpsDof::sample_factor(cov2d);
	const glm::vec2 ext = GpsDof::splat_extent(cov2d, GAUSSIAN_TRUNCATION_STD);

	const float g_max = GpsDof::defocus_g_max(camFx);
	const float inv_zf = 1.0f / camFx.focus_distance;
	const glm::vec2 base = MOTION ? p_open : p_close;
	const glm::vec2 motion = MOTION ? GpsDof::motion_segment(p_open, p_close) : glm::vec2(0.0f);
	const float dz = MOTION ? GpsDof::sub_rn(depth_close, depth_open) : 0.0f;
	const float g = (!MOTION && DOF) ? GpsDof::defocus_g(inv_zf, depth_close, g_max) : 0.0f;
	const uint64_t depth_bits_close = GpsDof::depth_quantize(depth_close, near_plane, far_plane, DEPTH_MAX) << DEPTH_SHIFT;

	auto write = [&](const uint64_t depth_bits, const int x, const int y, const int pass) {
		const int index = posToMemory(x, y, pass, numPasses, up_width, up_height);
		if (imageBuffer[index] <= depth_bits) return;
		if (use_unbiased_2d_splatting) {
			atomicMin(reinterpret_cast<unsigned long long*>(&imageBuffer[index]),
				static_cast<unsigned long long>(depth_bits | color));
		}
		else {
			atomicAddColor(&imageBuffer[index], depth_bits | color, true);
		}
	};

	glm::vec2 m0(0.0f);
	glm::ivec2 bmin0(0), bmax0(0);
	uint64_t depth_bits0 = depth_bits_close;
	// R = 1: a single camera sample per frame (shared-sample estimator)
	if constexpr (N == 1) {
		m0 = GpsDof::class_point<MOTION, DOF>(c_interleaveSamples.lens_px_x[0], c_interleaveSamples.lens_px_y[0],
			c_interleaveSamples.shutter[0], base, g, motion, depth_open, dz, inv_zf, g_max);
		if (!GpsDof::class_tile_bounds(m0, ext, up_width, up_height, bmin0, bmax0)) return;
		if constexpr (MOTION)
			depth_bits0 = GpsDof::depth_quantize(GpsDof::class_depth(c_interleaveSamples.shutter[0], depth_open, dz),
				near_plane, far_plane, DEPTH_MAX) << DEPTH_SHIFT;
	}

	for (uint32_t pt = 0; pt < num_points; ++pt) {
		for (int p = 0; p < numPasses * K; ++p) {
			const float2 xy = interleavedNormalPair(seed, opacity, use_unbiased_2d_splatting);
			const int pass = p / K;

			if constexpr (N == 1) {
				const glm::vec2 q = GpsDof::sample_point(m0, L, xy.x, xy.y);
				const int x = GpsDof::floor_to_int(q.x);
				const int y = GpsDof::floor_to_int(q.y);
				if (GpsDof::splat_accept(m0, bmin0, bmax0, x, y, conic, opacity)) write(depth_bits0, x, y, pass);
			}
			else {
				// point draw q0 from the pinhole Gaussian (shared covariance for all classes)
				const glm::vec2 q0 = GpsDof::sample_point(base, L, xy.x, xy.y);

				// [SCPS: Shared-Sigma early screening] cheap class test of all R^2 candidates, no Gaussian evaluation
				uint32_t accepted = 0u;
#pragma unroll (CLASS_TEST_UNROLL)
				for (int s = 0; s < N; ++s) {
					const bool hit = GpsDof::class_hit<R, MOTION, DOF>(c_interleaveSamples.lens_px_x[s], c_interleaveSamples.lens_px_y[s],
						c_interleaveSamples.shutter[s], s, q0, g, motion, depth_open, dz, inv_zf, g_max);
					accepted |= (hit ? 1u : 0u) << s;
				}

				// full evaluation (bounds, Mahalanobis weight, cutoff) and depth test only for matched candidates
				while (accepted != 0u) {
					const int s = __ffs(accepted) - 1;
					accepted &= accepted - 1u;
					int x, y;
					float z_s;
					if (!GpsDof::class_splat<MOTION, DOF>(c_interleaveSamples.lens_px_x[s], c_interleaveSamples.lens_px_y[s],
						c_interleaveSamples.shutter[s], q0, base, g, motion, depth_open, dz, inv_zf, g_max,
						ext, conic, opacity, up_width, up_height, x, y, z_s)) continue;
					uint64_t depth_bits = depth_bits_close;
					if constexpr (MOTION)
						depth_bits = GpsDof::depth_quantize(z_s, near_plane, far_plane, DEPTH_MAX) << DEPTH_SHIFT;
					write(depth_bits, x, y, pass);
				}
			}
		}
	}
}

// [SCPS: Multi-draw warp compaction]
// Each lane makes B = GPSDOF_COMPACT_BATCH point draws and screens their R^2 candidates. The matched
// (draw, class) pairs of the whole warp are packed densely (prefix sum over lanes) and evaluated by all
// 32 lanes, so no lane idles when a draw matches 0, 1 or several classes. Same splats, different order.
template<int R, bool MOTION, bool DOF, bool EARLY_CLASS_TEST = true>
__device__ __forceinline__ void splatGaussianPointInterleavedCompact(
	uint32_t* __restrict__ s_stage,
	const bool valid,
	const uint64_t color,
	const float opacity,
	uint64_t* __restrict__ imageBuffer,
	uint2& seed,
	const glm::vec2& p_close,
	const glm::vec2& p_open,
	const float depth_close,
	const float depth_open,
	const glm::vec3& cov2d,
	const float det,
	const int up_width,
	const int up_height,
	const int numPasses,
	const float near_plane,
	const float far_plane,
	const bool use_unbiased_2d_splatting,
	const int K,
	const CameraEffectsParams& camFx
) {
	static_assert(R == 2 || R == 4, "compaction is for R = 2 and R = 4 (R = 1 has a single candidate)");
	static_assert(MOTION || DOF, "without motion the interleaved path needs DoF");
	static_assert(DEPTH_SHIFT >= 32, "the staged depth word keeps only the high 32 bits");
	constexpr int N = R * R;
	constexpr int B = GPSDOF_COMPACT_BATCH;
	static_assert(B == 1 || B == 2, "GPSDOF_COMPACT_BATCH must be 1 or 2");
	constexpr int BITS = N * B;
	constexpr bool PACK = BITS <= 16;
	constexpr int CLASS_TEST_UNROLL = (MOTION && DOF && R == 4) ? 1 : N;
	using ST = GpsDof::CompactStage<MOTION>;
	constexpr unsigned FULL = 0xffffffffu;
	const int lane = static_cast<int>(threadIdx.x & 31u);

	const GpsDof::SampleFactor L = GpsDof::sample_factor(cov2d);
	const float g_max = GpsDof::defocus_g_max(camFx);
	const float inv_zf = 1.0f / camFx.focus_distance;
	const glm::vec2 base = MOTION ? p_open : p_close;
	const glm::vec2 motion = MOTION ? GpsDof::motion_segment(p_open, p_close) : glm::vec2(0.0f);
	const float dz = MOTION ? GpsDof::sub_rn(depth_close, depth_open) : 0.0f;
	const float g = (!MOTION && DOF) ? GpsDof::defocus_g(inv_zf, depth_close, g_max) : 0.0f;

	// stage this Gaussian's per-lane data in shared memory so other lanes can evaluate its candidates
	if (valid) {
		uint32_t* const st = s_stage + threadIdx.x * ST::STRIDE;
		const glm::vec3 conic = GpsDof::splat_conic(cov2d, det);
		const glm::vec2 ext = GpsDof::splat_extent(cov2d, GAUSSIAN_TRUNCATION_STD);
		st[ST::BASE_X] = GpsDof::stage_word(base.x);
		st[ST::BASE_Y] = GpsDof::stage_word(base.y);
		if constexpr (MOTION) {
			st[ST::MOTION_X] = GpsDof::stage_word(motion.x);
			st[ST::MOTION_Y] = GpsDof::stage_word(motion.y);
			st[ST::Z_OPEN] = GpsDof::stage_word(depth_open);
			st[ST::DZ] = GpsDof::stage_word(dz);
		}
		else {
			st[ST::G] = GpsDof::stage_word(g);
			const uint64_t depth_bits_close = GpsDof::depth_quantize(depth_close, near_plane, far_plane, DEPTH_MAX) << DEPTH_SHIFT;
			st[ST::DEPTH_HI] = static_cast<uint32_t>(depth_bits_close >> 32);
		}
		st[ST::EXT_X] = GpsDof::stage_word(ext.x);
		st[ST::EXT_Y] = GpsDof::stage_word(ext.y);
		st[ST::CONIC_X] = GpsDof::stage_word(conic.x);
		st[ST::CONIC_Y] = GpsDof::stage_word(conic.y);
		st[ST::CONIC_Z] = GpsDof::stage_word(conic.z);
		st[ST::OPACITY] = GpsDof::stage_word(opacity);
		st[ST::COLOR_LO] = static_cast<uint32_t>(color);
		st[ST::COLOR_HI] = static_cast<uint32_t>(color >> 32);
	}
	__syncwarp(FULL);
	const uint32_t* const warp_stage = s_stage + (threadIdx.x & ~31u) * ST::STRIDE;

	// one point draw + shared-Sigma early screening of its R^2 candidates -> bit mask of matched classes
	auto draw = [&](uint32_t& accepted) {
		const float2 xy = interleavedNormalPair(seed, opacity, use_unbiased_2d_splatting);
		const glm::vec2 q0 = GpsDof::sample_point(base, L, xy.x, xy.y);
		accepted = 0u;
        if constexpr (EARLY_CLASS_TEST) {
#pragma unroll (CLASS_TEST_UNROLL)
		for (int s = 0; s < N; ++s) {
			const bool hit = GpsDof::class_hit<R, MOTION, DOF>(c_interleaveSamples.lens_px_x[s], c_interleaveSamples.lens_px_y[s],
				c_interleaveSamples.shutter[s], s, q0, g, motion, depth_open, dz, inv_zf, g_max);
			accepted |= (hit ? 1u : 0u) << s;
		}
        } else {
            // Retain every (draw,class) pair from each valid lane. The consumer
            // applies the same class predicate after computing the splat.
            accepted = (1u << N) - 1u;
        }
		return q0;
	};

	const int T = numPasses * K;
	for (int p = 0; p < T; p += B) {
		uint32_t mask = 0u;
		glm::vec2 qa(0.0f), qb(0.0f);
		if (valid) {
			uint32_t m;
			qa = draw(m);
			mask = m;
			if constexpr (B == 2) {
				if (p + 1 < T) {
					qb = draw(m);
					mask |= m << N;
				}
			}
		}

		// warp-wide exclusive prefix sum of the matched counts -> dense list of (lane, draw, class) work items
		const int cnt = GpsDof::popc32(mask);
		int incl = cnt;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) {
			const int v = __shfl_up_sync(FULL, incl, d);
			if (lane >= d) incl += v;
		}
		const int excl = incl - cnt;
		const int total = __shfl_sync(FULL, incl, 31);
		uint32_t packed = mask;
		if constexpr (PACK) packed = GpsDof::compact_pack<BITS>(excl, mask);

		for (int r = 0; r < total; r += 32) {
			const int j = r + lane;
			const int src = GpsDof::compact_source_lane(j, [&](const int l) { return __shfl_sync(FULL, incl, l); });
			const uint32_t pk = __shfl_sync(FULL, packed, src);
			int excl_src;
			uint32_t mask_src;
			if constexpr (PACK) {
				GpsDof::compact_unpack<BITS>(pk, excl_src, mask_src);
			}
			else {
				mask_src = pk;
				excl_src = __shfl_sync(FULL, excl, src);
			}
			const int bit = GpsDof::nth_set_bit<BITS>(mask_src, j - excl_src);
			const int slot = bit / N;
			const int s = bit & (N - 1);
			glm::vec2 q0(__shfl_sync(FULL, qa.x, src), __shfl_sync(FULL, qa.y, src));
			if constexpr (B == 2) {
				const glm::vec2 q0b(__shfl_sync(FULL, qb.x, src), __shfl_sync(FULL, qb.y, src));
				if (slot != 0) q0 = q0b;
			}
			if (j >= total) continue;
			const int pass = (p + slot) / K;

			const uint32_t* const st = warp_stage + src * ST::STRIDE;
			const glm::vec2 b(GpsDof::stage_float(st[ST::BASE_X]), GpsDof::stage_float(st[ST::BASE_Y]));
			float g_s = 0.0f, z_open_s = 0.0f, dz_s = 0.0f;
			glm::vec2 motion_s(0.0f);
			if constexpr (MOTION) {
				motion_s = glm::vec2(GpsDof::stage_float(st[ST::MOTION_X]), GpsDof::stage_float(st[ST::MOTION_Y]));
				z_open_s = GpsDof::stage_float(st[ST::Z_OPEN]);
				dz_s = GpsDof::stage_float(st[ST::DZ]);
			}
			else {
				g_s = GpsDof::stage_float(st[ST::G]);
			}
			const glm::vec2 ext(GpsDof::stage_float(st[ST::EXT_X]), GpsDof::stage_float(st[ST::EXT_Y]));
			const glm::vec3 conic(GpsDof::stage_float(st[ST::CONIC_X]), GpsDof::stage_float(st[ST::CONIC_Y]),
				GpsDof::stage_float(st[ST::CONIC_Z]));

			int x, y;
			float z_s;
			if (!GpsDof::class_splat<MOTION, DOF>(c_interleaveSamples.lens_px_x[s], c_interleaveSamples.lens_px_y[s],
				c_interleaveSamples.shutter[s], q0, b, g_s, motion_s, z_open_s, dz_s, inv_zf, g_max,
				ext, conic, GpsDof::stage_float(st[ST::OPACITY]), up_width, up_height, x, y, z_s)) continue;
            if constexpr (!EARLY_CLASS_TEST) {
                int checked_class = s;
                // Keep the late predicate dependent on the successful splat.
                asm volatile("" : "+r"(checked_class) : "r"(x), "r"(y));
                if (!GpsDof::class_hit<R, MOTION, DOF>(c_interleaveSamples.lens_px_x[checked_class],
                    c_interleaveSamples.lens_px_y[checked_class], c_interleaveSamples.shutter[checked_class], checked_class,
                    q0, g_s, motion_s, z_open_s, dz_s, inv_zf, g_max)) continue;
            }
			uint64_t depth_bits;
			if constexpr (MOTION)
				depth_bits = GpsDof::depth_quantize(z_s, near_plane, far_plane, DEPTH_MAX) << DEPTH_SHIFT;
			else
				depth_bits = static_cast<uint64_t>(st[ST::DEPTH_HI]) << 32;
			const uint64_t color_s = static_cast<uint64_t>(st[ST::COLOR_LO]) | (static_cast<uint64_t>(st[ST::COLOR_HI]) << 32);
			const int index = posToMemory(x, y, pass, numPasses, up_width, up_height);
			if (imageBuffer[index] <= depth_bits) continue;
			if (use_unbiased_2d_splatting) {
				atomicMin(reinterpret_cast<unsigned long long*>(&imageBuffer[index]),
					static_cast<unsigned long long>(depth_bits | color_s));
			}
			else {
				atomicAddColor(&imageBuffer[index], depth_bits | color_s, true);
			}
		}
	}
}

// Preprocess kernel and wrapper
// --------------------------------------

// [GPS core + SCPS] Preprocess: culling and point-count estimation; INTERLEAVED uses the SCPS bounds
template<bool INTERLEAVED>
__global__ void preprocessGaussiansKernel(
	GPUGaussianScene scene,
	const bool onlyPreviouslyOccludedGaussians,
	uint32_t* __restrict__ d_gaussianPointWeights,
	WEIGHT_MASK_TYPE* __restrict__ d_gaussianPointWeightMasksCurrent,
	const WEIGHT_MASK_TYPE* __restrict__ d_gaussianPointWeightMasksPrevious,
	//#ifdef ENABLE_FREEZING_CULLING
	WEIGHT_MASK_TYPE* __restrict__ d_gaussianWeightFrameMask,
	const bool freeze_culling,
	//#endif    
	uint64_t* __restrict__ imageBuffer,
	const DepthMipChainDevice depthMipChain,
	const GaussianBVH::GaussianBVHDevice gaussianBVHDev,
	const glm::mat4 vpMatrix,
	const glm::mat4 vMatrix,
	const glm::mat4 camMatrix,
	const glm::vec4* d_frustumPlanes,
	const glm::vec2 tan_fov,
	const glm::vec2 focal,
	const int numGaussians,
	const int up_width,
	const int up_height,
	const int frame_seed,
	const int numPasses,
	const float near_plane,
	const float far_plane,
	const bool enable_occlusion_culling,
	const bool enable_hierarchical_culling,
	const bool cull_small_gaussians,
	const bool use_unbiased_2d_splatting,
	const bool reduce_point_count,
	const int supersampling_factor,
	const int immediate_splat_threshold,
	const CameraEffectsParams camFx
) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	uint2 seed = Random::makeSeed(idx, frame_seed);

	bool splats_points = false;
	do {
		if (idx >= numGaussians) break;

		if (enable_hierarchical_culling && gaussianBVHDev.is_culled(idx)) {
			break;
		}

#ifdef ENABLE_FREEZING_CULLING
		if (freeze_culling && d_gaussianWeightFrameMask[idx] <= 0) break;
#endif  

		if (onlyPreviouslyOccludedGaussians && WorkloadDistributor::is_valid_weight(idx, d_gaussianPointWeightMasksPrevious)) {
			break;
		}

		float opacity = scene.get_opacity(idx);
		if (opacity <= 0.0f) break;

		GaussianGeometry gaussianGeometry;
		glm::vec4 proj_mean;
		glm::vec2 pixel_mean;
		glm::vec3 cov2d;
		glm::ivec2 p_min_bounds, p_max_bounds;
		float det, view_z;
		float alpha_scale, alpha_cutoff;

		if constexpr (INTERLEAVED) {
			glm::vec2 p_open;
			float depth_open;
			alpha_scale = 1.0f;
			alpha_cutoff = GPSDOF_ALPHA_CUTOFF;
			if (!loadAndTransformGaussianInterleaved(
				scene, idx, vpMatrix, vMatrix, tan_fov, focal,
				up_width, up_height, supersampling_factor, camFx,
				gaussianGeometry, proj_mean, pixel_mean, cov2d,
				p_min_bounds, p_max_bounds, det, view_z,
				p_open, depth_open))
			{
				break;
			}
		}
		else {
			if (!loadAndTransformGaussian(
				scene, idx, vpMatrix, vMatrix, tan_fov, focal,
				up_width, up_height, supersampling_factor, camFx,
				gaussianGeometry, proj_mean, pixel_mean, cov2d,
				p_min_bounds, p_max_bounds, det, view_z,
				alpha_scale, alpha_cutoff))
			{
				break;
			}
		}
		opacity *= alpha_scale;

		// Frustum culling
		if (p_min_bounds.x >= up_width || p_min_bounds.y >= up_height || p_max_bounds.x < 0 || p_max_bounds.y < 0) {
			break;
		}

		if (cull_small_gaussians) {
			float _trace = cov2d.x + cov2d.z;
			float _traceOver2 = 0.5f * _trace;
			float _term2 = __fsqrt_rn(fmaxf(0.1f, _traceOver2 * _traceOver2 - det));
			float _eigenValue1 = _traceOver2 + _term2;
			float _eigenValue2 = _traceOver2 - _term2;

			if (_eigenValue1 < 0.02f || _eigenValue2 < 0.02f) break;
		}

		constexpr float TWO_PI = 2.0f * 3.14159265358979323846f;
		float importance = 0.0f;
		float s_det = __fsqrt_rn(det);

		if (use_unbiased_2d_splatting) {
			importance = TWO_PI * s_det * Random::dilog(opacity);
		}
		else {
			importance = opacity * TWO_PI * s_det;
		}

		if (enable_occlusion_culling && depth_mip_is_occluded(depthMipChain, proj_mean.z, p_min_bounds / supersampling_factor, p_max_bounds / supersampling_factor)) {
			break;
		}

		float K = static_cast<float>(supersampling_factor * supersampling_factor * POINTS_PER_KERNEL);
		if (!reduce_point_count) K = 1.0f;

		uint32_t expected_num_points = static_cast<uint32_t>(importance);
		uint32_t num_points = 0;

		if (use_unbiased_2d_splatting)
			num_points = Random::poisson(seed, importance);
		else
			num_points = Random::stochastic_round(importance, Random::pcg2d(seed).x);

		if (K > 1)
			num_points = Random::stochastic_round(static_cast<float>(num_points) / K, Random::pcg2d(seed).x);

		if (num_points <= 0)  break;

		num_points = glm::min(num_points, (uint32_t)(up_width * up_height / (2 * K)));

#ifndef DISABLE_SPHERICAL_HARMONICS
		glm::vec3 cameraPosition = glm::vec3(camMatrix[3]);
		scene.set_color(idx, scene.get_sh(idx, 4, gaussianGeometry.mean, cameraPosition));
#endif

#ifdef  ENABLE_IMMEDIATE_SPLATTING
		if (!INTERLEAVED && num_points <= immediate_splat_threshold) {
			// Inline splat small point counts to save global memory and future kernel execution
			if constexpr (!INTERLEAVED) splatGaussianPoint(
				idx, num_points, scene, imageBuffer, seed,
				pixel_mean, cov2d, p_min_bounds, p_max_bounds,
				det, view_z, up_width, up_height, numPasses,
				near_plane, far_plane, use_unbiased_2d_splatting,
				reduce_point_count, supersampling_factor,
				alpha_scale, alpha_cutoff
			);

			// Set pointcount to 0 so the points WorkloadDistributor skips it later
			d_gaussianPointWeights[idx] = 0;
			splats_points = false;
		}
		else 
#endif
		{
			d_gaussianPointWeights[idx] = num_points;
			splats_points = true;
		}

#ifdef ENABLE_FREEZING_CULLING
		d_gaussianWeightFrameMask[idx] = 1;
#endif 
	} while (false);

	uint32_t points_mask = __ballot_sync(0xffffffff, splats_points);
	if ((threadIdx.x & 31) == 0) {
		uint32_t warpBase = idx & ~31u;
		uint32_t wordIdx = warpBase >> 5;
		if (warpBase < numGaussians) {
			d_gaussianPointWeightMasksCurrent[wordIdx] = points_mask;
		}
	}
}


template<bool INTERLEAVED>
__device__ __forceinline__ void gpuAblationPreprocess(
	GPUGaussianScene scene,
	const bool onlyPreviouslyOccludedGaussians,
	uint32_t* __restrict__ d_gaussianPointWeights,
	WEIGHT_MASK_TYPE* __restrict__ d_gaussianPointWeightMasksCurrent,
	const WEIGHT_MASK_TYPE* __restrict__ d_gaussianPointWeightMasksPrevious,
	//#ifdef ENABLE_FREEZING_CULLING
	WEIGHT_MASK_TYPE* __restrict__ d_gaussianWeightFrameMask,
	const bool freeze_culling,
	//#endif    
	uint64_t* __restrict__ imageBuffer,
	const DepthMipChainDevice depthMipChain,
	const GaussianBVH::GaussianBVHDevice gaussianBVHDev,
	const glm::mat4 vpMatrix,
	const glm::mat4 vMatrix,
	const glm::mat4 camMatrix,
	const glm::vec4* d_frustumPlanes,
	const glm::vec2 tan_fov,
	const glm::vec2 focal,
	const int numGaussians,
	const int up_width,
	const int up_height,
	const int frame_seed,
	const int numPasses,
	const float near_plane,
	const float far_plane,
	const bool enable_occlusion_culling,
	const bool enable_hierarchical_culling,
	const bool cull_small_gaussians,
	const bool use_unbiased_2d_splatting,
	const bool reduce_point_count,
	const int supersampling_factor,
	const int immediate_splat_threshold,
	const CameraEffectsParams camFx
) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	uint2 seed = Random::makeSeed(idx, frame_seed);

	bool splats_points = false;
	do {
		if (idx >= numGaussians) break;

		if (enable_hierarchical_culling && gaussianBVHDev.is_culled(idx)) {
			break;
		}

#ifdef ENABLE_FREEZING_CULLING
		if (freeze_culling && d_gaussianWeightFrameMask[idx] <= 0) break;
#endif  

		if (onlyPreviouslyOccludedGaussians && WorkloadDistributor::is_valid_weight(idx, d_gaussianPointWeightMasksPrevious)) {
			break;
		}

		float opacity = scene.get_opacity(idx);
		if (opacity <= 0.0f) break;

		GaussianGeometry gaussianGeometry;
		glm::vec4 proj_mean;
		glm::vec2 pixel_mean;
		glm::vec3 cov2d;
		glm::ivec2 p_min_bounds, p_max_bounds;
		float det, view_z;
		float alpha_scale, alpha_cutoff;

		if constexpr (INTERLEAVED) {
			glm::vec2 p_open;
			float depth_open;
			alpha_scale = 1.0f;
			alpha_cutoff = GPSDOF_ALPHA_CUTOFF;
			if (!loadAndTransformGaussianInterleaved(
				scene, idx, vpMatrix, vMatrix, tan_fov, focal,
				up_width, up_height, supersampling_factor, camFx,
				gaussianGeometry, proj_mean, pixel_mean, cov2d,
				p_min_bounds, p_max_bounds, det, view_z,
				p_open, depth_open))
			{
				break;
			}
		}
		else {
			if (!loadAndTransformGaussian(
				scene, idx, vpMatrix, vMatrix, tan_fov, focal,
				up_width, up_height, supersampling_factor, camFx,
				gaussianGeometry, proj_mean, pixel_mean, cov2d,
				p_min_bounds, p_max_bounds, det, view_z,
				alpha_scale, alpha_cutoff))
			{
				break;
			}
		}
		opacity *= alpha_scale;

		// Frustum culling
		if (p_min_bounds.x >= up_width || p_min_bounds.y >= up_height || p_max_bounds.x < 0 || p_max_bounds.y < 0) {
			break;
		}

		if (cull_small_gaussians) {
			float _trace = cov2d.x + cov2d.z;
			float _traceOver2 = 0.5f * _trace;
			float _term2 = __fsqrt_rn(fmaxf(0.1f, _traceOver2 * _traceOver2 - det));
			float _eigenValue1 = _traceOver2 + _term2;
			float _eigenValue2 = _traceOver2 - _term2;

			if (_eigenValue1 < 0.02f || _eigenValue2 < 0.02f) break;
		}

		constexpr float TWO_PI = 2.0f * 3.14159265358979323846f;
		float importance = 0.0f;
		float s_det = __fsqrt_rn(det);

		if (use_unbiased_2d_splatting) {
			importance = TWO_PI * s_det * Random::dilog(opacity);
		}
		else {
			importance = opacity * TWO_PI * s_det;
		}

		if (enable_occlusion_culling && depth_mip_is_occluded(depthMipChain, proj_mean.z, p_min_bounds / supersampling_factor, p_max_bounds / supersampling_factor)) {
			break;
		}

		float K = static_cast<float>(supersampling_factor * supersampling_factor * POINTS_PER_KERNEL);
		if (!reduce_point_count) K = 1.0f;

		uint32_t expected_num_points = static_cast<uint32_t>(importance);
		uint32_t num_points = 0;

		if (use_unbiased_2d_splatting)
			num_points = Random::poisson(seed, importance);
		else
			num_points = Random::stochastic_round(importance, Random::pcg2d(seed).x);

		if (K > 1)
			num_points = Random::stochastic_round(static_cast<float>(num_points) / K, Random::pcg2d(seed).x);

		if (num_points <= 0)  break;

		num_points = glm::min(num_points, (uint32_t)(up_width * up_height / (2 * K)));

#ifndef DISABLE_SPHERICAL_HARMONICS
		glm::vec3 cameraPosition = glm::vec3(camMatrix[3]);
		scene.set_color(idx, scene.get_sh(idx, 4, gaussianGeometry.mean, cameraPosition));
#endif

#ifdef  ENABLE_IMMEDIATE_SPLATTING
		if (!INTERLEAVED && num_points <= immediate_splat_threshold) {
			// Inline splat small point counts to save global memory and future kernel execution
			if constexpr (!INTERLEAVED) splatGaussianPoint(
				idx, num_points, scene, imageBuffer, seed,
				pixel_mean, cov2d, p_min_bounds, p_max_bounds,
				det, view_z, up_width, up_height, numPasses,
				near_plane, far_plane, use_unbiased_2d_splatting,
				reduce_point_count, supersampling_factor,
				alpha_scale, alpha_cutoff
			);

			// Set pointcount to 0 so the points WorkloadDistributor skips it later
			d_gaussianPointWeights[idx] = 0;
			splats_points = false;
		}
		else 
#endif
		{
			d_gaussianPointWeights[idx] = num_points;
			splats_points = true;
		}

#ifdef ENABLE_FREEZING_CULLING
		d_gaussianWeightFrameMask[idx] = 1;
#endif 
	} while (false);

	uint32_t points_mask = __ballot_sync(0xffffffff, splats_points);
	if ((threadIdx.x & 31) == 0) {
		uint32_t warpBase = idx & ~31u;
		uint32_t wordIdx = warpBase >> 5;
		if (warpBase < numGaussians) {
			d_gaussianPointWeightMasksCurrent[wordIdx] = points_mask;
		}
	}
}

__global__ void gpuAblationPreprocessUnified(
	GPUGaussianScene scene,
	const bool onlyPreviouslyOccludedGaussians,
	uint32_t* __restrict__ d_gaussianPointWeights,
	WEIGHT_MASK_TYPE* __restrict__ d_gaussianPointWeightMasksCurrent,
	const WEIGHT_MASK_TYPE* __restrict__ d_gaussianPointWeightMasksPrevious,
	//#ifdef ENABLE_FREEZING_CULLING
	WEIGHT_MASK_TYPE* __restrict__ d_gaussianWeightFrameMask,
	const bool freeze_culling,
	//#endif    
	uint64_t* __restrict__ imageBuffer,
	const DepthMipChainDevice depthMipChain,
	const GaussianBVH::GaussianBVHDevice gaussianBVHDev,
	const glm::mat4 vpMatrix,
	const glm::mat4 vMatrix,
	const glm::mat4 camMatrix,
	const glm::vec4* d_frustumPlanes,
	const glm::vec2 tan_fov,
	const glm::vec2 focal,
	const int numGaussians,
	const int up_width,
	const int up_height,
	const int frame_seed,
	const int numPasses,
	const float near_plane,
	const float far_plane,
	const bool enable_occlusion_culling,
	const bool enable_hierarchical_culling,
	const bool cull_small_gaussians,
	const bool use_unbiased_2d_splatting,
	const bool reduce_point_count,
	const int supersampling_factor,
	const int immediate_splat_threshold,
	const CameraEffectsParams camFx
) {
    if (camFx.interleaved) gpuAblationPreprocess<true>(scene, onlyPreviouslyOccludedGaussians, d_gaussianPointWeights, d_gaussianPointWeightMasksCurrent, d_gaussianPointWeightMasksPrevious, d_gaussianWeightFrameMask, freeze_culling, imageBuffer, depthMipChain, gaussianBVHDev, vpMatrix, vMatrix, camMatrix, d_frustumPlanes, tan_fov, focal, numGaussians, up_width, up_height, frame_seed, numPasses, near_plane, far_plane, enable_occlusion_culling, enable_hierarchical_culling, cull_small_gaussians, use_unbiased_2d_splatting, reduce_point_count, supersampling_factor, immediate_splat_threshold, camFx);
    else gpuAblationPreprocess<false>(scene, onlyPreviouslyOccludedGaussians, d_gaussianPointWeights, d_gaussianPointWeightMasksCurrent, d_gaussianPointWeightMasksPrevious, d_gaussianWeightFrameMask, freeze_culling, imageBuffer, depthMipChain, gaussianBVHDev, vpMatrix, vMatrix, camMatrix, d_frustumPlanes, tan_fov, focal, numGaussians, up_width, up_height, frame_seed, numPasses, near_plane, far_plane, enable_occlusion_culling, enable_hierarchical_culling, cull_small_gaussians, use_unbiased_2d_splatting, reduce_point_count, supersampling_factor, immediate_splat_threshold, camFx);
}

static void launch_preprocessKernel(GPUGaussianScene& scene, const bool onlyPreviouslyOccludedGaussians,
	uint32_t* __restrict__ d_gaussianPointWeights,
	WEIGHT_MASK_TYPE* __restrict__ d_gaussianPointWeightMasksCurrent,
	const WEIGHT_MASK_TYPE* __restrict__ d_gaussianPointWeightMasksPrevious,
#ifdef ENABLE_FREEZING_CULLING
	WEIGHT_MASK_TYPE* __restrict__ d_gaussianWeightFrameMask,
	bool freeze_culling,
#endif      
	uint64_t* __restrict__ imageBuffer,
	const DepthMipChain& depthMipChain,
	const GaussianBVH& gaussianBVH,
	const glm::mat4& vpMatrix,
	const glm::mat4& vMatrix,
	const glm::mat4& camMatrix,
	const glm::vec4* d_frustumPlanes,
	const glm::vec2& tan_fov,
	const glm::vec2& focal,
	const int numGaussians,
	const int up_width, const int up_height, const int frame_seed,
	const int numPasses, const float near_plane, const float far_plane,
	const bool enable_occlusion_culling,
	const bool enable_hierarchical_culling,
	const bool cull_small_gaussians,
	const bool use_unbiased_2d_splatting,
	const bool reduce_point_count,
	const int supersampling_factor,
	const int immediate_splat_threshold,
	const CameraEffectsParams& camFx,
	const bool interleaved)
{
#ifndef ENABLE_FREEZING_CULLING
	WEIGHT_MASK_TYPE* d_gaussianWeightFrameMask = nullptr;
	bool freeze_culling = false;
#endif      

	int blockSize = 256;
	dim3 grid = makeGrid1D(numGaussians, blockSize);

	auto kernel = interleaved ? preprocessGaussiansKernel<true> : preprocessGaussiansKernel<false>;
    if (gpuAblationMode() == 1) kernel = gpuAblationPreprocessUnified;
    static bool resource_logged = false;
    if (!resource_logged) {
        logAblationResources("preprocess", kernel);
        resource_logged = true;
    }
	KERNEL_LAUNCH(kernel, grid, blockSize,
		scene,
		onlyPreviouslyOccludedGaussians,
		d_gaussianPointWeights,
		d_gaussianPointWeightMasksCurrent,
		d_gaussianPointWeightMasksPrevious,
		d_gaussianWeightFrameMask,
		freeze_culling,
		imageBuffer,
		depthMipChain.device_view(),
		gaussianBVH.device_view(),
		vpMatrix,
		vMatrix,
		camMatrix,
		d_frustumPlanes,
		tan_fov,
		focal,
		numGaussians,
		up_width,
		up_height,
		frame_seed,
		numPasses,
		near_plane,
		far_plane,
		enable_occlusion_culling,
		enable_hierarchical_culling,
		cull_small_gaussians,
		use_unbiased_2d_splatting,
		reduce_point_count,
		supersampling_factor,
		immediate_splat_threshold,
		camFx
	);
}

// --------------------------------------
// Points Splat kernel and wrapper
// --------------------------------------

__global__ void splatGaussianPointsKernel(
	const GPUGaussianScene scene,
	const uint32_t* __restrict__ d_gaussian_indices,
	uint64_t* __restrict__ depthBuffer,
	const glm::mat4 vpMatrix,
	const glm::mat4 vMatrix,
	const glm::mat4 camMatrix,
	const glm::vec2 tan_fov,
	const glm::vec2 focal,
	const int up_width,
	const int up_height,
	const int numPasses,
	const int frame_seed,
	const int numPoints,
	const float near_plane,
	const float far_plane,
	const bool use_unbiased_2d_splatting,
	const bool reduce_point_count,
	const int supersampling_factor,
	const CameraEffectsParams camFx
) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= numPoints) return;

	uint2 seed = Random::makeSeed(idx, frame_seed);
	uint32_t g_i = d_gaussian_indices[idx];

	GaussianGeometry gaussianGeometry;
	glm::vec4 proj_mean;
	glm::vec2 pixel_mean;
	glm::vec3 cov2d;
	glm::ivec2 p_min_bounds, p_max_bounds;
	float det, view_z;
	float alpha_scale, alpha_cutoff;

	if (!loadAndTransformGaussian(
		scene, g_i, vpMatrix, vMatrix, tan_fov, focal,
		up_width, up_height, supersampling_factor, camFx,
		gaussianGeometry, proj_mean, pixel_mean, cov2d,
		p_min_bounds, p_max_bounds, det, view_z,
		alpha_scale, alpha_cutoff))
	{
		return;
	}

	splatGaussianPoint(
		g_i, 1, scene, depthBuffer, seed,
		pixel_mean, cov2d, p_min_bounds, p_max_bounds,
		det, view_z, up_width, up_height, numPasses,
		near_plane, far_plane, use_unbiased_2d_splatting,
		reduce_point_count, supersampling_factor,
		alpha_scale, alpha_cutoff
	);
}

// [SCPS] Splat kernel, one thread per (Gaussian, point batch). Template: R (classes R x R), MOTION
// (motion blur on), COMPACT (multi-draw warp compaction).
template<int R, bool MOTION, bool COMPACT, bool EARLY_CLASS_TEST = true>
__global__ void splatGaussianPointsKernelInterleaved(
	const GPUGaussianScene scene,
	const uint32_t* __restrict__ d_gaussian_indices,
	uint64_t* __restrict__ depthBuffer,
	const glm::mat4 vpMatrix,
	const glm::mat4 vMatrix,
	const glm::mat4 camMatrix,
	const glm::vec2 tan_fov,
	const glm::vec2 focal,
	const int up_width,
	const int up_height,
	const int numPasses,
	const int frame_seed,
	const int numPoints,
	const float near_plane,
	const float far_plane,
	const bool use_unbiased_2d_splatting,
	const bool reduce_point_count,
	const int supersampling_factor,
	const CameraEffectsParams camFx
) {
	static_assert(!COMPACT || R > 1, "R = 1 has no class divergence and is never compacted");
	if constexpr (COMPACT) {
		__shared__ uint32_t s_stage[GPSDOF_COMPACT_MAX_BLOCK * GpsDof::CompactStage<MOTION>::STRIDE];
		const int idx = blockIdx.x * blockDim.x + threadIdx.x;
		const bool in_range = idx < numPoints;
		uint2 seed = Random::makeSeed(idx, frame_seed);
		const uint32_t g_i = in_range ? d_gaussian_indices[idx] : 0u;

		GaussianGeometry gaussianGeometry;
		glm::vec4 proj_mean;
		glm::vec2 pixel_mean(0.0f);
		glm::vec3 cov2d(1.0f, 0.0f, 1.0f);
		glm::ivec2 p_min_bounds, p_max_bounds;
		float det = 1.0f, view_z = -1.0f;
		glm::vec2 p_open(0.0f);
		float depth_open = 1.0f;
		const bool valid = in_range && loadAndTransformGaussianInterleaved(
			scene, g_i, vpMatrix, vMatrix, tan_fov, focal,
			up_width, up_height, supersampling_factor, camFx,
			gaussianGeometry, proj_mean, pixel_mean, cov2d,
			p_min_bounds, p_max_bounds, det, view_z,
			p_open, depth_open);
		if (__ballot_sync(0xffffffffu, valid) == 0u) return;

		uint64_t color = 0u;
		float opacity = 0.0f;
		if (valid) {
			color = scene.get_color(g_i);
			opacity = scene.get_opacity(g_i);
		}
		int K = supersampling_factor * supersampling_factor * POINTS_PER_KERNEL;
		if (!reduce_point_count) K = 1;

#define GPSDOF_SPLAT_ILC(DD) splatGaussianPointInterleavedCompact<R, MOTION, DD, EARLY_CLASS_TEST>(s_stage, valid, color, opacity, \
			depthBuffer, seed, pixel_mean, p_open, -view_z, depth_open, cov2d, det, up_width, up_height, numPasses, \
			near_plane, far_plane, use_unbiased_2d_splatting, K, camFx)
		if constexpr (MOTION) {
			if (camFx.dof_enabled) GPSDOF_SPLAT_ILC(true);
			else GPSDOF_SPLAT_ILC(false);
		}
		else {
			GPSDOF_SPLAT_ILC(true);
		}
#undef GPSDOF_SPLAT_ILC
		return;
	}
	else {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= numPoints) return;

	uint2 seed = Random::makeSeed(idx, frame_seed);
	uint32_t g_i = d_gaussian_indices[idx];

	GaussianGeometry gaussianGeometry;
	glm::vec4 proj_mean;
	glm::vec2 pixel_mean;
	glm::vec3 cov2d;
	glm::ivec2 p_min_bounds, p_max_bounds;
	float det, view_z;
	glm::vec2 p_open;
	float depth_open;

	if (!loadAndTransformGaussianInterleaved(
		scene, g_i, vpMatrix, vMatrix, tan_fov, focal,
		up_width, up_height, supersampling_factor, camFx,
		gaussianGeometry, proj_mean, pixel_mean, cov2d,
		p_min_bounds, p_max_bounds, det, view_z,
		p_open, depth_open))
	{
		return;
	}

	const uint64_t color = scene.get_color(g_i);
	const float opacity = scene.get_opacity(g_i);
	int K = supersampling_factor * supersampling_factor * POINTS_PER_KERNEL;
	if (!reduce_point_count) K = 1;

#define GPSDOF_SPLAT_IL(DD) splatGaussianPointInterleaved<R, MOTION, DD>(color, opacity, 1, depthBuffer, seed, \
		pixel_mean, p_open, -view_z, depth_open, cov2d, det, up_width, up_height, numPasses, \
		near_plane, far_plane, use_unbiased_2d_splatting, K, camFx)
	if constexpr (MOTION) {
		if (camFx.dof_enabled) GPSDOF_SPLAT_IL(true);
		else GPSDOF_SPLAT_IL(false);
	}
	else {
		GPSDOF_SPLAT_IL(true);
	}
#undef GPSDOF_SPLAT_IL
	}
}


__device__ __forceinline__ void gpuAblationSplatPlain(
	const GPUGaussianScene scene,
	const uint32_t* __restrict__ d_gaussian_indices,
	uint64_t* __restrict__ depthBuffer,
	const glm::mat4 vpMatrix,
	const glm::mat4 vMatrix,
	const glm::mat4 camMatrix,
	const glm::vec2 tan_fov,
	const glm::vec2 focal,
	const int up_width,
	const int up_height,
	const int numPasses,
	const int frame_seed,
	const int numPoints,
	const float near_plane,
	const float far_plane,
	const bool use_unbiased_2d_splatting,
	const bool reduce_point_count,
	const int supersampling_factor,
	const CameraEffectsParams camFx
) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= numPoints) return;

	uint2 seed = Random::makeSeed(idx, frame_seed);
	uint32_t g_i = d_gaussian_indices[idx];

	GaussianGeometry gaussianGeometry;
	glm::vec4 proj_mean;
	glm::vec2 pixel_mean;
	glm::vec3 cov2d;
	glm::ivec2 p_min_bounds, p_max_bounds;
	float det, view_z;
	float alpha_scale, alpha_cutoff;

	if (!loadAndTransformGaussian(
		scene, g_i, vpMatrix, vMatrix, tan_fov, focal,
		up_width, up_height, supersampling_factor, camFx,
		gaussianGeometry, proj_mean, pixel_mean, cov2d,
		p_min_bounds, p_max_bounds, det, view_z,
		alpha_scale, alpha_cutoff))
	{
		return;
	}

	splatGaussianPoint(
		g_i, 1, scene, depthBuffer, seed,
		pixel_mean, cov2d, p_min_bounds, p_max_bounds,
		det, view_z, up_width, up_height, numPasses,
		near_plane, far_plane, use_unbiased_2d_splatting,
		reduce_point_count, supersampling_factor,
		alpha_scale, alpha_cutoff
	);
}

template<int R, bool MOTION, bool COMPACT>
__device__ __forceinline__ void gpuAblationSplatInterleaved(
	const GPUGaussianScene scene,
	const uint32_t* __restrict__ d_gaussian_indices,
	uint64_t* __restrict__ depthBuffer,
	const glm::mat4 vpMatrix,
	const glm::mat4 vMatrix,
	const glm::mat4 camMatrix,
	const glm::vec2 tan_fov,
	const glm::vec2 focal,
	const int up_width,
	const int up_height,
	const int numPasses,
	const int frame_seed,
	const int numPoints,
	const float near_plane,
	const float far_plane,
	const bool use_unbiased_2d_splatting,
	const bool reduce_point_count,
	const int supersampling_factor,
	const CameraEffectsParams camFx, uint32_t* s_stage
) {
	static_assert(!COMPACT || R > 1, "R = 1 has no class divergence and is never compacted");
	if constexpr (COMPACT) {
		// Unified kernel supplies the shared staging buffer.
		const int idx = blockIdx.x * blockDim.x + threadIdx.x;
		const bool in_range = idx < numPoints;
		uint2 seed = Random::makeSeed(idx, frame_seed);
		const uint32_t g_i = in_range ? d_gaussian_indices[idx] : 0u;

		GaussianGeometry gaussianGeometry;
		glm::vec4 proj_mean;
		glm::vec2 pixel_mean(0.0f);
		glm::vec3 cov2d(1.0f, 0.0f, 1.0f);
		glm::ivec2 p_min_bounds, p_max_bounds;
		float det = 1.0f, view_z = -1.0f;
		glm::vec2 p_open(0.0f);
		float depth_open = 1.0f;
		const bool valid = in_range && loadAndTransformGaussianInterleaved(
			scene, g_i, vpMatrix, vMatrix, tan_fov, focal,
			up_width, up_height, supersampling_factor, camFx,
			gaussianGeometry, proj_mean, pixel_mean, cov2d,
			p_min_bounds, p_max_bounds, det, view_z,
			p_open, depth_open);
		if (__ballot_sync(0xffffffffu, valid) == 0u) return;

		uint64_t color = 0u;
		float opacity = 0.0f;
		if (valid) {
			color = scene.get_color(g_i);
			opacity = scene.get_opacity(g_i);
		}
		int K = supersampling_factor * supersampling_factor * POINTS_PER_KERNEL;
		if (!reduce_point_count) K = 1;

#define GPSDOF_SPLAT_ILC(DD) splatGaussianPointInterleavedCompact<R, MOTION, DD>(s_stage, valid, color, opacity, \
			depthBuffer, seed, pixel_mean, p_open, -view_z, depth_open, cov2d, det, up_width, up_height, numPasses, \
			near_plane, far_plane, use_unbiased_2d_splatting, K, camFx)
		if constexpr (MOTION) {
			if (camFx.dof_enabled) GPSDOF_SPLAT_ILC(true);
			else GPSDOF_SPLAT_ILC(false);
		}
		else {
			GPSDOF_SPLAT_ILC(true);
		}
#undef GPSDOF_SPLAT_ILC
		return;
	}
	else {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= numPoints) return;

	uint2 seed = Random::makeSeed(idx, frame_seed);
	uint32_t g_i = d_gaussian_indices[idx];

	GaussianGeometry gaussianGeometry;
	glm::vec4 proj_mean;
	glm::vec2 pixel_mean;
	glm::vec3 cov2d;
	glm::ivec2 p_min_bounds, p_max_bounds;
	float det, view_z;
	glm::vec2 p_open;
	float depth_open;

	if (!loadAndTransformGaussianInterleaved(
		scene, g_i, vpMatrix, vMatrix, tan_fov, focal,
		up_width, up_height, supersampling_factor, camFx,
		gaussianGeometry, proj_mean, pixel_mean, cov2d,
		p_min_bounds, p_max_bounds, det, view_z,
		p_open, depth_open))
	{
		return;
	}

	const uint64_t color = scene.get_color(g_i);
	const float opacity = scene.get_opacity(g_i);
	int K = supersampling_factor * supersampling_factor * POINTS_PER_KERNEL;
	if (!reduce_point_count) K = 1;

#define GPSDOF_SPLAT_IL(DD) splatGaussianPointInterleaved<R, MOTION, DD>(color, opacity, 1, depthBuffer, seed, \
		pixel_mean, p_open, -view_z, depth_open, cov2d, det, up_width, up_height, numPasses, \
		near_plane, far_plane, use_unbiased_2d_splatting, K, camFx)
	if constexpr (MOTION) {
		if (camFx.dof_enabled) GPSDOF_SPLAT_IL(true);
		else GPSDOF_SPLAT_IL(false);
	}
	else {
		GPSDOF_SPLAT_IL(true);
	}
#undef GPSDOF_SPLAT_IL
	}
}

__global__ void gpuAblationSplatUnified(
	const GPUGaussianScene scene,
	const uint32_t* __restrict__ d_gaussian_indices,
	uint64_t* __restrict__ depthBuffer,
	const glm::mat4 vpMatrix,
	const glm::mat4 vMatrix,
	const glm::mat4 camMatrix,
	const glm::vec2 tan_fov,
	const glm::vec2 focal,
	const int up_width,
	const int up_height,
	const int numPasses,
	const int frame_seed,
	const int numPoints,
	const float near_plane,
	const float far_plane,
	const bool use_unbiased_2d_splatting,
	const bool reduce_point_count,
	const int supersampling_factor,
	const CameraEffectsParams camFx
) {
    if (!camFx.interleaved) {
        gpuAblationSplatPlain(scene, d_gaussian_indices, depthBuffer, vpMatrix, vMatrix, camMatrix, tan_fov, focal, up_width, up_height, numPasses, frame_seed, numPoints, near_plane, far_plane, use_unbiased_2d_splatting, reduce_point_count, supersampling_factor, camFx);
        return;
    }
    __shared__ uint32_t stage[GPSDOF_COMPACT_MAX_BLOCK * GpsDof::CompactStage<true>::STRIDE];
    const bool motion = camFx.camera_motion_enabled || camFx.object_motion_enabled;
    
    if (camFx.R == 2) {
        if (camFx.compaction) {
            if (motion) gpuAblationSplatInterleaved<2, true, true>(scene, d_gaussian_indices, depthBuffer, vpMatrix, vMatrix, camMatrix, tan_fov, focal, up_width, up_height, numPasses, frame_seed, numPoints, near_plane, far_plane, use_unbiased_2d_splatting, reduce_point_count, supersampling_factor, camFx, stage);
            else gpuAblationSplatInterleaved<2, false, true>(scene, d_gaussian_indices, depthBuffer, vpMatrix, vMatrix, camMatrix, tan_fov, focal, up_width, up_height, numPasses, frame_seed, numPoints, near_plane, far_plane, use_unbiased_2d_splatting, reduce_point_count, supersampling_factor, camFx, stage);
        } else {
            if (motion) gpuAblationSplatInterleaved<2, true, false>(scene, d_gaussian_indices, depthBuffer, vpMatrix, vMatrix, camMatrix, tan_fov, focal, up_width, up_height, numPasses, frame_seed, numPoints, near_plane, far_plane, use_unbiased_2d_splatting, reduce_point_count, supersampling_factor, camFx, stage);
            else gpuAblationSplatInterleaved<2, false, false>(scene, d_gaussian_indices, depthBuffer, vpMatrix, vMatrix, camMatrix, tan_fov, focal, up_width, up_height, numPasses, frame_seed, numPoints, near_plane, far_plane, use_unbiased_2d_splatting, reduce_point_count, supersampling_factor, camFx, stage);
        }
        return;
    }

    if (camFx.R == 4) {
        if (camFx.compaction) {
            if (motion) gpuAblationSplatInterleaved<4, true, true>(scene, d_gaussian_indices, depthBuffer, vpMatrix, vMatrix, camMatrix, tan_fov, focal, up_width, up_height, numPasses, frame_seed, numPoints, near_plane, far_plane, use_unbiased_2d_splatting, reduce_point_count, supersampling_factor, camFx, stage);
            else gpuAblationSplatInterleaved<4, false, true>(scene, d_gaussian_indices, depthBuffer, vpMatrix, vMatrix, camMatrix, tan_fov, focal, up_width, up_height, numPasses, frame_seed, numPoints, near_plane, far_plane, use_unbiased_2d_splatting, reduce_point_count, supersampling_factor, camFx, stage);
        } else {
            if (motion) gpuAblationSplatInterleaved<4, true, false>(scene, d_gaussian_indices, depthBuffer, vpMatrix, vMatrix, camMatrix, tan_fov, focal, up_width, up_height, numPasses, frame_seed, numPoints, near_plane, far_plane, use_unbiased_2d_splatting, reduce_point_count, supersampling_factor, camFx, stage);
            else gpuAblationSplatInterleaved<4, false, false>(scene, d_gaussian_indices, depthBuffer, vpMatrix, vMatrix, camMatrix, tan_fov, focal, up_width, up_height, numPasses, frame_seed, numPoints, near_plane, far_plane, use_unbiased_2d_splatting, reduce_point_count, supersampling_factor, camFx, stage);
        }
        return;
    }

    if (motion) gpuAblationSplatInterleaved<1, true, false>(scene, d_gaussian_indices, depthBuffer, vpMatrix, vMatrix, camMatrix, tan_fov, focal, up_width, up_height, numPasses, frame_seed, numPoints, near_plane, far_plane, use_unbiased_2d_splatting, reduce_point_count, supersampling_factor, camFx, stage);
    else gpuAblationSplatInterleaved<1, false, false>(scene, d_gaussian_indices, depthBuffer, vpMatrix, vMatrix, camMatrix, tan_fov, focal, up_width, up_height, numPasses, frame_seed, numPoints, near_plane, far_plane, use_unbiased_2d_splatting, reduce_point_count, supersampling_factor, camFx, stage);
}

static void launch_splatPointsKernel(GPUGaussianScene& scene,
	WorkloadDistributor* pointsWorkload,
	uint64_t* d_imageBuffer,
	const glm::mat4& vpMatrix,
	const glm::mat4& vMatrix,
	const glm::mat4& camMatrix,
	const glm::vec2& tan_fov,
	const glm::vec2& focal,
	const int up_width,
	const int up_height,
	const int numPasses,
	const int frame_seed,
	const int numPoints,
	const float near_plane,
	const float far_plane,
	const bool use_unbiased_2d_splatting,
	const bool reduce_point_count,
	const int supersampling_factor,
	const CameraEffectsParams& camFx,
	const bool interleaved)
{
	// [SCPS] kernel selection: pinhole / v1 moment matching use the GPS kernel, SCPS the interleaved one
	auto kernel = splatGaussianPointsKernel;
	const bool compact = interleaved && camFx.compaction && camFx.R >= 2;
	if (interleaved) {
		const bool motion = camFx.camera_motion_enabled || camFx.object_motion_enabled;
		switch (camFx.R) {
		case 4:
			if (compact) kernel = motion ? splatGaussianPointsKernelInterleaved<4, true, true> : splatGaussianPointsKernelInterleaved<4, false, true>;
			else kernel = motion ? splatGaussianPointsKernelInterleaved<4, true, false> : splatGaussianPointsKernelInterleaved<4, false, false>;
			break;
		case 2:
			if (compact) kernel = motion ? splatGaussianPointsKernelInterleaved<2, true, true> : splatGaussianPointsKernelInterleaved<2, false, true>;
			else kernel = motion ? splatGaussianPointsKernelInterleaved<2, true, false> : splatGaussianPointsKernelInterleaved<2, false, false>;
			break;
		default: kernel = motion ? splatGaussianPointsKernelInterleaved<1, true, false> : splatGaussianPointsKernelInterleaved<1, false, false>; break;
		}
	}
	const int gpu_ablation = gpuAblationMode();
    if (gpu_ablation == 1) kernel = gpuAblationSplatUnified;
    if (gpu_ablation == 2) {
        if (!compact || camFx.R != 2 || !camFx.dof_enabled || camFx.camera_motion_enabled || camFx.object_motion_enabled)
            throw std::runtime_error("G2 requires compacted R=2 DoF-only rendering");
        kernel = splatGaussianPointsKernelInterleaved<2, false, true, false>;
    }
    static bool resource_logged = false;
    if (!resource_logged) {
        logAblationResources("splat", kernel);
        resource_logged = true;
    }
    int blockSize = suggestBlockSize(kernel);
    if (compact) {
		int minGridSize = 0, bs = 0;
		cudaOccupancyMaxPotentialBlockSize(&minGridSize, &bs, kernel, 0, GPSDOF_COMPACT_MAX_BLOCK);
		blockSize = bs > 0 ? bs : GPSDOF_COMPACT_MAX_BLOCK;
		blockSize = blockSize > GPSDOF_COMPACT_MAX_BLOCK ? GPSDOF_COMPACT_MAX_BLOCK : blockSize;
		blockSize = (blockSize / 32) * 32;
		if (blockSize < 32) blockSize = 32;
	}
	dim3 grid = makeGrid1D(numPoints, blockSize);

	uint32_t* d_gaussianIndices = pointsWorkload->getIndices().device_data();

	KERNEL_LAUNCH(kernel, grid, blockSize,
		scene,
		d_gaussianIndices,
		d_imageBuffer,
		vpMatrix,
		vMatrix,
		camMatrix,
		tan_fov,
		focal,
		up_width,
		up_height,
		numPasses,
		frame_seed,
		numPoints,
		near_plane,
		far_plane,
		use_unbiased_2d_splatting,
		reduce_point_count,
		supersampling_factor,
		camFx
	);
}

// --------------------------------------
// Screenspace passes
// --------------------------------------

template<bool depthOnly, bool keepOldIfInitialValue>
__global__ void processImageBuffer(
	const uint64_t* __restrict__ imageBuffer,
	glm::vec3* __restrict__ colorBuffer,
	float* __restrict__ depthBuffer,
	const int width,
	const int height,
	const int numPasses,
	const int imageBufferSize,
	const float near_plane,
	const float far_plane,
	const int supersampling_factor,
	const uint64_t initial_value
) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= width || y >= height) return;

	uint32_t idx = y * width + x;

	int buffer_x = x * supersampling_factor;
	int buffer_y = y * supersampling_factor;

	int up_width = width * supersampling_factor;
	int up_height = height * supersampling_factor;

	float depth = 1e9f;// depthBuffer[idx];// 1e9f;
	glm::vec3 color = glm::vec3(0.0);
	bool any_points = false;
#pragma unroll
	for (int dx = 0; dx < supersampling_factor; dx++)
#pragma unroll
		for (int dy = 0; dy < supersampling_factor; dy++)
			for (int p = 0; p < numPasses; ++p) {
				int i = posToMemory(buffer_x + dx, buffer_y + dy, p, numPasses, up_width, up_height);
				if (i >= imageBufferSize) continue;

				uint64_t val = imageBuffer[i];
				if (val != initial_value)
					any_points = true;

				float view_depth = CudaMath::convert_view_depth((uint64_t)((val >> 36ull) & DEPTH_MAX), near_plane, far_plane);
				float z_ndc = CudaMath::view_to_projected_depth(view_depth, near_plane, far_plane);
				depth = glm::min(depth, z_ndc);

				if constexpr (depthOnly) continue;

				//36 bits
				color.r += static_cast<float>((val >> 24) & 0xFFF) / 255.0f;
				color.g += static_cast<float>((val >> 12) & 0xFFF) / 255.0f;
				color.b += static_cast<float>((val >> 0) & 0xFFF) / 255.0f;
			}

	// Store averaged results
	float invPasses = 1.0f / (numPasses * supersampling_factor * supersampling_factor);
	if constexpr (!depthOnly) {
		colorBuffer[idx] = color * invPasses; //*10.0f;
	}
	if constexpr (keepOldIfInitialValue) {
		if (any_points)
			depthBuffer[idx] = depth;
	}
	else
		depthBuffer[idx] = depth;
}

template<bool depthOnly, bool keepOldIfInitialValue>
static void launch_combineKernel(uint64_t* d_imageBuffer,
	glm::vec3* d_image,
	float* d_depth,
	int width, int height,
	int numPasses, int imageBufferSize,
	const float near_plane, const float far_plane,
	const int supersampling_factor,
	uint64_t initial_value)
{
	auto kernel = processImageBuffer<depthOnly, keepOldIfInitialValue>;
	//const int blockSize = suggestBlockSize(kernel);
	dim3 blockSize(16, 16);
	dim3 grid = makeGrid2D(width, height, blockSize.x, blockSize.y);

	KERNEL_LAUNCH(kernel, grid, blockSize,
		d_imageBuffer,
		d_image,
		d_depth,
		width,
		height,
		numPasses,
		imageBufferSize,
		near_plane,
		far_plane,
		supersampling_factor,
		initial_value
	);
}

__global__ void clearImageBuffer(uint64_t* __restrict__ buffer, const uint64_t value, const int N) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < N) {
		buffer[idx] = value;
	}
}

static void launch_clearImageBuffer(uint64_t* d_buffer,
	uint64_t value,
	int imageBufferSize) {
	int blockSize = suggestBlockSize(clearImageBuffer);
	dim3 grid = makeGrid1D(imageBufferSize, blockSize);
	KERNEL_LAUNCH(clearImageBuffer, grid, blockSize, d_buffer, value, imageBufferSize);
}


// --------------------------------------
// GaussianPointSplatting: render()
// --------------------------------------
void GaussianPointSplatting::render(glm::vec3* d_image,
	float* d_depth,
	const RenderSettings& settings)
{
	update_image_buffers(settings);

	auto vMatrix = settings.cameraViewMatrix;
	auto camMatrix = glm::affineInverse(vMatrix);
	auto vpMatrix = settings.cameraProjectionMatrix * vMatrix;

	float r = settings.get_aspectXY();
	float t_f_y = glm::tan(glm::radians(settings.fovy) * 0.5f);
	float fovx = 2.0f * glm::atan(t_f_y * r);
	float t_f_x = glm::tan(fovx * 0.5f);
	glm::vec2 tan_fov{ t_f_x, t_f_y };
	glm::vec2 focal{ settings.resolution.x * settings.supersampling_factor / (2.0f * tan_fov.x),
					 settings.resolution.y * settings.supersampling_factor / (2.0f * tan_fov.y) };

	const float pixel_count = float(settings.resolution.x * settings.supersampling_factor) * float(settings.resolution.y * settings.supersampling_factor);

	// [SCPS: Lens & shutter samples] per-frame camera samples of the R^2 classes, uploaded to constant memory
	CameraEffectsParams camFx = GpsDof::make_params(settings.camera_effects, focal, settings.supersampling_factor);
	InterleaveSamples interleaveSamples;
	GpsDof::make_samples(settings.camera_effects, static_cast<uint32_t>(settings.frame),
		GpsDof::resolve_frame_index(settings.camera_effects, settings.frame), camFx, interleaveSamples);
	const bool interleaved = camFx.interleaved && GpsDof::any_enabled(camFx);
	if (interleaved)
		ERRCHECK(cudaMemcpyToSymbolAsync(c_interleaveSamples, &interleaveSamples, sizeof(InterleaveSamples), 0, cudaMemcpyHostToDevice, 0));
	const bool interleaved_dof = interleaved && camFx.dof_enabled;

	// optional per-stage GPU timing (preprocess / distribute / splat / resolve)
	const bool profile = settings.profile_stages;
	auto stage_elapsed = [&](int a, int b) {
		float ms = 0.0f;
		ERRCHECK(cudaEventElapsedTime(&ms, stageEvents[a], stageEvents[b]));
		return ms;
	};

	settings.statistics->numPoints = 0;
	uint64_t backGroundColor = 0xFFFFFFF000000000;
	backGroundColor |= CudaMath::vec3To36Bits(settings.backgroundColor);

	uint64_t* current_image_buffer = get_current_image_buffer(settings.frame);
	uint64_t* previous_image_buffer = get_previous_image_buffer(settings.frame);

	launch_clearImageBuffer(current_image_buffer,
		backGroundColor,
		imageBufferSize);

#ifdef ENABLE_FREEZING_CULLING
	//clear pre frame data if not frozen
	if (!settings.freeze_culling) {
		cudaMemset(per_frame_weights_mask.device_data(), 0, gaussians.size() * sizeof(WEIGHT_MASK_TYPE));
	}
#endif    

	// handle preprocessing and splatting
	auto renderPass = [&](TimingSystem::StochasticTiming& timings, const bool isFirstPass) {
		int frame = 4 * settings.frame + (isFirstPass ? 0 : 2);

		auto enable_hierarchical_culling = settings.enable_hierarchical_culling && !settings.fully_disable_hierarchical_culling
			&& !camFx.object_motion_enabled && !camFx.camera_motion_enabled && !interleaved_dof;
		const int ev = isFirstPass ? 0 : 4;

		if (enable_hierarchical_culling)
			gaussianBVH.update_hierarchical_culling(settings.cameraPosition, settings.d_frustumPlanes, vpMatrix, depthMipChain, settings.enable_occlusion_culling);

		if (profile) ERRCHECK(cudaEventRecord(stageEvents[ev + 0]));
		// preprocess        
		launch_preprocessKernel(gpuGaussianScene, !isFirstPass,
			pointsWorkload->getWeights().device_data(),
			pointsWorkload->getWeightsMaskCurrent().device_data(),
			pointsWorkload->getWeightsMaskPrevious().device_data(),
#ifdef ENABLE_FREEZING_CULLING
			per_frame_weights_mask.device_data(),
			settings.freeze_culling,
#endif    
			current_image_buffer,
			depthMipChain,
			gaussianBVH,
			vpMatrix, vMatrix, camMatrix, settings.d_frustumPlanes,
			tan_fov, focal,
			numGaussians,
			settings.resolution.x * settings.supersampling_factor, settings.resolution.y * settings.supersampling_factor, frame,
			numPasses, settings.near_view_plane, settings.far_view_plane,
			settings.enable_occlusion_culling, enable_hierarchical_culling, settings.cull_small_gaussians,
			settings.use_unbiased_2d_splatting,
			settings.reduce_point_count,
			settings.supersampling_factor,
			settings.immediate_splat_threshold,
			camFx, interleaved);

		if (profile) ERRCHECK(cudaEventRecord(stageEvents[ev + 1]));
		pointsWorkload->build();
		if (profile) ERRCHECK(cudaEventRecord(stageEvents[ev + 2]));
		uint32_t totalWeight = pointsWorkload->getNumSamples();
		int pointCount = totalWeight;
		int num_gaussians = pointsWorkload->getNumWeights();


		settings.statistics->totalWeight = totalWeight;

		if (isFirstPass) {
			settings.statistics->numPointsOne = pointCount;
			settings.statistics->numGaussiansOne = num_gaussians;
		}
		else {
			settings.statistics->numPointsTwo = pointCount;
			settings.statistics->numGaussiansTwo = num_gaussians;
		}
		timings.PointCount = pointCount;

		if (pointCount > 0) {
			launch_splatPointsKernel
			(gpuGaussianScene,
				pointsWorkload,
				current_image_buffer,
				vpMatrix, vMatrix, camMatrix, tan_fov, focal,
				settings.resolution.x * settings.supersampling_factor, settings.resolution.y * settings.supersampling_factor,
				numPasses,
				frame + 1,
				pointCount,
				settings.near_view_plane,
				settings.far_view_plane,
				settings.use_unbiased_2d_splatting,
				settings.reduce_point_count,
				settings.supersampling_factor,
				camFx, interleaved);
		}
		if (profile) ERRCHECK(cudaEventRecord(stageEvents[ev + 3]));
	};

	// -------- First render pass, use reprojected depth occlusion --------
	renderPass(TimingSystem::StochasticTimings::getCurrentTiming(), true);

#ifndef  NDEBUG
	std::cout << "1st Pass: " << TimingSystem::StochasticTimings::getCurrentTiming().PointCount << std::endl;
#endif // ! NDEBUG        

	if (settings.enable_occlusion_culling) {
		launch_combineKernel<true, false>(current_image_buffer, d_image, d_depth,
			settings.resolution.x, settings.resolution.y, numPasses, imageBufferSize,
			settings.near_view_plane, settings.far_view_plane,
			settings.supersampling_factor,
			backGroundColor);
		//launch_inPaintDepthKernel(d_depth, d_tempDepthBuffer, settings.resolution.x, settings.resolution.y, 3);
		depthMipChain.build_mipchain(d_depth, settings.occlusion_culling_min_reduce_count);

		// -------- Second pass render Gaussians that were occluded previously, but now are not --------
		renderPass(TimingSystem::StochasticTimings::getCurrentTiming(), false);
#ifndef  NDEBUG
		std::cout << "2nd Pass: " << TimingSystem::StochasticTimings::getCurrentTiming().PointCount << std::endl;
#endif // ! NDEBUG    
	}

	if (profile) ERRCHECK(cudaEventRecord(stageEvents[8]));
	launch_combineKernel<false, false>(current_image_buffer, d_image, d_depth,
		settings.resolution.x, settings.resolution.y, numPasses, imageBufferSize, settings.near_view_plane, settings.far_view_plane,
		settings.supersampling_factor,
		backGroundColor);
	if (profile) {
		ERRCHECK(cudaEventRecord(stageEvents[9]));
		ERRCHECK(cudaEventSynchronize(stageEvents[9]));
		float pre = stage_elapsed(0, 1), dist = stage_elapsed(1, 2), splat = stage_elapsed(2, 3);
		if (settings.enable_occlusion_culling) {
			pre += stage_elapsed(4, 5);
			dist += stage_elapsed(5, 6);
			splat += stage_elapsed(6, 7);
		}
		settings.statistics->preprocessMs = pre;
		settings.statistics->distributeMs = dist;
		settings.statistics->splatMs = splat;
		settings.statistics->resolveMs = stage_elapsed(8, 9);
	}

	if (settings.enable_occlusion_culling) {
		//launch_inPaintDepthKernel(d_depth, d_tempDepthBuffer, settings.resolution.x, settings.resolution.y, 3);
		depthMipChain.build_mipchain(d_depth, settings.occlusion_culling_min_reduce_count);
	}
}

uint64_t* GaussianPointSplatting::get_current_image_buffer(int frame_index) const
{
	return frame_index % 2 == 0 ? d_imageBufferA : d_imageBufferB;
}

uint64_t* GaussianPointSplatting::get_previous_image_buffer(int frame_index) const
{
	return frame_index % 2 == 0 ? d_imageBufferB : d_imageBufferA;
}

void GaussianPointSplatting::update_image_buffers(const RenderSettings& settings) {
#ifdef MORTON_ORDER_IMAGE_BUFFER
	int tiles_per_row = (settings.resolution.x * settings.supersampling_factor + MORTON_ORDER_TILE_SIZE - 1) >> MORTON_ORDER_TILE_BITS;
	int tiles_per_col = (settings.resolution.y * settings.supersampling_factor + MORTON_ORDER_TILE_SIZE - 1) >> MORTON_ORDER_TILE_BITS;

	size_t padded_pixels = static_cast<size_t>(tiles_per_row) *
		static_cast<size_t>(tiles_per_col) *
		MORTON_ORDER_TILE_SIZE * MORTON_ORDER_TILE_SIZE;
	uint32_t wishImageBufferSize = padded_pixels * static_cast<size_t>(numPasses);
#else
	uint32_t wishImageBufferSize = static_cast<size_t>(numPasses) * settings.resolution.x * settings.resolution.y;
#endif // MORTON_ORDER_IMAGE_BUFFER

	if (wishImageBufferSize == imageBufferSize) return;

	imageBufferSize = wishImageBufferSize;

	if (d_imageBufferA) ERRCHECK(cudaFree(d_imageBufferA));
	if (d_imageBufferB) ERRCHECK(cudaFree(d_imageBufferB));

	d_imageBufferA = nullptr;
	d_imageBufferB = nullptr;

	uint32_t N = wishImageBufferSize * sizeof(uint64_t);
	ERRCHECK(cudaMalloc((void**)(&d_imageBufferA), N));
	ERRCHECK(cudaMalloc((void**)(&d_imageBufferB), N));
}

GaussianPointSplatting::GaussianPointSplatting(const RenderSettings& settings)
	: numPasses(settings.render_pass_count), maxPointCount(settings.max_number_of_points), depthMipChain(settings.resolution.x, settings.resolution.y)
{
	gaussians.clear();
	std::vector<PlyComment> comments;
	auto sort_morton_order = settings.sort_morton_order && !settings.fully_disable_hierarchical_culling;
	GaussianLoader::loadPlyFile(settings.model_path, gaussians, comments, sort_morton_order);
	bool is_presorted = PlyCommentUtils::hasBVHSorted(comments);
	std::cout << "is pre-sorted: " << (is_presorted ? "True" : "false") << std::endl;

	numGaussians = static_cast<int>(gaussians.size());
	std::cout << "Loaded Gaussian Count: " << numGaussians << std::endl;

	pointsWorkload = new WorkloadDistributor(maxPointCount, numGaussians);

	if (!settings.fully_disable_hierarchical_culling) {
		if (!settings.sort_morton_order) {
			if (!is_presorted) {
				gaussianBVH.build_bvh_and_reorder(gaussians);
				gaussianBVH.release_bvh_host_data();
				std::cout << "Sorted Gaussians." << std::endl;
			}
		}
		gaussianBVH.build_hierarchical_structure(gaussians);
	}

#ifdef ENABLE_FREEZING_CULLING
	per_frame_weights_mask.resize(gaussians.size());
#endif    

	//std::cout << "Tree Span: " << hierarchicalCulling->get_device_view().tree_span << std::endl;
	gpuGaussianScene.upload_from_cpu(gaussians);

	ERRCHECK(cudaEventCreate(&start));
	ERRCHECK(cudaEventCreate(&stop));
	for (auto& e : stageEvents) ERRCHECK(cudaEventCreate(&e));

	update_image_buffers(settings);

	ERRCHECK(cudaMalloc((void**)(&d_tempDepthBuffer), settings.resolution.x * settings.resolution.y * sizeof(float)));
}

GaussianPointSplatting::~GaussianPointSplatting() {
	if (d_imageBufferA) ERRCHECK(cudaFree(d_imageBufferA));
	if (d_imageBufferB) ERRCHECK(cudaFree(d_imageBufferB));
	if (d_tempDepthBuffer) ERRCHECK(cudaFree(d_tempDepthBuffer));
	d_imageBufferA = nullptr;
	d_imageBufferB = nullptr;
	d_tempDepthBuffer = nullptr;

	gpuGaussianScene.free();

	ERRCHECK(cudaEventDestroy(start));
	ERRCHECK(cudaEventDestroy(stop));
	for (auto& e : stageEvents) ERRCHECK(cudaEventDestroy(e));

	if (pointsWorkload) {
		delete pointsWorkload;
		pointsWorkload = nullptr;
	}
}
