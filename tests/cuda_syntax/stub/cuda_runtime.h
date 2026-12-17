// Minimal CUDA runtime stub for the clang syntax check (tests/cuda_syntax/check.sh).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cmath>
#ifndef CUDA_VERSION
#define CUDA_VERSION 12060
#endif
#if defined(__CUDA__)
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#include <__clang_cuda_builtin_vars.h>
#else
#define __host__
#define __device__
#define __global__
#define __shared__
#define __constant__
#define __forceinline__ inline
#define __launch_bounds__(...)
#endif
#define GPSDOF_STUB_MATH1(f) __device__ float f(float); __device__ double f(double);
#define GPSDOF_STUB_MATH2(f) __device__ float f(float, float); __device__ double f(double, double);
__device__ float sqrtf(float); __device__ float fabsf(float); __device__ float expf(float); __device__ float logf(float);
__device__ float floorf(float); __device__ float ceilf(float); __device__ float truncf(float); __device__ float roundf(float);
__device__ float fmaxf(float, float); __device__ float fminf(float, float); __device__ float fmaf(float, float, float);
__device__ float powf(float, float); __device__ float sinf(float); __device__ float cosf(float); __device__ float tanf(float);
__device__ float atanf(float); __device__ float atan2f(float, float); __device__ float acosf(float); __device__ float asinf(float);
__device__ float rsqrtf(float); __device__ float log2f(float); __device__ float exp2f(float); __device__ float copysignf(float, float);
__device__ float fmodf(float, float); __device__ float log1pf(float); __device__ float expm1f(float);
__device__ int abs(int); __device__ long long llabs(long long); __device__ int min(int, int); __device__ int max(int, int);
__device__ unsigned min(unsigned, unsigned); __device__ unsigned max(unsigned, unsigned);
__device__ float min(float, float); __device__ float max(float, float);
__device__ double sqrt(double); __device__ double floor(double); __device__ double ceil(double); __device__ double exp(double);
__device__ double log(double); __device__ double fabs(double); __device__ double pow(double, double);
__device__ double sin(double); __device__ double cos(double); __device__ double fmax(double, double); __device__ double fmin(double, double);
__device__ float sqrt(float); __device__ float floor(float); __device__ float ceil(float); __device__ float exp(float);
__device__ float log(float); __device__ float fabs(float); __device__ float pow(float, float);
__device__ float sin(float); __device__ float cos(float); __device__ float fmax(float, float); __device__ float fmin(float, float);
__device__ float __sinf(float); __device__ float __cosf(float); __device__ float sinf(float); __device__ float cosf(float);

struct dim3 { unsigned x, y, z; __host__ __device__ dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {} };
struct uint2 { unsigned x, y; }; struct uint3 { unsigned x, y, z; }; struct uint4 { unsigned x, y, z, w; };
struct int2 { int x, y; }; struct int3 { int x, y, z; }; struct int4 { int x, y, z, w; };
struct float2 { float x, y; }; struct float3 { float x, y, z; }; struct float4 { float x, y, z, w; };
__host__ __device__ inline float2 make_float2(float x, float y) { return {x, y}; }
__host__ __device__ inline float3 make_float3(float x, float y, float z) { return {x, y, z}; }
__host__ __device__ inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
__host__ __device__ inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
__host__ __device__ inline int2 make_int2(int x, int y) { return {x, y}; }

typedef int cudaError_t; enum { cudaSuccess = 0 };
typedef struct CUevent_st* cudaEvent_t; typedef struct CUstream_st* cudaStream_t;
typedef struct cudaGraphicsResource* cudaGraphicsResource_t;
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice, cudaMemcpyDefault };
struct cudaDeviceProp { char name[256]; size_t totalGlobalMem; int major, minor, multiProcessorCount; };
cudaError_t cudaMalloc(void** p, size_t n); cudaError_t cudaFree(void* p);
cudaError_t cudaMallocHost(void** p, size_t n); cudaError_t cudaFreeHost(void* p);
cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind k);
cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t st = 0);
cudaError_t cudaMemset(void* d, int v, size_t n);
cudaError_t cudaDeviceSynchronize(); cudaError_t cudaGetLastError(); cudaError_t cudaPeekAtLastError();
const char* cudaGetErrorString(cudaError_t e);
cudaError_t cudaGetDeviceCount(int* c); cudaError_t cudaSetDevice(int d); cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int d);
cudaError_t cudaEventCreate(cudaEvent_t* e); cudaError_t cudaEventDestroy(cudaEvent_t e);
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = 0); cudaError_t cudaEventSynchronize(cudaEvent_t e);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b);
cudaError_t cudaMemGetInfo(size_t* f, size_t* t);
template <class T> cudaError_t cudaOccupancyMaxPotentialBlockSize(int* g, int* b, T func, size_t smem = 0, int lim = 0);
template <class T> cudaError_t cudaMalloc(T** p, size_t n) { return cudaMalloc((void**)p, n); }
cudaError_t cudaProfilerStart(); cudaError_t cudaProfilerStop();
template <class T> cudaError_t cudaMemcpyToSymbol(const T& sym, const void* s, size_t n, size_t off = 0, cudaMemcpyKind k = cudaMemcpyHostToDevice);
template <class T> cudaError_t cudaMemcpyToSymbolAsync(const T& sym, const void* s, size_t n, size_t off = 0, cudaMemcpyKind k = cudaMemcpyHostToDevice, cudaStream_t st = 0);
extern "C" int cudaConfigureCall(dim3 g, dim3 b, size_t smem = 0, cudaStream_t s = 0);
extern "C" unsigned __cudaPushCallConfiguration(dim3 g, dim3 b, size_t smem = 0, void* s = 0);

__device__ float __expf(float); __device__ float __logf(float); __device__ float __fsqrt_rn(float);
__device__ void __sincosf(float, float*, float*); __device__ int __float2int_rn(float); __device__ int __float2int_rd(float);
__device__ int __ffs(int); __device__ float __fadd_rd(float, float);
__device__ float __fdividef(float, float); __device__ float __powf(float, float);
__device__ float __fmaf_rn(float, float, float); __device__ float __fmul_rn(float, float);
__device__ float __fadd_rn(float, float); __device__ float __fsub_rn(float, float);
__device__ unsigned long long atomicMin(unsigned long long*, unsigned long long);
__device__ unsigned long long atomicCAS(unsigned long long*, unsigned long long, unsigned long long);
__device__ unsigned atomicAdd(unsigned*, unsigned); __device__ int atomicAdd(int*, int); __device__ float atomicAdd(float*, float);
__device__ unsigned long long atomicAdd(unsigned long long*, unsigned long long);
__device__ unsigned atomicMax(unsigned*, unsigned); __device__ int atomicMax(int*, int); __device__ unsigned atomicOr(unsigned*, unsigned);
__device__ unsigned __ballot_sync(unsigned, int); __device__ int __popc(unsigned); __device__ int __clz(int);
__device__ void __syncthreads(); __device__ void __syncwarp(unsigned m = 0xffffffff);
__device__ unsigned __shfl_sync(unsigned, unsigned, int, int w = 32);
__device__ int __shfl_sync(unsigned, int, int, int w = 32); __device__ float __shfl_sync(unsigned, float, int, int w = 32);
__device__ unsigned __shfl_up_sync(unsigned, unsigned, unsigned, int w = 32); __device__ int __shfl_up_sync(unsigned, int, unsigned, int w = 32);
__device__ float __shfl_up_sync(unsigned, float, unsigned, int w = 32);
__device__ float __uint_as_float(unsigned); __device__ unsigned __float_as_uint(float);
__device__ int __float_as_int(float); __device__ float __int_as_float(int);
