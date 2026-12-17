#pragma once
#include "cuda_runtime.h"
struct nv_bfloat16 {
	unsigned short x;
	__host__ __device__ nv_bfloat16() : x(0) {}
	__host__ __device__ nv_bfloat16(float f);
	__host__ __device__ operator float() const;
};
