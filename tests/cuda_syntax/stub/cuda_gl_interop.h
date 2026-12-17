#pragma once
#include "cuda_runtime.h"
typedef unsigned int GLuint;
cudaError_t cudaGraphicsGLRegisterBuffer(cudaGraphicsResource_t*, GLuint, unsigned);
cudaError_t cudaGraphicsMapResources(int, cudaGraphicsResource_t*, cudaStream_t s=0);
cudaError_t cudaGraphicsUnmapResources(int, cudaGraphicsResource_t*, cudaStream_t s=0);
cudaError_t cudaGraphicsResourceGetMappedPointer(void**, size_t*, cudaGraphicsResource_t);
enum { cudaGraphicsMapFlagsWriteDiscard = 2 };
