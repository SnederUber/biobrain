#pragma once
#include <cstddef>
typedef int cudaError_t;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorUnknown = 1;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
struct CUstream_st;
typedef CUstream_st* cudaStream_t;
struct uint3 { unsigned int x, y, z; };
struct dim3 { unsigned int x, y, z; };
inline cudaError_t cudaMalloc(void** p, size_t) { if (p) *p = nullptr; return 0; }
inline cudaError_t cudaFree(void*) { return 0; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return 0; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { if (s) *s = nullptr; return 0; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return 0; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return 0; }
inline cudaError_t cudaGetDeviceCount(int* c) { if (c) *c = 0; return 0; }
inline cudaError_t cudaSetDevice(int) { return 0; }
inline cudaError_t cudaGetLastError() { return 0; }
inline const char* cudaGetErrorString(cudaError_t) { return ""; }
#define __global__
#define __device__
#define __host__
#define __forceinline__
extern uint3 threadIdx, blockIdx, blockDim, gridDim;
inline float atomicAdd(float* p, float v) { *p += v; return *p; }
inline unsigned int atomicAdd(unsigned int* p, unsigned int v) { *p += v; return *p; }
inline unsigned int atomicMax(unsigned int* p, unsigned int v) { if (v > *p) *p = v; return *p; }
inline unsigned int atomicCAS(unsigned int* p, unsigned int c, unsigned int v) { if (*p == c) { *p = v; return c; } return *p; }
inline unsigned int __float_as_uint(float f) { union { float f; unsigned int u; } u; u.f = f; return u.u; }
