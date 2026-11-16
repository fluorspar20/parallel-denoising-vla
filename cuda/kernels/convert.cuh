// Convert fp32 arrays to 16-bit formats on the GPU.
//   fp16 (__half):          1 sign, 5 exponent, 10 mantissa bits. ~3 digits, max ~65504.
//   bf16 (__nv_bfloat16):   1 sign, 8 exponent,  7 mantissa bits. ~2 digits, fp32's range.
#pragma once

#include <algorithm>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common.cuh"

// store_as: write a float as type T (overloads; used by kernels templated on output type).
__device__ inline void store_as(float* p, float x) { *p = x; }
__device__ inline void store_as(__half* p, float x) { *p = __float2half(x); }
__device__ inline void store_as(__nv_bfloat16* p, float x) { *p = __float2bfloat16(x); }

template <class T>
__global__ void convert_kernel(const float* __restrict__ in, T* __restrict__ out, size_t n) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        store_as(out + i, in[i]);   // rounds to nearest representable value
    }
}

template <class T>
inline void convert(const float* in, T* out, size_t n, cudaStream_t stream = 0) {
    // Enough blocks for one element per thread, capped at 1024 (the loop covers the rest).
    const int blocks = int(std::min<size_t>(1024, (n + 255) / 256));
    convert_kernel<T><<<blocks, 256, 0, stream>>>(in, out, n);
    CUDA_CHECK_LAUNCH();
}
