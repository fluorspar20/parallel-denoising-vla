// Convert fp32 arrays to 16-bit formats on the GPU.
//   fp16 (__half):          1 sign, 5 exponent, 10 mantissa bits. ~3 digits, max ~65504.
//   bf16 (__nv_bfloat16):   1 sign, 8 exponent,  7 mantissa bits. ~2 digits, fp32's range.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common.cuh"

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
inline void convert(const float* in, T* out, size_t n) {
    convert_kernel<T><<<1024, 256>>>(in, out, n);
    CUDA_CHECK_LAUNCH();
}
