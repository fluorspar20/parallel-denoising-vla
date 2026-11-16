// RMSNorm (Gemma style), row-wise over the last dimension:
//     y[r][i] = x[r][i] / sqrt(mean_i(x[r][i]^2) + eps) * (1 + w[i])
// x, y: [rows, D] row-major.  w: [D].
//
// One thread block per row. Each thread handles D / blockDim.x elements
// (2 for D = 512 with 256 threads), then the block reduces the sum of squares.
#pragma once

#include "common.cuh"
#include "kernels/convert.cuh"
#include "kernels/reduce.cuh"

constexpr int kNormThreads = 256;

// ---------------------------------------------------------------------------
// Version 1: classic shared-memory tree reduction (the textbook version).
// ---------------------------------------------------------------------------
template <int THREADS>
__global__ void rmsnorm_smem_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                    float* __restrict__ y, int D, float eps) {
    static_assert((THREADS & (THREADS - 1)) == 0, "THREADS must be a power of two");
    __shared__ float partial[THREADS];

    const float* xr = x + size_t(blockIdx.x) * D;   // this block's row
    float* yr = y + size_t(blockIdx.x) * D;
    const int tid = threadIdx.x;

    // Step 0: each thread sums the squares of its own elements (strided loop,
    // so neighbouring threads read neighbouring addresses = coalesced).
    float sum = 0.f;
    for (int i = tid; i < D; i += THREADS) {
        const float v = xr[i];
        sum += v * v;
    }
    partial[tid] = sum;
    __syncthreads();

    // Tree: each step, the lower half adds in the upper half. log2(THREADS) steps.
    for (int s = THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) partial[tid] += partial[tid + s];
        __syncthreads();
    }

    // partial[0] is now the row's sum of squares; every thread reads it.
    const float inv_rms = rsqrtf(partial[0] / D + eps);
    for (int i = tid; i < D; i += THREADS) {
        yr[i] = xr[i] * inv_rms * (1.f + w[i]);
    }
}

inline void rmsnorm_smem(const float* x, const float* w, float* y, int rows, int D, float eps,
                         cudaStream_t stream = 0) {
    rmsnorm_smem_kernel<kNormThreads><<<rows, kNormThreads, 0, stream>>>(x, w, y, D, eps);
    CUDA_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// Version 2: warp-shuffle reduction via block_reduce_sum. The one we use.
// ---------------------------------------------------------------------------
// OutT = float, or __nv_bfloat16 when the next step is a bf16 GEMM (the math is
// still fp32; only the final store rounds to bf16, so no separate convert kernel).
template <class OutT>
__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                               OutT* __restrict__ y, int D, float eps) {
    const float* xr = x + size_t(blockIdx.x) * D;
    OutT* yr = y + size_t(blockIdx.x) * D;

    float sum = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    sum = block_reduce_sum(sum);

    const float inv_rms = rsqrtf(sum / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        store_as(yr + i, xr[i] * inv_rms * (1.f + w[i]));
    }
}

inline void rmsnorm(const float* x, const float* w, float* y, int rows, int D, float eps,
                    cudaStream_t stream = 0) {
    rmsnorm_kernel<float><<<rows, kNormThreads, 0, stream>>>(x, w, y, D, eps);
    CUDA_CHECK_LAUNCH();
}

inline void rmsnorm(const float* x, const float* w, __nv_bfloat16* y, int rows, int D, float eps,
                    cudaStream_t stream = 0) {
    rmsnorm_kernel<__nv_bfloat16><<<rows, kNormThreads, 0, stream>>>(x, w, y, D, eps);
    CUDA_CHECK_LAUNCH();
}
