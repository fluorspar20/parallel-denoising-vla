// Picard convergence check: parallel reductions (reference/picard.py, step 4).
//
// After the scan has produced new guesses for the window's states, Picard
// measures how much each state moved since the previous round:
//
//     err[k] = max_i |new[k][i] - old[k][i]| / scale,    k = 0 .. W-1
//
// and accepts the window's states up to the first k with err[k] > tol.
// scale is the standard deviation of the starting noise x_0, computed once
// per action chunk (torch's x0.std(), i.e. with the unbiased n-1 divisor).
//
//   vector_std         scale = std(x) of one vector, one block, written to
//                      device memory so the sampler never waits for the CPU
//   step_max_change    err[k] for W steps: one block per step, each thread
//                      takes a strided share of the n values, then
//                      block_reduce_max (warp shuffles, kernels/reduce.cuh)
//
// NaN: fmaxf would silently drop a NaN, which would make a broken state look
// converged. A NaN difference counts as +inf instead, so it never converges.
#pragma once

#include <cmath>

#include "common.cuh"
#include "kernels/reduce.cuh"

constexpr int kConvergeThreads = 256;   // multiple of 32, as block_reduce_* requires

// ---------------------------------------------------------------------------
// scale = sqrt( sum_i (x[i] - mean)^2 / (n - 1) ), one block of threads.
// Two passes over x (mean, then squared deviations): more accurate than
// sum(x^2) - n*mean^2, and x (1600 floats) stays in L1/L2 between them.
// ---------------------------------------------------------------------------
__global__ void vector_std_kernel(const float* __restrict__ x, int n, float* __restrict__ out) {
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += x[i];
    const float mean = block_reduce_sum(sum) / n;
    float sq = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float dev = x[i] - mean;
        sq += dev * dev;
    }
    const float total = block_reduce_sum(sq);
    if (threadIdx.x == 0) *out = n > 1 ? sqrtf(total / (n - 1)) : 0.f;
}

inline void vector_std(const float* x, int n, float* out, cudaStream_t stream = 0) {
    vector_std_kernel<<<1, 1024, 0, stream>>>(x, n, out);
    CUDA_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// err[k] = max_i |a[k][i] - b[k][i]| / *scale. Grid = W blocks (block k = step k).
// Consecutive threads read consecutive i, so every load is coalesced.
// ---------------------------------------------------------------------------
__device__ inline float abs_diff_or_inf(float a, float b) {
    const float d = fabsf(a - b);
    return isnan(d) ? INFINITY : d;
}

__global__ void step_max_change_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                       int n, const float* __restrict__ scale,
                                       float* __restrict__ err) {
    const int k = blockIdx.x;
    const float* ak = a + size_t(k) * n;
    const float* bk = b + size_t(k) * n;
    float m = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, abs_diff_or_inf(ak[i], bk[i]));
    m = block_reduce_max(m);
    if (threadIdx.x == 0) err[k] = m / *scale;
}

inline void step_max_change(const float* a, const float* b, int W, int n, const float* scale,
                            float* err, cudaStream_t stream = 0) {
    step_max_change_kernel<<<W, kConvergeThreads, 0, stream>>>(a, b, n, scale, err);
    CUDA_CHECK_LAUNCH();
}
