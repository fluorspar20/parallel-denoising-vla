// Fused Picard update: scan + in-place state update + convergence check +
// window advance, in ONE kernel launch (reference/picard.py, steps 3-5).
//
// The separate kernels (scan.cuh, converge.cuh) need a scan launch, a
// reduction launch, a copy of the new states into the trajectory, and a trip
// to the CPU to find the first unconverged state. At our size (n = 1600) each
// launch is ~2 us of mostly fixed cost, so this kernel does all of it at once:
//
//   x_k^new  = x_s + dt * (v_0 + ... + v_{k-1})           k = s+1 .. s+W   (scan)
//   err[j]   = max_i |x_{s+1+j}^new - x_{s+1+j}^old| / scale              (reduction)
//   x_{s+1..s+W} <- new values                                           (in place)
//   advance  = min(first j with err[j] > tol, plus 1;  W)                 (frontier)
//
// so the next window starts at s + advance. Picard accepts x_{s+1} .. x_{s+j}
// when err stays <= tol for them, and x_{s+j+1} (the first that moved) too,
// because all ITS inputs were final; if nothing moved, all W states are final.
//
// Layout: x points at x_s inside the trajectory, so x[0..n) = x_s and
// x[(k+1)*n ..) = x_{s+k+1}; v [W, n] are the window's velocities.
//
// One block does the whole window: n = 1600 is ~2 columns per thread with
// 1024 threads, so one block is plenty, and it needs no atomics, no memset
// and no second launch. Thread t owns columns t, t + 1024, ... for all W
// steps; its running sums live in shared memory (n floats), each touched only
// by its owner, so they need no synchronisation. For each step the block
// reduces the max change with block_reduce_max (warp shuffles).
//
// Difference from the PyTorch reference: a NaN change counts as +inf, so it is
// never accepted (torch's `err > tol` is False for NaN, which would accept it).
#pragma once

#include <algorithm>
#include <cmath>

#include "common.cuh"
#include "kernels/converge.cuh"
#include "kernels/reduce.cuh"

constexpr int kPicardThreads = 1024;
// n floats of running sums in shared memory: 32 KB, well under the 48 KB
// default (block_reduce_max adds its own 128 bytes). Our model and pi0: n = 1600.
constexpr int kPicardMaxN = 8192;

__global__ void picard_update_kernel(float* __restrict__ x, const float* __restrict__ v,
                                     float dt, int W, int n, const float* __restrict__ scale,
                                     float tol, float* __restrict__ err,
                                     int* __restrict__ advance) {
    extern __shared__ float acc[];                   // running sum of velocities per column
    for (int i = threadIdx.x; i < n; i += blockDim.x) acc[i] = 0.f;
    const float s_err = *scale;                      // err = max change / scale, like torch
    int first_bad = W;                               // first j with err[j] > tol (W = none)

    for (int k = 0; k < W; ++k) {
        float* xk = x + size_t(k + 1) * n;           // state x_{s+k+1}
        const float* vk = v + size_t(k) * n;
        float m = 0.f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float a = acc[i] + vk[i];
            acc[i] = a;
            const float nw = x[i] + dt * a;          // x[i] = x_s[i], never written here
            m = fmaxf(m, abs_diff_or_inf(nw, xk[i]));
            xk[i] = nw;
        }
        const float e = block_reduce_max(m) / s_err;  // every thread gets the same e
        if (first_bad == W && e > tol) first_bad = k;
        if (threadIdx.x == 0) err[k] = e;
    }
    if (threadIdx.x == 0) *advance = min(first_bad + 1, W);
}

// x: trajectory pointer at x_s; v: [W, n]; scale: device float (vector_std);
// err: [W] device floats; advance: one device int. All on `stream`.
inline void picard_update(float* x, const float* v, float dt, int W, int n, const float* scale,
                          float tol, float* err, int* advance, cudaStream_t stream = 0) {
    if (n > kPicardMaxN) {
        std::fprintf(stderr, "picard_update: n=%d > %d (shared-memory running sums)\n", n,
                     kPicardMaxN);
        std::exit(1);
    }
    picard_update_kernel<<<1, kPicardThreads, n * sizeof(float), stream>>>(x, v, dt, W, n, scale,
                                                                          tol, err, advance);
    CUDA_CHECK_LAUNCH();
}

// Copy-init guess (reference/picard.py step 1): dst[r] = src for r = 0..rows-1,
// i.e. x_{filled+1} .. x_e <- x_filled, in one launch instead of `rows` copies.
// src and dst must not overlap (src is the row just before dst in the sampler).
__global__ void broadcast_row_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                     int rows, int n) {
    const size_t total = size_t(rows) * n;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride)
        dst[i] = src[i % n];
}

inline void broadcast_row(const float* src, float* dst, int rows, int n, cudaStream_t stream = 0) {
    if (rows <= 0) return;
    constexpr int kThreads = 256;
    const int blocks = int(std::min<size_t>((size_t(rows) * n + kThreads - 1) / kThreads, 1024));
    broadcast_row_kernel<<<blocks, kThreads, 0, stream>>>(src, dst, rows, n);
    CUDA_CHECK_LAUNCH();
}
