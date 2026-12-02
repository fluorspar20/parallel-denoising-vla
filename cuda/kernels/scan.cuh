// Picard prefix sum (scan) over the denoising-step axis.
//
// One Picard round evaluates the velocities of a window of W states in one
// batched network call, then rebuilds the states from the window's first
// (already final) state x_s with a running sum (reference/picard.py, step 3):
//
//     out[k][i] = x_s[i] + dt * (v[0][i] + v[1][i] + ... + v[k][i]),   k = 0 .. W-1
//
// so out[k] is the new guess for state x_{s+k+1}.
//   x_s [n]      window start state (n = H*A = 1600 numbers for our model)
//   v   [W, n]   the window's velocities, row k = step s+k (as forward() writes them)
//   out [W, n]   must not overlap x_s or v
//
// The scan runs along the SHORT axis (W <= 16 steps) and is independent for
// each of the n columns. Two kernels:
//
//   scan_steps       one thread per column walks down its W values in a
//                    serial loop. W adds per thread, every load and store
//                    coalesced (a warp touches 32 neighbouring floats of one
//                    row). This is the right design for W <= 16 and is the
//                    one the Picard sampler uses.
//   scan_steps_hs    Hillis-Steele parallel scan along the step axis: a block
//                    of 32 columns x W steps, one thread per value, log2(W)
//                    rounds of "add the value `offset` rows above" in shared
//                    memory. The textbook parallel scan; kept for comparison
//                    (it does W*log2(W) adds instead of W, and synchronises).
//
// Both accumulate in fp32 in a different order from the sequential sampler's
// x <- x + dt*v, so they match it to fp32 rounding, not bitwise.
#pragma once

#include "common.cuh"

// ---------------------------------------------------------------------------
// Version 1: serial scan per column. The one we use.
// ---------------------------------------------------------------------------
__global__ void scan_steps_kernel(const float* __restrict__ x_s, const float* __restrict__ v,
                                  float dt, float* __restrict__ out, int W, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // my column
    if (i >= n) return;
    const float x0 = x_s[i];
    float acc = 0.f;                                       // running sum of velocities
    for (int k = 0; k < W; ++k) {
        acc += v[size_t(k) * n + i];
        out[size_t(k) * n + i] = x0 + dt * acc;            // same order as x_s + dt*cumsum(v)
    }
}

inline void scan_steps(const float* x_s, const float* v, float dt, float* out, int W, int n,
                       cudaStream_t stream = 0) {
    constexpr int kThreads = 256;
    scan_steps_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(x_s, v, dt, out,
                                                                               W, n);
    CUDA_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// Version 2: Hillis-Steele scan along the step axis.
// Block = 32 columns (threadIdx.x) x W steps (threadIdx.y), W <= 32.
// A warp is one step-row of 32 neighbouring columns, so global loads/stores
// are coalesced and tile[k][0..31] reads hit 32 different shared-memory banks.
//
//   offset 1: row k += row k-1      -> each row holds the sum of 2 values
//   offset 2: row k += row k-2      -> sums of 4
//   offset 4: ...                   -> after ceil(log2 W) rounds, row k = v[0] + ... + v[k]
//
// Each round reads the old value `offset` rows up, waits for every thread to
// finish reading (__syncthreads), then writes, and waits again, so no thread
// reads a value that was already updated in the same round.
// ---------------------------------------------------------------------------
constexpr int kScanMaxW = 32;

__global__ void scan_steps_hs_kernel(const float* __restrict__ x_s, const float* __restrict__ v,
                                     float dt, float* __restrict__ out, int W, int n) {
    __shared__ float tile[kScanMaxW][32];
    const int cx = threadIdx.x;                            // column within the block
    const int k = threadIdx.y;                             // step
    const int i = blockIdx.x * 32 + cx;                    // global column
    const bool in = i < n;

    float val = in ? v[size_t(k) * n + i] : 0.f;
    tile[k][cx] = val;
    __syncthreads();
    for (int offset = 1; offset < W; offset <<= 1) {
        const float add = k >= offset ? tile[k - offset][cx] : 0.f;
        __syncthreads();                                   // all reads of this round done
        val += add;
        tile[k][cx] = val;
        __syncthreads();                                   // all writes of this round done
    }
    if (in) out[size_t(k) * n + i] = x_s[i] + dt * val;
}

inline void scan_steps_hs(const float* x_s, const float* v, float dt, float* out, int W, int n,
                          cudaStream_t stream = 0) {
    if (W < 1 || W > kScanMaxW) {
        std::fprintf(stderr, "scan_steps_hs: W=%d outside 1..%d\n", W, kScanMaxW);
        std::exit(1);
    }
    const dim3 block(32, W);
    scan_steps_hs_kernel<<<(n + 31) / 32, block, 0, stream>>>(x_s, v, dt, out, W, n);
    CUDA_CHECK_LAUNCH();
}
