// Parallel reduction building blocks (sum across threads), reused by RMSNorm,
// softmax (attention) and the Picard convergence check.
#pragma once

#include <cmath>

#include "common.cuh"

// Sum `v` across the 32 threads of a warp. After the call, lane 0 holds the total.
//
// __shfl_down_sync(mask, v, offset): each lane reads `v` from the lane `offset`
// above it, straight from that lane's registers (no shared memory, no barrier).
//   offset 16: lane i += lane i+16   -> lanes 0..15 hold sums of 2 values
//   offset  8: lane i += lane i+8    -> lanes 0..7  hold sums of 4
//   ... 4, 2, 1                      -> lane 0 holds the sum of all 32
// The mask 0xffffffff says all 32 lanes take part, so blockDim.x must be a
// multiple of 32 wherever this is used.
__device__ inline float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Like warp_reduce_sum, but EVERY lane ends up with the total (butterfly
// pattern: lane i swaps with lane i^16, i^8, ... so no lane is left out).
__device__ inline float warp_allreduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

// Max across the warp; every lane gets it (butterfly, like warp_allreduce_sum).
__device__ inline float warp_allreduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

// Max across the warp; lane 0 holds the result.
__device__ inline float warp_reduce_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

// Max across the block; every thread gets it. Same rules as block_reduce_sum.
__device__ inline float block_reduce_max(float v) {
    __shared__ float warp_maxes[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    v = warp_reduce_max(v);
    if (lane == 0) warp_maxes[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < num_warps) ? warp_maxes[lane] : -INFINITY;
        v = warp_reduce_max(v);
        if (lane == 0) warp_maxes[0] = v;
    }
    __syncthreads();
    v = warp_maxes[0];
    __syncthreads();
    return v;
}

// Sum `v` across all threads of the block; every thread gets the total.
// Requires blockDim.x to be a multiple of 32 (and <= 1024). Every thread of the
// block must call it (it contains __syncthreads).
__device__ inline float block_reduce_sum(float v) {
    __shared__ float warp_sums[32];               // one slot per warp (max 32 warps)
    const int lane = threadIdx.x & 31;            // position within the warp
    const int warp = threadIdx.x >> 5;            // which warp
    const int num_warps = blockDim.x >> 5;

    v = warp_reduce_sum(v);                       // 1. each warp reduces its 32 values
    if (lane == 0) warp_sums[warp] = v;           // 2. warp leaders publish their totals
    __syncthreads();

    if (warp == 0) {                              // 3. warp 0 reduces the warp totals
        v = (lane < num_warps) ? warp_sums[lane] : 0.f;
        v = warp_reduce_sum(v);
        if (lane == 0) warp_sums[0] = v;
    }
    __syncthreads();
    v = warp_sums[0];                             // 4. everyone reads the result
    __syncthreads();                              // so a later call can reuse warp_sums safely
    return v;
}
