// Rotary position embedding (RoPE), "split-half" form, applied IN PLACE.
//
// Each head vector of length HD is split into two halves. Element j of the
// first half and element j of the second half form a 2-D point, which is
// rotated by the angle for (token position, frequency j):
//     a = x[j], b = x[j + HD/2]
//     x[j]        = a * cos - b * sin
//     x[j + HD/2] = b * cos + a * sin
// cos/sin come from precomputed tables [H, HD/2] (row = position within the
// action chunk), exported by reference/export.py so both sides use identical values.
//
// Batched Picard steps: x has W*H rows (W steps of H tokens each). Every step
// puts its tokens at the same positions, so row r uses table row r % H.
//
// One thread per (row, head, j) pair: it reads 2 values and writes 2 values.
// No thread touches another's elements, so in-place is safe and no
// synchronisation is needed. Consecutive threads have consecutive j, so a warp
// reads 32 neighbouring floats from each half (coalesced).
#pragma once

#include "common.cuh"

constexpr int kRopeThreads = 256;

__device__ __forceinline__ void rope_rotate(float* v, const float* cos_row,
                                            const float* sin_row, int j, int half) {
    const float a = v[j], b = v[j + half];
    const float c = cos_row[j], s = sin_row[j];
    v[j] = a * c - b * s;
    v[j + half] = b * c + a * s;
}

// ---------------------------------------------------------------------------
// One tensor: x [rows, heads, HD]. Used once for q (heads = NH), once for k (heads = 1).
// ---------------------------------------------------------------------------
__global__ void rope_kernel(float* __restrict__ x, const float* __restrict__ cos_t,
                            const float* __restrict__ sin_t, int rows, int heads, int HD,
                            int H) {
    const int half = HD / 2;
    const long long total = (long long)rows * heads * half;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int j = int(idx % half);                 // which pair inside the head
    const long long vec = idx / half;              // which (row, head) vector
    const int row = int(vec / heads);
    const int pos = row % H;                       // position inside the action chunk
    rope_rotate(x + vec * HD, cos_t + size_t(pos) * half, sin_t + size_t(pos) * half, j, half);
}

inline void rope(float* x, const float* cos_t, const float* sin_t, int rows, int heads, int HD,
                 int H, cudaStream_t stream = 0) {
    const long long total = (long long)rows * heads * (HD / 2);
    const int blocks = int((total + kRopeThreads - 1) / kRopeThreads);
    rope_kernel<<<blocks, kRopeThreads, 0, stream>>>(x, cos_t, sin_t, rows, heads, HD, H);
    CUDA_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// Fused: q [rows, NH, HD] and k [rows, HD] in ONE launch. Think of each row as
// having NH + 1 heads, where "head" NH is k. Same work as two rope() calls,
// one launch fewer.
// ---------------------------------------------------------------------------
//
// ldq / ldk = row strides (floats from one token's q/k to the next token's).
// Plain buffers: ldq = NH*HD, ldk = HD. Fused qkv GEMM output [rows, NH*HD + 2*HD]:
// q = qkv, k = qkv + NH*HD, ldq = ldk = NH*HD + 2*HD (rope_qk_ld below).
__global__ void rope_qk_kernel(float* __restrict__ q, float* __restrict__ k,
                               const float* __restrict__ cos_t, const float* __restrict__ sin_t,
                               int rows, int NH, int HD, int H, int ldq, int ldk) {
    const int half = HD / 2;
    const long long total = (long long)rows * (NH + 1) * half;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int j = int(idx % half);
    const long long t = idx / half;
    const int head = int(t % (NH + 1));
    const int row = int(t / (NH + 1));
    const int pos = row % H;

    float* v = (head < NH) ? q + size_t(row) * ldq + size_t(head) * HD   // a query head
                           : k + size_t(row) * ldk;                       // the shared key
    rope_rotate(v, cos_t + size_t(pos) * half, sin_t + size_t(pos) * half, j, half);
}

inline void rope_qk_ld(float* q, int ldq, float* k, int ldk, const float* cos_t,
                       const float* sin_t, int rows, int NH, int HD, int H,
                       cudaStream_t stream = 0) {
    const long long total = (long long)rows * (NH + 1) * (HD / 2);
    const int blocks = int((total + kRopeThreads - 1) / kRopeThreads);
    rope_qk_kernel<<<blocks, kRopeThreads, 0, stream>>>(q, k, cos_t, sin_t, rows, NH, HD, H, ldq,
                                                        ldk);
    CUDA_CHECK_LAUNCH();
}

// Contiguous q [rows, NH, HD] and k [rows, HD].
inline void rope_qk(float* q, float* k, const float* cos_t, const float* sin_t, int rows, int NH,
                    int HD, int H, cudaStream_t stream = 0) {
    rope_qk_ld(q, NH * HD, k, HD, cos_t, sin_t, rows, NH, HD, H, stream);
}
