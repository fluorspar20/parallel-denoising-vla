// Multi-query attention (MQA) for the action expert, with W Picard steps stacked.
//
// Shapes (row-major, fp32):
//   q  [W*H, NH, HD]   queries, already roped        (NH heads per token)
//   k  [W*H, HD]       keys of the action tokens, roped (ONE head, shared by all NH)
//   v  [W*H, HD]       values of the action tokens
//   pk [P, HD], pv [P, HD]   this layer's prefix keys/values (same for every step)
//   o  [W*H, NH, HD]   output (same layout as q)
//
// For a query in step s (row r, s = r / H), the keys are
//   prefix keys 0..P-1   followed by   k[s*H .. s*H + H-1]       (S = P + H keys)
// i.e. a token sees the prefix and the action tokens of ITS OWN step only.
// No mask inside a step (every action token sees all H action tokens).
//
//   o = softmax(q . K^T / sqrt(HD)) . V
//
// Two kernels:
//   attention_naive  one block per (row, head). Scores for all S keys go to
//                    shared memory, then a block max, exp, block sum, weighted
//                    sum of V. Easy to follow; reads K and V from global memory
//                    once per (row, head), i.e. NH times more than necessary.
//   attention_flash  one warp per (row, head), 8 warps per block, all from the
//                    same step. The block loads K/V tiles into shared memory
//                    ONCE and all 8 warps reuse them (that's the MQA saving).
//                    Uses "online softmax": a running max and running sum, so
//                    it never stores all S scores and works for any S.
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "common.cuh"
#include "kernels/reduce.cuh"

// Key t (0..S-1) for a query in step `step`: prefix first, then the step's own action keys.
__device__ __forceinline__ const float* key_row(const float* k, const float* pk, int t, int step,
                                                int H, int P, int HD) {
    return t < P ? pk + size_t(t) * HD : k + (size_t(step) * H + (t - P)) * HD;
}

// ---------------------------------------------------------------------------
// Version 1: naive. Grid = W*H*NH blocks. Dynamic shared memory: (S + HD) floats.
// ---------------------------------------------------------------------------
constexpr int kAttnNaiveThreads = 128;

__global__ void attention_naive_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                       const float* __restrict__ v, const float* __restrict__ pk,
                                       const float* __restrict__ pv, float* __restrict__ o, int H,
                                       int NH, int HD, int P, float scale) {
    extern __shared__ float smem[];
    const int S = P + H;
    float* scores = smem;          // [S]
    float* qs = smem + S;          // [HD]

    const int row = blockIdx.x / NH, head = blockIdx.x % NH;
    const int step = row / H;
    const size_t qoff = (size_t(row) * NH + head) * HD;
    const int tid = threadIdx.x;

    for (int d = tid; d < HD; d += blockDim.x) qs[d] = q[qoff + d];
    __syncthreads();

    // 1. scores: each thread takes keys tid, tid+128, ... and does a full dot product.
    float local_max = -INFINITY;
    for (int t = tid; t < S; t += blockDim.x) {
        const float* kr = key_row(k, pk, t, step, H, P, HD);
        float dot = 0.f;
        for (int d = 0; d < HD; ++d) dot += qs[d] * kr[d];
        scores[t] = dot * scale;
        local_max = fmaxf(local_max, scores[t]);
    }
    // 2. softmax: subtract the max first so expf never overflows.
    const float mx = block_reduce_max(local_max);
    float local_sum = 0.f;
    for (int t = tid; t < S; t += blockDim.x) {
        scores[t] = expf(scores[t] - mx);
        local_sum += scores[t];
    }
    const float inv_sum = 1.f / block_reduce_sum(local_sum);   // also a barrier: scores complete

    // 3. output: each thread owns output dims d, tid+128, ... and sums over all keys.
    for (int d = tid; d < HD; d += blockDim.x) {
        float acc = 0.f;
        for (int t = 0; t < S; ++t) {
            acc += scores[t] * key_row(v, pv, t, step, H, P, HD)[d];
        }
        o[qoff + d] = acc * inv_sum;
    }
}

inline void attention_naive(const float* q, const float* k, const float* v, const float* pk,
                            const float* pv, float* o, int W, int H, int NH, int HD, int P,
                            cudaStream_t stream = 0) {
    const size_t smem = size_t(P + H + HD) * sizeof(float);
    const float scale = 1.f / std::sqrt(float(HD));
    attention_naive_kernel<<<W * H * NH, kAttnNaiveThreads, smem, stream>>>(q, k, v, pk, pv, o, H,
                                                                          NH, HD, P, scale);
    CUDA_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// Version 2: flash-style, one warp per query vector.
// Grid = (ceil(H*NH / 8), W): blockIdx.y is the step, so a block's 8 queries
// always share the same keys. Each lane keeps DPL = ceil(HD/32) dims of q and of
// the output accumulator in registers (lane owns dims lane, lane+32, ...).
// ---------------------------------------------------------------------------
constexpr int kAttnWarps = 8;
constexpr int kAttnTile = 16;     // keys per shared-memory tile (16*256*4*2 = 32 KB at HD=256)

template <int DPL>
__global__ void attention_flash_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                       const float* __restrict__ v, const float* __restrict__ pk,
                                       const float* __restrict__ pv, float* __restrict__ o, int H,
                                       int NH, int HD, int P, float scale) {
    extern __shared__ float smem[];
    float* Ks = smem;                       // [kAttnTile][HD]
    float* Vs = smem + kAttnTile * HD;      // [kAttnTile][HD]

    const int S = P + H;
    const int step = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qi = blockIdx.x * kAttnWarps + warp;        // query index inside this step
    const bool active = qi < H * NH;                      // last block may have spare warps
    const int row = step * H + qi / NH, head = qi % NH;
    const size_t qoff = (size_t(row) * NH + head) * HD;

    float qr[DPL], acc[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
        const int d = lane + 32 * i;
        qr[i] = (active && d < HD) ? q[qoff + d] * scale : 0.f;   // fold the scale into q
        acc[i] = 0.f;
    }
    float m = -INFINITY;   // running max of scores seen so far
    float l = 0.f;         // running sum of exp(score - m)

    for (int t0 = 0; t0 < S; t0 += kAttnTile) {
        const int n = min(kAttnTile, S - t0);
        // All 256 threads load the tile (consecutive threads -> consecutive d: coalesced).
        // Spare warps still help here, and must reach the barriers.
        __syncthreads();                                  // previous tile fully used
        for (int i = threadIdx.x; i < n * HD; i += blockDim.x) {
            const int kk = i / HD, d = i % HD;
            Ks[i] = key_row(k, pk, t0 + kk, step, H, P, HD)[d];
            Vs[i] = key_row(v, pv, t0 + kk, step, H, P, HD)[d];
        }
        __syncthreads();
        if (!active) continue;

        for (int kk = 0; kk < n; ++kk) {
            float part = 0.f;
#pragma unroll
            for (int i = 0; i < DPL; ++i) {
                const int d = lane + 32 * i;
                if (d < HD) part += qr[i] * Ks[kk * HD + d];
            }
            const float s = warp_allreduce_sum(part);    // every lane gets the score

            // Online softmax: if the new score raises the max, shrink what we have so far.
            const float m_new = fmaxf(m, s);
            const float corr = expf(m - m_new);          // 1 if the max did not change
            const float p = expf(s - m_new);
            l = l * corr + p;
#pragma unroll
            for (int i = 0; i < DPL; ++i) {
                const int d = lane + 32 * i;
                acc[i] = acc[i] * corr + (d < HD ? p * Vs[kk * HD + d] : 0.f);
            }
            m = m_new;
        }
    }

    if (active) {
        const float inv_l = 1.f / l;
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
            const int d = lane + 32 * i;
            if (d < HD) o[qoff + d] = acc[i] * inv_l;
        }
    }
}

inline void attention_flash(const float* q, const float* k, const float* v, const float* pk,
                            const float* pv, float* o, int W, int H, int NH, int HD, int P,
                            cudaStream_t stream = 0) {
    const dim3 grid((H * NH + kAttnWarps - 1) / kAttnWarps, W);
    const int threads = 32 * kAttnWarps;
    const size_t smem = size_t(2) * kAttnTile * HD * sizeof(float);
    const float scale = 1.f / std::sqrt(float(HD));
    if (HD <= 32)
        attention_flash_kernel<1><<<grid, threads, smem, stream>>>(q, k, v, pk, pv, o, H, NH, HD, P, scale);
    else if (HD <= 64)
        attention_flash_kernel<2><<<grid, threads, smem, stream>>>(q, k, v, pk, pv, o, H, NH, HD, P, scale);
    else if (HD <= 128)
        attention_flash_kernel<4><<<grid, threads, smem, stream>>>(q, k, v, pk, pv, o, H, NH, HD, P, scale);
    else if (HD <= 256)
        attention_flash_kernel<8><<<grid, threads, smem, stream>>>(q, k, v, pk, pv, o, H, NH, HD, P, scale);
    else {
        std::fprintf(stderr, "attention_flash: head_dim %d > 256 not supported\n", HD);
        std::exit(1);
    }
    CUDA_CHECK_LAUNCH();
}
