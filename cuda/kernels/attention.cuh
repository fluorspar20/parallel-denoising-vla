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
// Three kernels (attention_flash2 is defined at the bottom of this file):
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

// Same, when the action keys have row stride ld (e.g. inside a fused qkv buffer).
// The prefix is always its own contiguous [P, HD] array.
__device__ __forceinline__ const float* key_row_ld(const float* k, const float* pk, int t,
                                                   int step, int H, int P, int HD, int ld) {
    return t < P ? pk + size_t(t) * HD : k + (size_t(step) * H + (t - P)) * ld;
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

// ---------------------------------------------------------------------------
// Version 3: flash2, one LANE per key.
//
// flash v1 spends 5 shuffles + 2 expf on EVERY (query, key) pair, in one long
// dependent chain. Here a warp still owns one query, but its 32 lanes score 32
// different keys at once (each lane does a full HD-long dot product), so:
//   scores:  no shuffles at all
//   softmax: one max-reduction and one rescale per tile of 32 keys, not per key
//   P.V:     lanes switch back to owning output dims; the weight of key kk is
//            broadcast from lane kk with ONE shuffle
//
// Shared memory bank conflicts: shared memory is split into 32 banks (bank =
// float index % 32). If lane i reads Ks[i][d] with row stride HD (a multiple
// of 32), all 32 lanes hit the SAME bank and are served one at a time. Padding
// each row to HD + 1 floats puts lane i on bank (i + d) % 32: all different.
// Vs is read as Vs[kk][lane + 32*j] (consecutive addresses), so it needs no pad.
//
// Shared memory: Ks [32][HD+1] + Vs [32][HD] + qs [8][HD]. At HD = 256 that is
// ~73 KB, above the 48 KB default, so the launcher opts in to more (sm_89 allows 99 KB).
// ---------------------------------------------------------------------------
constexpr int kAttn2Tile = 32;    // keys per tile = one per lane

template <int DPL>
__global__ void attention_flash2_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                        const float* __restrict__ v, const float* __restrict__ pk,
                                        const float* __restrict__ pv, float* __restrict__ o, int H,
                                        int NH, int HD, int P, float scale, int ldq, int ldkv) {
    extern __shared__ float smem[];
    const int KST = HD + 1;                          // padded K row stride
    float* Ks = smem;                                // [32][HD+1]
    float* Vs = Ks + kAttn2Tile * KST;               // [32][HD]
    float* qs = Vs + kAttn2Tile * HD;                // [8][HD]

    const int S = P + H;
    const int step = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qi = blockIdx.x * kAttnWarps + warp;
    const bool active = qi < H * NH;
    const int row = step * H + qi / NH, head = qi % NH;
    const size_t qoff = size_t(row) * ldq + size_t(head) * HD;      // input q (strided)
    const size_t ooff = (size_t(row) * NH + head) * HD;              // output o (contiguous)

    float* qw = qs + warp * HD;                      // this warp's (scaled) query
    if (active) {
        for (int d = lane; d < HD; d += 32) qw[d] = q[qoff + d] * scale;
    }
    // (made visible by the __syncthreads at the top of the first tile)

    float acc[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) acc[i] = 0.f;
    float m = -INFINITY;     // running max (same value in every lane)
    float l_lane = 0.f;      // this lane's share of the running sum

    for (int t0 = 0; t0 < S; t0 += kAttn2Tile) {
        const int n = min(kAttn2Tile, S - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < n * HD; i += blockDim.x) {
            const int kk = i / HD, d = i % HD;
            Ks[kk * KST + d] = key_row_ld(k, pk, t0 + kk, step, H, P, HD, ldkv)[d];
            Vs[kk * HD + d] = key_row_ld(v, pv, t0 + kk, step, H, P, HD, ldkv)[d];
        }
        __syncthreads();
        if (!active) continue;

        // 1. lane = key: full dot product. qw[d] is the same address for all
        //    lanes (a broadcast, free); Ks rows are padded (no conflicts).
        float s = -INFINITY;
        if (lane < n) {
            const float* kr = Ks + lane * KST;
            float dot = 0.f;
            for (int d = 0; d < HD; ++d) dot += qw[d] * kr[d];
            s = dot;
        }
        // 2. online softmax, once per tile
        const float m_new = fmaxf(m, warp_allreduce_max(s));
        const float corr = expf(m - m_new);          // 0 on the first tile (m = -inf)
        const float p = (lane < n) ? expf(s - m_new) : 0.f;
        l_lane = l_lane * corr + p;
        m = m_new;

        // 3. lane = output dim again: acc += p[kk] * V[kk]
#pragma unroll
        for (int i = 0; i < DPL; ++i) acc[i] *= corr;
        for (int kk = 0; kk < n; ++kk) {
            const float pk_w = __shfl_sync(0xffffffffu, p, kk);   // weight of key kk
#pragma unroll
            for (int i = 0; i < DPL; ++i) {
                const int d = lane + 32 * i;
                if (d < HD) acc[i] += pk_w * Vs[kk * HD + d];
            }
        }
    }

    const float l = warp_allreduce_sum(l_lane);      // all warps reach here (no barrier inside)
    if (active) {
        const float inv_l = 1.f / l;
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
            const int d = lane + 32 * i;
            if (d < HD) o[ooff + d] = acc[i] * inv_l;
        }
    }
}

template <int DPL>
static void launch_flash2(dim3 grid, int threads, size_t smem, cudaStream_t stream,
                          const float* q, const float* k, const float* v, const float* pk,
                          const float* pv, float* o, int H, int NH, int HD, int P, float scale,
                          int ldq, int ldkv) {
    static size_t opted_in = 48 * 1024;              // per template instance, set once
    if (smem > opted_in) {
        CUDA_CHECK(cudaFuncSetAttribute(attention_flash2_kernel<DPL>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
        opted_in = smem;
    }
    attention_flash2_kernel<DPL><<<grid, threads, smem, stream>>>(q, k, v, pk, pv, o, H, NH, HD,
                                                                  P, scale, ldq, ldkv);
}

// q/k/v may live inside one fused qkv buffer: ldq = row stride of q, ldkv =
// row stride of k and v (floats). Output o is always contiguous [W*H, NH, HD].
inline void attention_flash2_ld(const float* q, int ldq, const float* k, const float* v, int ldkv,
                                const float* pk, const float* pv, float* o, int W, int H, int NH,
                                int HD, int P, cudaStream_t stream = 0) {
    const dim3 grid((H * NH + kAttnWarps - 1) / kAttnWarps, W);
    const int threads = 32 * kAttnWarps;
    const size_t smem =
        (size_t(kAttn2Tile) * (HD + 1) + size_t(kAttn2Tile) * HD + size_t(kAttnWarps) * HD) *
        sizeof(float);
    const float scale = 1.f / std::sqrt(float(HD));
    if (HD <= 32)
        launch_flash2<1>(grid, threads, smem, stream, q, k, v, pk, pv, o, H, NH, HD, P, scale,
                         ldq, ldkv);
    else if (HD <= 64)
        launch_flash2<2>(grid, threads, smem, stream, q, k, v, pk, pv, o, H, NH, HD, P, scale,
                         ldq, ldkv);
    else if (HD <= 128)
        launch_flash2<4>(grid, threads, smem, stream, q, k, v, pk, pv, o, H, NH, HD, P, scale,
                         ldq, ldkv);
    else if (HD <= 256)
        launch_flash2<8>(grid, threads, smem, stream, q, k, v, pk, pv, o, H, NH, HD, P, scale,
                         ldq, ldkv);
    else {
        std::fprintf(stderr, "attention_flash2: head_dim %d > 256 not supported\n", HD);
        std::exit(1);
    }
    CUDA_CHECK_LAUNCH();
}

// Contiguous q [W*H, NH, HD], k and v [W*H, HD].
inline void attention_flash2(const float* q, const float* k, const float* v, const float* pk,
                             const float* pv, float* o, int W, int H, int NH, int HD, int P,
                             cudaStream_t stream = 0) {
    attention_flash2_ld(q, NH * HD, k, v, HD, pk, pv, o, W, H, NH, HD, P, stream);
}
