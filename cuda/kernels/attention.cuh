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

#include <algorithm>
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

// ---------------------------------------------------------------------------
// attention v3a: split the keys across blocks ("flash-decoding"), then merge.
//
// Nsight Compute showed flash2 at one step (W = 1) is LATENCY-bound: one step
// gives only 50 blocks x 8 warps for 48 SMs (~8 of 48 possible warps per SM),
// so while a warp waits for its K/V tile nothing else runs.
//
// Fix: give each block only a CHUNK of the S = P + H keys. blockIdx.z picks the
// chunk, so the grid gets nsplit times more blocks (W = 1: 50 -> 300). Each
// block computes, for its 8 queries and its keys only, the online-softmax state
//     m  (max score), l (sum of exp(score - m)), acc[d] (sum of exp(score - m) * v[d])
// and writes it to a scratch buffer. A second kernel merges the nsplit partial
// states of each query exactly (rescaling each to the common max M):
//     L = sum_i l_i e^(m_i - M),   o[d] = sum_i acc_i[d] e^(m_i - M) / L
// Same answer as one pass over all keys, up to rounding.
//
// Also new vs flash2: the per-lane dot product uses 4 accumulators, so 4
// independent FMA chains run side by side instead of one long dependent chain
// (ncu's "wait" stall).
//
// When nsplit = 1 (enough blocks already, e.g. W = 16) the kernel writes the
// final output directly and no merge runs.
// ---------------------------------------------------------------------------
struct AttnSplit { int nsplit, chunk; };

inline int num_sms() {
    static int n = 0;
    if (n == 0) {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    }
    return n;
}

// Aim for ~6 blocks per SM; each chunk is a whole number of 32-key tiles.
inline AttnSplit attn_v3a_split(int W, int H, int NH, int P) {
    const int S = P + H;
    const int base = ((H * NH + kAttnWarps - 1) / kAttnWarps) * W;   // blocks without a split
    const int target = 6 * num_sms();
    int want = std::max(1, (target + base - 1) / base);
    want = std::min(want, (S + kAttn2Tile - 1) / kAttn2Tile);
    const int chunk = ((S + want - 1) / want + kAttn2Tile - 1) / kAttn2Tile * kAttn2Tile;
    return {(S + chunk - 1) / chunk, chunk};
}

// Scratch floats needed: per (split, query) the HD accumulators + m + l.
inline size_t attn_v3a_workspace_floats(int W, int H, int NH, int HD, int P) {
    const AttnSplit sp = attn_v3a_split(W, H, NH, P);
    return sp.nsplit > 1 ? size_t(sp.nsplit) * W * H * NH * (HD + 2) : 0;
}

template <int DPL>
__global__ void attention_v3a_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                     const float* __restrict__ v, const float* __restrict__ pk,
                                     const float* __restrict__ pv, float* __restrict__ o,
                                     float* __restrict__ part, int H, int NH, int HD, int P,
                                     float scale, int ldq, int ldkv, int chunk, int nsplit) {
    extern __shared__ float smem[];
    const int KST = HD + 1;                          // padded K row stride (no bank conflicts)
    float* Ks = smem;                                // [32][HD+1]
    float* Vs = Ks + kAttn2Tile * KST;               // [32][HD]
    float* qs = Vs + kAttn2Tile * HD;                // [8][HD]

    const int S = P + H;
    const int step = blockIdx.y, split = blockIdx.z;
    const int t_begin = split * chunk, t_end = min(S, t_begin + chunk);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qi = blockIdx.x * kAttnWarps + warp;
    const bool active = qi < H * NH;
    const int row = step * H + qi / NH, head = qi % NH;
    const size_t qg = size_t(row) * NH + head;       // global query index (output row)
    const size_t qoff = size_t(row) * ldq + size_t(head) * HD;

    float* qw = qs + warp * HD;
    if (active) {
        for (int d = lane; d < HD; d += 32) qw[d] = q[qoff + d] * scale;
    }

    float acc[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) acc[i] = 0.f;
    float m = -INFINITY, l_lane = 0.f;

    for (int t0 = t_begin; t0 < t_end; t0 += kAttn2Tile) {
        const int n = min(kAttn2Tile, t_end - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < n * HD; i += blockDim.x) {
            const int kk = i / HD, d = i % HD;
            Ks[kk * KST + d] = key_row_ld(k, pk, t0 + kk, step, H, P, HD, ldkv)[d];
            Vs[kk * HD + d] = key_row_ld(v, pv, t0 + kk, step, H, P, HD, ldkv)[d];
        }
        __syncthreads();
        if (!active) continue;

        // 1. lane = key; 4 independent partial sums break the FMA dependency chain
        float s = -INFINITY;
        if (lane < n) {
            const float* kr = Ks + lane * KST;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            int d = 0;
            for (; d + 3 < HD; d += 4) {
                d0 += qw[d] * kr[d];
                d1 += qw[d + 1] * kr[d + 1];
                d2 += qw[d + 2] * kr[d + 2];
                d3 += qw[d + 3] * kr[d + 3];
            }
            for (; d < HD; ++d) d0 += qw[d] * kr[d];
            s = (d0 + d1) + (d2 + d3);
        }
        // 2. online softmax over this tile
        const float m_new = fmaxf(m, warp_allreduce_max(s));
        const float corr = expf(m - m_new);
        const float p = (lane < n) ? expf(s - m_new) : 0.f;
        l_lane = l_lane * corr + p;
        m = m_new;
        // 3. lane = output dim: acc += p[kk] * V[kk]
#pragma unroll
        for (int i = 0; i < DPL; ++i) acc[i] *= corr;
        for (int kk = 0; kk < n; ++kk) {
            const float w = __shfl_sync(0xffffffffu, p, kk);
#pragma unroll
            for (int i = 0; i < DPL; ++i) {
                const int d = lane + 32 * i;
                if (d < HD) acc[i] += w * Vs[kk * HD + d];
            }
        }
    }

    const float l = warp_allreduce_sum(l_lane);
    if (!active) return;
    if (nsplit == 1) {                               // whole key range: final answer
        const float inv_l = 1.f / l;
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
            const int d = lane + 32 * i;
            if (d < HD) o[qg * HD + d] = acc[i] * inv_l;
        }
    } else {                                         // partial state for the merge
        const size_t nq = size_t(gridDim.y) * H * NH;
        float* pa = part + (size_t(split) * nq + qg) * (HD + 2);
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
            const int d = lane + 32 * i;
            if (d < HD) pa[d] = acc[i];
        }
        if (lane == 0) {
            pa[HD] = m;
            pa[HD + 1] = l;
        }
    }
}

// One warp per query: combine the nsplit partial states into the final output.
__global__ void attention_merge_kernel(const float* __restrict__ part, float* __restrict__ o,
                                       int nq, int nsplit, int HD) {
    const int lane = threadIdx.x & 31;
    const long long qg = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (qg >= nq) return;
    const size_t stride = size_t(nq) * (HD + 2);     // from one split's state to the next
    const float* p0 = part + size_t(qg) * (HD + 2);
    float M = -INFINITY;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, p0[s * stride + HD]);
    float L = 0.f;
    for (int s = 0; s < nsplit; ++s) L += p0[s * stride + HD + 1] * expf(p0[s * stride + HD] - M);
    const float inv_L = 1.f / L;
    for (int d = lane; d < HD; d += 32) {
        float a = 0.f;
        for (int s = 0; s < nsplit; ++s) a += p0[s * stride + d] * expf(p0[s * stride + HD] - M);
        o[size_t(qg) * HD + d] = a * inv_L;
    }
}

template <int DPL>
static void launch_v3a(dim3 grid, int threads, size_t smem, cudaStream_t stream, const float* q,
                       const float* k, const float* v, const float* pk, const float* pv, float* o,
                       float* part, int H, int NH, int HD, int P, float scale, int ldq, int ldkv,
                       int chunk, int nsplit) {
    static size_t opted_in = 48 * 1024;
    if (smem > opted_in) {
        CUDA_CHECK(cudaFuncSetAttribute(attention_v3a_kernel<DPL>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
        opted_in = smem;
    }
    attention_v3a_kernel<DPL><<<grid, threads, smem, stream>>>(q, k, v, pk, pv, o, part, H, NH, HD,
                                                               P, scale, ldq, ldkv, chunk, nsplit);
}

// q/k/v may be strided (fused qkv buffer). `part` = scratch of
// attn_v3a_workspace_floats(...) floats (may be null when that is 0).
inline void attention_v3a_ld(const float* q, int ldq, const float* k, const float* v, int ldkv,
                             const float* pk, const float* pv, float* o, float* part, int W,
                             int H, int NH, int HD, int P, cudaStream_t stream = 0) {
    const AttnSplit sp = attn_v3a_split(W, H, NH, P);
    if (sp.nsplit > 1 && part == nullptr) {
        std::fprintf(stderr, "attention_v3a: needs a scratch buffer for %d splits\n", sp.nsplit);
        std::exit(1);
    }
    const dim3 grid((H * NH + kAttnWarps - 1) / kAttnWarps, W, sp.nsplit);
    const int threads = 32 * kAttnWarps;
    const size_t smem =
        (size_t(kAttn2Tile) * (HD + 1) + size_t(kAttn2Tile) * HD + size_t(kAttnWarps) * HD) *
        sizeof(float);
    const float scale = 1.f / std::sqrt(float(HD));
#define PDVLA_V3A(DPL)                                                                         \
    launch_v3a<DPL>(grid, threads, smem, stream, q, k, v, pk, pv, o, part, H, NH, HD, P, scale, \
                    ldq, ldkv, sp.chunk, sp.nsplit)
    if (HD <= 32) PDVLA_V3A(1);
    else if (HD <= 64) PDVLA_V3A(2);
    else if (HD <= 128) PDVLA_V3A(4);
    else if (HD <= 256) PDVLA_V3A(8);
    else {
        std::fprintf(stderr, "attention_v3a: head_dim %d > 256 not supported\n", HD);
        std::exit(1);
    }
#undef PDVLA_V3A
    CUDA_CHECK_LAUNCH();
    if (sp.nsplit > 1) {
        const int nq = W * H * NH;
        attention_merge_kernel<<<(nq + kAttnWarps - 1) / kAttnWarps, 32 * kAttnWarps, 0, stream>>>(
            part, o, nq, sp.nsplit, HD);
        CUDA_CHECK_LAUNCH();
    }
}

// Contiguous q/k/v, with a scratch buffer kept inside (grown on demand with
// cudaMalloc). Convenient for tests; NOT usable while capturing a CUDA Graph
// (the model passes its own scratch to attention_v3a_ld instead).
inline void attention_v3a(const float* q, const float* k, const float* v, const float* pk,
                          const float* pv, float* o, int W, int H, int NH, int HD, int P,
                          cudaStream_t stream = 0) {
    static DeviceBuffer scratch;
    const size_t need = attn_v3a_workspace_floats(W, H, NH, HD, P);
    if (need > scratch.n) scratch = DeviceBuffer(need);
    attention_v3a_ld(q, NH * HD, k, v, HD, pk, pv, o, scratch.ptr, W, H, NH, HD, P, stream);
}

// ---------------------------------------------------------------------------
// attention v3b: one warp serves ALL heads of a token (head reuse) + float4 loads.
//
// Nsight Compute showed stacked calls (W >= 4) are limited by shared-memory
// traffic (L1/shared 80-91% busy, top stall mio_throttle). In flash2/v3a each
// warp handles one (token, head), so the same key is loaded from shared memory
// once per head, and each value loaded feeds ONE multiply-add.
//
// Multi-query attention: all heads of a token share the same keys and values.
// So here a warp takes HPW heads (all 8 in our model) of one token:
//   scores: lane = key; per 4 dims it loads the key ONCE as a float4 and the 8
//           queries as float4 broadcasts -> 32 multiply-adds per 9 loads
//           (v3a: about 5 loads per 4 multiply-adds). The 8 heads are 8
//           independent FMA chains.
//   P.V:    lane = DPL contiguous output dims; each V value loaded once feeds
//           all 8 heads (weights broadcast by shuffle).
// K rows are padded to HD + 4 floats so float4 rows stay 16-byte aligned and a
// quarter-warp's 8 float4 reads hit different banks.
//
// One warp per token gives 8x fewer warps, which would starve W = 1 again
// (the v3a problem), so v3b keeps v3a's key split + merge to get enough blocks.
// Supported: HD a multiple of 32 and <= 128 (smem); otherwise falls back to v3a.
// ---------------------------------------------------------------------------
inline int attn_v3b_hpw(int NH) { return NH % 8 == 0 ? 8 : NH % 4 == 0 ? 4 : NH % 2 == 0 ? 2 : 1; }
inline bool attn_v3b_supported(int HD) { return HD % 32 == 0 && HD <= 128; }

inline AttnSplit attn_v3b_split(int W, int H, int NH, int P) {
    const int S = P + H;
    const int base = (NH / attn_v3b_hpw(NH)) * ((H + kAttnWarps - 1) / kAttnWarps) * W;
    const int target = 6 * num_sms();
    int want = std::max(1, (target + base - 1) / base);
    want = std::min(want, (S + kAttn2Tile - 1) / kAttn2Tile);
    const int chunk = ((S + want - 1) / want + kAttn2Tile - 1) / kAttn2Tile * kAttn2Tile;
    return {(S + chunk - 1) / chunk, chunk};
}

// Scratch floats for v3b (or v3a when v3b falls back), same layout as v3a.
inline size_t attn_v3b_workspace_floats(int W, int H, int NH, int HD, int P) {
    if (!attn_v3b_supported(HD)) return attn_v3a_workspace_floats(W, H, NH, HD, P);
    const AttnSplit sp = attn_v3b_split(W, H, NH, P);
    return sp.nsplit > 1 ? size_t(sp.nsplit) * W * H * NH * (HD + 2) : 0;
}

template <int DPL, int HPW>
__global__ void attention_v3b_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                     const float* __restrict__ v, const float* __restrict__ pk,
                                     const float* __restrict__ pv, float* __restrict__ o,
                                     float* __restrict__ part, int H, int NH, int HD, int P,
                                     float scale, int ldq, int ldkv, int chunk, int nsplit) {
    extern __shared__ float4 smem_v3b[];             // float4: 16-byte aligned base
    float* smem = reinterpret_cast<float*>(smem_v3b);
    const int KST = HD + 4;                          // padded, still a multiple of 4
    float* Ks = smem;                                // [32][HD+4]
    float* Vs = Ks + kAttn2Tile * KST;               // [32][HD]
    float* qs = Vs + kAttn2Tile * HD;                // [8 warps][HPW][HD]

    const int S = P + H;
    const int NG = NH / HPW;                         // head groups (1 when HPW = NH)
    const int tg = blockIdx.x / NG, hg = blockIdx.x % NG;
    const int step = blockIdx.y, split = blockIdx.z;
    const int t_begin = split * chunk, t_end = min(S, t_begin + chunk);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int tok = tg * kAttnWarps + warp;          // this warp's token within the step
    const bool active = tok < H;
    const int row = step * H + tok;
    const int d0 = lane * DPL;                       // this lane's output dims d0 .. d0+DPL-1

    float* qw = qs + warp * HPW * HD;                // this warp's HPW (scaled) queries
    if (active) {
        for (int h = 0; h < HPW; ++h)
            for (int d = lane; d < HD; d += 32)
                qw[h * HD + d] = q[size_t(row) * ldq + size_t(hg * HPW + h) * HD + d] * scale;
    }

    float acc[HPW][DPL], m[HPW], l_lane[HPW];
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
        m[h] = -INFINITY;
        l_lane[h] = 0.f;
#pragma unroll
        for (int j = 0; j < DPL; ++j) acc[h][j] = 0.f;
    }

    for (int t0 = t_begin; t0 < t_end; t0 += kAttn2Tile) {
        const int n = min(kAttn2Tile, t_end - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < n * HD; i += blockDim.x) {
            const int kk = i / HD, d = i % HD;
            Ks[kk * KST + d] = key_row_ld(k, pk, t0 + kk, step, H, P, HD, ldkv)[d];
            Vs[kk * HD + d] = key_row_ld(v, pv, t0 + kk, step, H, P, HD, ldkv)[d];
        }
        __syncthreads();
        if (!active) continue;

        // 1. scores: lane = key, one float4 of K feeds all HPW heads
        float s[HPW];
#pragma unroll
        for (int h = 0; h < HPW; ++h) s[h] = 0.f;
        if (lane < n) {
            const float* kr = Ks + lane * KST;
            for (int d = 0; d < HD; d += 4) {
                const float4 kv = *reinterpret_cast<const float4*>(kr + d);
#pragma unroll
                for (int h = 0; h < HPW; ++h) {
                    const float4 qv = *reinterpret_cast<const float4*>(qw + h * HD + d);
                    s[h] = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, fmaf(qv.w, kv.w, s[h]))));
                }
            }
        }
        // 2. online softmax per head
        float p[HPW];
#pragma unroll
        for (int h = 0; h < HPW; ++h) {
            const float sh = lane < n ? s[h] : -INFINITY;
            const float m_new = fmaxf(m[h], warp_allreduce_max(sh));
            const float corr = expf(m[h] - m_new);
            p[h] = lane < n ? expf(sh - m_new) : 0.f;
            l_lane[h] = l_lane[h] * corr + p[h];
            m[h] = m_new;
#pragma unroll
            for (int j = 0; j < DPL; ++j) acc[h][j] *= corr;
        }
        // 3. P.V: lane = DPL contiguous dims; each V value feeds all HPW heads
        for (int kk = 0; kk < n; ++kk) {
            float vv[DPL];
#pragma unroll
            for (int j = 0; j < DPL; ++j) vv[j] = Vs[kk * HD + d0 + j];
#pragma unroll
            for (int h = 0; h < HPW; ++h) {
                const float w = __shfl_sync(0xffffffffu, p[h], kk);
#pragma unroll
                for (int j = 0; j < DPL; ++j) acc[h][j] += w * vv[j];
            }
        }
    }

    float lsum[HPW];
#pragma unroll
    for (int h = 0; h < HPW; ++h) lsum[h] = warp_allreduce_sum(l_lane[h]);
    if (!active) return;
    const size_t nq = size_t(gridDim.y) * H * NH;
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
        const size_t qg = size_t(row) * NH + hg * HPW + h;
        if (nsplit == 1) {
            const float inv_l = 1.f / lsum[h];
#pragma unroll
            for (int j = 0; j < DPL; ++j) o[qg * HD + d0 + j] = acc[h][j] * inv_l;
        } else {
            float* pa = part + (size_t(split) * nq + qg) * (HD + 2);
#pragma unroll
            for (int j = 0; j < DPL; ++j) pa[d0 + j] = acc[h][j];
            if (lane == 0) {
                pa[HD] = m[h];
                pa[HD + 1] = lsum[h];
            }
        }
    }
}

template <int DPL, int HPW>
static void launch_v3b(dim3 grid, size_t smem, cudaStream_t stream, const float* q, const float* k,
                       const float* v, const float* pk, const float* pv, float* o, float* part,
                       int H, int NH, int HD, int P, float scale, int ldq, int ldkv, int chunk,
                       int nsplit) {
    static size_t opted_in = 48 * 1024;
    if (smem > opted_in) {
        CUDA_CHECK(cudaFuncSetAttribute(attention_v3b_kernel<DPL, HPW>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
        opted_in = smem;
    }
    attention_v3b_kernel<DPL, HPW><<<grid, 32 * kAttnWarps, smem, stream>>>(
        q, k, v, pk, pv, o, part, H, NH, HD, P, scale, ldq, ldkv, chunk, nsplit);
}

// Same interface as attention_v3a_ld; scratch = attn_v3b_workspace_floats(...).
inline void attention_v3b_ld(const float* q, int ldq, const float* k, const float* v, int ldkv,
                             const float* pk, const float* pv, float* o, float* part, int W,
                             int H, int NH, int HD, int P, cudaStream_t stream = 0) {
    if (!attn_v3b_supported(HD)) {
        attention_v3a_ld(q, ldq, k, v, ldkv, pk, pv, o, part, W, H, NH, HD, P, stream);
        return;
    }
    const int HPW = attn_v3b_hpw(NH);
    const AttnSplit sp = attn_v3b_split(W, H, NH, P);
    if (sp.nsplit > 1 && part == nullptr) {
        std::fprintf(stderr, "attention_v3b: needs a scratch buffer for %d splits\n", sp.nsplit);
        std::exit(1);
    }
    const dim3 grid((NH / HPW) * ((H + kAttnWarps - 1) / kAttnWarps), W, sp.nsplit);
    const size_t smem = (size_t(kAttn2Tile) * (HD + 4) + size_t(kAttn2Tile) * HD +
                         size_t(kAttnWarps) * HPW * HD) * sizeof(float);
    const float scale = 1.f / std::sqrt(float(HD));
    const int DPL = HD / 32;
#define PDVLA_V3B(D, G)                                                                       \
    launch_v3b<D, G>(grid, smem, stream, q, k, v, pk, pv, o, part, H, NH, HD, P, scale, ldq, \
                     ldkv, sp.chunk, sp.nsplit)
#define PDVLA_V3B_HPW(D)              \
    if (HPW == 8) PDVLA_V3B(D, 8);    \
    else if (HPW == 4) PDVLA_V3B(D, 4); \
    else if (HPW == 2) PDVLA_V3B(D, 2); \
    else PDVLA_V3B(D, 1)
    if (DPL == 1) { PDVLA_V3B_HPW(1); }
    else if (DPL == 2) { PDVLA_V3B_HPW(2); }
    else { PDVLA_V3B_HPW(4); }
#undef PDVLA_V3B_HPW
#undef PDVLA_V3B
    CUDA_CHECK_LAUNCH();
    if (sp.nsplit > 1) {
        const int nq = W * H * NH;
        attention_merge_kernel<<<(nq + kAttnWarps - 1) / kAttnWarps, 32 * kAttnWarps, 0, stream>>>(
            part, o, nq, sp.nsplit, HD);
        CUDA_CHECK_LAUNCH();
    }
}

// Contiguous q/k/v with an internal scratch buffer (tests only; not graph-safe).
inline void attention_v3b(const float* q, const float* k, const float* v, const float* pk,
                          const float* pv, float* o, int W, int H, int NH, int HD, int P,
                          cudaStream_t stream = 0) {
    static DeviceBuffer scratch;
    const size_t need = attn_v3b_workspace_floats(W, H, NH, HD, P);
    if (need > scratch.n) scratch = DeviceBuffer(need);
    attention_v3b_ld(q, NH * HD, k, v, HD, pk, pv, o, scratch.ptr, W, H, NH, HD, P, stream);
}
