// Tensor-core attention for the action expert (Phase 5), bf16 inputs, fp32 accumulation and output.
//
// Why: at pi0 size (HD = 256, ~530 prefix keys) the fp32 CUDA-core kernels (v3a/v3b/flash/flash2) run at
// ~0.9 TFLOP/s and make up 73-86% of a network call (nsys, Phase 5), and their cost grows with the number of
// stacked steps, which is exactly what Picard needs NOT to happen. pi0 is multi-query (ONE K/V head shared by
// all NH query heads), so with the tokens and heads folded into the rows of one matrix the whole prefix part
// of attention is a plain GEMM that cuBLAS runs on tensor cores:
//
//   rows   r' = (step w, token h, head n)  ->  M = W*H*NH rows of q, each HD long      (qh, bf16, packed)
//   1. Sp  [M, Pp]  = qh  [M, HD] @ pk_h[Pp, HD]^T          prefix scores, one GEMM for every step and head
//   2. So  [M, Hp]  = qh_w[H*NH, HD] @ kh_w[Hp, HD]^T        own-step scores, strided-batched over the W steps
//   3. softmax over the P + H real keys of each row (scale 1/sqrt(HD), zero probability on the padding),
//      probabilities written in bf16
//   4. O   [M, HD]  = Pp @ pv_h                              then
//      O  +[M, HD] += Po_w @ vh_w                            (beta = 1, batched over the steps)
//
// A query sees the whole prefix and the H action keys of ITS OWN step only (same semantics as attention.cuh).
// Pp = P rounded up to a multiple of 8 and Hp = H rounded up to 8: all leading dimensions are multiples of 8
// so cuBLAS can use tensor cores; the padded key columns get probability 0 and the padded rows of K/V are
// zero (so 0 * pad = 0). pk_h / pv_h are therefore [Pp, HD] per layer (Model builds them zero-padded).
//
// Accuracy: q, k, v, prefix K/V and the probabilities are rounded to bf16 (about 2-3 significant digits);
// sums are fp32. Same noise class as the bf16 GEMMs (the project's bf16 tolerance is 5e-2).
// Every launch goes on `stream` and allocates nothing: usable inside a CUDA Graph.
#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "common.cuh"
#include "kernels/gemm_cublas.cuh"
#include "kernels/reduce.cuh"

inline int attn_tc_pad(int x) { return (x + 7) / 8 * 8; }
inline bool attn_tc_supported(int HD) { return HD % 8 == 0; }
inline size_t attn_tc_round(size_t n) { return (n + 63) / 64 * 64; }   // 128-byte aligned sub-buffers

struct AttnTcSizes {
    size_t sp, so;                    // fp32 elements: prefix scores, own scores
    size_t qh, kh, vh, pp, po;        // bf16 elements: packed q/k/v, probabilities (prefix, own)
    size_t floats() const { return sp + so; }
    size_t halves() const { return qh + kh + vh + pp + po; }
};

inline AttnTcSizes attn_tc_sizes(int W, int H, int NH, int HD, int P) {
    const size_t M = size_t(W) * H * NH, Pp = attn_tc_pad(P), Hp = attn_tc_pad(H);
    return {attn_tc_round(M * Pp), attn_tc_round(M * Hp), attn_tc_round(M * HD),
            attn_tc_round(size_t(W) * Hp * HD), attn_tc_round(size_t(W) * Hp * HD),
            attn_tc_round(M * Pp), attn_tc_round(M * Hp)};
}

// q (fp32, row stride ldq) -> qh [M, HD] bf16 contiguous, row r' = (row * NH + head);
// k, v (fp32, row stride ldkv) -> kh, vh [W, Hp, HD] bf16, rows >= H zero.
__global__ void attn_tc_pack_kernel(const float* __restrict__ q, int ldq, const float* __restrict__ k,
                                    const float* __restrict__ v, int ldkv, __nv_bfloat16* __restrict__ qh,
                                    __nv_bfloat16* __restrict__ kh, __nv_bfloat16* __restrict__ vh,
                                    int rows, int NH, int HD, int W, int H, int Hp) {
    const size_t nq = size_t(rows) * NH * HD, nk = size_t(W) * Hp * HD, total = nq + 2 * nk;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        if (i < nq) {
            const int d = int(i % HD);
            const size_t rh = i / HD;
            const int head = int(rh % NH);
            const size_t row = rh / NH;
            qh[i] = __float2bfloat16(q[row * ldq + size_t(head) * HD + d]);
        } else {
            size_t j = i - nq;
            const bool is_v = j >= nk;
            if (is_v) j -= nk;
            const int d = int(j % HD);
            const size_t t = j / HD;
            const int hh = int(t % Hp);
            const size_t w = t / Hp;
            float val = 0.f;
            if (hh < H) val = (is_v ? v : k)[(w * H + hh) * ldkv + d];
            (is_v ? vh : kh)[j] = __float2bfloat16(val);
        }
    }
}

// One block per row r'. Softmax over the P prefix scores (sp) and the H own scores (so) together;
// writes bf16 probabilities, zero on the padding columns. Scores are raw q.k (scale applied here).
__global__ void attn_tc_softmax_kernel(const float* __restrict__ sp, const float* __restrict__ so,
                                       __nv_bfloat16* __restrict__ pp, __nv_bfloat16* __restrict__ po,
                                       int P, int Pp, int H, int Hp, float scale) {
    const size_t r = blockIdx.x;
    const float* a = sp + r * Pp;
    const float* b = so + r * Hp;
    float mx = -INFINITY;
    for (int t = threadIdx.x; t < P; t += blockDim.x) mx = fmaxf(mx, a[t]);
    for (int t = threadIdx.x; t < H; t += blockDim.x) mx = fmaxf(mx, b[t]);
    mx = block_reduce_max(mx);                        // scale > 0, so max(raw) * scale is the max
    float sum = 0.f;
    for (int t = threadIdx.x; t < P; t += blockDim.x) sum += expf((a[t] - mx) * scale);
    for (int t = threadIdx.x; t < H; t += blockDim.x) sum += expf((b[t] - mx) * scale);
    const float inv = 1.f / block_reduce_sum(sum);
    for (int t = threadIdx.x; t < Pp; t += blockDim.x)
        pp[r * Pp + t] = __float2bfloat16(t < P ? expf((a[t] - mx) * scale) * inv : 0.f);
    for (int t = threadIdx.x; t < Hp; t += blockDim.x)
        po[r * Hp + t] = __float2bfloat16(t < H ? expf((b[t] - mx) * scale) * inv : 0.f);
}

// q [W*H, NH, HD] fp32 with row stride ldq (already roped); k, v [W*H, HD] fp32 with row stride ldkv;
// pk_h, pv_h [Pp, HD] bf16, zero-padded (this layer's prefix); o [W*H, NH, HD] fp32 (contiguous);
// sf / sh: scratch from attn_tc_sizes(...).floats() / .halves() (allocated once, outside any graph capture).
inline void attention_tc_ld(cublasHandle_t hb, const float* q, int ldq, const float* k, const float* v,
                            int ldkv, const __nv_bfloat16* pk_h, const __nv_bfloat16* pv_h, float* o,
                            float* sf, __nv_bfloat16* sh, int W, int H, int NH, int HD, int P,
                            cudaStream_t s = 0) {
    if (!attn_tc_supported(HD)) {
        std::fprintf(stderr, "attention_tc: head_dim %d must be a multiple of 8\n", HD);
        std::exit(1);
    }
    CUBLAS_CHECK(cublasSetStream(hb, s));
    const AttnTcSizes z = attn_tc_sizes(W, H, NH, HD, P);
    const int Pp = attn_tc_pad(P), Hp = attn_tc_pad(H), rows = W * H;
    const int M = rows * NH;
    float* sp = sf;
    float* so = sp + z.sp;
    __nv_bfloat16* qh = sh;
    __nv_bfloat16* kh = qh + z.qh;
    __nv_bfloat16* vh = kh + z.kh;
    __nv_bfloat16* pp = vh + z.vh;
    __nv_bfloat16* po = pp + z.pp;

    const size_t total = size_t(rows) * NH * HD + 2 * size_t(W) * Hp * HD;
    const int blocks = int(std::min<size_t>(4096, (total + 255) / 256));
    attn_tc_pack_kernel<<<blocks, 256, 0, s>>>(q, ldq, k, v, ldkv, qh, kh, vh, rows, NH, HD, W, H, Hp);
    CUDA_CHECK_LAUNCH();

    const float one = 1.f, zero = 0.f;
    // 1. prefix scores: row-major Sp[M, Pp] = qh[M, HD] @ pk_h[Pp, HD]^T  (cuBLAS is column-major: see
    //    gemm_cublas.cuh; here the second matrix is used transposed)
    CUBLAS_CHECK(cublasGemmEx(hb, CUBLAS_OP_T, CUBLAS_OP_N, Pp, M, HD, &one, pk_h, CUDA_R_16BF, HD, qh,
                              CUDA_R_16BF, HD, &zero, sp, CUDA_R_32F, Pp, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT));
    // 2. own-step scores, one small GEMM per step: So_w[H*NH, Hp] = qh_w[H*NH, HD] @ kh_w[Hp, HD]^T
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        hb, CUBLAS_OP_T, CUBLAS_OP_N, Hp, H * NH, HD, &one, kh, CUDA_R_16BF, HD, (long long)Hp * HD, qh,
        CUDA_R_16BF, HD, (long long)H * NH * HD, &zero, so, CUDA_R_32F, Hp, (long long)H * NH * Hp, W,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    // 3. softmax over both parts
    attn_tc_softmax_kernel<<<M, 128, 0, s>>>(sp, so, pp, po, P, Pp, H, Hp, 1.f / std::sqrt(float(HD)));
    CUDA_CHECK_LAUNCH();
    // 4. O = Pp @ pv_h (fp32 out), then O += Po_w @ vh_w per step
    gemm_cublas_ex(hb, pp, pv_h, o, M, HD, Pp, CUDA_R_16BF, CUBLAS_COMPUTE_32F, 0.f);
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        hb, CUBLAS_OP_N, CUBLAS_OP_N, HD, H * NH, Hp, &one, vh, CUDA_R_16BF, HD, (long long)Hp * HD, po,
        CUDA_R_16BF, Hp, (long long)H * NH * Hp, &one, o, CUDA_R_32F, HD, (long long)H * NH * HD, W,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
