// Phase 4: our own bf16 tensor-core GEMM (the "own GEMM" for the bf16 model path).
//
//   C[M,N] (fp32) = A[M,K] @ B[K,N]  (+ beta * C, beta = 0 or 1)
//   A, B bf16, row-major (A = activations, B = weights [in, out]); fp32 accumulation.
//   Needs K % 8 == 0, N % 8 == 0 and 16-byte aligned A, B (true for every model GEMM).
//
// How it works:
//   - A block of 4 warps computes a 64 x 64 tile of C; each warp owns 32 x 32 of it,
//     i.e. 2 x 2 tensor-core fragments of 16 x 16 (WMMA, the CUDA C++ tensor-core API).
//   - It walks K in steps of 32: the block copies a 64 x 32 tile of A and a 32 x 64 tile
//     of B into shared memory with 16-byte vector loads (8 bf16 at a time), then each
//     warp runs 2 x 2 x 2 mma_sync. The next tiles are loaded into registers while the
//     current ones are multiplied, so global-memory latency overlaps the math.
//   - Shared-memory rows are padded (+8 bf16) so the fragment loads spread over banks.
//   - Split-K: with one denoising step a GEMM has only M = 50 rows, so a 64 x 64 tiling
//     gives 8-64 blocks for 48 SMs. Like cuBLAS, we then split K across extra blocks;
//     each adds its partial tile into C with atomicAdd (C is zeroed first when beta = 0).
//     Atomic adds make the low bits depend on the order blocks finish: results can
//     differ by ~1 ulp between runs. The default model path (cuBLAS) is unaffected.
//   - Rows >= M and columns >= N load zeros and are not stored, so any M works.
#pragma once

#include <cuda_bf16.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>

#include "common.cuh"

namespace gemm_tc {
constexpr int BM = 64, BN = 64, BK = 32;
constexpr int kThreads = 128;    // 4 warps
constexpr int LDA = BK + 8;      // padded row strides in shared memory (multiples of 8 for WMMA)
constexpr int LDB = BN + 8;
constexpr int LDC = BN + 4;      // fp32 staging tile (multiple of 4 for WMMA)
}  // namespace gemm_tc

__global__ void __launch_bounds__(gemm_tc::kThreads)
gemm_tc_bf16_kernel(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
                    float* __restrict__ C, int M, int N, int K, int k_per_split, float beta,
                    bool atomic) {
    using namespace nvcuda;
    using namespace gemm_tc;
    __shared__ __align__(128) __nv_bfloat16 As[BM * LDA];
    __shared__ __align__(128) __nv_bfloat16 Bs[BK * LDB];
    __shared__ __align__(128) float Cs[BM * LDC];

    const int tid = threadIdx.x, warp = tid / 32;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int k_begin = blockIdx.z * k_per_split;
    const int k_end = min(K, k_begin + k_per_split);
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;   // this warp's 32 x 32 of the tile

    // Each thread moves 2 vectors of 8 bf16 for A (64 rows x 4 vectors) and 2 for B
    // (32 rows x 8 vectors) per K step.
    uint4 ra[2], rb[2];
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    auto load_global = [&](int k0) {
        for (int i = 0; i < 2; ++i) {
            const int v = tid + i * kThreads;
            const int ar = v / (BK / 8), ac = (v % (BK / 8)) * 8;     // A tile row, col
            const int gm = m0 + ar, gk = k0 + ac;
            ra[i] = (gm < M && gk < k_end)
                        ? *reinterpret_cast<const uint4*>(A + size_t(gm) * K + gk) : zero;
            const int br = v / (BN / 8), bc = (v % (BN / 8)) * 8;     // B tile row, col
            const int bk = k0 + br, gn = n0 + bc;
            rb[i] = (bk < k_end && gn < N)
                        ? *reinterpret_cast<const uint4*>(B + size_t(bk) * N + gn) : zero;
        }
    };
    auto store_shared = [&]() {
        for (int i = 0; i < 2; ++i) {
            const int v = tid + i * kThreads;
            const int ar = v / (BK / 8), ac = (v % (BK / 8)) * 8;
            *reinterpret_cast<uint4*>(As + ar * LDA + ac) = ra[i];
            const int br = v / (BN / 8), bc = (v % (BN / 8)) * 8;
            *reinterpret_cast<uint4*>(Bs + br * LDB + bc) = rb[i];
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);

    if (k_begin < k_end) load_global(k_begin);
    for (int k0 = k_begin; k0 < k_end; k0 += BK) {
        __syncthreads();                       // everyone is done with the previous tile
        store_shared();
        __syncthreads();                       // the new tile is complete
        if (k0 + BK < k_end) load_global(k0 + BK);   // in flight during the MMAs below
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b[2];
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], As + (wm + i * 16) * LDA + kk, LDA);
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], Bs + kk * LDB + wn + j * 16, LDB);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }

    // Stage the tile in shared memory, then write it out row by row (coalesced, bounds-checked).
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(Cs + (wm + i * 16) * LDC + wn + j * 16, acc[i][j], LDC,
                                    wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < BM * BN; idx += kThreads) {
        const int r = idx / BN, c = idx % BN;
        const int gm = m0 + r, gn = n0 + c;
        if (gm >= M || gn >= N) continue;
        const float val = Cs[r * LDC + c];
        float* out = C + size_t(gm) * N + gn;
        if (atomic) atomicAdd(out, val);
        else *out = beta == 0.f ? val : val + beta * *out;   // beta = 0: never read C
    }
}

inline int gemm_tc_num_sms() {
    static const int n = [] {
        int dev = 0, sms = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        return sms;
    }();
    return n;
}

// Number of K splits the launcher uses for this shape (0 < splits; 1 = no split-K).
// Aim for ~2 blocks per SM, with at least 2 K steps (64) per split.
inline int gemm_tc_auto_splits(int M, int N, int K) {
    using namespace gemm_tc;
    const int tiles = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
    const int want = (2 * gemm_tc_num_sms() + tiles - 1) / tiles;
    return std::max(1, std::min(want, K / (2 * BK)));
}

// splits <= 0: choose automatically. beta must be 0 or 1 when K is split.
inline void gemm_tc_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C, int M, int N,
                         int K, float beta = 0.f, cudaStream_t stream = 0, int splits = 0) {
    using namespace gemm_tc;
    if (K % 8 || N % 8 || reinterpret_cast<uintptr_t>(A) % 16 || reinterpret_cast<uintptr_t>(B) % 16) {
        std::fprintf(stderr, "gemm_tc_bf16: needs K %% 8 == 0, N %% 8 == 0, 16-byte aligned A, B "
                             "(M=%d N=%d K=%d)\n", M, N, K);
        std::exit(1);
    }
    if (splits <= 0) splits = gemm_tc_auto_splits(M, N, K);
    if (beta != 0.f && beta != 1.f) splits = 1;
    int k_per_split = ((K + splits - 1) / splits + BK - 1) / BK * BK;
    splits = (K + k_per_split - 1) / k_per_split;
    const bool atomic = splits > 1;
    if (atomic && beta == 0.f)
        CUDA_CHECK(cudaMemsetAsync(C, 0, size_t(M) * N * sizeof(float), stream));
    const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, splits);
    gemm_tc_bf16_kernel<<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K, k_per_split, beta, atomic);
    CUDA_CHECK_LAUNCH();
}
