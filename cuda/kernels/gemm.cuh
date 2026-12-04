// GEMM: C[M,N] = A[M,K] @ B[K,N] (+ bias[N]).  All matrices row-major fp32.
//   A = activations (M = tokens: 50 per denoising step, 50*W when batching W steps)
//   B = weights, stored [in, out] = [K, N] (see reference/model.py)
//   bias may be nullptr. gemm_tiled also takes beta: C = A @ B + bias + beta * C
//   (beta = 1 is the model's residual add, x += o @ wo; beta = 0 never reads C).
#pragma once

#include "common.cuh"

// ---------------------------------------------------------------------------
// 1. Naive: one thread computes one output C[m][n] straight from global memory.
// ---------------------------------------------------------------------------
// threadIdx.x -> column n, so the 32 threads of a warp read 32 *neighbouring*
// floats of B in each loop iteration (one "coalesced" memory transaction), and
// all read the same A[m][k] (a broadcast).
__global__ void gemm_naive_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                  const float* __restrict__ bias, float* __restrict__ C,
                                  int M, int N, int K) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;   // output column
    const int m = blockIdx.y * blockDim.y + threadIdx.y;   // output row
    if (m >= M || n >= N) return;

    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        acc += A[m * K + k] * B[k * N + n];   // row m of A  .  column n of B
    }
    if (bias) acc += bias[n];
    C[m * N + n] = acc;
}

inline void gemm_naive(const float* A, const float* B, const float* bias, float* C,
                       int M, int N, int K, cudaStream_t stream = 0) {
    const dim3 block(32, 8);                                  // 256 threads
    const dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    gemm_naive_kernel<<<grid, block, 0, stream>>>(A, B, bias, C, M, N, K);
    CUDA_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// 2. Tiled: a block of kTile x kTile threads computes a kTile x kTile tile of C.
// ---------------------------------------------------------------------------
// It walks along K in steps of kTile. Each step, the block cooperatively copies
// one kTile x kTile tile of A and one of B into shared memory (fast, on-chip,
// visible to all threads in the block). Every element loaded is then used
// kTile times from shared memory instead of being re-read from global memory.
//
//              K ->                         N ->
//        +----+----+----+            +----+----+----+
//   M    | A0 | A1 | A2 |   K   |    | B0 |    |    |
//   |    +----+----+----+   |   |    +----+    |    |
//   v    |    |    |    |   v   |    | B1 |    |    |      C tile = A0@B0 + A1@B1 + A2@B2
//        +----+----+----+       |    +----+    |    |
//                               |    | B2 |    |    |
//                                    +----+----+----+
//
// TILE is a template parameter: the compiler builds a separate kernel for each
// value we use (8, 16, 32), with the tile size baked in as a constant.
// TILE*TILE threads per block, so TILE <= 32 (max 1024 threads per block).
template <int TILE>
__global__ void gemm_tiled_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                  const float* __restrict__ bias, float* __restrict__ C,
                                  int M, int N, int K, float beta) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int n = blockIdx.x * TILE + tx;   // output column this thread owns
    const int m = blockIdx.y * TILE + ty;   // output row this thread owns

    // NOTE: no early `return` for out-of-range threads. Every thread must reach
    // every __syncthreads(), and out-of-range threads still help load tiles.
    float acc = 0.f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        // Each thread loads ONE element of each tile. Outside the matrix -> 0,
        // which adds nothing to the sum (handles M = 50, which isn't a multiple of 16).
        As[ty][tx] = (m < M && k0 + tx < K) ? A[m * K + (k0 + tx)] : 0.f;
        Bs[ty][tx] = (k0 + ty < K && n < N) ? B[(k0 + ty) * N + n] : 0.f;
        __syncthreads();   // wait until the whole tile is loaded

        for (int kk = 0; kk < TILE; ++kk) {
            acc += As[ty][kk] * Bs[kk][tx];
        }
        __syncthreads();   // wait until everyone is done before overwriting the tile
    }
    if (m < M && n < N) {
        const float out = acc + (bias ? bias[n] : 0.f);
        C[m * N + n] = beta == 0.f ? out : out + beta * C[m * N + n];
    }
}

template <int TILE = 16>
inline void gemm_tiled(const float* A, const float* B, const float* bias, float* C,
                       int M, int N, int K, cudaStream_t stream = 0, float beta = 0.f) {
    static_assert(TILE * TILE <= 1024, "too many threads per block");
    const dim3 block(TILE, TILE);
    const dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    gemm_tiled_kernel<TILE><<<grid, block, 0, stream>>>(A, B, bias, C, M, N, K, beta);
    CUDA_CHECK_LAUNCH();
}
