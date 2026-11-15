// cuBLAS GEMM, used as the "how fast could it be" yardstick for our own kernels.
#pragma once

#include <cublas_v2.h>

#include "common.cuh"

#define CUBLAS_CHECK(call)                                                          \
    do {                                                                            \
        cublasStatus_t st_ = (call);                                                \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                         \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n  in: %s\n", int(st_),   \
                         __FILE__, __LINE__, #call);                                \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

// Row-major C[M,N] = A[M,K] @ B[K,N] using cuBLAS, which assumes COLUMN-major.
// A row-major matrix read as column-major is its transpose, so we ask cuBLAS for
//     C^T[N,M] = B^T[N,K] @ A^T[K,M]
// i.e. pass B first, A second, and swap M and N. No data is moved.
// cublasSgemm with default math mode is plain fp32 (no TF32 tensor cores).
inline void gemm_cublas(cublasHandle_t handle, const float* A, const float* B, float* C,
                        int M, int N, int K) {
    const float alpha = 1.f, beta = 0.f;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K,
                             &alpha, B, N,   // "A" for cuBLAS: B^T, leading dim N
                             A, K,           // "B" for cuBLAS: A^T, leading dim K
                             &beta, C, N));
}
