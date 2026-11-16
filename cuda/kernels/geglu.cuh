// GeGLU activation, the middle of the MLP:
//     out[r][j] = gelu_tanh(gate[r][j]) * up[r][j]
// where gate = xn @ w_gate and up = xn @ w_up (both [rows, F]) and
//     gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))
// (the same tanh approximation PyTorch uses with approximate="tanh").
//
// gate and up are read with a row stride `ld`, so two layouts work:
//   separate buffers:  gate [rows, F], up [rows, F]            -> ld = F
//   one fused GEMM:    gu = xn @ [w_gate | w_up]  [rows, 2F]   -> gate = gu, up = gu + F, ld = 2F
// The fused layout replaces two GEMM launches by one wider GEMM (fewer launches,
// and cuBLAS is more efficient on the bigger matrix).
//
// Element-wise: one thread per output element, like axpy.
#pragma once

#include "common.cuh"
#include "kernels/convert.cuh"

constexpr int kGegluThreads = 256;

__device__ __forceinline__ float gelu_tanh(float x) {
    const float kAlpha = 0.7978845608028654f;      // sqrt(2 / pi)
    return 0.5f * x * (1.f + tanhf(kAlpha * (x + 0.044715f * x * x * x)));
}

// OutT = float, or __nv_bfloat16 when it feeds the bf16 down-projection GEMM.
template <class OutT>
__global__ void geglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                             int ld, OutT* __restrict__ out, int rows, int F) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)rows * F) return;
    const int r = int(idx / F), j = int(idx % F);
    const size_t in = size_t(r) * ld + j;
    store_as(out + idx, gelu_tanh(gate[in]) * up[in]);
}

template <class OutT>
inline void geglu(const float* gate, const float* up, int ld, OutT* out, int rows, int F,
                  cudaStream_t stream = 0) {
    const long long total = (long long)rows * F;
    const int blocks = int((total + kGegluThreads - 1) / kGegluThreads);
    geglu_kernel<OutT><<<blocks, kGegluThreads, 0, stream>>>(gate, up, ld, out, rows, F);
    CUDA_CHECK_LAUNCH();
}
