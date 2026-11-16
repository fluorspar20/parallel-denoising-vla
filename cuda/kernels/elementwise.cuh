// Small element-wise kernels that glue the model together (embedding stage).
#pragma once

#include "common.cuh"

constexpr int kEltThreads = 256;

inline int elt_blocks(long long n) { return int((n + kEltThreads - 1) / kEltThreads); }

enum class Act { None, Silu };

// y[r][j] = act(y[r][j] + b[j]), in place. y: [rows, N], b: [N].
__global__ void bias_act_kernel(float* __restrict__ y, const float* __restrict__ b, int rows,
                                int N, Act act) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)rows * N) return;
    float v = y[idx] + b[idx % N];
    if (act == Act::Silu) v = v / (1.f + expf(-v));      // silu(x) = x * sigmoid(x)
    y[idx] = v;
}

inline void bias_act(float* y, const float* b, int rows, int N, Act act,
                     cudaStream_t stream = 0) {
    bias_act_kernel<<<elt_blocks((long long)rows * N), kEltThreads, 0, stream>>>(y, b, rows, N,
                                                                                 act);
    CUDA_CHECK_LAUNCH();
}

// h[r] = [a[r] | temb[r / H]]: [rows, 2D]. With W stacked Picard steps, every
// token of step s gets that step's time embedding (temb is [W, D]).
__global__ void concat_temb_kernel(const float* __restrict__ a, const float* __restrict__ temb,
                                   float* __restrict__ h, int rows, int H, int D) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)rows * 2 * D) return;
    const int r = int(idx / (2 * D)), j = int(idx % (2 * D));
    h[idx] = j < D ? a[size_t(r) * D + j] : temb[size_t(r / H) * D + (j - D)];
}

inline void concat_temb(const float* a, const float* temb, float* h, int rows, int H, int D,
                        cudaStream_t stream = 0) {
    concat_temb_kernel<<<elt_blocks((long long)rows * 2 * D), kEltThreads, 0, stream>>>(
        a, temb, h, rows, H, D);
    CUDA_CHECK_LAUNCH();
}
