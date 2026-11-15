// axpy: x[i] += a * v[i]. In the sampler this is the Euler step x <- x + dt * v.
#pragma once

#include "common.cuh"

// __global__ = runs on the GPU, launched from the CPU.
// One thread handles one element. __restrict__ promises x and v don't overlap,
// which lets the compiler load v without worrying that writing x changed it.
__global__ void axpy_kernel(float* __restrict__ x, const float* __restrict__ v, float a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // my global index
    if (i < n) {                                           // last block may overhang
        x[i] += a * v[i];
    }
}

// CPU-side launcher: picks the grid size so there is >= 1 thread per element.
inline void axpy(float* x, const float* v, float a, int n, cudaStream_t stream = 0) {
    constexpr int kThreads = 256;                          // threads per block
    const int blocks = (n + kThreads - 1) / kThreads;      // ceil(n / kThreads)
    axpy_kernel<<<blocks, kThreads, 0, stream>>>(x, v, a, n);
    CUDA_CHECK_LAUNCH();
}
