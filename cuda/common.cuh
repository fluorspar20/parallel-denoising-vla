// Shared helpers for every CUDA program in this project:
//   CUDA_CHECK        stop with file:line if a CUDA call fails
//   Dataset           read the .bin files written by reference/export.py
//   DeviceBuffer      GPU memory that frees itself (RAII)
//   compare           max error vs. the PyTorch reference, PASS/FAIL
//   GpuTimer          time GPU work with CUDA events
#pragma once

#include <cuda_runtime.h>

#include "host_data.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

// Every CUDA API call returns a cudaError_t. Ignoring it means bugs fail silently.
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n  in: %s\n",         \
                         __FILE__, __LINE__, cudaGetErrorString(err_), #call);  \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// Kernel launches return nothing. A bad launch configuration is reported by
// cudaGetLastError(); a crash *inside* the kernel shows up at the next
// synchronising call (e.g. cudaMemcpy, cudaDeviceSynchronize).
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

inline void print_device_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    std::printf("GPU: %s | compute capability %d.%d | %d SMs | %.1f GiB | L2 %.0f MiB\n",
                p.name, p.major, p.minor, p.multiProcessorCount,
                p.totalGlobalMem / 1073741824.0, p.l2CacheSize / 1048576.0);
}


// ---------------------------------------------------------------------------
// GPU memory
// ---------------------------------------------------------------------------

// Owns `n` elements of type T in GPU memory; freed automatically when it goes
// out of scope. DeviceBuffer (= DeviceArray<float>) is the common case.
template <class T>
struct DeviceArray {
    T* ptr = nullptr;
    size_t n = 0;

    DeviceArray() = default;
    explicit DeviceArray(size_t count) : n(count) {
        CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
    }
    explicit DeviceArray(const std::vector<T>& host) : DeviceArray(host.size()) {
        upload(host.data(), host.size());
    }
    ~DeviceArray() {
        if (ptr) cudaFree(ptr);
    }
    // Not copyable (two owners would free twice); movable.
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    DeviceArray(DeviceArray&& o) noexcept : ptr(o.ptr), n(o.n) { o.ptr = nullptr; o.n = 0; }
    DeviceArray& operator=(DeviceArray&& o) noexcept {
        if (this != &o) {
            if (ptr) cudaFree(ptr);
            ptr = o.ptr; n = o.n;
            o.ptr = nullptr; o.n = 0;
        }
        return *this;
    }

    // host -> device
    void upload(const T* host, size_t count, size_t offset = 0) {
        CUDA_CHECK(cudaMemcpy(ptr + offset, host, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    // device -> host (waits for all earlier GPU work to finish)
    std::vector<T> download() const {
        std::vector<T> host(n);
        CUDA_CHECK(cudaMemcpy(host.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
};

using DeviceBuffer = DeviceArray<float>;

// Fill GPU memory with pseudo-random values in [-1, 1) (a cheap integer hash per
// index; no state). Used for timing buffers: all-zero data can run faster than
// real data because the GPU draws less power multiplying zeros.
//
// "Grid-stride loop": a fixed number of threads walks over any n, each thread
// handling elements i, i + stride, i + 2*stride, ...
__global__ void fill_uniform_kernel(float* p, size_t n, uint32_t seed) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        uint32_t x = uint32_t(i) * 2654435761u ^ seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        p[i] = float(x >> 8) * (2.0f / 16777216.0f) - 1.0f;
    }
}

inline void fill_uniform(float* p, size_t n, uint32_t seed = 1) {
    fill_uniform_kernel<<<1024, 256>>>(p, n, seed);
    CUDA_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

// CUDA events are timestamps placed in the GPU's work queue, so they measure
// when the GPU actually ran the work, not when the CPU asked for it.
class GpuTimer {
public:
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    void start(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(start_, s)); }
    float stop_ms(cudaStream_t s = 0) {
        CUDA_CHECK(cudaEventRecord(stop_, s));
        CUDA_CHECK(cudaEventSynchronize(stop_));   // wait for the GPU to reach it
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }

private:
    cudaEvent_t start_, stop_;
};

// Average GPU time of launch(i) for i = 0..iters-1, in microseconds.
// One warm-up call first (the first launch of a kernel pays one-time setup costs).
template <class Launch>
inline float time_us(Launch&& launch, int iters) {
    launch(0);
    CUDA_CHECK(cudaDeviceSynchronize());
    GpuTimer timer;
    timer.start();
    for (int i = 0; i < iters; ++i) launch(i);
    return 1000.f * timer.stop_ms() / iters;
}
