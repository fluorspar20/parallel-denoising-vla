// Shared helpers for every CUDA program in this project:
//   CUDA_CHECK        stop with file:line if a CUDA call fails
//   Dataset           read the .bin files written by reference/export.py
//   DeviceBuffer      GPU memory that frees itself (RAII)
//   compare           max error vs. the PyTorch reference, PASS/FAIL
//   GpuTimer          time GPU work with CUDA events
#pragma once

#include <cuda_runtime.h>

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
// Reading the exported reference data
// ---------------------------------------------------------------------------

struct HostTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;   // row-major (C order), like the .bin file

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t s : shape) n *= s;
        return n;
    }
};

class Dataset {
public:
    explicit Dataset(std::string dir) : dir_(std::move(dir)) {
        // manifest.txt: "<name> <ndim> <dim0> <dim1> ..."
        std::ifstream m(dir_ + "/manifest.txt");
        if (!m) fail("cannot open " + dir_ + "/manifest.txt (run reference/export.py first)");
        std::string line;
        while (std::getline(m, line)) {
            std::istringstream ss(line);
            std::string name;
            int ndim = 0;
            ss >> name >> ndim;
            std::vector<int64_t> shape(ndim);
            for (auto& s : shape) ss >> s;
            shapes_[name] = shape;
        }
        // config.txt: "<key> <value>"
        std::ifstream c(dir_ + "/config.txt");
        if (!c) fail("cannot open " + dir_ + "/config.txt");
        std::string key, value;
        while (c >> key >> value) config_[key] = value;
    }

    HostTensor load(const std::string& name) const {
        auto it = shapes_.find(name);
        if (it == shapes_.end()) fail("tensor not in manifest: " + name);
        HostTensor t{name, it->second, {}};
        t.data.resize(t.numel());

        std::ifstream f(dir_ + "/" + name + ".bin", std::ios::binary | std::ios::ate);
        if (!f) fail("cannot open " + name + ".bin");
        const std::streamsize bytes = f.tellg();
        if (bytes != std::streamsize(t.numel() * sizeof(float)))
            fail(name + ".bin has wrong size for its manifest shape");
        f.seekg(0);
        f.read(reinterpret_cast<char*>(t.data.data()), bytes);
        return t;
    }

    // True if the manifest lists `name` (optional tensors, e.g. Picard references).
    bool has(const std::string& name) const { return shapes_.count(name) > 0; }
    const std::string& dir() const { return dir_; }

    int config_int(const std::string& key) const { return std::stoi(config(key)); }
    float config_float(const std::string& key) const { return std::stof(config(key)); }

private:
    const std::string& config(const std::string& key) const {
        auto it = config_.find(key);
        if (it == config_.end()) fail("key not in config.txt: " + key);
        return it->second;
    }
    [[noreturn]] static void fail(const std::string& msg) {
        std::fprintf(stderr, "Dataset error: %s\n", msg.c_str());
        std::exit(1);
    }

    std::string dir_;
    std::map<std::string, std::vector<int64_t>> shapes_;
    std::map<std::string, std::string> config_;
};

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
// Checking against the reference
// ---------------------------------------------------------------------------

struct CompareResult {
    double max_abs;
    double max_rel;   // max |got - want| / max |want|  (same metric as export.py)
    bool ok;
};

inline CompareResult compare(const std::string& label, const float* got, const float* want,
                             size_t n, double tol) {
    double max_abs = 0.0, max_ref = 0.0;
    bool finite = true;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) finite = false;
        max_abs = std::fmax(max_abs, std::fabs(double(got[i]) - double(want[i])));
        max_ref = std::fmax(max_ref, std::fabs(double(want[i])));
    }
    const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
    const bool ok = finite && rel <= tol;
    std::printf("  %-24s max_abs=%.3e  max_rel=%.3e  %s\n", label.c_str(), max_abs, rel,
                ok ? "PASS" : (finite ? "FAIL" : "FAIL (nan/inf)"));
    return {max_abs, rel, ok};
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
