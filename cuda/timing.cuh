// Repeated timing with medians, for benchmarks whose numbers go into the docs.
//
// common.cuh's time_us returns one average, which is fine inside a test. For
// reported numbers we follow the project rule (CLAUDE.md): run-to-run noise is
// 5-15%, so time each variant several times and report the MEDIAN. A benchmark
// takes one sample per variant per repeat, in turn (A B C A B C ...), so a slow
// drift of the GPU clock affects every variant alike instead of the last one.
//
//   const float us = sample_us(stream, [&] { work(); }, iters);   // one sample
//   Summary t = summarize(samples);                                 // median, spread
//
// sample_us uses CUDA events on `stream`, so it measures GPU time from the
// first piece of work to the last, INCLUDING any time the GPU sits idle while
// the CPU launches kernels or waits for a result: for a CPU-driven loop such
// as the eager Picard sampler that idle time is part of the real cost.
#pragma once

#include <algorithm>
#include <chrono>
#include <vector>

#include "common.cuh"

// Average time of one f() call over `iters` back-to-back calls, in microseconds.
// Waits for earlier work on the stream first, so it is not counted.
template <class F>
inline float sample_us(cudaStream_t stream, F&& f, int iters) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    GpuTimer t;
    t.start(stream);
    for (int i = 0; i < iters; ++i) f();
    return 1000.f * t.stop_ms(stream) / iters;
}

// Same, measured on the CPU clock (cross-check for CPU-driven loops: should
// agree with sample_us to within a few microseconds).
template <class F>
inline float sample_wall_us(cudaStream_t stream, F&& f, int iters) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) f();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<float, std::micro>(t1 - t0).count() / iters;
}

struct Summary {
    float median = 0.f, min = 0.f, max = 0.f;
    int n = 0;
    // Spread as a fraction of the median: (max - min) / median.
    float spread() const { return median > 0.f ? (max - min) / median : 0.f; }
};

inline Summary summarize(std::vector<float> v) {
    Summary s;
    s.n = int(v.size());
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    const size_t h = v.size() / 2;
    s.median = v.size() % 2 ? v[h] : 0.5f * (v[h - 1] + v[h]);
    s.min = v.front();
    s.max = v.back();
    return s;
}
