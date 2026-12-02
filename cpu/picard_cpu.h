// OpenMP CPU baseline for the Picard scan and convergence reduction
// (PLAN.md, Phase 4; docs/phase4/openmp-plan.md). Same arguments, layout and
// results as the GPU kernels in cuda/kernels/scan.cuh and converge.cuh:
//
//   scan_steps        out[k][i] = x_s[i] + dt * (v[0][i] + ... + v[k][i]),  k = 0 .. W-1
//   vector_std        scale = std(x_0), unbiased (n - 1), like torch's x0.std()
//   step_max_change   err[k] = max_i |a[k][i] - b[k][i]| / scale  (a NaN difference = +inf)
//
//   v, a, b, out [W, n] row-major (row k = step s+k), x_s [n]; n = H*A = 1600 for our model.
//
// Each function has a *_serial version (the reference: plain loops, one thread)
// and an *_omp version (OpenMP threads + SIMD). The *_omp versions use the
// thread count set with omp_set_num_threads / OMP_NUM_THREADS.
//
// Vectorisation is switchable at compile time so its effect can be measured
// on its own: build with -DPICARD_NO_SIMD (and -fno-tree-vectorize) for the
// scalar variant. The Makefile's `cpu` target builds both.
//
// Results vs the serial versions:
//   scan             same summation order per column (running sum over k), so it
//                    differs from serial only by FMA contraction (~1 ulp)
//   step_max_change  max is order-independent: bitwise equal
//   vector_std       sums in a different order (per thread, then combined), in double
#pragma once

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define PICARD_PRAGMA(x) _Pragma(#x)
#ifdef PICARD_NO_SIMD
#define PICARD_SIMD(clauses)
constexpr bool kPicardSimd = false;
#else
#define PICARD_SIMD(clauses) PICARD_PRAGMA(omp simd clauses)
constexpr bool kPicardSimd = true;
#endif

// |a - b|, with NaN mapped to +inf so that a broken state never looks converged
// (a plain max would drop the NaN). Written as a compare + select so it vectorises.
inline float abs_diff_or_inf_cpu(float a, float b) {
    const float d = std::fabs(a - b);
    return d != d ? INFINITY : d;
}

// Columns [i0, i1) owned by thread `tid` of `nt`: contiguous, sizes differ by at most 1.
inline void thread_range(int n, int tid, int nt, int& i0, int& i1) {
    const int base = n / nt, extra = n % nt;
    i0 = tid * base + std::min(tid, extra);
    i1 = i0 + base + (tid < extra ? 1 : 0);
}

// ===========================================================================
// Scan
// ===========================================================================

// Reference: one column at a time, a running sum down the W steps (the same
// algorithm one GPU thread runs in scan_steps_kernel). The inner loop is strided
// by n, so it does not vectorise.
inline void scan_steps_serial(const float* x_s, const float* v, float dt, float* out, int W,
                              int n) {
    for (int i = 0; i < n; ++i) {
        const float x0 = x_s[i];
        float acc = 0.f;
        for (int k = 0; k < W; ++k) {
            acc += v[size_t(k) * n + i];
            out[size_t(k) * n + i] = x0 + dt * acc;
        }
    }
}

// OpenMP + SIMD: each thread owns a contiguous range of columns and walks it in
// blocks of kScanBlock columns. Within a block the loops are swapped (steps
// outer, columns inner), so the inner loop is unit-stride and vectorises; the
// block's running sums (acc) stay in L1. Same per-column summation order as the
// serial version and the GPU kernel.
constexpr int kScanBlock = 512;   // 2 KB of running sums

inline void scan_steps_omp(const float* x_s, const float* v, float dt, float* out, int W, int n) {
#pragma omp parallel
    {
        int i0, i1;
        thread_range(n, omp_get_thread_num(), omp_get_num_threads(), i0, i1);
        float acc[kScanBlock];
        for (int b0 = i0; b0 < i1; b0 += kScanBlock) {
            const int len = std::min(kScanBlock, i1 - b0);
            const float* xs = x_s + b0;
            PICARD_SIMD()
            for (int i = 0; i < len; ++i) acc[i] = 0.f;
            for (int k = 0; k < W; ++k) {
                const float* vk = v + size_t(k) * n + b0;
                float* ok = out + size_t(k) * n + b0;
                PICARD_SIMD()
                for (int i = 0; i < len; ++i) {
                    const float a = acc[i] + vk[i];
                    acc[i] = a;
                    ok[i] = xs[i] + dt * a;
                }
            }
        }
    }
}

// ===========================================================================
// Reduction: error scale
// ===========================================================================

// Two passes (mean, then squared deviations), accumulated in double.
inline float vector_std_serial(const float* x, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += x[i];
    const double mean = sum / n;
    double sq = 0.0;
    for (int i = 0; i < n; ++i) {
        const double dev = x[i] - mean;
        sq += dev * dev;
    }
    return n > 1 ? float(std::sqrt(sq / (n - 1))) : 0.f;
}

inline float vector_std_omp(const float* x, int n) {
    double sum = 0.0, sq = 0.0;
#pragma omp parallel
    {
        int i0, i1;
        thread_range(n, omp_get_thread_num(), omp_get_num_threads(), i0, i1);
        double s = 0.0;
        PICARD_SIMD(reduction(+ : s))
        for (int i = i0; i < i1; ++i) s += x[i];
#pragma omp atomic
        sum += s;
#pragma omp barrier
        const double mean = sum / n;
        double q = 0.0;
        PICARD_SIMD(reduction(+ : q))
        for (int i = i0; i < i1; ++i) {
            const double dev = x[i] - mean;
            q += dev * dev;
        }
#pragma omp atomic
        sq += q;
    }
    return n > 1 ? float(std::sqrt(sq / (n - 1))) : 0.f;
}

// ===========================================================================
// Reduction: per-step max change
// ===========================================================================

inline void step_max_change_serial(const float* a, const float* b, int W, int n, float scale,
                                   float* err) {
    for (int k = 0; k < W; ++k) {
        const float* ak = a + size_t(k) * n;
        const float* bk = b + size_t(k) * n;
        float m = 0.f;
        for (int i = 0; i < n; ++i) m = std::max(m, abs_diff_or_inf_cpu(ak[i], bk[i]));
        err[k] = m / scale;
    }
}

// One parallel region for all W steps (one fork/join per call, not W): each
// thread takes a contiguous range of columns, computes its max for every step,
// and the per-step maxima are combined with an array-section reduction.
//
// The max is taken over the float's bit pattern as an unsigned int. Every d is
// >= 0 or +inf (NaN was mapped to +inf), and for non-negative floats the bit
// patterns order exactly like the values, so the result is bitwise the same as
// a float max. Why: without -ffast-math, clang does not vectorise a float max
// reduction (it must allow for NaN), but an unsigned max vectorises everywhere.
constexpr int kMaxStepsCpu = 64;

inline uint32_t float_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
}
inline float bits_float(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

inline void step_max_change_omp(const float* a, const float* b, int W, int n, float scale,
                                float* err) {
    if (W < 1 || W > kMaxStepsCpu) {
        std::fprintf(stderr, "step_max_change_omp: W=%d outside 1..%d\n", W, kMaxStepsCpu);
        std::exit(1);
    }
    uint32_t m[kMaxStepsCpu] = {};   // bits of 0.0f = 0
#pragma omp parallel reduction(max : m[:W])
    {
        int i0, i1;
        thread_range(n, omp_get_thread_num(), omp_get_num_threads(), i0, i1);
        for (int k = 0; k < W; ++k) {
            const float* ak = a + size_t(k) * n;
            const float* bk = b + size_t(k) * n;
            uint32_t mk = 0;
            PICARD_SIMD(reduction(max : mk))
            for (int i = i0; i < i1; ++i) {
                const uint32_t d = float_bits(abs_diff_or_inf_cpu(ak[i], bk[i]));
                mk = d > mk ? d : mk;
            }
            m[k] = std::max(m[k], mk);
        }
    }
    for (int k = 0; k < W; ++k) err[k] = bits_float(m[k]) / scale;
}
