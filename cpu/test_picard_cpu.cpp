// OpenMP CPU baseline test: the Picard scan and convergence reduction on the CPU
// (cpu/picard_cpu.h), checked like the GPU kernels (cuda/tests/test_scan.cu,
// test_converge.cu), then timed at the GPU tests' sizes for the CPU-vs-GPU comparison.
//   [1] scan vs PyTorch: rebuild the sequential trajectory ref.xs from ref.vs
//   [2] scan vs CPU double on awkward shapes; OpenMP == serial at every thread count
//   [3] vector_std vs CPU double
//   [4] step_max_change vs PyTorch Picard, every round of every exported run
//   [5] step_max_change vs CPU double on awkward shapes, NaN handling, OpenMP == serial
//   [6] timing: serial, then OpenMP at 1, 2, 4, ... threads (median of repeats)
//
// Usage: ./build/cpu/test_picard_cpu [data_dir]       (default data/small)
// Thread counts swept: 1, 2, 4, ... up to OMP_NUM_THREADS (default: all cores).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "host_data.h"
#include "picard_cpu.h"
#include "picard_ref.cuh"

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Thread counts to test and time: 1, 2, 4, ..., and the maximum itself.
// Fixed at the first call (from OMP_NUM_THREADS / the core count): later
// omp_set_num_threads calls change omp_get_max_threads, so it is not re-read.
static const std::vector<int>& thread_counts() {
    static const std::vector<int> ts = [] {
        const int max_t = omp_get_max_threads();
        std::vector<int> v;
        for (int t = 1; t < max_t; t *= 2) v.push_back(t);
        v.push_back(max_t);
        return v;
    }();
    return ts;
}

// Same values as fill_uniform in cuda/common.cuh (integer hash -> [-1, 1)).
// Rows are filled with the column partition the kernels use, so on a
// multi-socket node each thread first-touches the memory it will read.
static void fill_uniform_cpu(float* p, int rows, int n, uint32_t seed) {
#pragma omp parallel
    {
        int i0, i1;
        thread_range(n, omp_get_thread_num(), omp_get_num_threads(), i0, i1);
        for (int r = 0; r < rows; ++r)
            for (int i = i0; i < i1; ++i) {
                const size_t idx = size_t(r) * n + i;
                uint32_t x = uint32_t(idx) * 2654435761u ^ seed;
                x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
                p[idx] = float(x >> 8) * (2.0f / 16777216.0f) - 1.0f;
            }
    }
}

// Median over `repeats` of the average time of `iters` calls, in microseconds.
// One untimed warm-up call first (the first parallel region starts the threads).
template <class F>
static double time_us(F&& f, int iters, int repeats = 7) {
    f();
    std::vector<double> t(repeats);
    for (double& r : t) {
        const double t0 = omp_get_wtime();
        for (int i = 0; i < iters; ++i) f();
        r = (omp_get_wtime() - t0) * 1e6 / iters;
    }
    std::sort(t.begin(), t.end());
    return t[repeats / 2];
}

// ---------------------------------------------------------------------------
// Scan
// ---------------------------------------------------------------------------

// out[k][i] = x_s[i] + dt * sum_{j<=k} v[j][i], accumulated in double.
static std::vector<float> double_scan(const float* x_s, const float* v, double dt, int W, int n) {
    std::vector<float> out(size_t(W) * n);
    for (int i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int k = 0; k < W; ++k) {
            acc += v[size_t(k) * n + i];
            out[size_t(k) * n + i] = float(x_s[i] + dt * acc);
        }
    }
    return out;
}

// From x_s = ref.xs[s] and ref.vs[s .. s+W-1], both versions must give ref.xs[s+1 .. s+W].
// Tolerance 1e-5 as in test_scan: the sampler summed x <- x + dt*v step by step.
static bool check_scan_window(const HostTensor& xs, const HostTensor& vs, int s, int W, float dt) {
    const int n = int(xs.shape[1] * xs.shape[2]);
    const float* x_s = xs.data.data() + size_t(s) * n;
    const float* v = vs.data.data() + size_t(s) * n;
    const float* want = xs.data.data() + size_t(s + 1) * n;
    const std::string win = " x" + std::to_string(s + 1) + "..x" + std::to_string(s + W);
    std::vector<float> out(size_t(W) * n);
    scan_steps_serial(x_s, v, dt, out.data(), W, n);
    bool ok = compare("serial" + win, out.data(), want, out.size(), 1e-5).ok;
    scan_steps_omp(x_s, v, dt, out.data(), W, n);
    ok &= compare("omp" + win, out.data(), want, out.size(), 1e-5).ok;
    return ok;
}

// Serial vs double (1e-5, as test_scan), and OpenMP vs serial at every thread
// count (1e-6: same summation order, only FMA contraction may differ).
static bool check_scan_random(int W, int n, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> x(n), v(size_t(W) * n), ser(v.size()), par(v.size());
    for (auto& a : x) a = normal(rng);
    for (auto& a : v) a = normal(rng);
    const float dt = -0.1f;
    const std::vector<float> want = double_scan(x.data(), v.data(), dt, W, n);
    const std::string shape = " W=" + std::to_string(W) + " n=" + std::to_string(n);
    scan_steps_serial(x.data(), v.data(), dt, ser.data(), W, n);
    bool ok = compare("serial" + shape, ser.data(), want.data(), want.size(), 1e-5).ok;
    double worst = 0.0, max_ref = 0.0;
    for (float s : ser) max_ref = std::max(max_ref, double(std::fabs(s)));
    for (int t : thread_counts()) {
        omp_set_num_threads(t);
        scan_steps_omp(x.data(), v.data(), dt, par.data(), W, n);
        for (size_t i = 0; i < par.size(); ++i)
            worst = std::max(worst, std::fabs(double(par[i]) - ser[i]));
    }
    omp_set_num_threads(thread_counts().back());
    const double rel = max_ref > 0.0 ? worst / max_ref : worst;   // same metric as compare()
    const bool same = rel <= 1e-6;
    std::printf("  %-24s max_rel vs serial = %.3e at every thread count  %s\n",
                ("omp" + shape).c_str(), rel, same ? "PASS" : "FAIL");
    return ok && same;
}

// ---------------------------------------------------------------------------
// Reduction
// ---------------------------------------------------------------------------

static double double_std(const float* x, int n) {
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    double sq = 0.0;
    for (int i = 0; i < n; ++i) sq += (x[i] - mean) * (x[i] - mean);
    return n > 1 ? std::sqrt(sq / (n - 1)) : 0.0;
}

static bool check_std(const float* x, int n, const std::string& label) {
    const float want = float(double_std(x, n));
    const float ser = vector_std_serial(x, n);
    bool ok = compare("serial " + label, &ser, &want, 1, 1e-6).ok;
    for (int t : thread_counts()) {
        omp_set_num_threads(t);
        const float par = vector_std_omp(x, n);
        ok &= compare("omp " + label + " t=" + std::to_string(t), &par, &want, 1, 1e-6).ok;
    }
    omp_set_num_threads(thread_counts().back());
    return ok;
}

// Replays one PyTorch Picard run (same rule as test_converge.cu): for round r,
// "old" is the previous round's snapshot, except states no round had produced
// yet, which the copy-init guess sets to x_filled; "new" is snapshot r.
static bool check_max_change_vs_pytorch(const Dataset& ds, const PicardRef& ref, float scale) {
    if (ref.init != "copy") {
        std::printf("  W=%d: init=%s, skipped (this replay rebuilds copy-init guesses only)\n",
                    ref.W, ref.init.c_str());
        return true;
    }
    const int d = ds.config_int("num_steps");
    const int n = ds.config_int("horizon") * ds.config_int("action_dim");
    const HostTensor noise = ds.load("noise");
    std::vector<float> prev(size_t(d + 1) * n);
    for (int k = 0; k <= d; ++k) std::copy(noise.data.begin(), noise.data.end(), &prev[size_t(k) * n]);

    std::vector<float> ser_all, omp_all, want_all, err(ref.W);
    int filled = 0;
    for (int r = 0; r < ref.R; ++r) {
        const int s = ref.s(r), e = ref.e(r), w = e - s;
        std::vector<float> old(prev.begin() + size_t(s + 1) * n, prev.begin() + size_t(e + 1) * n);
        const float* x_filled = prev.data() + size_t(filled) * n;
        for (int k = std::max(filled, s) + 1; k <= e; ++k)
            std::copy(x_filled, x_filled + n, old.data() + size_t(k - s - 1) * n);
        const float* nw = ref.snapshot(r) + size_t(s + 1) * n;
        step_max_change_serial(nw, old.data(), w, n, scale, err.data());
        ser_all.insert(ser_all.end(), err.begin(), err.begin() + w);
        step_max_change_omp(nw, old.data(), w, n, scale, err.data());
        omp_all.insert(omp_all.end(), err.begin(), err.begin() + w);
        want_all.insert(want_all.end(), ref.err(r), ref.err(r) + w);
        prev.assign(ref.snapshot(r), ref.snapshot(r) + size_t(d + 1) * n);
        filled = std::max(filled, e);
    }
    const std::string label = "W=" + std::to_string(ref.W) + ", " + std::to_string(ref.R) + " rounds";
    bool ok = compare("serial " + label, ser_all.data(), want_all.data(), want_all.size(), 1e-5).ok;
    ok &= compare("omp " + label, omp_all.data(), want_all.data(), want_all.size(), 1e-5).ok;
    return ok;
}

// Serial vs double (1e-6, as test_converge); OpenMP must equal serial bitwise.
static bool check_max_change_random(int W, int n, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> a(size_t(W) * n), b(a.size());
    for (auto& x : a) x = normal(rng);
    for (auto& x : b) x = normal(rng);
    const float scale = 0.7f;
    std::vector<float> want(W), ser(W), par(W);
    for (int k = 0; k < W; ++k) {
        double m = 0.0;
        for (int i = 0; i < n; ++i)
            m = std::fmax(m, std::fabs(double(a[size_t(k) * n + i]) - b[size_t(k) * n + i]));
        want[k] = float(m / scale);
    }
    const std::string shape = " W=" + std::to_string(W) + " n=" + std::to_string(n);
    step_max_change_serial(a.data(), b.data(), W, n, scale, ser.data());
    bool ok = compare("serial" + shape, ser.data(), want.data(), W, 1e-6).ok;
    bool same = true;
    for (int t : thread_counts()) {
        omp_set_num_threads(t);
        step_max_change_omp(a.data(), b.data(), W, n, scale, par.data());
        same &= std::equal(par.begin(), par.end(), ser.begin());
    }
    omp_set_num_threads(thread_counts().back());
    std::printf("  %-24s bitwise equal to serial at every thread count  %s\n",
                ("omp" + shape).c_str(), same ? "PASS" : "FAIL");
    return ok && same;
}

// A NaN anywhere in step k must give err[k] = +inf (never converged), and leave
// the other steps' errors finite.
static bool check_nan() {
    const int W = 3, n = 1601;
    std::vector<float> a(size_t(W) * n, 1.f), b(a.size(), 1.f), err(W);
    a[size_t(1) * n + 777] = NAN;
    bool ok = true;
    for (int variant = 0; variant < 2; ++variant) {
        if (variant == 0) step_max_change_serial(a.data(), b.data(), W, n, 1.f, err.data());
        else step_max_change_omp(a.data(), b.data(), W, n, 1.f, err.data());
        const bool v_ok = err[0] == 0.f && std::isinf(err[1]) && err[1] > 0.f && err[2] == 0.f;
        std::printf("  %-24s err = [%g, %g, %g]  %s\n",
                    variant == 0 ? "serial NaN in step 1" : "omp NaN in step 1", err[0], err[1],
                    err[2], v_ok ? "PASS" : "FAIL");
        ok &= v_ok;
    }
    return ok;
}

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

static void print_time_header() {
    std::printf("  %-26s %10s", "", "serial");
    for (int t : thread_counts()) std::printf("  %8s", ("omp t=" + std::to_string(t)).c_str());
    std::printf("   (us per call; GB/s at the best)\n");
}

// One row: serial time, then OpenMP at each thread count, and the best GB/s.
template <class Serial, class Omp>
static void time_row(const std::string& label, double bytes, int iters, Serial&& serial, Omp&& omp) {
    omp_set_num_threads(1);
    const double t_ser = time_us(serial, iters);
    double best = t_ser;
    std::printf("  %-26s %10.2f", label.c_str(), t_ser);
    for (int t : thread_counts()) {
        omp_set_num_threads(t);
        const double us = time_us(omp, iters);
        best = std::min(best, us);
        std::printf("  %8.2f", us);
    }
    omp_set_num_threads(thread_counts().back());
    std::printf("   %6.1f GB/s\n", bytes / (best * 1e3));
}

static void time_scan(int W, int n, int iters) {
    std::vector<float> x(n), v(size_t(W) * n), out(v.size());
    fill_uniform_cpu(x.data(), 1, n, 1);
    fill_uniform_cpu(v.data(), W, n, 2);
    fill_uniform_cpu(out.data(), W, n, 3);
    const double bytes = (double(n) + 2.0 * W * n) * sizeof(float);   // read x_s, v; write out
    time_row("scan W=" + std::to_string(W) + " n=" + std::to_string(n), bytes, iters,
             [&] { scan_steps_serial(x.data(), v.data(), -0.1f, out.data(), W, n); },
             [&] { scan_steps_omp(x.data(), v.data(), -0.1f, out.data(), W, n); });
}

static void time_max_change(int W, int n, int iters) {
    std::vector<float> a(size_t(W) * n), b(a.size()), err(W);
    fill_uniform_cpu(a.data(), W, n, 1);
    fill_uniform_cpu(b.data(), W, n, 2);
    const double bytes = 2.0 * W * n * sizeof(float);   // read a, b
    time_row("max_change W=" + std::to_string(W) + " n=" + std::to_string(n), bytes, iters,
             [&] { step_max_change_serial(a.data(), b.data(), W, n, 0.7f, err.data()); },
             [&] { step_max_change_omp(a.data(), b.data(), W, n, 0.7f, err.data()); });
}

static void time_std(int n, int iters) {
    std::vector<float> x(n);
    fill_uniform_cpu(x.data(), 1, n, 1);
    volatile float sink = 0.f;   // keep the result alive
    time_row("vector_std n=" + std::to_string(n), 2.0 * n * sizeof(float), iters,
             [&] { sink = vector_std_serial(x.data(), n); },
             [&] { sink = vector_std_omp(x.data(), n); });
    (void)sink;
}

// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    std::printf("OpenMP CPU baseline: max threads %d, SIMD %s (build: %s)\n",
                thread_counts().back(), kPicardSimd ? "on" : "off (scalar build)",
#if defined(__clang__)
                "clang " __clang_version__
#elif defined(__GNUC__)
                "gcc " __VERSION__
#else
                "unknown compiler"
#endif
    );
    std::printf("data: %s\n", dir.c_str());
    const Dataset ds(dir);
    const int d = ds.config_int("num_steps");
    const float dt = -1.0f / d;
    const HostTensor xs = ds.load("ref.xs");   // [d+1, H, A]
    const HostTensor vs = ds.load("ref.vs");   // [d, H, A]
    const HostTensor noise = ds.load("noise");
    const int n = int(xs.shape[1] * xs.shape[2]);
    bool ok = true;

    std::printf("\n[1] scan: rebuild PyTorch's sequential trajectory from its velocities (tol 1e-5)\n");
    ok &= check_scan_window(xs, vs, 0, d, dt);
    if (d >= 4) ok &= check_scan_window(xs, vs, d / 3, d / 2, dt);

    std::printf("\n[2] scan vs CPU double on awkward shapes (tol 1e-5); omp vs serial\n");
    std::mt19937 rng(7);
    for (int W : {1, 2, 3, 5, 10, 16, 32})
        for (int nn : {1, 33, n, n + 1}) ok &= check_scan_random(W, nn, rng);

    std::printf("\n[3] vector_std vs CPU double (tol 1e-6)\n");
    ok &= check_std(noise.data.data(), n, "std(noise)");
    std::normal_distribution<float> normal(0.5f, 2.f);
    for (int nn : {2, 33, 1601, 5000}) {
        std::vector<float> x(nn);
        for (auto& a : x) a = normal(rng);
        ok &= check_std(x.data(), nn, "n=" + std::to_string(nn));
    }

    std::printf("\n[4] step_max_change vs PyTorch Picard, every round (tol 1e-5)\n");
    const float scale = vector_std_omp(noise.data.data(), n);
    int found = 0;
    for (int W = 1; W <= 16; ++W) {
        if (!PicardRef::exists(ds, W)) continue;
        ok &= check_max_change_vs_pytorch(ds, PicardRef(ds, W), scale);
        ++found;
    }
    if (found == 0) {
        std::printf("  no Picard reference found: run reference/export_picard.py --W 5 --tol 1e-2\n");
        ok = false;
    }

    std::printf("\n[5] step_max_change vs CPU double on awkward shapes (tol 1e-6), NaN handling\n");
    for (int W : {1, 3, 16})
        for (int nn : {1, 33, n + 1}) ok &= check_max_change_random(W, nn, rng);
    ok &= check_nan();

    std::printf("\n[6] timing (median of 7 repeats)\n");
    print_time_header();
    std::printf("  our model, n = H*A = %d\n", n);
    for (int W : {1, 2, 4, 5, 8, 10, 16}) time_scan(W, n, 2000);
    for (int W : {1, 2, 5, 10, 16}) time_max_change(W, n, 2000);
    time_std(n, 2000);
    std::printf("  large n (bandwidth-bound; same sizes as test_scan)\n");
    for (int W : {4, 16, 32}) time_scan(W, 1 << 20, 10);
    for (int W : {4, 16, 32}) time_max_change(W, 1 << 20, 10);

    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
