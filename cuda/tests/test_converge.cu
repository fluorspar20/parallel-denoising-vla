// Phase 3 convergence-check test: the Picard reductions (kernels/converge.cuh).
//   [1] vector_std: the error scale std(x_0) vs a CPU double version
//       (unbiased n-1 divisor, like torch's x0.std())
//   [2] step_max_change vs PyTorch: every round's err_k of every exported
//       Picard reference (reference/export_picard.py), from its snapshots
//   [3] vs a CPU double version on awkward shapes, and a NaN must never converge
//   [4] timing at our model's size
//
// Usage: ./build/test_converge [data_dir]      (default data/small)

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "common.cuh"
#include "kernels/converge.cuh"
#include "picard_ref.cuh"

static double cpu_std(const float* x, int n) {
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    double sq = 0.0;
    for (int i = 0; i < n; ++i) sq += (x[i] - mean) * (x[i] - mean);
    return n > 1 ? std::sqrt(sq / (n - 1)) : 0.0;
}

static bool check_std(const float* x, int n, const std::string& label) {
    DeviceBuffer dx(n), dout(1);
    dx.upload(x, n);
    vector_std(dx.ptr, n, dout.ptr);
    const float want = float(cpu_std(x, n));
    return compare(label, dout.download().data(), &want, 1, 1e-6).ok;
}

// Replays one PyTorch Picard run: for every round r, the states the round
// compared against ("old") are the previous round's snapshot, except states no
// round had produced yet, which the copy-init guess sets to x_filled. The
// kernel must reproduce the exported err_k from new = snapshot r and old.
// All rounds of one W are checked as one vector (one PASS/FAIL line per W).
static bool check_vs_pytorch(const Dataset& ds, const PicardRef& ref, const float* d_scale) {
    if (ref.init != "copy") {
        std::printf("  W=%d: init=%s, skipped (this replay rebuilds copy-init guesses only)\n",
                    ref.W, ref.init.c_str());
        return true;
    }
    const int d = ds.config_int("num_steps");
    const int n = ds.config_int("horizon") * ds.config_int("action_dim");
    const HostTensor noise = ds.load("noise");
    std::vector<float> prev(size_t(d + 1) * n);   // trajectory before round r
    for (int k = 0; k <= d; ++k) std::copy(noise.data.begin(), noise.data.end(), &prev[size_t(k) * n]);

    DeviceBuffer dnew(size_t(ref.W) * n), dold(size_t(ref.W) * n), derr(ref.W);
    std::vector<float> got_all, want_all;
    int filled = 0;
    for (int r = 0; r < ref.R; ++r) {
        const int s = ref.s(r), e = ref.e(r), w = e - s;
        std::vector<float> old(prev.begin() + size_t(s + 1) * n, prev.begin() + size_t(e + 1) * n);
        const float* x_filled = prev.data() + size_t(filled) * n;
        for (int k = std::max(filled, s) + 1; k <= e; ++k)          // stale: copy of x_filled
            std::copy(x_filled, x_filled + n, old.data() + size_t(k - s - 1) * n);
        dnew.upload(ref.snapshot(r) + size_t(s + 1) * n, size_t(w) * n);
        dold.upload(old.data(), size_t(w) * n);
        step_max_change(dnew.ptr, dold.ptr, w, n, d_scale, derr.ptr);
        const std::vector<float> got = derr.download();
        got_all.insert(got_all.end(), got.begin(), got.begin() + w);
        want_all.insert(want_all.end(), ref.err(r), ref.err(r) + w);
        prev.assign(ref.snapshot(r), ref.snapshot(r) + size_t(d + 1) * n);
        filled = std::max(filled, e);
    }
    const std::string label = "W=" + std::to_string(ref.W) + ", " + std::to_string(ref.R) +
                              " rounds";
    return compare(label, got_all.data(), want_all.data(), got_all.size(), 1e-5).ok;
}

static bool check_random(int W, int n, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> a(size_t(W) * n), b(a.size());
    for (auto& x : a) x = normal(rng);
    for (auto& x : b) x = normal(rng);
    const float scale = 0.7f;
    std::vector<float> want(W);
    for (int k = 0; k < W; ++k) {
        double m = 0.0;
        for (int i = 0; i < n; ++i)
            m = std::fmax(m, std::fabs(double(a[size_t(k) * n + i]) - b[size_t(k) * n + i]));
        want[k] = float(m / scale);
    }
    DeviceBuffer da(a), db(b), dscale(std::vector<float>{scale}), derr(W);
    step_max_change(da.ptr, db.ptr, W, n, dscale.ptr, derr.ptr);
    const std::string label = "W=" + std::to_string(W) + " n=" + std::to_string(n);
    return compare(label, derr.download().data(), want.data(), W, 1e-6).ok;
}

// A NaN anywhere in step k must give err[k] = +inf (not converged), and leave
// the other steps' errors finite.
static bool check_nan() {
    const int W = 3, n = 1601;
    std::vector<float> a(size_t(W) * n, 1.f), b(a.size(), 1.f);
    a[size_t(1) * n + 777] = NAN;
    DeviceBuffer da(a), db(b), dscale(std::vector<float>{1.f}), derr(W);
    step_max_change(da.ptr, db.ptr, W, n, dscale.ptr, derr.ptr);
    const std::vector<float> err = derr.download();
    const bool ok = err[0] == 0.f && std::isinf(err[1]) && err[1] > 0.f && err[2] == 0.f;
    std::printf("  %-24s err = [%g, %g, %g]  %s\n", "NaN in step 1", err[0], err[1], err[2],
                ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    print_device_info();
    std::printf("data: %s\n", dir.c_str());
    const Dataset ds(dir);
    const int n = ds.config_int("horizon") * ds.config_int("action_dim");
    const HostTensor noise = ds.load("noise");
    bool ok = true;

    std::printf("\n[1] vector_std vs CPU double (tol 1e-6)\n");
    ok &= check_std(noise.data.data(), n, "std(noise)");
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.5f, 2.f);
    for (int nn : {2, 33, 1601, 5000}) {
        std::vector<float> x(nn);
        for (auto& v : x) v = normal(rng);
        ok &= check_std(x.data(), nn, "std n=" + std::to_string(nn));
    }

    std::printf("\n[2] step_max_change vs PyTorch Picard, every round (tol 1e-5)\n");
    DeviceBuffer dnoise(noise.data), dscale(1);
    vector_std(dnoise.ptr, n, dscale.ptr);       // the scale the sampler will use
    int found = 0;
    for (int W = 1; W <= 16; ++W) {
        if (!PicardRef::exists(ds, W)) continue;
        ok &= check_vs_pytorch(ds, PicardRef(ds, W), dscale.ptr);
        ++found;
    }
    if (found == 0) {
        std::printf("  no Picard reference found: run reference/export_picard.py --W 5 --tol 1e-2\n");
        ok = false;
    }

    std::printf("\n[3] vs CPU double on awkward shapes (tol 1e-6), and NaN handling\n");
    for (int W : {1, 3, 16})
        for (int nn : {1, 33, n + 1}) ok &= check_random(W, nn, rng);
    ok &= check_nan();

    std::printf("\n[4] timing at n = %d (average of 200 launches)\n", n);
    std::printf("  vector_std:                 %7.2f us\n",
                time_us([&](int) { vector_std(dnoise.ptr, n, dscale.ptr); }, 200));
    for (int W : {1, 2, 5, 10, 16}) {
        DeviceBuffer da(size_t(W) * n), db(size_t(W) * n), derr(W);
        fill_uniform(da.ptr, da.n, 1);
        fill_uniform(db.ptr, db.n, 2);
        const float us =
            time_us([&](int) { step_max_change(da.ptr, db.ptr, W, n, dscale.ptr, derr.ptr); }, 200);
        std::printf("  step_max_change W=%-3d       %7.2f us\n", W, us);
    }

    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
