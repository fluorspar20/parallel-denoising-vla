// Phase 3 fused Picard update test (kernels/picard_update.cuh).
//   [1] vs a CPU double version AND vs the separate kernels (scan_steps +
//       step_max_change + host frontier) on awkward shapes; rows outside the
//       window must stay untouched
//   [2] vs PyTorch: every round of every exported Picard reference
//       (reference/export_picard.py): new states, err_k, and the window advance
//       (= the next round's start s, or d after the last round)
//   [3] the frontier rule on hand-made cases: nothing moved -> W, first state
//       moved -> 1, err == tol counts as converged, NaN never converges
//   [4] timing: one fused launch vs the separate kernels (+ the state copy), and
//       the cost of reading the advance back to the CPU each round
//
// Usage: ./build/test_picard_update [data_dir]      (default data/small)

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "common.cuh"
#include "kernels/converge.cuh"
#include "kernels/picard_update.cuh"
#include "kernels/scan.cuh"
#include "picard_ref.cuh"

// The frontier rule of reference/picard.py, from a window's errors:
// advance = (first j with err[j] > tol) + 1, or W if there is none.
// A NaN error counts as not converged (the kernels turn NaN changes into +inf).
static int host_advance(const float* err, int W, float tol) {
    for (int j = 0; j < W; ++j)
        if (std::isnan(err[j]) || err[j] > tol) return j + 1;
    return W;
}

static bool check_int(const std::string& label, int got, int want) {
    const bool ok = got == want;
    std::printf("  %-24s got=%d want=%d  %s\n", label.c_str(), got, want, ok ? "PASS" : "FAIL");
    return ok;
}

// Rows the kernel must not write (x_s and everything after the window) are
// compared bit for bit.
static bool check_untouched(const std::string& label, const float* got, const float* want,
                            size_t n) {
    const bool ok = std::equal(got, got + n, want);
    std::printf("  %-24s %s\n", label.c_str(), ok ? "unchanged  PASS" : "MODIFIED  FAIL");
    return ok;
}

// ---------------------------------------------------------------------------
// [1] Random window: trajectory rows x_s, x_{s+1..s+W} (old guesses), and one
// guard row after the window that must not change.
// ---------------------------------------------------------------------------
static bool check_random(int W, int n, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.f, 1.f);
    const float dt = -0.1f, scale = 0.8f;
    const size_t rows = size_t(W) + 2;                     // x_s, W states, guard
    std::vector<float> traj(rows * n), v(size_t(W) * n);
    for (auto& x : traj) x = normal(rng);
    for (auto& x : v) x = normal(rng);

    // CPU double: states, errors.
    std::vector<float> want_x(size_t(W) * n), want_err(W);
    {
        std::vector<double> acc(n, 0.0);
        for (int k = 0; k < W; ++k) {
            double m = 0.0;
            for (int i = 0; i < n; ++i) {
                acc[i] += v[size_t(k) * n + i];
                const double nw = double(traj[i]) + double(dt) * acc[i];
                m = std::fmax(m, std::fabs(nw - traj[size_t(k + 1) * n + i]));
                want_x[size_t(k) * n + i] = float(nw);
            }
            want_err[k] = float(m / scale);
        }
    }
    // A tolerance between the errors, so the advance is neither always 1 nor W.
    std::vector<float> sorted(want_err);
    std::sort(sorted.begin(), sorted.end());
    const float tol = sorted[W / 2];

    // Fused kernel.
    DeviceBuffer dtraj(traj), dv(v), dscale(std::vector<float>{scale}), derr(W);
    DeviceArray<int> dadv(1);
    picard_update(dtraj.ptr, dv.ptr, dt, W, n, dscale.ptr, tol, derr.ptr, dadv.ptr);
    const std::vector<float> got_traj = dtraj.download();
    const std::vector<float> got_err = derr.download();
    const int got_adv = dadv.download()[0];

    // Separate kernels on the same input.
    DeviceBuffer dtraj2(traj), dout(size_t(W) * n), derr2(W);
    scan_steps(dtraj2.ptr, dv.ptr, dt, dout.ptr, W, n);
    step_max_change(dout.ptr, dtraj2.ptr + n, W, n, dscale.ptr, derr2.ptr);
    const std::vector<float> sep_x = dout.download();
    const std::vector<float> sep_err = derr2.download();

    const std::string tag = "W=" + std::to_string(W) + " n=" + std::to_string(n);
    const float* got_x = got_traj.data() + n;
    bool ok = true;
    ok &= compare(tag + " x vs cpu", got_x, want_x.data(), want_x.size(), 1e-6).ok;
    ok &= compare(tag + " err vs cpu", got_err.data(), want_err.data(), W, 1e-5).ok;
    ok &= compare(tag + " x vs separate", got_x, sep_x.data(), sep_x.size(), 1e-6).ok;
    ok &= compare(tag + " err vs separate", got_err.data(), sep_err.data(), W, 1e-6).ok;
    ok &= check_int(tag + " advance", got_adv, host_advance(got_err.data(), W, tol));
    ok &= check_untouched(tag + " x_s", got_traj.data(), traj.data(), n);
    ok &= check_untouched(tag + " guard row", got_traj.data() + (rows - 1) * n,
                          traj.data() + (rows - 1) * n, n);
    return ok;
}

// ---------------------------------------------------------------------------
// [2] Replay every round of one exported PyTorch run on the GPU trajectory.
// Before round r the trajectory is the previous snapshot, with the copy-init
// guess (x_filled) in states no round had produced yet. The velocities the
// round used are recovered (in double) from its new states:
//   v_j = (x_{s+1+j}^new - x_{s+j}^new) / dt,  with x_s^new = x_s.
// ---------------------------------------------------------------------------
static bool check_vs_pytorch(const Dataset& ds, const PicardRef& ref, const float* d_scale) {
    if (ref.init != "copy") {
        std::printf("  W=%d: init=%s, skipped (this replay rebuilds copy-init guesses only)\n",
                    ref.W, ref.init.c_str());
        return true;
    }
    const int d = ds.config_int("num_steps");
    const int n = ds.config_int("horizon") * ds.config_int("action_dim");
    const float dt = -1.0f / d;
    const size_t traj_n = size_t(d + 1) * n;
    const HostTensor noise = ds.load("noise");
    std::vector<float> prev(traj_n);                        // trajectory before round r
    for (int k = 0; k <= d; ++k) std::copy(noise.data.begin(), noise.data.end(), &prev[size_t(k) * n]);

    DeviceBuffer dtraj(traj_n), dv(size_t(ref.W) * n), derr(ref.W);
    DeviceArray<int> dadv(1);
    std::vector<float> got_x, want_x, got_err, want_err;
    bool untouched = true, adv_ok = true;
    float margin = INFINITY;                                // closest |err - tol| / tol
    int filled = 0;
    for (int r = 0; r < ref.R; ++r) {
        const int s = ref.s(r), e = ref.e(r), w = e - s;
        const float* snap = ref.snapshot(r);

        std::vector<float> old(prev);                       // with the stale guesses
        for (int k = filled + 1; k <= e; ++k)
            std::copy(prev.data() + size_t(filled) * n, prev.data() + size_t(filled + 1) * n,
                      old.data() + size_t(k) * n);

        std::vector<float> v(size_t(w) * n);
        for (int j = 0; j < w; ++j)
            for (int i = 0; i < n; ++i) {
                const double hi = snap[size_t(s + 1 + j) * n + i];
                const double lo = j == 0 ? old[size_t(s) * n + i] : snap[size_t(s + j) * n + i];
                v[size_t(j) * n + i] = float((hi - lo) / dt);
            }

        dtraj.upload(old.data(), traj_n);
        dv.upload(v.data(), v.size());
        picard_update(dtraj.ptr + size_t(s) * n, dv.ptr, dt, w, n, d_scale, ref.tol, derr.ptr,
                      dadv.ptr);
        const std::vector<float> traj = dtraj.download();
        const std::vector<float> err = derr.download();
        const int adv = dadv.download()[0];

        got_x.insert(got_x.end(), traj.begin() + size_t(s + 1) * n, traj.begin() + size_t(e + 1) * n);
        want_x.insert(want_x.end(), snap + size_t(s + 1) * n, snap + size_t(e + 1) * n);
        got_err.insert(got_err.end(), err.begin(), err.begin() + w);
        want_err.insert(want_err.end(), ref.err(r), ref.err(r) + w);
        untouched &= std::equal(traj.begin(), traj.begin() + size_t(s + 1) * n, old.begin()) &&
                     std::equal(traj.begin() + size_t(e + 1) * n, traj.end(),
                                old.begin() + size_t(e + 1) * n);

        const int want_adv = (r + 1 < ref.R ? ref.s(r + 1) : d) - s;
        if (adv != want_adv) {
            std::printf("  W=%d round %d (s=%d, e=%d): advance %d, PyTorch %d\n", ref.W, r, s, e,
                        adv, want_adv);
            adv_ok = false;
        }
        for (int j = 0; j < w; ++j) margin = std::fmin(margin, std::fabs(ref.err(r)[j] - ref.tol) / ref.tol);

        prev.assign(snap, snap + traj_n);
        filled = std::max(filled, e);
    }
    const std::string tag = "W=" + std::to_string(ref.W) + ", " + std::to_string(ref.R) + " rounds";
    bool ok = true;
    ok &= compare(tag + " x", got_x.data(), want_x.data(), got_x.size(), 1e-5).ok;
    ok &= compare(tag + " err", got_err.data(), want_err.data(), got_err.size(), 1e-5).ok;
    std::printf("  %-24s %s  (closest err to tol: %.1e relative)\n", (tag + " advance").c_str(),
                adv_ok ? "all rounds match  PASS" : "FAIL", margin);
    ok &= adv_ok;
    std::printf("  %-24s %s\n", (tag + " outside window").c_str(),
                untouched ? "unchanged  PASS" : "MODIFIED  FAIL");
    return ok && untouched;
}

// ---------------------------------------------------------------------------
// [3] Frontier cases. v = 0, so every new state equals x_s = 1; the old guess
// of state j is 1 + change[j] in one column, so err[j] = |change[j]| (scale 1).
// ---------------------------------------------------------------------------
static bool check_frontier(const std::string& label, std::vector<float> change, int want_adv,
                           bool nan_in_v = false) {
    const int W = int(change.size()), n = 1601, col = 777;
    const float tol = 0.5f;                                 // exact in binary
    std::vector<float> traj(size_t(W + 1) * n, 1.f), v(size_t(W) * n, 0.f);
    for (int j = 0; j < W; ++j) traj[size_t(j + 1) * n + col] += change[j];
    if (nan_in_v) v[size_t(2) * n + col] = NAN;             // poisons states 2.. via the sum
    DeviceBuffer dtraj(traj), dv(v), dscale(std::vector<float>{1.f}), derr(W);
    DeviceArray<int> dadv(1);
    picard_update(dtraj.ptr, dv.ptr, 0.25f, W, n, dscale.ptr, tol, derr.ptr, dadv.ptr);
    const std::vector<float> err = derr.download();
    const int adv = dadv.download()[0];

    std::string errs;
    for (int j = 0; j < W; ++j) errs += (j ? ", " : "") + std::to_string(err[j]).substr(0, 4);
    const bool ok = adv == want_adv;
    std::printf("  %-28s err=[%s]  advance %d (want %d)  %s\n", label.c_str(), errs.c_str(), adv,
                want_adv, ok ? "PASS" : "FAIL");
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

    std::printf("\n[1] fused vs CPU double and vs the separate kernels (tol 1e-6 / 1e-5)\n");
    std::mt19937 rng(7);
    for (int W : {1, 2, 5, 10, 32})
        for (int nn : {1, 33, 1025, n, kPicardMaxN}) ok &= check_random(W, nn, rng);

    std::printf("\n[2] vs PyTorch Picard, every round: states, err_k, advance (tol 1e-5)\n");
    DeviceBuffer dnoise(noise.data), dscale(1);
    vector_std(dnoise.ptr, n, dscale.ptr);                  // the scale the sampler will use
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

    std::printf("\n[3] frontier rule (tol 0.5): advance = first err > tol, plus 1; else W\n");
    ok &= check_frontier("nothing moved", {0, 0, 0, 0, 0}, 5);
    ok &= check_frontier("first state moved", {1, 0, 0, 0, 0}, 1);
    ok &= check_frontier("state 2 moved", {0.1f, 0.2f, 1, 0, 0}, 3);
    ok &= check_frontier("states 1 and 3 moved", {0, 2, 0, 2, 0}, 2);
    ok &= check_frontier("only the last moved", {0, 0, 0, 0, 3}, 5);
    ok &= check_frontier("err == tol converges", {0.5f, 0.5f, 0, 0, 0}, 5);
    ok &= check_frontier("W = 1, moved", {9}, 1);
    ok &= check_frontier("NaN velocity at step 2", {0, 0, 0, 0, 0}, 3, true);
    ok &= check_frontier("NaN in old state 1", {0, NAN, 0, 0, 0}, 2);

    std::printf("\n[4] timing at n = %d (average of 200 launches)\n", n);
    std::printf("  %-4s %12s %22s %20s\n", "W", "fused", "scan+change+copy", "fused+read advance");
    for (int W : {1, 2, 5, 10}) {
        DeviceBuffer dtraj(size_t(W + 1) * n), dv(size_t(W) * n), dout(size_t(W) * n), derr(W);
        DeviceArray<int> dadv(1);
        fill_uniform(dtraj.ptr, dtraj.n, 1);
        fill_uniform(dv.ptr, dv.n, 2);
        const float dt = -0.1f, tol = 1e-2f;
        const float fused = time_us([&](int) {
            picard_update(dtraj.ptr, dv.ptr, dt, W, n, dscale.ptr, tol, derr.ptr, dadv.ptr);
        }, 200);
        const float separate = time_us([&](int) {
            scan_steps(dtraj.ptr, dv.ptr, dt, dout.ptr, W, n);
            step_max_change(dout.ptr, dtraj.ptr + n, W, n, dscale.ptr, derr.ptr);
            CUDA_CHECK(cudaMemcpyAsync(dtraj.ptr + n, dout.ptr, size_t(W) * n * sizeof(float),
                                       cudaMemcpyDeviceToDevice));
        }, 200);
        int host_adv = 0;
        const float readback = time_us([&](int) {
            picard_update(dtraj.ptr, dv.ptr, dt, W, n, dscale.ptr, tol, derr.ptr, dadv.ptr);
            CUDA_CHECK(cudaMemcpy(&host_adv, dadv.ptr, sizeof(int), cudaMemcpyDeviceToHost));
        }, 200);
        std::printf("  %-4d %9.2f us %19.2f us %17.2f us\n", W, fused, separate, readback);
    }
    std::printf("  (the separate path still needs its errors on the CPU to find the advance)\n");

    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
