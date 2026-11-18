// Phase 3 scan test: the Picard prefix sum over the step axis (kernels/scan.cuh).
//   [1] vs PyTorch: rebuild the sequential trajectory ref.xs from its velocities
//       ref.vs, as one window over all d steps and as a window starting mid-way
//   [2] vs a CPU double version on awkward shapes (W = 1..32, n not a multiple
//       of the block size, n = 1)
//   [3] timing: our model's size (launch-bound) and a large n (bandwidth)
//
// Usage: ./build/test_scan [data_dir]      (default data/small)

#include <random>
#include <string>
#include <vector>

#include "common.cuh"
#include "kernels/scan.cuh"

using ScanFn = void (*)(const float*, const float*, float, float*, int, int, cudaStream_t);
struct Kernel { const char* name; ScanFn fn; };
static const Kernel kKernels[] = {{"serial", scan_steps}, {"hillis-steele", scan_steps_hs}};

// out[k][i] = x_s[i] + dt * sum_{j<=k} v[j][i], accumulated in double.
static std::vector<float> cpu_scan(const std::vector<float>& x_s, const std::vector<float>& v,
                                   double dt, int W, int n) {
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

// One window of the true trajectory: from x_s = ref.xs[s] and the velocities
// ref.vs[s .. s+W-1], every kernel must give ref.xs[s+1 .. s+W].
// Tolerance 1e-5: the sampler summed x <- x + dt*v step by step, the scan sums
// the velocities first, so they differ by fp32 rounding only.
static bool check_window(const HostTensor& xs, const HostTensor& vs, int s, int W, float dt) {
    const int n = int(xs.shape[1] * xs.shape[2]);
    DeviceBuffer dx(n), dv(size_t(W) * n), dout(size_t(W) * n);
    dx.upload(xs.data.data() + size_t(s) * n, n);
    dv.upload(vs.data.data() + size_t(s) * n, size_t(W) * n);
    const float* want = xs.data.data() + size_t(s + 1) * n;
    bool ok = true;
    for (const Kernel& k : kKernels) {
        k.fn(dx.ptr, dv.ptr, dt, dout.ptr, W, n, 0);
        const std::string label = std::string(k.name) + " x" + std::to_string(s + 1) + "..x" +
                                  std::to_string(s + W);
        ok &= compare(label, dout.download().data(), want, size_t(W) * n, 1e-5).ok;
    }
    return ok;
}

static bool check_random(int W, int n, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> x(n), v(size_t(W) * n);
    for (auto& a : x) a = normal(rng);
    for (auto& a : v) a = normal(rng);
    const double dt = -0.1;
    const std::vector<float> want = cpu_scan(x, v, dt, W, n);
    DeviceBuffer dx(x), dv(v), dout(v.size());
    bool ok = true;
    for (const Kernel& k : kKernels) {
        k.fn(dx.ptr, dv.ptr, float(dt), dout.ptr, W, n, 0);
        const std::string label = std::string(k.name) + " W=" + std::to_string(W) + " n=" +
                                  std::to_string(n);
        ok &= compare(label, dout.download().data(), want.data(), want.size(), 1e-5).ok;
    }
    return ok;
}

// Microseconds per launch for every kernel at one (W, n), on random data.
static void time_shape(int W, int n) {
    DeviceBuffer dx(n), dv(size_t(W) * n), dout(size_t(W) * n);
    fill_uniform(dx.ptr, dx.n, 1);
    fill_uniform(dv.ptr, dv.n, 2);
    CUDA_CHECK(cudaDeviceSynchronize());
    // Bytes the scan must move at least once: read x_s and v, write out.
    const double bytes = (double(n) + 2.0 * W * n) * sizeof(float);
    std::printf("  W=%-3d n=%-7d", W, n);
    for (const Kernel& k : kKernels) {
        const float us = time_us([&](int) { k.fn(dx.ptr, dv.ptr, -0.1f, dout.ptr, W, n, 0); }, 200);
        std::printf("  %s %7.2f us (%6.1f GB/s)", k.name, us, bytes / (us * 1e3));
    }
    std::printf("\n");
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    print_device_info();
    std::printf("data: %s\n", dir.c_str());
    const Dataset ds(dir);
    const int d = ds.config_int("num_steps");
    const float dt = -1.0f / d;
    const HostTensor xs = ds.load("ref.xs");   // [d+1, H, A]
    const HostTensor vs = ds.load("ref.vs");   // [d, H, A]
    const int n = int(xs.shape[1] * xs.shape[2]);
    bool ok = true;

    std::printf("\n[1] rebuild PyTorch's sequential trajectory from its velocities (tol 1e-5)\n");
    ok &= check_window(xs, vs, 0, d, dt);                    // the whole trajectory
    if (d >= 4) ok &= check_window(xs, vs, d / 3, d / 2, dt); // a window that starts mid-way

    std::printf("\n[2] vs CPU double on awkward shapes (tol 1e-5)\n");
    std::mt19937 rng(7);
    for (int W : {1, 2, 3, 5, 10, 16, 32})
        for (int nn : {1, 33, n, n + 1}) ok &= check_random(W, nn, rng);

    std::printf("\n[3] timing (average of 200 launches)\n");
    std::printf("  our model, n = H*A = %d (tiny: launch-bound)\n", n);
    for (int W : {1, 2, 4, 5, 8, 10, 16}) time_shape(W, n);
    std::printf("  large n (bandwidth-bound; for comparing the two kernels)\n");
    for (int W : {4, 16, 32}) time_shape(W, 1 << 20);

    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
