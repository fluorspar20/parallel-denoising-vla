// RMSNorm test: both kernels (shared-memory tree, warp shuffle) vs PyTorch and
// vs a CPU double-precision version on awkward shapes, then timing.
//
// Usage: ./build/test_rmsnorm [data_dir]      (default data/small)

#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "common.cuh"
#include "kernels/rmsnorm.cuh"

using NormFn = void (*)(const float*, const float*, float*, int, int, float, cudaStream_t);
struct Kernel { const char* name; NormFn fn; };
static const Kernel kKernels[] = {{"smem", rmsnorm_smem}, {"warp", rmsnorm}};

static std::vector<float> cpu_rmsnorm(const std::vector<float>& x, const std::vector<float>& w,
                                      int rows, int D, float eps) {
    std::vector<float> y(x.size());
    for (int r = 0; r < rows; ++r) {
        const float* xr = &x[size_t(r) * D];
        double ss = 0.0;
        for (int i = 0; i < D; ++i) ss += double(xr[i]) * xr[i];
        const double inv = 1.0 / std::sqrt(ss / D + eps);
        for (int i = 0; i < D; ++i) y[size_t(r) * D + i] = float(xr[i] * inv * (1.0 + w[i]));
    }
    return y;
}

// The two RMSNorms of layer 0, using PyTorch's saved inputs and outputs.
static bool check_vs_pytorch(const Dataset& ds, const std::string& input,
                             const std::string& weight, const std::string& out, float eps) {
    const HostTensor x = ds.load(input);                 // [H, D]
    const HostTensor w = ds.load(weight);                // [D]
    const HostTensor want = ds.load(out);                // [H, D]
    const int rows = int(x.shape[0]), D = int(x.shape[1]);
    DeviceBuffer dx(x.data), dw(w.data), dy(x.data.size());
    bool ok = true;
    for (const Kernel& k : kKernels) {
        k.fn(dx.ptr, dw.ptr, dy.ptr, rows, D, eps, 0);
        ok &= compare(std::string(k.name) + " " + out.substr(out.rfind('.') + 1),
                      dy.download().data(), want.data.data(), want.data.size(), 1e-5).ok;
    }
    return ok;
}

static bool check_random(int rows, int D, float eps, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> x(size_t(rows) * D), w(D);
    for (auto& v : x) v = normal(rng);
    for (auto& v : w) v = 0.1f * normal(rng);
    const std::vector<float> want = cpu_rmsnorm(x, w, rows, D, eps);
    DeviceBuffer dx(x), dw(w), dy(x.size());
    bool ok = true;
    for (const Kernel& k : kKernels) {
        k.fn(dx.ptr, dw.ptr, dy.ptr, rows, D, eps, 0);
        ok &= compare(std::string(k.name) + " " + std::to_string(rows) + "x" + std::to_string(D),
                      dy.download().data(), want.data(), want.size(), 1e-5).ok;
    }
    return ok;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    print_device_info();
    std::printf("data: %s\n", dir.c_str());
    const Dataset ds(dir);
    const float eps = ds.config_float("rms_eps");
    const int H = ds.config_int("horizon");
    const int D = ds.config_int("width");

    bool ok = true;
    std::printf("\n[1] vs PyTorch: layer 0 norms (tolerance 1e-5)\n");
    ok &= check_vs_pytorch(ds, "ref.step0.embed", "layers.0.attn_norm",
                           "ref.step0.layer0.attn_norm", eps);
    ok &= check_vs_pytorch(ds, "ref.step0.layer0.attn_resid", "layers.0.mlp_norm",
                           "ref.step0.layer0.mlp_norm", eps);

    std::printf("\n[2] vs CPU (double), rows x D (D not a multiple of 256, single row, ...)\n");
    std::mt19937 rng(7);
    const int shapes[][2] = {{1, 1}, {3, 33}, {5, 1000}, {50, 512}, {800, 1024}};
    for (const auto& s : shapes) ok &= check_random(s[0], s[1], eps, rng);

    // Bytes moved: read x, write y, read w once per row (cached after the first).
    std::printf("\n[3] timing (data stays in L2, as activations do in the real model)\n");
    std::printf("  %-18s %10s %10s %12s\n", "rows x D", "smem us", "warp us", "warp GB/s");
    const int cases[][2] = {{H, D}, {16 * H, D}, {H, 2 * D}, {16 * H, 2 * D}};
    for (const auto& c : cases) {
        const int rows = c[0], d = c[1];
        DeviceBuffer x(size_t(rows) * d), w(d), y(size_t(rows) * d);
        fill_uniform(x.ptr, x.n, 1);
        fill_uniform(w.ptr, w.n, 2);
        float us[2];
        for (int k = 0; k < 2; ++k) {
            us[k] = time_us([&](int) { kKernels[k].fn(x.ptr, w.ptr, y.ptr, rows, d, eps, 0); }, 1000);
        }
        const double bytes = 2.0 * rows * d * sizeof(float);
        std::printf("  %-18s %10.2f %10.2f %12.0f\n",
                    (std::to_string(rows) + " x " + std::to_string(d)).c_str(), us[0], us[1],
                    bytes / (us[1] * 1e-6) / 1e9);
    }

    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
