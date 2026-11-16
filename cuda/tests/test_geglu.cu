// GeGLU test: the MLP's middle (gate/up GEMMs + gelu(gate) * up) vs PyTorch,
// with separate and fused (one [D, 2F] GEMM) layouts; the kernel vs a CPU
// double version; then timing of the kernel alone and of the whole MLP front.
//
// Usage: ./build/test_geglu [data_dir]      (default data/small)

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "common.cuh"
#include "kernels/gemm_cublas.cuh"
#include "kernels/geglu.cuh"

static double cpu_gelu(double x) {
    return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / 3.14159265358979323846) * (x + 0.044715 * x * x * x)));
}

// Concatenate two [D, F] row-major weights into one [D, 2F]: row i = [w_gate row i | w_up row i].
static std::vector<float> concat_cols(const std::vector<float>& a, const std::vector<float>& b,
                                      int D, int F) {
    std::vector<float> c(size_t(D) * 2 * F);
    for (int i = 0; i < D; ++i) {
        std::copy(&a[size_t(i) * F], &a[size_t(i) * F] + F, &c[size_t(i) * 2 * F]);
        std::copy(&b[size_t(i) * F], &b[size_t(i) * F] + F, &c[size_t(i) * 2 * F + F]);
    }
    return c;
}

// Kernel vs CPU on random data; `fused` puts gate and up side by side (ld = 2F).
static bool check_random(int rows, int F, bool fused, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.f, 3.f);   // wide: covers tanh saturation
    const int ld = fused ? 2 * F : F;
    std::vector<float> gu(size_t(rows) * ld), up_sep(size_t(rows) * F);
    for (auto& x : gu) x = normal(rng);
    for (auto& x : up_sep) x = normal(rng);
    std::vector<float> want(size_t(rows) * F);
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < F; ++j) {
            const double g = gu[size_t(r) * ld + j];
            const double u = fused ? gu[size_t(r) * ld + F + j] : up_sep[size_t(r) * F + j];
            want[size_t(r) * F + j] = float(cpu_gelu(g) * u);
        }
    DeviceBuffer dgu(gu), dup(up_sep), dout(want.size());
    geglu(dgu.ptr, fused ? dgu.ptr + F : dup.ptr, ld, dout.ptr, rows, F);
    return compare(std::string(fused ? "fused " : "separate ") + std::to_string(rows) + "x" +
                       std::to_string(F),
                   dout.download().data(), want.data(), want.size(), 1e-5).ok;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    print_device_info();
    std::printf("data: %s\n", dir.c_str());
    const Dataset ds(dir);
    const int H = ds.config_int("horizon");
    const int D = ds.config_int("width");
    const int F = ds.config_int("mlp_dim");
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    bool ok = true;
    std::printf("\n[1] vs PyTorch: layer 0 mlp_act = gelu(xn @ w_gate) * (xn @ w_up)  (tol 1e-5)\n");
    {
        const HostTensor xn = ds.load("ref.step0.layer0.mlp_norm");   // [H, D]
        const HostTensor wg = ds.load("layers.0.w_gate");             // [D, F]
        const HostTensor wu = ds.load("layers.0.w_up");               // [D, F]
        const HostTensor want = ds.load("ref.step0.layer0.mlp_act");  // [H, F]
        DeviceBuffer dx(xn.data), dwg(wg.data), dwu(wu.data);
        DeviceBuffer dwc(concat_cols(wg.data, wu.data, D, F));
        DeviceBuffer gate(size_t(H) * F), up(size_t(H) * F), gu(size_t(H) * 2 * F),
            out(size_t(H) * F);

        gemm_cublas(handle, dx.ptr, dwg.ptr, gate.ptr, H, F, D);       // 2 GEMMs + geglu
        gemm_cublas(handle, dx.ptr, dwu.ptr, up.ptr, H, F, D);
        geglu(gate.ptr, up.ptr, F, out.ptr, H, F);
        ok &= compare("separate mlp_act", out.download().data(), want.data.data(),
                      want.data.size(), 1e-5).ok;

        gemm_cublas(handle, dx.ptr, dwc.ptr, gu.ptr, H, 2 * F, D);     // 1 GEMM + geglu
        geglu(gu.ptr, gu.ptr + F, 2 * F, out.ptr, H, F);
        ok &= compare("fused mlp_act", out.download().data(), want.data.data(),
                      want.data.size(), 1e-5).ok;
    }

    std::printf("\n[2] kernel vs CPU (double), values ~N(0, 3^2) so tanh saturates\n");
    std::mt19937 rng(7);
    ok &= check_random(1, 1, false, rng);
    ok &= check_random(3, 1000, false, rng);
    ok &= check_random(5, 333, true, rng);
    ok &= check_random(16 * H, F, true, rng);

    std::printf("\n[3a] geglu kernel alone (bytes = read gate + up, write out)\n");
    std::printf("  %-16s %10s %10s\n", "rows x F", "us", "GB/s");
    const int cases[][2] = {{H, F}, {16 * H, F}, {H, 2 * F}, {16 * H, 2 * F}};
    for (const auto& c : cases) {
        const int rows = c[0], f = c[1];
        DeviceBuffer gu(size_t(rows) * 2 * f), out(size_t(rows) * f);
        fill_uniform(gu.ptr, gu.n, 1);
        const float us = time_us([&](int) { geglu(gu.ptr, gu.ptr + f, 2 * f, out.ptr, rows, f); },
                                 1000);
        std::printf("  %-16s %10.2f %10.0f\n",
                    (std::to_string(rows) + " x " + std::to_string(f)).c_str(), us,
                    3.0 * rows * f * sizeof(float) / (us * 1e-6) / 1e9);
    }

    // The front half of the MLP, both ways. Weights stay in L2 here (8 MB), so this
    // shows launch/shape effects, not DRAM cost.
    std::printf("\n[3b] MLP front, fp32 cuBLAS: 2 GEMMs + geglu vs 1 fused GEMM + geglu\n");
    std::printf("  %-6s %14s %12s %10s\n", "W", "separate us", "fused us", "c(W) fused");
    float fused_w1 = 0.f;
    for (int W : {1, 2, 4, 8, 16}) {
        const int rows = W * H;
        DeviceBuffer x(size_t(rows) * D), wg(size_t(D) * F), wu(size_t(D) * F),
            wc(size_t(D) * 2 * F), gate(size_t(rows) * F), up(size_t(rows) * F),
            gu(size_t(rows) * 2 * F), out(size_t(rows) * F);
        fill_uniform(x.ptr, x.n, 1);
        fill_uniform(wg.ptr, wg.n, 2);
        fill_uniform(wu.ptr, wu.n, 3);
        fill_uniform(wc.ptr, wc.n, 4);
        const float sep = time_us([&](int) {
            gemm_cublas(handle, x.ptr, wg.ptr, gate.ptr, rows, F, D);
            gemm_cublas(handle, x.ptr, wu.ptr, up.ptr, rows, F, D);
            geglu(gate.ptr, up.ptr, F, out.ptr, rows, F);
        }, 200);
        const float fused = time_us([&](int) {
            gemm_cublas(handle, x.ptr, wc.ptr, gu.ptr, rows, 2 * F, D);
            geglu(gu.ptr, gu.ptr + F, 2 * F, out.ptr, rows, F);
        }, 200);
        if (W == 1) fused_w1 = fused;
        std::printf("  %-6d %14.2f %12.2f %10.2f\n", W, sep, fused, fused / fused_w1);
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
