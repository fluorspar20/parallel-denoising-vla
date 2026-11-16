// GEMM test: correctness (vs PyTorch and vs a CPU double-precision GEMM) and speed
// (naive vs tiled vs cuBLAS, compared with the memory-bandwidth limit), plus a
// tile-size sweep for our tiled kernel.
//
// Usage: ./build/test_gemm [data_dir]      (default data/small)

#include <algorithm>
#include <random>
#include <string>
#include <vector>

#include "common.cuh"
#include "kernels/gemm.cuh"
#include "kernels/gemm_cublas.cuh"

// Reference GEMM on the CPU, accumulated in double so its own rounding is negligible.
static std::vector<float> cpu_gemm(const std::vector<float>& A, const std::vector<float>& B,
                                   const float* bias, int M, int N, int K) {
    std::vector<float> C(size_t(M) * N);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += double(A[size_t(m) * K + k]) * B[size_t(k) * N + n];
            if (bias) acc += bias[n];
            C[size_t(m) * N + n] = float(acc);
        }
    return C;
}

// 1a. Real model data: layer 0's Q/K/V projections must match what PyTorch computed.
static bool check_vs_pytorch(const Dataset& ds, cublasHandle_t handle,
                             const std::string& weight, const std::string& out) {
    const HostTensor x = ds.load("ref.step0.layer0.attn_norm");   // [H, D]
    const HostTensor w = ds.load("layers.0." + weight);           // [D, N]
    const HostTensor want = ds.load("ref.step0.layer0." + out);   // [H, N]
    const int M = int(x.shape[0]), K = int(x.shape[1]), N = int(w.shape[1]);
    DeviceBuffer dx(x.data), dw(w.data), dc(size_t(M) * N);

    bool ok = true;
    gemm_naive(dx.ptr, dw.ptr, nullptr, dc.ptr, M, N, K);
    ok &= compare("naive  " + out, dc.download().data(), want.data.data(), M * N, 1e-5).ok;
    gemm_tiled(dx.ptr, dw.ptr, nullptr, dc.ptr, M, N, K);
    ok &= compare("tiled  " + out, dc.download().data(), want.data.data(), M * N, 1e-5).ok;
    gemm_cublas(handle, dx.ptr, dw.ptr, dc.ptr, M, N, K);
    ok &= compare("cublas " + out, dc.download().data(), want.data.data(), M * N, 1e-5).ok;
    return ok;
}

// 1b. Awkward shapes (not multiples of the tile size) with bias, vs the CPU.
static bool check_random_shape(int M, int N, int K, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> A(size_t(M) * K), B(size_t(K) * N), bias(N);
    for (auto& a : A) a = normal(rng);
    for (auto& b : B) b = normal(rng);
    for (auto& b : bias) b = normal(rng);
    const std::vector<float> want = cpu_gemm(A, B, bias.data(), M, N, K);

    DeviceBuffer dA(A), dB(B), dbias(bias), dC(size_t(M) * N);
    const std::string shape = std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
    bool ok = true;
    gemm_naive(dA.ptr, dB.ptr, dbias.ptr, dC.ptr, M, N, K);
    ok &= compare("naive   " + shape, dC.download().data(), want.data(), want.size(), 1e-5).ok;
    gemm_tiled<8>(dA.ptr, dB.ptr, dbias.ptr, dC.ptr, M, N, K);
    ok &= compare("tiled8  " + shape, dC.download().data(), want.data(), want.size(), 1e-5).ok;
    gemm_tiled<16>(dA.ptr, dB.ptr, dbias.ptr, dC.ptr, M, N, K);
    ok &= compare("tiled16 " + shape, dC.download().data(), want.data(), want.size(), 1e-5).ok;
    gemm_tiled<32>(dA.ptr, dB.ptr, dbias.ptr, dC.ptr, M, N, K);
    ok &= compare("tiled32 " + shape, dC.download().data(), want.data(), want.size(), 1e-5).ok;
    return ok;
}

// 2. Measured DRAM bandwidth: copy 256 MiB on the GPU (each byte read once + written once).
static double measure_bandwidth_gbs() {
    const size_t n = size_t(64) << 20;   // 64M floats = 256 MiB
    DeviceBuffer src(n), dst(n);
    CUDA_CHECK(cudaMemset(src.ptr, 0, n * sizeof(float)));
    const float us = time_us([&](int) {
        CUDA_CHECK(cudaMemcpyAsync(dst.ptr, src.ptr, n * sizeof(float), cudaMemcpyDeviceToDevice));
    }, 20);
    return 2.0 * n * sizeof(float) / (us * 1e-6) / 1e9;
}

// Weights for timing. The L2 cache (40 MiB) would keep one small weight matrix
// resident across repeated calls, making every call after the first look
// unrealistically fast. In the real model, ~117 MiB of weights stream through
// per step, so each matrix comes from DRAM. We mimic that by cycling through
// enough copies of the weights (>= 160 MiB total) that none stays in L2.
struct ColdWeights {
    DeviceBuffer buf;
    size_t per_copy;
    int copies;
    ColdWeights(int K, int N) : per_copy(size_t(K) * N) {
        const size_t target = size_t(160) << 20;   // bytes
        copies = int(std::max<size_t>(2, (target + per_copy * 4 - 1) / (per_copy * 4)));
        buf = DeviceBuffer(per_copy * copies);
        fill_uniform(buf.ptr, buf.n, 7);
    }
    const float* get(int i) const { return buf.ptr + size_t(i % copies) * per_copy; }
};

struct Timings { float naive, tiled, cublas; };

static Timings time_shape(cublasHandle_t handle, int M, int N, int K, bool with_naive) {
    ColdWeights W(K, N);
    DeviceBuffer A(size_t(M) * K), C(size_t(M) * N);
    fill_uniform(A.ptr, A.n, 3);
    const int iters = std::max(200, W.copies);
    Timings t{0.f, 0.f, 0.f};
    if (with_naive)
        t.naive = time_us([&](int i) { gemm_naive(A.ptr, W.get(i), nullptr, C.ptr, M, N, K); }, iters);
    t.tiled = time_us([&](int i) { gemm_tiled(A.ptr, W.get(i), nullptr, C.ptr, M, N, K); }, iters);
    t.cublas = time_us([&](int i) { gemm_cublas(handle, A.ptr, W.get(i), C.ptr, M, N, K); }, iters);
    return t;
}

template <int TILE>
static float time_tiled(int M, int N, int K) {
    ColdWeights W(K, N);
    DeviceBuffer A(size_t(M) * K), C(size_t(M) * N);
    fill_uniform(A.ptr, A.n, 3);
    const int iters = std::max(200, W.copies);
    return time_us([&](int i) { gemm_tiled<TILE>(A.ptr, W.get(i), nullptr, C.ptr, M, N, K); }, iters);
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    print_device_info();
    std::printf("data: %s\n", dir.c_str());
    const Dataset ds(dir);
    const int H = ds.config_int("horizon");

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    // ---------------- 1. correctness ----------------
    bool ok = true;
    std::printf("\n[1a] vs PyTorch: layer 0 projections  attn_norm @ W (tolerance 1e-5)\n");
    ok &= check_vs_pytorch(ds, handle, "wq", "q");
    ok &= check_vs_pytorch(ds, handle, "wk", "k");
    ok &= check_vs_pytorch(ds, handle, "wv", "v");

    std::printf("\n[1b] vs CPU (double), awkward shapes MxNxK with bias\n");
    std::mt19937 rng(123);
    const int shapes[][3] = {{1, 1, 1}, {17, 33, 129}, {37, 100, 75}, {64, 64, 64}, {50, 2048, 512}};
    for (const auto& s : shapes) ok &= check_random_shape(s[0], s[1], s[2], rng);

    // ---------------- 2. bandwidth ----------------
    const double bw = measure_bandwidth_gbs();
    std::printf("\n[2] measured DRAM bandwidth (device-to-device copy): %.0f GB/s\n", bw);

    // ---------------- 3. model-sized GEMMs, one denoising step (M = 50) -------
    // ideal = time to read the weight matrix once at the measured bandwidth
    std::printf("\n[3] model GEMMs, M=%d (one step), weights cold in DRAM. Times in us.\n", H);
    std::printf("  %-22s %8s %9s %9s %9s   %s\n", "layer (K x N)", "ideal", "naive", "tiled",
                "cublas", "tiled/ideal  cublas/ideal");
    struct Named { const char* name; int N, K; };
    const Named model[] = {{"wq, wo   (512x512)", 512, 512},
                           {"gate, up (512x2048)", 2048, 512},
                           {"down     (2048x512)", 512, 2048}};
    for (const auto& s : model) {
        const Timings t = time_shape(handle, H, s.N, s.K, true);
        const double ideal = double(s.K) * s.N * sizeof(float) / (bw * 1e9) * 1e6;
        std::printf("  %-22s %8.1f %9.1f %9.1f %9.1f   %8.1fx %10.1fx\n", s.name, ideal,
                    t.naive, t.tiled, t.cublas, t.tiled / ideal, t.cublas / ideal);
    }

    // ---------------- 4. preview of the project question: batch W steps --------
    // M = 50*W rows share the same weights. If the GEMM is memory-bound, time
    // barely grows with W. c(W) = time(W) / time(1).
    std::printf("\n[4] batching W steps: gate/up GEMM (512x2048), M = %d*W\n", H);
    std::printf("  %4s %6s %10s %8s %10s %8s\n", "W", "M", "tiled us", "c(W)", "cublas us", "c(W)");
    Timings base{};
    for (int W : {1, 2, 4, 8, 16}) {
        const Timings t = time_shape(handle, H * W, 2048, 512, false);
        if (W == 1) base = t;
        std::printf("  %4d %6d %10.1f %8.2f %10.1f %8.2f\n", W, H * W, t.tiled, t.tiled / base.tiled,
                    t.cublas, t.cublas / base.cublas);
    }

    // ---------------- 5. tile size sweep for our tiled kernel ----------------
    std::printf("\n[5] tile size of our tiled GEMM, weights cold. Times in us (lower is better).\n");
    std::printf("  %-28s %8s %8s %8s\n", "shape", "T=8", "T=16", "T=32");
    struct Case { const char* name; int M, N, K; };
    const Case cases[] = {{"wq, wo   M=50  (512x512)", H, 512, 512},
                          {"gate, up M=50  (512x2048)", H, 2048, 512},
                          {"down     M=50  (2048x512)", H, 512, 2048},
                          {"gate, up M=800 (512x2048)", 16 * H, 2048, 512}};
    for (const auto& c : cases) {
        std::printf("  %-28s %8.1f %8.1f %8.1f\n", c.name, time_tiled<8>(c.M, c.N, c.K),
                    time_tiled<16>(c.M, c.N, c.K), time_tiled<32>(c.M, c.N, c.K));
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
