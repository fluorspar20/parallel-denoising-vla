// Phase 4: our bf16 tensor-core GEMM (kernels/gemm_tc.cuh) vs cuBLAS.
//   [1] correctness: vs a CPU double GEMM on the same bf16-rounded inputs (tol 1e-5), and vs
//       cublasGemmEx (tol 1e-5): the model's four layer GEMMs at W = 1 and 16 (M = 50, 800),
//       beta = 0 and beta = 1 (residual add), split-K on and off, and awkward shapes
//   [2] timing per model GEMM, W = 1..16 (M = 50 W): ours vs cuBLAS, us, GB/s, TFLOP/s, and
//       c(W) = t(W) / t(1) for each. Weights are cycled through > L2-size copies so they come
//       from DRAM, as in the model (same method as test_gemm).
//
// Usage: ./build/test_gemm_tc [data_dir]      (default data/small; only config.txt is read)

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "common.cuh"
#include "kernels/convert.cuh"
#include "kernels/gemm_cublas.cuh"
#include "kernels/gemm_tc.cuh"

using bf16 = __nv_bfloat16;

static float round_bf16(float x) { return __bfloat162float(__float2bfloat16(x)); }

// C = A @ B + beta * C0 in double, on bf16-rounded A and B.
static std::vector<float> cpu_gemm(const std::vector<float>& A, const std::vector<float>& B,
                                   const std::vector<float>& C0, float beta, int M, int N, int K) {
    std::vector<float> C(size_t(M) * N);
    std::vector<double> row(N);
    for (int m = 0; m < M; ++m) {
        std::fill(row.begin(), row.end(), 0.0);
        for (int k = 0; k < K; ++k) {
            const double a = A[size_t(m) * K + k];
            const float* b = &B[size_t(k) * N];
            for (int n = 0; n < N; ++n) row[n] += a * b[n];
        }
        for (int n = 0; n < N; ++n)
            C[size_t(m) * N + n] = float(row[n] + double(beta) * C0[size_t(m) * N + n]);
    }
    return C;
}

static std::vector<float> random_bf16_values(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t x = seed * 2654435761u + 1u;
    for (auto& e : v) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        e = round_bf16(float(x >> 8) * (2.0f / 16777216.0f) - 1.0f);
    }
    return v;
}

static DeviceArray<bf16> to_device_bf16(const std::vector<float>& v) {
    DeviceBuffer f(v);
    DeviceArray<bf16> h(v.size());
    convert(f.ptr, h.ptr, v.size());
    CUDA_CHECK(cudaDeviceSynchronize());
    return h;
}

static bool check_shape(cublasHandle_t hb, int M, int N, int K, float beta, int splits,
                        const std::string& label) {
    const auto A = random_bf16_values(size_t(M) * K, 11 + M + K);
    const auto B = random_bf16_values(size_t(K) * N, 23 + N + K);
    const auto C0 = random_bf16_values(size_t(M) * N, 37 + M + N);
    const auto want = cpu_gemm(A, B, C0, beta, M, N, K);
    auto dA = to_device_bf16(A);
    auto dB = to_device_bf16(B);
    DeviceBuffer dC(C0), dR(C0);
    gemm_tc_bf16(dA.ptr, dB.ptr, dC.ptr, M, N, K, beta, 0, splits);
    gemm_cublas_ex(hb, dA.ptr, dB.ptr, dR.ptr, M, N, K, CUDA_R_16BF, CUBLAS_COMPUTE_32F, beta);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = dC.download();
    const auto cub = dR.download();
    const int used = splits > 0 ? splits : gemm_tc_auto_splits(M, N, K);
    const std::string tag = label + " M=" + std::to_string(M) + " N=" + std::to_string(N) +
                            " K=" + std::to_string(K) + " b=" + std::to_string(int(beta)) +
                            " s=" + std::to_string(used);
    bool ok = compare(tag, got.data(), want.data(), got.size(), 1e-5).ok;
    ok &= compare("  vs cuBLAS", got.data(), cub.data(), got.size(), 1e-5).ok;
    return ok;
}

// Weights cycled through enough copies (>= 160 MiB) that none stays in the 40 MiB L2.
struct ColdWeights16 {
    DeviceArray<bf16> buf;
    size_t per_copy;
    int copies;
    ColdWeights16(int K, int N) : per_copy(size_t(K) * N) {
        const size_t target = size_t(160) << 20;
        copies = int(std::max<size_t>(2, (target + per_copy * 2 - 1) / (per_copy * 2)));
        DeviceBuffer f(per_copy * copies);
        fill_uniform(f.ptr, f.n, 7);
        buf = DeviceArray<bf16>(f.n);
        convert(f.ptr, buf.ptr, f.n);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    const bf16* get(int i) const { return buf.ptr + size_t(i % copies) * per_copy; }
};

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    print_device_info();
    std::printf("data: %s\n", dir.c_str());
    const Dataset ds(dir);
    const int H = ds.config_int("horizon"), D = ds.config_int("width");
    const int F = ds.config_int("mlp_dim"), NH = ds.config_int("num_heads");
    const int HD = ds.config_int("head_dim");
    const int QKV = NH * HD + 2 * HD;

    cublasHandle_t hb;
    CUBLAS_CHECK(cublasCreate(&hb));
    bool ok = true;

    struct Shape { const char* name; int N, K; float beta; };
    const Shape shapes[] = {{"qkv", QKV, D, 0.f}, {"o_proj", D, NH * HD, 1.f},
                            {"gate_up", 2 * F, D, 0.f}, {"down", D, F, 1.f}};

    std::printf("\n[1] correctness vs CPU double and vs cuBLAS (tol 1e-5)\n");
    for (const Shape& sh : shapes)
        for (int W : {1, 16}) {
            ok &= check_shape(hb, W * H, sh.N, sh.K, sh.beta, 0, sh.name);   // auto split-K
            ok &= check_shape(hb, W * H, sh.N, sh.K, sh.beta, 1, sh.name);   // no split
        }
    ok &= check_shape(hb, H, D, D, 0.f, 3, "split 3");                      // uneven split
    for (int M : {1, 17, 63, 65, 129})
        for (int NK : {8, 72})
            for (float beta : {0.f, 1.f}) ok &= check_shape(hb, M, NK + 64, NK, beta, 0, "awkward");
    ok &= check_shape(hb, 33, 136, 520, 1.f, 0, "awkward");
    if (!ok) {
        std::printf("\nSOME FAILED (no timing)\n");
        return 1;
    }

    std::printf("\n[2] timing (us per GEMM, weights from DRAM), ours vs cuBLAS bf16, and c(W)\n");
    for (const Shape& sh : shapes) {
        ColdWeights16 Wt(sh.K, sh.N);
        const int maxM = 16 * H;
        DeviceArray<bf16> A(size_t(maxM) * sh.K);
        {
            DeviceBuffer f(A.n);
            fill_uniform(f.ptr, f.n, 3);
            convert(f.ptr, A.ptr, f.n);
        }
        DeviceBuffer C(size_t(maxM) * sh.N);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::printf("\n  %s: N=%d K=%d (weights %.2f MiB)\n", sh.name, sh.N, sh.K,
                    double(sh.K) * sh.N * 2 / 1048576.0);
        std::printf("  %-4s %-5s %10s %10s %8s %8s %9s %9s %7s\n", "W", "M", "own us", "cuBLAS us",
                    "own/cub", "splits", "own GB/s", "own TF/s", "c own");
        float t1_own = 0.f, t1_cub = 0.f;
        for (int W = 1; W <= 16; ++W) {
            const int M = W * H;
            const int iters = std::max(200, Wt.copies);
            const float t_own = time_us([&](int i) {
                gemm_tc_bf16(A.ptr, Wt.get(i), C.ptr, M, sh.N, sh.K, sh.beta);
            }, iters);
            const float t_cub = time_us([&](int i) {
                gemm_cublas_ex(hb, A.ptr, Wt.get(i), C.ptr, M, sh.N, sh.K, CUDA_R_16BF,
                               CUBLAS_COMPUTE_32F, sh.beta);
            }, iters);
            if (W == 1) { t1_own = t_own; t1_cub = t_cub; }
            const double bytes = 2.0 * (double(sh.K) * sh.N + double(M) * sh.K) +
                                 4.0 * double(M) * sh.N * (sh.beta != 0.f ? 2 : 1);
            const double flops = 2.0 * M * sh.N * sh.K;
            std::printf("  %-4d %-5d %10.2f %10.2f %8.2f %8d %9.1f %9.2f %7.2f   c cuBLAS %5.2f\n",
                        W, M, t_own, t_cub, t_own / t_cub, gemm_tc_auto_splits(M, sh.N, sh.K),
                        bytes / (t_own * 1e3), flops / (t_own * 1e6), t_own / t1_own,
                        t_cub / t1_cub);
        }
    }
    CUBLAS_CHECK(cublasDestroy(hb));
    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
