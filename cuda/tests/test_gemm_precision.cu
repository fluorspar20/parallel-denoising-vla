// Precision test: does tensor-core math keep batching W denoising steps cheap?
//
// For four cuBLAS modes (fp32, TF32, fp16, bf16; all accumulate in fp32):
//   [1] accuracy of layer-0 q = attn_norm @ wq vs the fp32 PyTorch reference
//   [2] time of the gate/up GEMM (512x2048) with M = 50*W rows, weights cold in DRAM,
//       c(W) = time(W)/time(1), and the best-case Picard speedup this allows.
//
// Usage: ./build/test_gemm_precision [data_dir]      (default data/small)

#include <algorithm>
#include <string>
#include <vector>

#include "common.cuh"
#include "kernels/convert.cuh"
#include "kernels/gemm_cublas.cuh"

struct Mode {
    const char* name;
    cudaDataType_t ab_type;         // storage type of A and B
    cublasComputeType_t compute;
    int bytes;                      // bytes per element of A and B
    double tol;                     // accuracy we expect vs fp32 (max_rel)
};

static const Mode kModes[] = {
    {"fp32", CUDA_R_32F, CUBLAS_COMPUTE_32F, 4, 1e-5},
    {"tf32", CUDA_R_32F, CUBLAS_COMPUTE_32F_FAST_TF32, 4, 1e-2},
    {"fp16", CUDA_R_16F, CUBLAS_COMPUTE_32F, 2, 1e-2},
    {"bf16", CUDA_R_16BF, CUBLAS_COMPUTE_32F, 2, 3e-2},
};

// Copy an fp32 GPU array into the mode's storage type; returned as raw bytes.
static DeviceArray<char> to_mode(const float* src, size_t n, const Mode& m) {
    DeviceArray<char> out(n * m.bytes);
    if (m.ab_type == CUDA_R_32F)
        CUDA_CHECK(cudaMemcpy(out.ptr, src, n * sizeof(float), cudaMemcpyDeviceToDevice));
    else if (m.ab_type == CUDA_R_16F)
        convert(src, reinterpret_cast<__half*>(out.ptr), n);
    else
        convert(src, reinterpret_cast<__nv_bfloat16*>(out.ptr), n);
    return out;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    print_device_info();
    std::printf("data: %s\n", dir.c_str());
    const Dataset ds(dir);
    const int H = ds.config_int("horizon");
    const int d = ds.config_int("num_steps");

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    // ---------------- 1. accuracy ----------------
    std::printf("\n[1] accuracy vs fp32 PyTorch: layer-0 q = attn_norm @ wq\n");
    const HostTensor x = ds.load("ref.step0.layer0.attn_norm");   // [H, D]
    const HostTensor w = ds.load("layers.0.wq");                  // [D, QD]
    const HostTensor want = ds.load("ref.step0.layer0.q");        // [H, QD]
    const int M = int(x.shape[0]), K = int(x.shape[1]), N = int(w.shape[1]);
    DeviceBuffer dx(x.data), dw(w.data), dc(size_t(M) * N);
    bool ok = true;
    for (const Mode& m : kModes) {
        const DeviceArray<char> ax = to_mode(dx.ptr, dx.n, m);
        const DeviceArray<char> aw = to_mode(dw.ptr, dw.n, m);
        gemm_cublas_ex(handle, ax.ptr, aw.ptr, dc.ptr, M, N, K, m.ab_type, m.compute);
        ok &= compare(std::string(m.name) + " q", dc.download().data(), want.data.data(),
                      size_t(M) * N, m.tol).ok;
    }

    // ---------------- 2. batching sweep ----------------
    const int GN = 2048, GK = 512, kMaxW = 16;
    const size_t w_elems = size_t(GK) * GN;
    float fp32_t1 = 0.f;
    for (const Mode& m : kModes) {
        // Cold weights: cycle through >= 160 MiB of copies so none stays in L2.
        const size_t copy_bytes = w_elems * m.bytes;
        const int copies = int(std::max<size_t>(2, ((size_t(160) << 20) + copy_bytes - 1) / copy_bytes));
        DeviceArray<char> wts;
        {
            DeviceBuffer tmp(w_elems * copies);
            fill_uniform(tmp.ptr, tmp.n, 11);
            wts = to_mode(tmp.ptr, tmp.n, m);
        }
        DeviceBuffer a32(size_t(H) * kMaxW * GK);
        fill_uniform(a32.ptr, a32.n, 12);
        const DeviceArray<char> A = to_mode(a32.ptr, a32.n, m);
        DeviceBuffer C(size_t(H) * kMaxW * GN);
        const int iters = std::max(200, copies);

        std::printf("\n[2] %s: gate/up GEMM 512x2048, weights %.0f MiB per copy (cold)\n", m.name,
                    copy_bytes / 1048576.0);
        std::printf("  %3s %5s %8s %6s %8s %8s %12s %13s\n", "W", "M", "us", "c(W)", "TFLOP/s",
                    "wt GB/s", "vs fp32 W=1", "best speedup");
        float t1 = 0.f;
        for (int W : {1, 2, 4, 8, 16}) {
            const int MW = H * W;
            const float t = time_us([&](int i) {
                gemm_cublas_ex(handle, A.ptr, wts.ptr + size_t(i % copies) * copy_bytes, C.ptr,
                               MW, GN, GK, m.ab_type, m.compute);
            }, iters);
            if (W == 1) t1 = t;
            if (W == 1 && m.ab_type == CUDA_R_32F && m.compute == CUBLAS_COMPUTE_32F) fp32_t1 = t;
            const double c = t / t1;
            const double tflops = 2.0 * MW * GN * GK / (t * 1e-6) / 1e12;
            const double gbs = copy_bytes / (t * 1e-6) / 1e9;
            // Best case: a window of W steps finalises at most W steps per round,
            // and at least 2 rounds are needed (compute + confirm convergence).
            char best[32] = "-";
            if (W <= d) {
                const int r_min = std::max(2, (d + W - 1) / W);
                std::snprintf(best, sizeof best, "%.2fx", d / (r_min * c));
            }
            std::printf("  %3d %5d %8.1f %6.2f %8.1f %8.0f %11.2fx %13s\n", W, MW, t, c, tflops, gbs,
                        t / fp32_t1, best);
        }
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
