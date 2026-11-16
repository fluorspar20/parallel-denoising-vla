// Phase 1 fusion: q, k and v from ONE GEMM ([wq | wk | wv], N = NH*HD + 2*HD)
// instead of three. RoPE and attention read q/k/v in place from the fused
// buffer through row strides, so nothing is copied.
//   [1] fused vs PyTorch, and fused vs unfused, in fp32 and bf16
//   [2] timing with graphs: unfused vs fused, one call / sampler / c(W) / Picard ceiling
//
// Usage: ./build/test_fusion [data_dir]      (default data/small)

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "common.cuh"
#include "model/model.cuh"

template <class F>
static float time_on(cudaStream_t s, F&& f, int iters) {
    f();
    CUDA_CHECK(cudaStreamSynchronize(s));
    GpuTimer t;
    t.start(s);
    for (int i = 0; i < iters; ++i) f();
    return 1000.f * t.stop_ms(s) / iters;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    print_device_info();
    std::printf("data: %s\n", dir.c_str());
    const Dataset ds(dir);
    Model m(ds);
    const ModelConfig& c = m.c;
    constexpr int kMaxW = 16;
    Workspace ws(c, std::max(kMaxW, c.d));
    const int n = c.H * c.A;
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));

    const HostTensor noise = ds.load("noise");
    const HostTensor ref_v0 = ds.load("ref.step0.velocity");
    const HostTensor ref_actions = ds.load("ref.actions");
    bool ok = true;

    std::printf("\n[1] correctness (fp32 tol 1e-4, bf16 tol 5e-2)\n");
    DeviceBuffer x0(noise.data), v(n), xs(size_t(c.d + 1) * n), vs(size_t(c.d) * n);
    for (Precision p : {Precision::FP32, Precision::BF16}) {
        m.prec = p;
        const double tol = p == Precision::FP32 ? 1e-4 : 5e-2;
        const std::string tag = precision_name(p);
        std::vector<float> vel[2];
        for (int fuse = 0; fuse < 2; ++fuse) {
            m.fuse_qkv = fuse;
            forward(m, ws, x0.ptr, m.time_emb.ptr, v.ptr, 1, nullptr, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            vel[fuse] = v.download();
        }
        ok &= compare(tag + " fused velocity", vel[1].data(), ref_v0.data.data(), n, tol).ok;
        compare(tag + " fused vs unfused", vel[1].data(), vel[0].data(), n, tol);
        m.fuse_qkv = true;
        xs.upload(noise.data.data(), n);
        sample_euler(m, ws, xs.ptr, vs.ptr, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        ok &= compare(tag + " fused actions", xs.download().data() + size_t(c.d) * n,
                      ref_actions.data.data(), n, tol).ok;
    }

    std::printf("\n[2] timing with CUDA Graphs: unfused (3 GEMMs) vs fused (1 GEMM)\n");
    DeviceBuffer xin(size_t(kMaxW) * n), vout(size_t(kMaxW) * n), temb(size_t(kMaxW) * c.D);
    fill_uniform(xin.ptr, xin.n, 1);
    fill_uniform(temb.ptr, temb.n, 2);
    CUDA_CHECK(cudaDeviceSynchronize());

    for (Precision p : {Precision::FP32, Precision::BF16}) {
        m.prec = p;
        std::printf("\n  %s\n", precision_name(p));
        float call[2], samp[2];
        for (int fuse = 0; fuse < 2; ++fuse) {
            m.fuse_qkv = fuse;
            CudaGraph g1, gs;
            g1.capture(s, [&] { forward(m, ws, xin.ptr, temb.ptr, vout.ptr, 1, nullptr, s); });
            gs.capture(s, [&] { sample_euler(m, ws, xs.ptr, vs.ptr, s); });
            call[fuse] = time_on(s, [&] { g1.launch(s); }, 50);
            samp[fuse] = time_on(s, [&] { gs.launch(s); }, 10);
        }
        std::printf("  one call: unfused %7.1f us | fused %7.1f us | saved %5.1f us (%.0f%%)\n",
                    call[0], call[1], call[0] - call[1], 100.0 * (call[0] - call[1]) / call[0]);
        std::printf("  sampler:  unfused %7.2f ms | fused %7.2f ms\n", samp[0] / 1000.0,
                    samp[1] / 1000.0);

        std::printf("  %-4s %11s %10s %10s %14s %14s\n", "W", "unfused us", "fused us",
                    "c fused", "ceil unfused", "ceil fused");
        float base[2] = {0.f, 0.f};
        for (int W : {1, 2, 3, 4, 5, 8, c.d, 16}) {
            if (W > kMaxW) continue;
            float us[2];
            for (int fuse = 0; fuse < 2; ++fuse) {
                m.fuse_qkv = fuse;
                CudaGraph g;
                g.capture(s, [&] { forward(m, ws, xin.ptr, temb.ptr, vout.ptr, W, nullptr, s); });
                us[fuse] = time_on(s, [&] { g.launch(s); }, 20);
                if (W == 1) base[fuse] = us[fuse];
            }
            const int R = std::max(2, (c.d + W - 1) / W);
            const double c0 = us[0] / base[0], c1 = us[1] / base[1];
            std::printf("  %-4d %11.1f %10.1f %10.2f %13.2fx %13.2fx  (R=%d)\n", W, us[0], us[1],
                        c1, c.d / (R * c0), c.d / (R * c1), R);
        }
    }

    CUDA_CHECK(cudaStreamDestroy(s));
    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
