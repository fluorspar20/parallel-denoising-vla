// Phase 1e step 3: bf16 GEMMs (tensor cores) in the full model.
//   [1] one bf16 call vs the fp32 PyTorch reference, layer by layer: how much
//       error does bf16 add, and does it grow through the layers?
//   [2] the bf16 sampler vs PyTorch: does the error grow over the 10 steps?
//   [3] batching noise: one stacked bf16 call on bf16's OWN trajectory vs the
//       sequential bf16 velocities (a floor for Picard's convergence tolerance)
//   [4] timing with graphs, fp32 vs bf16: one call, sampler, c(W), Picard ceiling
//
// bf16 keeps ~3 significant digits, so we expect ~1e-3..1e-2 relative error,
// not the ~1e-6 of fp32. The tolerance here (5e-2) only catches real bugs.
//
// Usage: ./build/test_bf16 [data_dir]      (default data/small)

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "common.cuh"
#include "model/model.cuh"

constexpr double kTol = 5e-2;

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
    const HostTensor ref_vs = ds.load("ref.vs");
    const HostTensor ref_actions = ds.load("ref.actions");
    bool ok = true;

    // ---------------------------------------------------------------- [1]
    m.prec = Precision::BF16;
    std::printf("\n[1] one bf16 call (step 0) vs fp32 PyTorch, layer by layer (tol %.0e)\n", kTol);
    {
        DeviceBuffer x0(noise.data), v(n);
        forward(m, ws, x0.ptr, m.time_emb.ptr, v.ptr, 1,
                [&](const std::string& name, const float* dev, size_t count) {
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    std::vector<float> got(count);
                    CUDA_CHECK(cudaMemcpy(got.data(), dev, count * sizeof(float),
                                          cudaMemcpyDeviceToHost));
                    const HostTensor want = ds.load("ref.step0." + name);
                    ok &= compare(name, got.data(), want.data.data(), want.data.size(), kTol).ok;
                },
                s);
    }

    // ---------------------------------------------------------------- [2]
    std::printf("\n[2] bf16 sampler (%d steps) vs fp32 PyTorch\n", c.d);
    DeviceBuffer xs(size_t(c.d + 1) * n), vs(size_t(c.d) * n);
    xs.upload(noise.data.data(), n);
    sample_euler(m, ws, xs.ptr, vs.ptr, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    const auto bxs = xs.download(), bvs = vs.download();
    for (int k = 0; k < c.d; ++k) {
        ok &= compare("v_" + std::to_string(k), bvs.data() + size_t(k) * n,
                      ref_vs.data.data() + size_t(k) * n, n, kTol).ok;
    }
    ok &= compare("actions (x_d)", bxs.data() + size_t(c.d) * n, ref_actions.data.data(), n,
                  kTol).ok;

    // ---------------------------------------------------------------- [3]
    std::printf("\n[3] batching noise: stacked bf16 call (W=%d) on bf16's own x_0..x_%d\n"
                "    vs the sequential bf16 velocities (fp32 gave ~1e-6 here)\n", c.d, c.d - 1);
    {
        DeviceBuffer xstack(size_t(c.d) * n), v(size_t(c.d) * n);
        xstack.upload(bxs.data(), size_t(c.d) * n);
        forward(m, ws, xstack.ptr, m.time_emb.ptr, v.ptr, c.d, nullptr, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        const auto got = v.download();
        compare("stacked vs sequential", got.data(), bvs.data(), bvs.size(), kTol);
        std::printf("    (different M -> cuBLAS may pick different kernels/split-K -> different\n"
                    "     rounding. Picard's stopping tolerance must sit above this.)\n");
    }

    // ---------------------------------------------------------------- [4]
    std::printf("\n[4] timing with CUDA Graphs: fp32 vs bf16\n");
    DeviceBuffer xin(size_t(kMaxW) * n), vout(size_t(kMaxW) * n), temb(size_t(kMaxW) * c.D);
    fill_uniform(xin.ptr, xin.n, 1);
    fill_uniform(temb.ptr, temb.n, 2);
    CUDA_CHECK(cudaDeviceSynchronize());

    float call_us[2], samp_us[2];
    for (Precision p : {Precision::FP32, Precision::BF16}) {
        m.prec = p;
        const int i = p == Precision::FP32 ? 0 : 1;
        CudaGraph g1, gs;
        g1.capture(s, [&] { forward(m, ws, xin.ptr, temb.ptr, vout.ptr, 1, nullptr, s); });
        gs.capture(s, [&] { sample_euler(m, ws, xs.ptr, vs.ptr, s); });
        call_us[i] = time_on(s, [&] { g1.launch(s); }, 50);
        samp_us[i] = time_on(s, [&] { gs.launch(s); }, 10);
        const double floor_us = m.weight_bytes_read(p) / 300e9 * 1e6;
        std::printf("  %s: one call %7.1f us (weight-read floor %4.0f us, %.2fx) | sampler %6.2f ms\n",
                    precision_name(p), call_us[i], floor_us, call_us[i] / floor_us,
                    samp_us[i] / 1000.0);
    }
    std::printf("  bf16 speedup over fp32: one call %.2fx, sampler %.2fx\n", call_us[0] / call_us[1],
                samp_us[0] / samp_us[1]);

    std::printf("\n  whole network, W stacked steps (graphs)\n");
    std::printf("  %-4s %10s %10s %8s %8s %12s %12s\n", "W", "fp32 us", "bf16 us", "c fp32",
                "c bf16", "ceil fp32", "ceil bf16");
    float base[2] = {0.f, 0.f};
    for (int W : {1, 2, 3, 4, 5, 8, c.d, 16}) {
        if (W > kMaxW) continue;
        float us[2];
        for (Precision p : {Precision::FP32, Precision::BF16}) {
            m.prec = p;
            const int i = p == Precision::FP32 ? 0 : 1;
            CudaGraph g;
            g.capture(s, [&] { forward(m, ws, xin.ptr, temb.ptr, vout.ptr, W, nullptr, s); });
            us[i] = time_on(s, [&] { g.launch(s); }, 20);
            if (W == 1) base[i] = us[i];
        }
        const int R = std::max(2, (c.d + W - 1) / W);
        const double c0 = us[0] / base[0], c1 = us[1] / base[1];
        std::printf("  %-4d %10.1f %10.1f %8.2f %8.2f %11.2fx %11.2fx  (R=%d)\n", W, us[0], us[1],
                    c0, c1, c.d / (R * c0), c.d / (R * c1), R);
    }
    std::printf("  (ceiling = d / (R * c(W)) with the fewest possible rounds R; each precision\n"
                "   is compared with its OWN sequential baseline)\n");

    CUDA_CHECK(cudaStreamDestroy(s));
    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
