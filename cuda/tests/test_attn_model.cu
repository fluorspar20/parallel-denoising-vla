// Attention kernels inside the full model (fused q/k/v, CUDA Graphs).
// Variants: flash2, v3a, v3b everywhere (v3b = model default), and "mixed" (v3a
// for W < 4, v3b from 4). Note: a mixed variant's ceiling compares stacked v3b
// calls against a slower v3a baseline, so it flatters Picard; report v3b.
//   [1] each variant vs PyTorch (fp32 tol 1e-4, bf16 tol 5e-2), and vs flash2
//   [2] timing: one call and sampler per variant, then W stacked steps per call
//       with the best-case Picard ceiling d / (R c(W)) for each variant
//
// Usage: ./build/test_attn_model [data_dir]      (default data/small)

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

struct Variant { const char* name; AttnKernel small, large; };
static const Variant kVariants[] = {
    {"flash2", AttnKernel::Flash2, AttnKernel::Flash2},
    {"v3a", AttnKernel::V3A, AttnKernel::V3A},
    {"v3b", AttnKernel::V3B, AttnKernel::V3B},
    {"mixed", AttnKernel::V3A, AttnKernel::V3B},
    {"tc", AttnKernel::TC, AttnKernel::TC},      // tensor-core attention: bf16 only, v3b in the fp32 rows
};
constexpr int kNumVariants = 5;

static void use(Model& m, const Variant& v) {
    m.attn_small = v.small;
    m.attn_large = v.large;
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
    std::printf("mixed = v3a for W < %d, v3b from W = %d (its ceiling flatters Picard)\n",
                m.attn_large_from_W, m.attn_large_from_W);

    const HostTensor noise = ds.load("noise");
    const HostTensor ref_v0 = ds.load("ref.step0.velocity");
    const HostTensor ref_actions = ds.load("ref.actions");
    const HostTensor ref_xs = ds.load("ref.xs");
    const HostTensor ref_vs = ds.load("ref.vs");
    bool ok = true;

    std::printf("\n[1] correctness (fp32 tol 1e-4, bf16 tol 5e-2)\n");
    DeviceBuffer x0(noise.data), v(n), xs(size_t(c.d + 1) * n), vs(size_t(c.d) * n);
    DeviceBuffer xstack(size_t(c.d) * n), vstack(size_t(c.d) * n);
    xstack.upload(ref_xs.data.data(), size_t(c.d) * n);
    for (Precision p : {Precision::FP32, Precision::BF16}) {
        m.prec = p;
        const double tol = p == Precision::FP32 ? 1e-4 : 5e-2;
        std::vector<float> base;
        for (const Variant& var : kVariants) {
            use(m, var);
            const std::string tag = std::string(precision_name(p)) + " " + var.name;
            forward(m, ws, x0.ptr, m.time_emb.ptr, v.ptr, 1, nullptr, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto vel = v.download();
            ok &= compare(tag + " velocity", vel.data(), ref_v0.data.data(), n, tol).ok;
            if (base.empty()) base = vel;
            else compare(tag + " vs flash2", vel.data(), base.data(), n, tol);
            // stacked call on the true trajectory (W = d uses attn_large for auto)
            forward(m, ws, xstack.ptr, m.time_emb.ptr, vstack.ptr, c.d, nullptr, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            ok &= compare(tag + " stacked W=d", vstack.download().data(), ref_vs.data.data(),
                          size_t(c.d) * n, tol).ok;
            xs.upload(noise.data.data(), n);
            sample_euler(m, ws, xs.ptr, vs.ptr, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            ok &= compare(tag + " actions", xs.download().data() + size_t(c.d) * n,
                          ref_actions.data.data(), n, tol).ok;
        }
    }

    std::printf("\n[2] timing with CUDA Graphs\n");
    DeviceBuffer xin(size_t(kMaxW) * n), vout(size_t(kMaxW) * n), temb(size_t(kMaxW) * c.D);
    fill_uniform(xin.ptr, xin.n, 1);
    fill_uniform(temb.ptr, temb.n, 2);
    CUDA_CHECK(cudaDeviceSynchronize());

    for (Precision p : {Precision::FP32, Precision::BF16}) {
        m.prec = p;
        std::printf("\n  %s: one call (W=1) and sampler (%d calls)\n", precision_name(p), c.d);
        for (const Variant& var : kVariants) {
            use(m, var);
            CudaGraph g1, gs;
            g1.capture(s, [&] { forward(m, ws, xin.ptr, temb.ptr, vout.ptr, 1, nullptr, s); });
            gs.capture(s, [&] { sample_euler(m, ws, xs.ptr, vs.ptr, s); });
            const float call = time_on(s, [&] { g1.launch(s); }, 50);
            const float samp = time_on(s, [&] { gs.launch(s); }, 10);
            std::printf("    %-7s one call %7.1f us | sampler %6.2f ms\n", var.name, call,
                        samp / 1000.0);
        }

        std::printf("\n  %s: us per call with W stacked steps (ceiling = best-case Picard speedup "
                    "vs that variant's own W=1)\n", precision_name(p));
        std::printf("  %-4s", "W");
        for (const Variant& var : kVariants) std::printf(" %9s", var.name);
        for (const Variant& var : kVariants) std::printf(" %9s", (std::string("ceil ") + var.name).c_str());
        std::printf("\n");
        float base[kNumVariants] = {};
        for (int W : {1, 2, 3, 4, 5, 8, c.d, 16}) {
            if (W > kMaxW) continue;
            float us[kNumVariants];
            for (int i = 0; i < kNumVariants; ++i) {
                use(m, kVariants[i]);
                CudaGraph g;
                g.capture(s, [&] { forward(m, ws, xin.ptr, temb.ptr, vout.ptr, W, nullptr, s); });
                us[i] = time_on(s, [&] { g.launch(s); }, 20);
                if (W == 1) base[i] = us[i];
            }
            const int R = std::max(2, (c.d + W - 1) / W);
            std::printf("  %-4d", W);
            for (int i = 0; i < kNumVariants; ++i) std::printf(" %9.1f", us[i]);
            for (int i = 0; i < kNumVariants; ++i) std::printf(" %8.2fx", c.d / (R * us[i] / base[i]));
            std::printf("  (R=%d)\n", R);
        }
    }
    use(m, kVariants[3]);

    CUDA_CHECK(cudaStreamDestroy(s));
    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
