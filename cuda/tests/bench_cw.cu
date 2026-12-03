// Phase 4 benchmark: call cost c(W) = t(W) / t(1) of one network call with W stacked
// denoising steps, W = 1..16 (not a test; scripts/run_tests.sh skips bench_*).
//
//   [1] correctness first, for every configuration below, vs PyTorch (fp32 tol 1e-4,
//       bf16 tol 5e-2): one call, a stacked call of W = d steps on the true trajectory,
//       and the sampler's actions. No timing if anything fails.
//   [2] whole call, W = 1..16, 8 configurations:
//         {fp32, bf16} x {cuBLAS, own GEMM} x {graph: one CUDA Graph replay,
//                                              eager: ~100 kernels launched one by one}
//       Median of `repeats` samples, all 128 variants interleaved (timing.cuh), c(W)
//       against the same configuration's W = 1, and the best-case Picard ceiling
//       d / (R c(W)) with R = max(2, ceil(d / W)) (Phase 1's definition).
//   [3] per kind of kernel, graph mode, W = 1..16, {fp32, bf16} x {cuBLAS, own}: each part
//       of forward() (FwdPart: embed, norm, qkv, rope, attn, convert, o_proj, gate_up,
//       geglu, down, out) captured over all layers on its own, so it runs back to back as
//       in the full graph: us per call, c_part(W), and its share of the whole call. The
//       parts' sum next to the whole call shows how well they add up.
//
// Own GEMM = gemm_tiled<16> for fp32 (Phase 1) and gemm_tc_bf16 for the bf16 layer GEMMs
// (Phase 4); see GemmImpl in model/model.cuh.
//
// Usage: ./build/bench_cw [data_dir] [repeats] [csv_prefix]
//        (defaults data/small 7, no CSV). Writes <prefix>_calls.csv and <prefix>_parts.csv.
//        Normally run via scripts/run_cw.sh.

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "common.cuh"
#include "model/model.cuh"
#include "timing.cuh"

struct Config {
    Precision p;
    GemmImpl g;
    std::string name() const { return std::string(precision_name(p)) + " " + gemm_impl_name(g); }
};
static const Config kConfigs[] = {{Precision::FP32, GemmImpl::CuBLAS}, {Precision::FP32, GemmImpl::Own},
                                  {Precision::BF16, GemmImpl::CuBLAS}, {Precision::BF16, GemmImpl::Own}};
constexpr int kNumConfigs = 4;
constexpr int kMaxW = 16;

static void use(Model& m, const Config& cfg) {
    m.prec = cfg.p;
    m.gemm_impl = cfg.g;
}

struct Variant {
    std::function<void()> run;
    int iters;
    std::vector<float> samples;
};

// `repeats` samples of every variant, interleaved (A B C A B C ...).
static void measure(std::vector<Variant*>& vs, cudaStream_t s, int repeats) {
    for (auto* v : vs) v->run();   // warm-up: cuBLAS heuristics, first-launch costs
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (int r = 0; r < repeats; ++r)
        for (auto* v : vs) v->samples.push_back(sample_us(s, v->run, v->iters));
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    const int repeats = argc > 2 ? std::atoi(argv[2]) : 7;
    const std::string prefix = argc > 3 ? argv[3] : "";
    print_device_info();
    std::printf("data: %s  repeats: %d\n", dir.c_str(), repeats);
    const Dataset ds(dir);
    Model m(ds);
    const ModelConfig& c = m.c;
    Workspace ws(c, std::max(kMaxW, c.d));
    const int n = c.H * c.A;
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));

    // ---------------- [1] correctness ----------------
    std::printf("\n[1] correctness vs PyTorch (fp32 tol 1e-4, bf16 tol 5e-2)\n");
    const HostTensor noise = ds.load("noise");
    const HostTensor ref_v0 = ds.load("ref.step0.velocity");
    const HostTensor ref_actions = ds.load("ref.actions");
    const HostTensor ref_xs = ds.load("ref.xs");
    const HostTensor ref_vs = ds.load("ref.vs");
    DeviceBuffer x0(noise.data), v(n), xs(size_t(c.d + 1) * n), vs(size_t(c.d) * n);
    DeviceBuffer xstack(size_t(c.d) * n), vstack(size_t(c.d) * n);
    xstack.upload(ref_xs.data.data(), size_t(c.d) * n);
    bool ok = true;
    for (const Config& cfg : kConfigs) {
        use(m, cfg);
        const double tol = cfg.p == Precision::FP32 ? 1e-4 : 5e-2;
        forward(m, ws, x0.ptr, m.time_emb.ptr, v.ptr, 1, nullptr, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        ok &= compare(cfg.name() + " velocity", v.download().data(), ref_v0.data.data(), n, tol).ok;
        forward(m, ws, xstack.ptr, m.time_emb.ptr, vstack.ptr, c.d, nullptr, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        ok &= compare(cfg.name() + " stacked W=d", vstack.download().data(), ref_vs.data.data(),
                      size_t(c.d) * n, tol).ok;
        xs.upload(noise.data.data(), n);
        sample_euler(m, ws, xs.ptr, vs.ptr, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        ok &= compare(cfg.name() + " actions", xs.download().data() + size_t(c.d) * n,
                      ref_actions.data.data(), n, tol).ok;
    }
    if (!ok) {
        std::printf("\nSOME FAILED (no timing)\n");
        return 1;
    }

    DeviceBuffer xin(size_t(kMaxW) * n), vout(size_t(kMaxW) * n), temb(size_t(kMaxW) * c.D);
    fill_uniform(xin.ptr, xin.n, 1);
    fill_uniform(temb.ptr, temb.n, 2);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto best_R = [&](int W) { return std::max(2, (c.d + W - 1) / W); };

    // ---------------- [2] whole call ----------------
    std::printf("\n[2] whole call, W = 1..%d (median of %d; graph = one CUDA Graph replay, "
                "eager = kernels launched one by one)\n", kMaxW, repeats);
    // calls[cfg][mode][W-1], mode 0 = graph, 1 = eager
    std::vector<std::unique_ptr<CudaGraph>> graphs;
    std::vector<Variant> calls(size_t(kNumConfigs) * 2 * kMaxW);
    auto call_at = [&](int ci, int mode, int W) -> Variant& {
        return calls[(size_t(ci) * 2 + mode) * kMaxW + (W - 1)];
    };
    for (int ci = 0; ci < kNumConfigs; ++ci) {
        const Config cfg = kConfigs[ci];
        use(m, cfg);
        for (int W = 1; W <= kMaxW; ++W) {
            graphs.push_back(std::make_unique<CudaGraph>());
            CudaGraph* g = graphs.back().get();
            g->capture(s, [&] { forward(m, ws, xin.ptr, temb.ptr, vout.ptr, W, nullptr, s); });
            call_at(ci, 0, W) = Variant{[g, s] { g->launch(s); }, 20, {}};
            call_at(ci, 1, W) = Variant{[&m, &ws, &xin, &temb, &vout, cfg, W, s] {
                use(m, cfg);
                forward(m, ws, xin.ptr, temb.ptr, vout.ptr, W, nullptr, s);
            }, 20, {}};
        }
    }
    {
        std::vector<Variant*> all;
        for (auto& v : calls) all.push_back(&v);
        measure(all, s, repeats);
    }
    std::vector<Summary> call_sum(calls.size());
    for (size_t i = 0; i < calls.size(); ++i) call_sum[i] = summarize(calls[i].samples);
    auto cs = [&](int ci, int mode, int W) -> const Summary& {
        return call_sum[(size_t(ci) * 2 + mode) * kMaxW + (W - 1)];
    };
    const char* mode_name[2] = {"graph", "eager"};

    std::printf("\n  us per call (median)\n  %-4s", "W");
    for (int mode = 0; mode < 2; ++mode)
        for (int ci = 0; ci < kNumConfigs; ++ci)
            std::printf(" %13s", (kConfigs[ci].name() + " " + mode_name[mode][0]).c_str());
    std::printf("\n");
    for (int W = 1; W <= kMaxW; ++W) {
        std::printf("  %-4d", W);
        for (int mode = 0; mode < 2; ++mode)
            for (int ci = 0; ci < kNumConfigs; ++ci) std::printf(" %13.1f", cs(ci, mode, W).median);
        std::printf("\n");
    }
    std::printf("  (g = graph, e = eager; largest spread (max-min)/median:");
    float worst = 0.f;
    for (const auto& x : call_sum) worst = std::max(worst, x.spread());
    std::printf(" %.0f%%)\n", 100.f * worst);

    std::printf("\n  c(W) = t(W) / t(1), same configuration\n  %-4s", "W");
    for (int mode = 0; mode < 2; ++mode)
        for (int ci = 0; ci < kNumConfigs; ++ci)
            std::printf(" %13s", (kConfigs[ci].name() + " " + mode_name[mode][0]).c_str());
    std::printf("\n");
    for (int W = 1; W <= kMaxW; ++W) {
        std::printf("  %-4d", W);
        for (int mode = 0; mode < 2; ++mode)
            for (int ci = 0; ci < kNumConfigs; ++ci)
                std::printf(" %13.2f", cs(ci, mode, W).median / cs(ci, mode, 1).median);
        std::printf("\n");
    }

    std::printf("\n  best-case Picard ceiling d / (R c(W)), R = max(2, ceil(d/W)), graph mode;\n"
                "  own vs cuBLAS = own GEMM call time / cuBLAS call time\n");
    std::printf("  %-4s %-3s", "W", "R");
    for (int ci = 0; ci < kNumConfigs; ++ci) std::printf(" %13s", kConfigs[ci].name().c_str());
    std::printf(" %13s %13s\n", "own/cub fp32", "own/cub bf16");
    for (int W = 1; W <= kMaxW; ++W) {
        const int R = best_R(W);
        std::printf("  %-4d %-3d", W, R);
        for (int ci = 0; ci < kNumConfigs; ++ci)
            std::printf(" %12.2fx", c.d / (R * cs(ci, 0, W).median / cs(ci, 0, 1).median));
        std::printf(" %13.2f %13.2f\n", cs(1, 0, W).median / cs(0, 0, W).median,
                    cs(3, 0, W).median / cs(2, 0, W).median);
    }

    if (!prefix.empty()) {
        const std::string path = prefix + "_calls.csv";
        std::ofstream f(path);
        f << "prec,gemm,mode,W,median_us,min_us,max_us,c\n";
        for (int ci = 0; ci < kNumConfigs; ++ci)
            for (int mode = 0; mode < 2; ++mode)
                for (int W = 1; W <= kMaxW; ++W) {
                    const Summary& x = cs(ci, mode, W);
                    f << precision_name(kConfigs[ci].p) << ',' << gemm_impl_name(kConfigs[ci].g) << ','
                      << mode_name[mode] << ',' << W << ',' << x.median << ',' << x.min << ','
                      << x.max << ',' << x.median / cs(ci, mode, 1).median << '\n';
                }
        std::printf("  wrote %s\n", path.c_str());
    }
    graphs.clear();

    // ---------------- [3] per part ----------------
    std::printf("\n[3] per kind of kernel, graph mode (each part captured over all %d layers on its own)\n",
                c.L);
    std::ofstream pf;
    if (!prefix.empty()) {
        pf.open(prefix + "_parts.csv");
        pf << "prec,gemm,W,part,median_us,min_us,max_us,c_part,share_of_call\n";
    }
    for (int ci = 0; ci < kNumConfigs; ++ci) {
        const Config cfg = kConfigs[ci];
        use(m, cfg);
        forward(m, ws, xin.ptr, temb.ptr, vout.ptr, kMaxW, nullptr, s);   // fill all buffers
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<int> part_ids;
        for (int i = 0; i < kNumFwdParts; ++i)
            if (!((1u << i) == kPartConvert && cfg.p == Precision::FP32)) part_ids.push_back(i);
        const int np = int(part_ids.size());
        std::vector<std::unique_ptr<CudaGraph>> pg;
        std::vector<Variant> pv(size_t(np) * kMaxW);
        for (int W = 1; W <= kMaxW; ++W)
            for (int j = 0; j < np; ++j) {
                pg.push_back(std::make_unique<CudaGraph>());
                CudaGraph* g = pg.back().get();
                const unsigned part = 1u << part_ids[j];
                g->capture(s, [&] { forward(m, ws, xin.ptr, temb.ptr, vout.ptr, W, nullptr, s, part); });
                pv[size_t(W - 1) * np + j] = Variant{[g, s] { g->launch(s); }, 20, {}};
            }
        std::vector<Variant*> all;
        for (auto& x : pv) all.push_back(&x);
        measure(all, s, repeats);
        std::vector<Summary> ps(pv.size());
        for (size_t i = 0; i < pv.size(); ++i) ps[i] = summarize(pv[i].samples);
        auto at = [&](int W, int j) -> const Summary& { return ps[size_t(W - 1) * np + j]; };

        std::printf("\n  %s: us per call by part\n  %-4s", cfg.name().c_str(), "W");
        for (int j = 0; j < np; ++j) std::printf(" %8s", fwd_part_name(part_ids[j]));
        std::printf(" %8s %8s %8s\n", "gemms", "sum", "call");
        for (int W = 1; W <= kMaxW; ++W) {
            std::printf("  %-4d", W);
            float sum = 0.f, gemms = 0.f;
            for (int j = 0; j < np; ++j) {
                const float us = at(W, j).median;
                sum += us;
                if ((1u << part_ids[j]) & kPartGemms) gemms += us;
                std::printf(" %8.1f", us);
            }
            std::printf(" %8.1f %8.1f %8.1f\n", gemms, sum, cs(ci, 0, W).median);
        }
        std::printf("  c_part(W) = t(W) / t(1) and share of the whole call\n");
        std::printf("  %-8s %9s %9s %8s %8s %8s %8s %9s %9s\n", "part", "us W=1", "us W=16", "c(2)",
                    "c(4)", "c(8)", "c(16)", "share W1", "share W16");
        for (int j = 0; j < np; ++j) {
            const float t1 = at(1, j).median;
            std::printf("  %-8s %9.1f %9.1f %8.2f %8.2f %8.2f %8.2f %8.0f%% %8.0f%%\n",
                        fwd_part_name(part_ids[j]), t1, at(kMaxW, j).median, at(2, j).median / t1,
                        at(4, j).median / t1, at(8, j).median / t1, at(kMaxW, j).median / t1,
                        100.f * t1 / cs(ci, 0, 1).median,
                        100.f * at(kMaxW, j).median / cs(ci, 0, kMaxW).median);
        }
        if (pf.is_open())
            for (int W = 1; W <= kMaxW; ++W)
                for (int j = 0; j < np; ++j) {
                    const Summary& x = at(W, j);
                    pf << precision_name(cfg.p) << ',' << gemm_impl_name(cfg.g) << ',' << W << ','
                       << fwd_part_name(part_ids[j]) << ',' << x.median << ',' << x.min << ','
                       << x.max << ',' << x.median / at(1, j).median << ','
                       << x.median / cs(ci, 0, W).median << '\n';
                }
    }
    if (pf.is_open()) std::printf("\n  wrote %s_parts.csv\n", prefix.c_str());

    CUDA_CHECK(cudaStreamDestroy(s));
    std::printf("\nALL PASS (correctness checks in [1])\n");
    return 0;
}
