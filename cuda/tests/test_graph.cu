// Phase 1e step 2: CUDA Graphs. Same kernels as test_forward, but recorded once
// and replayed with one CPU call.
//   [1] one call: graph vs PyTorch, and graph vs eager (should be identical)
//   [2] the whole 10-step sampler as ONE graph vs PyTorch
//   [3] timing eager vs graph: one call, the sampler, and c(W) / Picard ceiling
//
// Usage: ./build/test_graph [data_dir]      (default data/small)

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "common.cuh"
#include "model/model.cuh"

constexpr double kTol = 1e-4;

// Average time of f() on stream s, in microseconds (one warm-up call first).
template <class F>
static float time_on(cudaStream_t s, F&& f, int iters) {
    f();
    CUDA_CHECK(cudaStreamSynchronize(s));
    GpuTimer t;
    t.start(s);
    for (int i = 0; i < iters; ++i) f();
    return 1000.f * t.stop_ms(s) / iters;
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - b[i]));
    return m;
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
    CUDA_CHECK(cudaStreamCreate(&s));   // capture needs a stream other than the legacy default

    const HostTensor noise = ds.load("noise");
    const HostTensor ref_vs = ds.load("ref.vs");
    const HostTensor ref_actions = ds.load("ref.actions");
    const HostTensor ref_v0 = ds.load("ref.step0.velocity");
    bool ok = true;

    // ---------------------------------------------------------------- [1]
    std::printf("\n[1] one call (W=1) as a graph\n");
    DeviceBuffer x1(n), v_eager(n), v_graph(n);
    x1.upload(noise.data.data(), n);
    forward(m, ws, x1.ptr, m.time_emb.ptr, v_eager.ptr, 1, nullptr, s);   // eager (also warms up)
    CudaGraph g1;
    g1.capture(s, [&] { forward(m, ws, x1.ptr, m.time_emb.ptr, v_graph.ptr, 1, nullptr, s); });
    g1.launch(s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    const auto ve = v_eager.download(), vg = v_graph.download();
    ok &= compare("graph velocity", vg.data(), ref_v0.data.data(), n, kTol).ok;
    const double d_ge = max_abs_diff(vg, ve);
    std::printf("  graph vs eager: max |diff| = %.3e  %s\n", d_ge,
                d_ge == 0.0 ? "(bit-identical: same kernels, same order)" : "(cuBLAS chose differently)");
    std::printf("  graph nodes per call: %d  (our estimate counted each cuBLAS call as 1: ~%d)\n",
                g1.nodes(), launches_per_forward(c));

    // ---------------------------------------------------------------- [2]
    std::printf("\n[2] the whole %d-step sampler as ONE graph (tol %.0e)\n", c.d, kTol);
    DeviceBuffer xs(size_t(c.d + 1) * n), vs(size_t(c.d) * n);
    xs.upload(noise.data.data(), n);
    sample_euler(m, ws, xs.ptr, vs.ptr, s);                                // eager warm-up
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaMemset(xs.ptr + n, 0, size_t(c.d) * n * sizeof(float))); // so the graph must redo it
    CUDA_CHECK(cudaMemset(vs.ptr, 0, size_t(c.d) * n * sizeof(float)));
    CudaGraph gs;
    gs.capture(s, [&] { sample_euler(m, ws, xs.ptr, vs.ptr, s); });
    gs.launch(s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    {
        const auto got_xs = xs.download(), got_vs = vs.download();
        ok &= compare("all velocities", got_vs.data(), ref_vs.data.data(), ref_vs.data.size(), kTol).ok;
        ok &= compare("actions (x_d)", got_xs.data() + size_t(c.d) * n, ref_actions.data.data(), n,
                      kTol).ok;
    }
    std::printf("  graph nodes for the sampler: %d\n", gs.nodes());

    // ---------------------------------------------------------------- [3]
    std::printf("\n[3] timing: eager (one CPU launch per kernel) vs graph (one per replay)\n");
    const float e1 = time_on(s, [&] { forward(m, ws, x1.ptr, m.time_emb.ptr, v_eager.ptr, 1, nullptr, s); }, 50);
    const float g1us = time_on(s, [&] { g1.launch(s); }, 50);
    std::printf("  one call:      eager %8.1f us | graph %8.1f us | saved %6.1f us (%.0f%%)\n", e1,
                g1us, e1 - g1us, 100.0 * (e1 - g1us) / e1);
    const float es = time_on(s, [&] { sample_euler(m, ws, xs.ptr, vs.ptr, s); }, 10);
    const float gsus = time_on(s, [&] { gs.launch(s); }, 10);
    std::printf("  sampler:       eager %8.2f ms | graph %8.2f ms | per action chunk\n",
                es / 1000.0, gsus / 1000.0);

    std::printf("\n  whole network, W stacked steps per call (c and ceiling use graph times)\n");
    std::printf("  %-4s %10s %10s %8s %22s\n", "W", "eager us", "graph us", "c(W)",
                "Picard ceiling d/(R c)");
    DeviceBuffer xin(size_t(kMaxW) * n), vout(size_t(kMaxW) * n), temb(size_t(kMaxW) * c.D);
    fill_uniform(xin.ptr, xin.n, 1);
    fill_uniform(temb.ptr, temb.n, 2);
    CUDA_CHECK(cudaDeviceSynchronize());
    float g_w1 = 0.f;
    for (int W : {1, 2, 4, 8, c.d, 16}) {
        if (W > kMaxW) continue;
        auto issue = [&] { forward(m, ws, xin.ptr, temb.ptr, vout.ptr, W, nullptr, s); };
        const float eu = time_on(s, issue, 20);
        CudaGraph gw;
        gw.capture(s, issue);
        const float gu = time_on(s, [&] { gw.launch(s); }, 20);
        if (W == 1) g_w1 = gu;
        const double cw = gu / g_w1;
        const int R = std::max(2, (c.d + W - 1) / W);
        std::printf("  %-4d %10.1f %10.1f %8.2f %16.2fx (R=%d)\n", W, eu, gu, cw, c.d / (R * cw), R);
    }

    CUDA_CHECK(cudaStreamDestroy(s));
    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
