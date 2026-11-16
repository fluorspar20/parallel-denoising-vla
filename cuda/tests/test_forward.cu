// Phase 1d: the whole action expert on the GPU vs PyTorch.
//   [1] one network call, checked after the embedding, after every layer, and at the output
//   [2] the full sequential Euler sampler (d calls) vs ref.xs / ref.vs / ref.actions
//   [3] ONE stacked call on the true trajectory x_0..x_{d-1} reproduces all d velocities
//       (the Picard primitive: if the guess is right, one batched call confirms it)
//   [4] timing: one call, the whole sampler, and c(W) for the whole network
//
// Usage: ./build/test_forward [data_dir]      (default data/small)

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "common.cuh"
#include "model/model.cuh"

// fp32 GPU vs fp32 CPU differ only by rounding order; export.py measured the
// fp32-vs-fp64 gap at ~1e-6 (velocity), so 1e-4 leaves plenty of room while
// still catching any real bug (those show up as 1e-2 .. 1).
constexpr double kTol = 1e-4;

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    print_device_info();
    std::printf("data: %s\n", dir.c_str());
    const Dataset ds(dir);

    Model m(ds);
    const ModelConfig& c = m.c;
    constexpr int kMaxW = 16;
    Workspace ws(c, std::max(kMaxW, c.d));
    const int n = c.H * c.A;   // one action chunk
    std::printf("model: L=%d D=%d F=%d NH=%d HD=%d P=%d H=%d A=%d d=%d | weights %.1f MiB fp32\n",
                c.L, c.D, c.F, c.NH, c.HD, c.P, c.H, c.A, c.d, m.weight_bytes() / 1048576.0);

    const HostTensor noise = ds.load("noise");
    const HostTensor ref_xs = ds.load("ref.xs");          // [d+1, H, A]
    const HostTensor ref_vs = ds.load("ref.vs");          // [d, H, A]
    const HostTensor ref_actions = ds.load("ref.actions");
    bool ok = true;

    std::printf("\n[1] one call (step 0) vs PyTorch, layer by layer (tol %.0e)\n", kTol);
    {
        DeviceBuffer x0(noise.data), v(n);
        forward(m, ws, x0.ptr, m.time_emb.ptr, v.ptr, 1,
                [&](const std::string& name, const float* dev, size_t count) {
                    std::vector<float> got(count);
                    CUDA_CHECK(cudaMemcpy(got.data(), dev, count * sizeof(float),
                                          cudaMemcpyDeviceToHost));
                    const HostTensor want = ds.load("ref.step0." + name);
                    ok &= compare(name, got.data(), want.data.data(), want.data.size(), kTol).ok;
                });
    }

    std::printf("\n[2] full Euler sampler, %d sequential calls (tol %.0e)\n", c.d, kTol);
    DeviceBuffer xs(size_t(c.d + 1) * n), vs(size_t(c.d) * n);
    {
        xs.upload(noise.data.data(), n);
        sample_euler(m, ws, xs.ptr, vs.ptr);
        const auto got_xs = xs.download(), got_vs = vs.download();
        for (int k = 0; k < c.d; ++k) {
            ok &= compare("v_" + std::to_string(k), got_vs.data() + size_t(k) * n,
                          ref_vs.data.data() + size_t(k) * n, n, kTol).ok;
        }
        ok &= compare("actions (x_d)", got_xs.data() + size_t(c.d) * n, ref_actions.data.data(),
                      n, kTol).ok;
    }

    std::printf("\n[3] one STACKED call: W=%d states x_0..x_%d -> all %d velocities\n", c.d,
                c.d - 1, c.d);
    {
        DeviceBuffer xstack(size_t(c.d) * n);
        xstack.upload(ref_xs.data.data(), size_t(c.d) * n);       // first d states
        DeviceBuffer v(size_t(c.d) * n);
        forward(m, ws, xstack.ptr, m.time_emb.ptr, v.ptr, c.d);   // temb rows 0..d-1
        ok &= compare("stacked velocities", v.download().data(), ref_vs.data.data(),
                      size_t(c.d) * n, kTol).ok;
    }

    std::printf("\n[4] timing (fp32, cuBLAS GEMMs, model-default attention, no CUDA Graphs)\n");
    const double dram_gbs = 300.0;   // measured on the regular card (test_gemm [2])
    const double floor_us = m.weight_bytes() / (dram_gbs * 1e9) * 1e6;
    std::printf("  launches per call: ~%d | reading the weights once at %.0f GB/s: >= %.0f us\n",
                launches_per_forward(c), dram_gbs, floor_us);

    DeviceBuffer xin(size_t(kMaxW) * n), vout(size_t(kMaxW) * n), temb(size_t(kMaxW) * c.D);
    fill_uniform(xin.ptr, xin.n, 1);
    fill_uniform(temb.ptr, temb.n, 2);

    const float call_us = time_us([&](int) { forward(m, ws, xin.ptr, temb.ptr, vout.ptr, 1); }, 50);
    std::printf("  one call (W=1):          %9.1f us   (%.2fx the weight-read floor)\n", call_us,
                call_us / floor_us);
    // xs[0] (the noise) is never overwritten, so the sampler can simply rerun.
    const float samp_us = time_us([&](int) { sample_euler(m, ws, xs.ptr, vs.ptr); }, 10);
    std::printf("  full sampler (%2d calls): %9.1f us   = %.2f ms per action chunk\n", c.d,
                samp_us, samp_us / 1000.0);

    std::printf("\n  whole network, W stacked steps in one call\n");
    std::printf("  %-4s %10s %8s %22s\n", "W", "us", "c(W)", "Picard ceiling d/(R c)");
    for (int W : {1, 2, 4, 8, c.d, 16}) {
        if (W > kMaxW) continue;
        const float us = time_us([&](int) { forward(m, ws, xin.ptr, temb.ptr, vout.ptr, W); }, 20);
        const double cw = us / call_us;
        // Best case: R = max(2, ceil(d/W)) rounds (one to compute, one to confirm).
        const int R = std::max(2, (c.d + W - 1) / W);
        std::printf("  %-4d %10.1f %8.2f %16.2fx (R=%d)\n", W, us, cw, c.d / (R * cw), R);
    }

    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
