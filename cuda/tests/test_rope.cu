// RoPE test: separate (q then k) and fused (q and k in one launch) kernels vs
// PyTorch, vs a CPU double version on a batched (Picard-style) input, then timing.
//
// Usage: ./build/test_rope [data_dir]      (default data/small)

#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "common.cuh"
#include "kernels/rope.cuh"

// CPU reference in double, for x [rows, heads, HD] with table row = row % H.
static std::vector<float> cpu_rope(const std::vector<float>& x, const std::vector<float>& cos_t,
                                   const std::vector<float>& sin_t, int rows, int heads, int HD,
                                   int H) {
    const int half = HD / 2;
    std::vector<float> y(x.size());
    for (int r = 0; r < rows; ++r) {
        const int pos = r % H;
        for (int h = 0; h < heads; ++h) {
            const size_t base = (size_t(r) * heads + h) * HD;
            for (int j = 0; j < half; ++j) {
                const double a = x[base + j], b = x[base + j + half];
                const double c = cos_t[size_t(pos) * half + j], s = sin_t[size_t(pos) * half + j];
                y[base + j] = float(a * c - b * s);
                y[base + j + half] = float(b * c + a * s);
            }
        }
    }
    return y;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    print_device_info();
    std::printf("data: %s\n", dir.c_str());
    const Dataset ds(dir);
    const int H = ds.config_int("horizon");
    const int NH = ds.config_int("num_heads");
    const int HD = ds.config_int("head_dim");

    const HostTensor cos_t = ds.load("rope_cos");                 // [H, HD/2]
    const HostTensor sin_t = ds.load("rope_sin");
    const HostTensor q = ds.load("ref.step0.layer0.q");           // [H, NH*HD]
    const HostTensor k = ds.load("ref.step0.layer0.k");           // [H, HD]
    const HostTensor q_want = ds.load("ref.step0.layer0.q_rope");
    const HostTensor k_want = ds.load("ref.step0.layer0.k_rope");
    DeviceBuffer dcos(cos_t.data), dsin(sin_t.data);
    DeviceBuffer dq(q.data), dk(k.data);

    bool ok = true;
    std::printf("\n[1] vs PyTorch: layer 0 q and k (tolerance 1e-5)\n");
    rope(dq.ptr, dcos.ptr, dsin.ptr, H, NH, HD, H);               // separate: two launches
    rope(dk.ptr, dcos.ptr, dsin.ptr, H, 1, HD, H);
    ok &= compare("separate q_rope", dq.download().data(), q_want.data.data(), q_want.data.size(), 1e-5).ok;
    ok &= compare("separate k_rope", dk.download().data(), k_want.data.data(), k_want.data.size(), 1e-5).ok;

    dq.upload(q.data.data(), q.data.size());                     // reset: the kernels work in place
    dk.upload(k.data.data(), k.data.size());
    rope_qk(dq.ptr, dk.ptr, dcos.ptr, dsin.ptr, H, NH, HD, H);   // fused: one launch
    ok &= compare("fused q_rope", dq.download().data(), q_want.data.data(), q_want.data.size(), 1e-5).ok;
    ok &= compare("fused k_rope", dk.download().data(), k_want.data.data(), k_want.data.size(), 1e-5).ok;

    // W Picard steps stacked: rows = W*H, and row r must use position r % H.
    std::printf("\n[2] vs CPU (double), W = 16 stacked steps (checks position = row %% H)\n");
    {
        const int W = 16, rows = W * H;
        std::mt19937 rng(7);
        std::normal_distribution<float> normal(0.f, 1.f);
        std::vector<float> bq(size_t(rows) * NH * HD), bk(size_t(rows) * HD);
        for (auto& v : bq) v = normal(rng);
        for (auto& v : bk) v = normal(rng);
        const auto q_ref = cpu_rope(bq, cos_t.data, sin_t.data, rows, NH, HD, H);
        const auto k_ref = cpu_rope(bk, cos_t.data, sin_t.data, rows, 1, HD, H);
        DeviceBuffer gq(bq), gk(bk);
        rope_qk(gq.ptr, gk.ptr, dcos.ptr, dsin.ptr, rows, NH, HD, H);
        ok &= compare("fused q W=16", gq.download().data(), q_ref.data(), q_ref.size(), 1e-5).ok;
        ok &= compare("fused k W=16", gk.download().data(), k_ref.data(), k_ref.size(), 1e-5).ok;
    }

    // Timing. The kernels run in place, so repeating them just keeps rotating
    // (a rotation preserves length: no overflow). Bytes = read + write q and k.
    std::printf("\n[3] timing: separate (2 launches) vs fused (1 launch)\n");
    std::printf("  %-22s %12s %10s %12s\n", "rows x heads x HD", "separate us", "fused us", "fused GB/s");
    const int cases[][2] = {{H, HD}, {16 * H, HD}, {H, 256}, {16 * H, 256}};   // 256 = pi0 head_dim
    for (const auto& c : cases) {
        const int rows = c[0], hd = c[1];
        DeviceBuffer tq(size_t(rows) * NH * hd), tk(size_t(rows) * hd);
        DeviceBuffer tc(size_t(H) * hd / 2), ts(size_t(H) * hd / 2);
        fill_uniform(tq.ptr, tq.n, 1);
        fill_uniform(tk.ptr, tk.n, 2);
        fill_uniform(tc.ptr, tc.n, 3);
        fill_uniform(ts.ptr, ts.n, 4);
        const float sep = time_us([&](int) {
            rope(tq.ptr, tc.ptr, ts.ptr, rows, NH, hd, H);
            rope(tk.ptr, tc.ptr, ts.ptr, rows, 1, hd, H);
        }, 1000);
        const float fused = time_us([&](int) {
            rope_qk(tq.ptr, tk.ptr, tc.ptr, ts.ptr, rows, NH, hd, H);
        }, 1000);
        const double bytes = 2.0 * rows * (NH + 1) * hd * sizeof(float);
        std::printf("  %-22s %12.2f %10.2f %12.0f\n",
                    (std::to_string(rows) + " x " + std::to_string(NH + 1) + " x " +
                     std::to_string(hd)).c_str(),
                    sep, fused, bytes / (fused * 1e-6) / 1e9);
    }

    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
