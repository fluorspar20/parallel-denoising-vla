// Attention test: naive and flash (online-softmax, shared K/V tiles) kernels
// vs PyTorch, vs a CPU double version on stacked Picard steps and awkward
// shapes, then timing for our model and pi0-size heads.
//
// Usage: ./build/test_attention [data_dir]      (default data/small)

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "common.cuh"
#include "kernels/attention.cuh"

using AttnFn = void (*)(const float*, const float*, const float*, const float*, const float*,
                        float*, int, int, int, int, int, cudaStream_t);
struct Kernel { const char* name; AttnFn fn; };
static const Kernel kKernels[] = {{"naive", attention_naive}, {"flash", attention_flash},
                                    {"flash2", attention_flash2}, {"v3a", attention_v3a},
                                    {"v3b", attention_v3b}};

struct Shape { int W, H, NH, HD, P; };

static std::string shape_str(const Shape& s) {
    return "W" + std::to_string(s.W) + " H" + std::to_string(s.H) + " NH" + std::to_string(s.NH) +
           " HD" + std::to_string(s.HD) + " P" + std::to_string(s.P);
}

// CPU reference in double. Step s sees prefix + its own H action keys only.
static std::vector<float> cpu_attention(const std::vector<float>& q, const std::vector<float>& k,
                                        const std::vector<float>& v, const std::vector<float>& pk,
                                        const std::vector<float>& pv, const Shape& sh) {
    const int S = sh.P + sh.H, HD = sh.HD;
    std::vector<float> o(q.size());
    std::vector<double> sc(S);
    for (int r = 0; r < sh.W * sh.H; ++r) {
        const int step = r / sh.H;
        auto key = [&](const std::vector<float>& pre, const std::vector<float>& act, int t) {
            return t < sh.P ? &pre[size_t(t) * HD] : &act[(size_t(step) * sh.H + t - sh.P) * HD];
        };
        for (int h = 0; h < sh.NH; ++h) {
            const float* qr = &q[(size_t(r) * sh.NH + h) * HD];
            double mx = -1e300;
            for (int t = 0; t < S; ++t) {
                const float* kr = key(pk, k, t);
                double dot = 0;
                for (int d = 0; d < HD; ++d) dot += double(qr[d]) * kr[d];
                sc[t] = dot / std::sqrt(double(HD));
                mx = std::max(mx, sc[t]);
            }
            double sum = 0;
            for (int t = 0; t < S; ++t) sum += (sc[t] = std::exp(sc[t] - mx));
            for (int d = 0; d < HD; ++d) {
                double acc = 0;
                for (int t = 0; t < S; ++t) acc += sc[t] * key(pv, v, t)[d];
                o[(size_t(r) * sh.NH + h) * HD + d] = float(acc / sum);
            }
        }
    }
    return o;
}

static bool check_random(const Shape& sh, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.f, 1.f);
    auto randvec = [&](size_t n) {
        std::vector<float> x(n);
        for (auto& e : x) e = normal(rng);
        return x;
    };
    const size_t rows = size_t(sh.W) * sh.H;
    const auto q = randvec(rows * sh.NH * sh.HD), k = randvec(rows * sh.HD),
               v = randvec(rows * sh.HD), pk = randvec(size_t(sh.P) * sh.HD),
               pv = randvec(size_t(sh.P) * sh.HD);
    const auto want = cpu_attention(q, k, v, pk, pv, sh);
    DeviceBuffer dq(q), dk(k), dv(v), dpk(pk), dpv(pv), dout(q.size());
    bool ok = true;
    for (const Kernel& kn : kKernels) {
        CUDA_CHECK(cudaMemset(dout.ptr, 0, dout.n * sizeof(float)));
        kn.fn(dq.ptr, dk.ptr, dv.ptr, dpk.ptr, dpv.ptr, dout.ptr, sh.W, sh.H, sh.NH, sh.HD, sh.P, 0);
        ok &= compare(std::string(kn.name) + " " + shape_str(sh), dout.download().data(),
                      want.data(), want.size(), 1e-5).ok;
    }
    return ok;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    print_device_info();
    std::printf("data: %s\n", dir.c_str());
    const Dataset ds(dir);
    const int H = ds.config_int("horizon");
    const int NH = ds.config_int("num_heads");
    const int HD = ds.config_int("head_dim");
    const int P = ds.config_int("prefix_len");

    bool ok = true;
    std::printf("\n[1] vs PyTorch: layer 0 attention output (tolerance 1e-5)\n");
    {
        const HostTensor q = ds.load("ref.step0.layer0.q_rope");   // [H, NH*HD]
        const HostTensor k = ds.load("ref.step0.layer0.k_rope");   // [H, HD]
        const HostTensor v = ds.load("ref.step0.layer0.v");        // [H, HD]
        const HostTensor pk = ds.load("prefix_k");                 // [L, P, HD]; layer 0 comes first
        const HostTensor pv = ds.load("prefix_v");
        const HostTensor want = ds.load("ref.step0.layer0.attn_out");
        DeviceBuffer dq(q.data), dk(k.data), dv(v.data), dpk(pk.data), dpv(pv.data),
            dout(want.data.size());
        for (const Kernel& kn : kKernels) {
            CUDA_CHECK(cudaMemset(dout.ptr, 0, dout.n * sizeof(float)));
            kn.fn(dq.ptr, dk.ptr, dv.ptr, dpk.ptr, dpv.ptr, dout.ptr, 1, H, NH, HD, P, 0);
            ok &= compare(std::string(kn.name) + " attn_out", dout.download().data(),
                          want.data.data(), want.data.size(), 1e-5).ok;
        }
    }

    std::printf("\n[2] vs CPU (double): stacked steps must only see their own keys\n");
    std::mt19937 rng(7);
    const Shape shapes[] = {
        {4, H, NH, HD, P},   // our model, 4 Picard steps with different k/v per step
        {3, 7, 3, 40, 5},    // H*NH = 21 (spare warps), HD = 40 (half-empty lanes), tiny prefix
        {2, 5, 2, 16, 8},    // the "tiny" preset's head size
        {2, 50, 8, 256, 816}, // pi0-size heads and prefix (v3b falls back to v3a)
        {3, 13, 4, 32, 20},   // v3b with 4 heads per warp, HD = 32, H not a multiple of 8
        {2, 9, 6, 64, 10},    // v3b with 2 heads per warp (NH = 6)
        {2, 50, 8, 128, 64}   // v3b at HD = 128 (> 48 KB shared memory)
    };
    for (const Shape& s : shapes) ok &= check_random(s, rng);

    std::printf("\n[3] timing in us (FLOPs = 4 * rows * NH * S * HD); naive skipped\n");
    std::printf("  splits = key chunks per query (v3a / v3b); c(W) = time at W / time at W=1\n");
    std::printf("  %-28s %8s %8s %8s %8s %7s %8s %8s %8s\n", "shape", "flash", "flash2", "v3a",
                "v3b", "splits", "v3b GF/s", "c v3a", "c v3b");
    const Shape cases[] = {{1, H, NH, HD, P},    {2, H, NH, HD, P},    {4, H, NH, HD, P},
                           {5, H, NH, HD, P},    {8, H, NH, HD, P},    {16, H, NH, HD, P},
                           {1, 50, 8, 256, 816}, {4, 50, 8, 256, 816}, {16, 50, 8, 256, 816}};
    float w1[2] = {0.f, 0.f};
    for (const Shape& s : cases) {
        const size_t rows = size_t(s.W) * s.H;
        DeviceBuffer q(rows * s.NH * s.HD), k(rows * s.HD), v(rows * s.HD),
            pk(size_t(s.P) * s.HD), pv(size_t(s.P) * s.HD), out(rows * s.NH * s.HD);
        fill_uniform(q.ptr, q.n, 1);
        fill_uniform(k.ptr, k.n, 2);
        fill_uniform(v.ptr, v.n, 3);
        fill_uniform(pk.ptr, pk.n, 4);
        fill_uniform(pv.ptr, pv.n, 5);
        float us[5];
        for (int i = 1; i < 5; ++i) {   // kKernels[0] = naive: too slow to be interesting
            us[i] = time_us([&](int) {
                kKernels[i].fn(q.ptr, k.ptr, v.ptr, pk.ptr, pv.ptr, out.ptr, s.W, s.H, s.NH, s.HD,
                               s.P, 0);
            }, 50);
        }
        if (s.W == 1) { w1[0] = us[3]; w1[1] = us[4]; }
        const double flops = 4.0 * rows * s.NH * (s.P + s.H) * s.HD;
        const std::string splits =
            std::to_string(attn_v3a_split(s.W, s.H, s.NH, s.P).nsplit) + "/" +
            (attn_v3b_supported(s.HD) ? std::to_string(attn_v3b_split(s.W, s.H, s.NH, s.P).nsplit)
                                      : std::string("-"));
        std::printf("  %-28s %8.2f %8.2f %8.2f %8.2f %7s %8.0f %8.2f %8.2f\n",
                    shape_str(s).c_str(), us[1], us[2], us[3], us[4], splits.c_str(),
                    flops / (us[4] * 1e-6) / 1e9, us[3] / w1[0], us[4] / w1[1]);
    }
    std::printf("  (v3b falls back to v3a when HD is not a multiple of 32 or > 128, e.g. pi0)\n");

    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
