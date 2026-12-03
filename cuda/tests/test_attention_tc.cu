// Tensor-core attention (cuda/kernels/attention_tc.cuh) vs a CPU double reference, on awkward shapes and on
// pi0-size shapes, then timing against v3a (the fp32 kernel the pi0-size model used so far).
//
// The kernel rounds q, k, v, the prefix K/V and the probabilities to bf16, so the check is bf16-class:
// max|err| / max|ref| < 2e-2 (the project's bf16 model tolerance is 5e-2).
//
// Usage: ./build/test_attention_tc          (no data directory needed: random inputs)

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "common.cuh"
#include "kernels/attention.cuh"
#include "kernels/attention_tc.cuh"
#include "kernels/convert.cuh"

struct Shape { int W, H, NH, HD, P; };

static std::string shape_str(const Shape& s) {
    return "W" + std::to_string(s.W) + " H" + std::to_string(s.H) + " NH" + std::to_string(s.NH) +
           " HD" + std::to_string(s.HD) + " P" + std::to_string(s.P);
}

// Step s sees the prefix and its own H action keys only (same as test_attention.cu).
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

static std::vector<__nv_bfloat16> padded(const std::vector<float>& src, int P, int HD) {
    std::vector<__nv_bfloat16> out(size_t(attn_tc_pad(P)) * HD, __float2bfloat16(0.f));
    for (size_t i = 0; i < size_t(P) * HD; ++i) out[i] = __float2bfloat16(src[i]);
    return out;
}

// ldq > NH*HD exercises the strided (fused qkv) layout like the model's.
static bool check(const Shape& sh, std::mt19937& rng, cublasHandle_t hb, cudaStream_t s, bool fused_ld) {
    std::normal_distribution<float> normal(0.f, 1.f);
    auto randvec = [&](size_t n) {
        std::vector<float> x(n);
        for (auto& e : x) e = normal(rng);
        return x;
    };
    const int rows = sh.W * sh.H, QD = sh.NH * sh.HD;
    const int ldq = fused_ld ? QD + 2 * sh.HD : QD, ldkv = fused_ld ? ldq : sh.HD;
    // host tensors in plain layout, then copied into the (possibly strided) device layout
    const auto q = randvec(size_t(rows) * QD), k = randvec(size_t(rows) * sh.HD),
               v = randvec(size_t(rows) * sh.HD), pk = randvec(size_t(sh.P) * sh.HD),
               pv = randvec(size_t(sh.P) * sh.HD);
    std::vector<float> qd(size_t(rows) * ldq, 0.f), kd, vd;
    for (int r = 0; r < rows; ++r) std::copy(&q[size_t(r) * QD], &q[size_t(r) * QD] + QD, &qd[size_t(r) * ldq]);
    const float* kptr;
    const float* vptr;
    DeviceBuffer dq(qd), dk, dv;
    if (fused_ld) {   // k and v live inside the q buffer, after the q columns, like in the fused qkv GEMM
        for (int r = 0; r < rows; ++r) {
            std::copy(&k[size_t(r) * sh.HD], &k[size_t(r) * sh.HD] + sh.HD, &qd[size_t(r) * ldq + QD]);
            std::copy(&v[size_t(r) * sh.HD], &v[size_t(r) * sh.HD] + sh.HD, &qd[size_t(r) * ldq + QD + sh.HD]);
        }
        dq = DeviceBuffer(qd);
        kptr = dq.ptr + QD;
        vptr = dq.ptr + QD + sh.HD;
    } else {
        dk = DeviceBuffer(k);
        dv = DeviceBuffer(v);
        kptr = dk.ptr;
        vptr = dv.ptr;
    }
    DeviceArray<__nv_bfloat16> dpk(padded(pk, sh.P, sh.HD)), dpv(padded(pv, sh.P, sh.HD));
    const AttnTcSizes z = attn_tc_sizes(sh.W, sh.H, sh.NH, sh.HD, sh.P);
    DeviceBuffer sf(z.floats()), o(size_t(rows) * QD);
    DeviceArray<__nv_bfloat16> sh_(z.halves());
    attention_tc_ld(hb, dq.ptr, ldq, kptr, vptr, ldkv, dpk.ptr, dpv.ptr, o.ptr, sf.ptr, sh_.ptr, sh.W,
                    sh.H, sh.NH, sh.HD, sh.P, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    const auto want = cpu_attention(q, k, v, pk, pv, sh);
    const auto got = o.download();
    return compare("tc " + shape_str(sh) + (fused_ld ? " fused-ld" : ""), got.data(), want.data(),
                   want.size(), 2e-2).ok;
}

int main() {
    print_device_info();
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));
    cublasHandle_t hb;
    CUBLAS_CHECK(cublasCreate(&hb));
    DeviceArray<char> ws(size_t(32) << 20);
    CUBLAS_CHECK(cublasSetWorkspace(hb, ws.ptr, ws.n));
    std::mt19937 rng(7);
    bool ok = true;

    std::printf("[1] vs CPU double (bf16 tolerance 2e-2)\n");
    const Shape shapes[] = {{1, 50, 8, 256, 534}, {2, 50, 8, 256, 816}, {5, 50, 8, 256, 526},
                            {3, 13, 4, 32, 20},   {2, 9, 6, 64, 10},     {3, 7, 3, 40, 5},
                            {4, 50, 8, 64, 128},  {1, 1, 1, 8, 1},       {10, 50, 8, 256, 533}};
    for (const Shape& sh : shapes) {
        ok &= check(sh, rng, hb, s, false);
        ok &= check(sh, rng, hb, s, true);
    }

    std::printf("\n[2] timing, us per call (tc vs v3a fp32), pi0 heads, graph-free, median of 21\n");
    std::printf("  %-26s %9s %9s %8s %8s\n", "shape", "v3a", "tc", "v3a/tc", "c_tc(W)");
    double tc1 = 0;
    for (const Shape sh : {Shape{1, 50, 8, 256, 534}, Shape{2, 50, 8, 256, 534}, Shape{3, 50, 8, 256, 534},
                           Shape{5, 50, 8, 256, 534}, Shape{10, 50, 8, 256, 534}, Shape{1, 50, 8, 256, 816},
                           Shape{5, 50, 8, 256, 816}}) {
        const int rows = sh.W * sh.H, QD = sh.NH * sh.HD;
        DeviceBuffer q(size_t(rows) * QD), k(size_t(rows) * sh.HD), v(size_t(rows) * sh.HD),
            pk(size_t(sh.P) * sh.HD), pv(size_t(sh.P) * sh.HD), o(size_t(rows) * QD);
        fill_uniform(q.ptr, q.n, 1);
        fill_uniform(k.ptr, k.n, 2);
        fill_uniform(v.ptr, v.n, 3);
        fill_uniform(pk.ptr, pk.n, 4);
        fill_uniform(pv.ptr, pv.n, 5);
        DeviceArray<__nv_bfloat16> hk(size_t(attn_tc_pad(sh.P)) * sh.HD), hv(size_t(attn_tc_pad(sh.P)) * sh.HD);
        CUDA_CHECK(cudaMemset(hk.ptr, 0, hk.n * 2));
        CUDA_CHECK(cudaMemset(hv.ptr, 0, hv.n * 2));
        convert(pk.ptr, hk.ptr, pk.n, s);
        convert(pv.ptr, hv.ptr, pv.n, s);
        const AttnTcSizes z = attn_tc_sizes(sh.W, sh.H, sh.NH, sh.HD, sh.P);
        DeviceBuffer sf(z.floats()), part(attn_v3a_workspace_floats(sh.W, sh.H, sh.NH, sh.HD, sh.P));
        DeviceArray<__nv_bfloat16> sh_(z.halves());
        auto run_tc = [&] {
            attention_tc_ld(hb, q.ptr, QD, k.ptr, v.ptr, sh.HD, hk.ptr, hv.ptr, o.ptr, sf.ptr, sh_.ptr, sh.W,
                            sh.H, sh.NH, sh.HD, sh.P, s);
        };
        auto run_v3a = [&] {
            attention_v3a_ld(q.ptr, QD, k.ptr, v.ptr, sh.HD, pk.ptr, pv.ptr, o.ptr, part.ptr, sh.W, sh.H,
                             sh.NH, sh.HD, sh.P, s);
        };
        auto med = [&](auto&& f) {
            f();
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<float> t;
            for (int i = 0; i < 21; ++i) {
                GpuTimer g;
                g.start(s);
                for (int j = 0; j < 10; ++j) f();
                t.push_back(1000.f * g.stop_ms(s) / 10);
            }
            std::sort(t.begin(), t.end());
            return double(t[t.size() / 2]);
        };
        const double a = med(run_v3a), b = med(run_tc);
        if (sh.W == 1 && sh.P == 534) tc1 = b;
        std::printf("  %-26s %9.1f %9.1f %7.1fx %8.2f\n", shape_str(sh).c_str(), a, b, a / b,
                    sh.P == 534 ? b / tc1 : 0.0);
    }
    CUBLAS_CHECK(cublasDestroy(hb));
    CUDA_CHECK(cudaStreamDestroy(s));
    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
