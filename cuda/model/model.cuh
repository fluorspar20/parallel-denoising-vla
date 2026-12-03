// Phase 1d: the full action expert on the GPU (fp32), built from the 1c kernels.
//
//   Model      weights + context (prefix K/V, time embeddings, RoPE tables) on the GPU
//   Workspace  activation buffers, sized for up to max_W stacked steps
//   forward()  one network call for W stacked steps at once:
//                x_t [W*H, A], temb [W, D]  ->  velocity [W*H, A]
//              W = 1 is the ordinary call; W > 1 is what Picard will use.
//   sample_euler()  the sequential baseline: d calls of forward(W=1) + Euler updates.
//
// Mirrors reference/model.py line by line; the comments name the PyTorch line.
#pragma once

#include <algorithm>
#include <functional>
#include <string>
#include <vector>

#include "common.cuh"
#include "kernels/attention.cuh"
#include "kernels/attention_tc.cuh"
#include "kernels/axpy.cuh"
#include "kernels/convert.cuh"
#include "kernels/elementwise.cuh"
#include "kernels/geglu.cuh"
#include "kernels/gemm.cuh"
#include "kernels/gemm_cublas.cuh"
#include "kernels/gemm_tc.cuh"
#include "kernels/rmsnorm.cuh"
#include "kernels/rope.cuh"

struct ModelConfig {
    int H, A, D, F, NH, HD, P, L, d;
    float eps;
    int QD() const { return NH * HD; }

    static ModelConfig from(const Dataset& ds) {
        return {ds.config_int("horizon"),  ds.config_int("action_dim"), ds.config_int("width"),
                ds.config_int("mlp_dim"),  ds.config_int("num_heads"),  ds.config_int("head_dim"),
                ds.config_int("prefix_len"), ds.config_int("depth"),    ds.config_int("num_steps"),
                ds.config_float("rms_eps")};
    }
};

// Precision of the 48 per-layer GEMMs (the 4 small embedding/output GEMMs,
// norms, attention and the residual stream x always stay fp32).
//   FP32: plain fp32 cuBLAS (no tensor cores).
//   BF16: bf16 weights AND bf16 GEMM inputs, fp32 accumulation and fp32 output,
//         on tensor cores. RMSNorm and GeGLU write their outputs directly in
//         bf16; attention's output is converted by a separate small kernel.
enum class Precision { FP32, BF16 };

inline const char* precision_name(Precision p) { return p == Precision::FP32 ? "fp32" : "bf16"; }

using bf16 = __nv_bfloat16;

// Which GEMM implementation forward() uses (Phase 4 c(W) comparison; cuBLAS is the default
// and the GEMM of record).
//   CuBLAS: cublasSgemm (fp32) / cublasGemmEx on tensor cores (bf16).
//   Own:    our kernels: gemm_tiled<16> (fp32, Phase 1) for every fp32 GEMM, including the
//           4 small embedding/output ones; gemm_tc_bf16 (bf16 tensor cores, Phase 4) for the
//           per-layer GEMMs in BF16. Own bf16 split-K uses atomics: low bits vary run to run.
enum class GemmImpl { CuBLAS, Own };
inline const char* gemm_impl_name(GemmImpl g) { return g == GemmImpl::CuBLAS ? "cublas" : "own"; }

// Parts of one forward() call, so a benchmark can time one kind of kernel on its own
// (bench_cw [3]): forward(..., parts) issues only the launches of those parts, for every
// layer. Its output is then meaningless; the default (kPartAll) is the normal call.
enum FwdPart : unsigned {
    kPartEmbed   = 1u << 0,   // action_in, time MLP (3 small GEMMs + bias/act + concat)
    kPartNorm    = 1u << 1,   // the 2 RMSNorms per layer
    kPartQKV     = 1u << 2,   // q/k/v projection GEMM(s)
    kPartRope    = 1u << 3,
    kPartAttn    = 1u << 4,
    kPartConvert = 1u << 5,   // attention output -> bf16 (BF16 only)
    kPartOProj   = 1u << 6,   // x += o @ wo
    kPartGateUp  = 1u << 7,   // [gate | up] GEMM
    kPartGeglu   = 1u << 8,
    kPartDown    = 1u << 9,   // x += act @ w_down
    kPartOut     = 1u << 10,  // final norm + action_out GEMM + bias
    kPartAll     = (1u << 11) - 1,
};
constexpr int kNumFwdParts = 11;
inline const char* fwd_part_name(int i) {
    static const char* names[kNumFwdParts] = {"embed", "norm", "qkv", "rope", "attn", "convert",
                                              "o_proj", "gate_up", "geglu", "down", "out"};
    return names[i];
}
constexpr unsigned kPartGemms = kPartQKV | kPartOProj | kPartGateUp | kPartDown;

// TC = tensor-core attention (kernels/attention_tc.cuh): bf16 path only; in fp32 it falls back to v3b.
enum class AttnKernel { Flash2, V3A, V3B, TC };
inline const char* attn_name(AttnKernel a) {
    return a == AttnKernel::Flash2 ? "flash2" : a == AttnKernel::V3A ? "v3a" : a == AttnKernel::V3B ? "v3b" : "tc";
}

struct LayerWeights {
    DeviceBuffer attn_norm, wq, wk, wv, wo, mlp_norm;
    DeviceBuffer w_gu;      // [D, 2F] = [w_gate | w_up], so gate and up are ONE GEMM
    DeviceBuffer w_down;
    // bf16 copies of the GEMM weights (rounded to nearest, like torch's .bfloat16())
    DeviceArray<bf16> wq_h, wk_h, wv_h, wo_h, w_gu_h, w_down_h;
    // [D, NH*HD + 2*HD] = [wq | wk | wv]: q, k and v from ONE GEMM (fuse_qkv)
    DeviceBuffer w_qkv;
    DeviceArray<bf16> w_qkv_h;
};

inline DeviceArray<bf16> to_bf16(const DeviceBuffer& src) {
    DeviceArray<bf16> out(src.n);
    convert(src.ptr, out.ptr, src.n);
    return out;
}

struct Model {
    ModelConfig c;
    DeviceBuffer action_in_w, action_in_b, time_in_w, time_in_b, time_out_w, time_out_b;
    std::vector<LayerWeights> layers;
    DeviceBuffer final_norm, action_out_w, action_out_b;
    // context
    DeviceBuffer prefix_k, prefix_v;   // [L, P, HD]
    DeviceArray<bf16> prefix_k_h, prefix_v_h;   // [L, Pp, HD] bf16, rows P..Pp-1 zero (tensor-core attention)
    DeviceBuffer time_emb;             // [d, D]
    DeviceBuffer rope_cos, rope_sin;   // [H, HD/2]
    Precision prec = Precision::FP32;   // which GEMM path forward() takes
    bool fuse_qkv = true;               // q, k, v in one GEMM (false: three GEMMs, for ablation)
    GemmImpl gemm_impl = GemmImpl::CuBLAS;   // Own: our GEMMs everywhere (c(W) comparison)
    // Attention kernel: attn_small for W < attn_large_from_W, attn_large from there on.
    // Default: v3b at every W (measured faster than v3a at W = 1 too: 15.7 vs 21.7 us).
    // Keep both equal for headline numbers, so the sequential baseline (W = 1) and
    // the stacked calls use the same, best kernel. Different values = experiments.
    AttnKernel attn_small = AttnKernel::V3B;
    AttnKernel attn_large = AttnKernel::V3B;
    int attn_large_from_W = 4;
    cublasHandle_t cublas = nullptr;
    // cuBLAS scratch space we own, so cuBLAS never allocates memory itself while a
    // CUDA Graph is being captured (allocations are not allowed during capture).
    DeviceArray<char> cublas_ws;

    explicit Model(const Dataset& ds) : c(ModelConfig::from(ds)) {
        auto up = [&](const std::string& name) { return DeviceBuffer(ds.load(name).data); };
        action_in_w = up("action_in.w");     action_in_b = up("action_in.b");
        time_in_w = up("time_mlp_in.w");     time_in_b = up("time_mlp_in.b");
        time_out_w = up("time_mlp_out.w");   time_out_b = up("time_mlp_out.b");
        for (int l = 0; l < c.L; ++l) {
            const std::string pre = "layers." + std::to_string(l) + ".";
            LayerWeights w;
            w.attn_norm = up(pre + "attn_norm");
            w.wq = up(pre + "wq");
            w.wk = up(pre + "wk");
            w.wv = up(pre + "wv");
            w.wo = up(pre + "wo");
            w.mlp_norm = up(pre + "mlp_norm");
            w.w_gu = DeviceBuffer(concat_cols(ds.load(pre + "w_gate").data,
                                              ds.load(pre + "w_up").data, c.D, c.F));
            w.w_down = up(pre + "w_down");
            w.wq_h = to_bf16(w.wq);
            w.wk_h = to_bf16(w.wk);
            w.wv_h = to_bf16(w.wv);
            w.wo_h = to_bf16(w.wo);
            w.w_gu_h = to_bf16(w.w_gu);
            w.w_down_h = to_bf16(w.w_down);
            w.w_qkv = DeviceBuffer(hcat({ds.load(pre + "wq").data, ds.load(pre + "wk").data,
                                         ds.load(pre + "wv").data},
                                        {c.QD(), c.HD, c.HD}, c.D));
            w.w_qkv_h = to_bf16(w.w_qkv);
            layers.push_back(std::move(w));
        }
        final_norm = up("final_norm");
        action_out_w = up("action_out.w");
        action_out_b = up("action_out.b");
        prefix_k = up("prefix_k");
        prefix_v = up("prefix_v");
        prefix_k_h = padded_bf16(ds.load("prefix_k").data, c.L, c.P, c.HD);
        prefix_v_h = padded_bf16(ds.load("prefix_v").data, c.L, c.P, c.HD);
        // Experiments without recompiling: PDVLA_ATTN=tc|v3a|v3b|flash2 sets the attention kernel for every W.
        if (const char* e = std::getenv("PDVLA_ATTN")) {
            const std::string name = e;
            for (AttnKernel a : {AttnKernel::Flash2, AttnKernel::V3A, AttnKernel::V3B, AttnKernel::TC})
                if (name == attn_name(a)) attn_small = attn_large = a;
            std::printf("PDVLA_ATTN=%s -> attention kernel %s\n", e, attn_name(attn_small));
        }
        time_emb = up("time_emb");
        rope_cos = up("rope_cos");
        rope_sin = up("rope_sin");
        CUBLAS_CHECK(cublasCreate(&cublas));
        cublas_ws = DeviceArray<char>(size_t(32) << 20);   // 32 MiB, NVIDIA's suggested upper size
        CUBLAS_CHECK(cublasSetWorkspace(cublas, cublas_ws.ptr, cublas_ws.n));
    }
    ~Model() {
        if (cublas) cublasDestroy(cublas);
    }
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    size_t weight_bytes() const {
        size_t n = action_in_w.n + action_in_b.n + time_in_w.n + time_in_b.n + time_out_w.n +
                   time_out_b.n + final_norm.n + action_out_w.n + action_out_b.n;
        for (const auto& w : layers)
            n += w.attn_norm.n + w.wq.n + w.wk.n + w.wv.n + w.wo.n + w.mlp_norm.n + w.w_gu.n +
                 w.w_down.n;
        return n * sizeof(float);
    }

    // Bytes of weights one forward() call reads in precision p (the per-layer
    // GEMM weights are 2 bytes each in bf16; everything else stays 4 bytes).
    size_t weight_bytes_read(Precision p) const {
        if (p == Precision::FP32) return weight_bytes();
        size_t gemm = 0;
        for (const auto& w : layers) gemm += w.wq.n + w.wk.n + w.wv.n + w.wo.n + w.w_gu.n + w.w_down.n;
        return weight_bytes() - gemm * (sizeof(float) - sizeof(bf16));
    }

    // [L, P, HD] fp32 -> [L, pad8(P), HD] bf16 with zero rows at the end of every layer.
    static DeviceArray<bf16> padded_bf16(const std::vector<float>& src, int L, int P, int HD) {
        const int Pp = attn_tc_pad(P);
        std::vector<bf16> out(size_t(L) * Pp * HD, __float2bfloat16(0.f));
        for (int l = 0; l < L; ++l)
            for (size_t i = 0; i < size_t(P) * HD; ++i)
                out[size_t(l) * Pp * HD + i] = __float2bfloat16(src[size_t(l) * P * HD + i]);
        return DeviceArray<bf16>(out);
    }

    // Concatenate row-major [D, widths[j]] matrices side by side -> [D, sum(widths)].
    static std::vector<float> hcat(const std::vector<std::vector<float>>& parts,
                                   const std::vector<int>& widths, int D) {
        int total = 0;
        for (int wdt : widths) total += wdt;
        std::vector<float> out(size_t(D) * total);
        for (int i = 0; i < D; ++i) {
            size_t col = 0;
            for (size_t j = 0; j < parts.size(); ++j) {
                const auto src = parts[j].begin() + size_t(i) * widths[j];
                std::copy(src, src + widths[j], out.begin() + size_t(i) * total + col);
                col += widths[j];
            }
        }
        return out;
    }

    // [D, F] and [D, F] -> [D, 2F]: row i = [a row i | b row i]
    static std::vector<float> concat_cols(const std::vector<float>& a, const std::vector<float>& b,
                                          int D, int F) {
        std::vector<float> out(size_t(D) * 2 * F);
        for (int i = 0; i < D; ++i) {
            std::copy(a.begin() + size_t(i) * F, a.begin() + size_t(i + 1) * F,
                      out.begin() + size_t(i) * 2 * F);
            std::copy(b.begin() + size_t(i) * F, b.begin() + size_t(i + 1) * F,
                      out.begin() + size_t(i) * 2 * F + F);
        }
        return out;
    }
};

// Activation buffers for up to max_W stacked steps (rows = max_W * H).
struct Workspace {
    int max_W;
    DeviceBuffer x, xn, h, h2, q, k, v, qkv, att, gu, act;
    DeviceArray<bf16> xn_h, att_h, act_h;   // bf16 GEMM inputs (BF16 path only)
    DeviceBuffer attn_part;                 // attention v3a partial softmax states
    DeviceBuffer attn_tc_f;                 // tensor-core attention scratch (scores), fp32
    DeviceArray<bf16> attn_tc_h;            // ... and its bf16 part (packed q/k/v, probabilities)
    Workspace(const ModelConfig& c, int max_W_)
        : max_W(max_W_),
          x(rows(c) * c.D), xn(rows(c) * c.D), h(rows(c) * c.D), h2(rows(c) * 2 * c.D),
          q(rows(c) * c.QD()), k(rows(c) * c.HD), v(rows(c) * c.HD),
          qkv(rows(c) * (c.QD() + 2 * c.HD)), att(rows(c) * c.QD()),
          gu(rows(c) * 2 * c.F), act(rows(c) * c.F),
          xn_h(rows(c) * c.D), att_h(rows(c) * c.QD()), act_h(rows(c) * c.F),
          attn_part(attn_scratch(c, max_W_)),
          attn_tc_f(attn_tc_sizes(max_W_, c.H, c.NH, c.HD, c.P).floats()),
          attn_tc_h(attn_tc_sizes(max_W_, c.H, c.NH, c.HD, c.P).halves()) {}
    // Largest v3a scratch over W = 1..max_W (allocated once, before any graph capture).
    static size_t attn_scratch(const ModelConfig& c, int max_W) {
        size_t n = 1;
        for (int W = 1; W <= max_W; ++W)
            n = std::max({n, attn_v3a_workspace_floats(W, c.H, c.NH, c.HD, c.P),
                          attn_v3b_workspace_floats(W, c.H, c.NH, c.HD, c.P)});
        return n;
    }
    size_t rows(const ModelConfig& c) const { return size_t(max_W) * c.H; }
};

// Optional hook to inspect intermediate activations (device pointer, element count).
using TraceFn = std::function<void(const std::string& name, const float* dev, size_t n)>;

// One network call for W stacked steps. temb points at W consecutive rows of
// the time-embedding table (step s of the stack uses temb row s).
// Everything is issued on `stream` (cuBLAS too), so the call can be captured
// into a CUDA Graph. `trace` copies to the host, so it must be empty while capturing.
// `parts` (FwdPart bits) is for timing single kinds of kernels; keep the default otherwise.
inline void forward(Model& m, Workspace& ws, const float* x_t, const float* temb, float* v_out,
                    int W, const TraceFn& trace = nullptr, cudaStream_t s = 0,
                    unsigned parts = kPartAll) {
    const ModelConfig& c = m.c;
    if (W > ws.max_W) {
        std::fprintf(stderr, "forward: W=%d > workspace max_W=%d\n", W, ws.max_W);
        std::exit(1);
    }
    const int rows = W * c.H;
    cublasHandle_t hb = m.cublas;
    CUBLAS_CHECK(cublasSetStream(hb, s));
    const bool own = m.gemm_impl == GemmImpl::Own;
    auto on = [&](unsigned p) { return (parts & p) != 0u; };
    // fp32 GEMM C = A @ B (+ C if beta = 1), with the chosen implementation.
    auto gemm32 = [&](const float* A, const float* B, float* C, int M, int N, int K, float beta) {
        if (own) gemm_tiled<16>(A, B, nullptr, C, M, N, K, s, beta);
        else gemm_cublas(hb, A, B, C, M, N, K, beta);
    };

    // ---- embedding: x = time_mlp_out(silu(time_mlp_in([action_in(x_t) | temb]))) ----
    if (on(kPartEmbed)) {
        gemm32(x_t, m.action_in_w.ptr, ws.h.ptr, rows, c.D, c.A, 0.f);      // a = x_t @ W + b
        bias_act(ws.h.ptr, m.action_in_b.ptr, rows, c.D, Act::None, s);
        concat_temb(ws.h.ptr, temb, ws.h2.ptr, rows, c.H, c.D, s);           // [a | temb]
        gemm32(ws.h2.ptr, m.time_in_w.ptr, ws.h.ptr, rows, c.D, 2 * c.D, 0.f);
        bias_act(ws.h.ptr, m.time_in_b.ptr, rows, c.D, Act::Silu, s);
        gemm32(ws.h.ptr, m.time_out_w.ptr, ws.x.ptr, rows, c.D, c.D, 0.f);
        bias_act(ws.x.ptr, m.time_out_b.ptr, rows, c.D, Act::None, s);
    }
    if (trace) trace("embed", ws.x.ptr, size_t(rows) * c.D);

    // Layer GEMM in the model's precision: C (fp32) = A @ B, or C += A @ B if beta = 1.
    // FP32 uses the fp32 activation A32 and weight B32; BF16 uses A16 and B16.
    const bool h16 = m.prec == Precision::BF16;
    auto gemm = [&](const float* A32, const bf16* A16, const DeviceBuffer& B32,
                    const DeviceArray<bf16>& B16, float* C, int N, int K, float beta) {
        if (h16 && own) gemm_tc_bf16(A16, B16.ptr, C, rows, N, K, beta, s);
        else if (h16) gemm_cublas_ex(hb, A16, B16.ptr, C, rows, N, K, CUDA_R_16BF, CUBLAS_COMPUTE_32F, beta);
        else gemm32(A32, B32.ptr, C, rows, N, K, beta);
    };
    const int QKV = c.QD() + 2 * c.HD;
    const size_t layer_pre = size_t(c.P) * c.HD;

    for (int l = 0; l < c.L; ++l) {
        const LayerWeights& w = m.layers[l];
        // ---- attention ----
        if (on(kPartNorm)) {
            if (h16) rmsnorm(ws.x.ptr, w.attn_norm.ptr, ws.xn_h.ptr, rows, c.D, c.eps, s);  // -> bf16
            else     rmsnorm(ws.x.ptr, w.attn_norm.ptr, ws.xn.ptr, rows, c.D, c.eps, s);
        }
        float *q, *k, *v;
        int ldq, ldkv;   // row strides of q and of k/v
        if (m.fuse_qkv) {
            // One GEMM -> qkv [rows, QD + 2 HD]; each row is [q (NH*HD) | k (HD) | v (HD)].
            if (on(kPartQKV))
                gemm(ws.xn.ptr, ws.xn_h.ptr, w.w_qkv, w.w_qkv_h, ws.qkv.ptr, QKV, c.D, 0.f);
            q = ws.qkv.ptr;
            k = q + c.QD();
            v = k + c.HD;
            ldq = ldkv = QKV;
        } else {
            if (on(kPartQKV)) {
                gemm(ws.xn.ptr, ws.xn_h.ptr, w.wq, w.wq_h, ws.q.ptr, c.QD(), c.D, 0.f);
                gemm(ws.xn.ptr, ws.xn_h.ptr, w.wk, w.wk_h, ws.k.ptr, c.HD, c.D, 0.f);
                gemm(ws.xn.ptr, ws.xn_h.ptr, w.wv, w.wv_h, ws.v.ptr, c.HD, c.D, 0.f);
            }
            q = ws.q.ptr;  k = ws.k.ptr;  v = ws.v.ptr;
            ldq = c.QD();  ldkv = c.HD;
        }
        if (on(kPartRope))
            rope_qk_ld(q, ldq, k, ldkv, m.rope_cos.ptr, m.rope_sin.ptr, rows, c.NH, c.HD, c.H, s);
        const float* lpk = m.prefix_k.ptr + l * layer_pre;
        const float* lpv = m.prefix_v.ptr + l * layer_pre;
        if (on(kPartAttn)) switch (W < m.attn_large_from_W ? m.attn_small : m.attn_large) {
            case AttnKernel::Flash2:
                attention_flash2_ld(q, ldq, k, v, ldkv, lpk, lpv, ws.att.ptr, W, c.H, c.NH, c.HD,
                                    c.P, s);
                break;
            case AttnKernel::V3A:
                attention_v3a_ld(q, ldq, k, v, ldkv, lpk, lpv, ws.att.ptr, ws.attn_part.ptr, W,
                                 c.H, c.NH, c.HD, c.P, s);
                break;
            case AttnKernel::TC:
                if (h16 && attn_tc_supported(c.HD)) {
                    const size_t lpre_h = size_t(attn_tc_pad(c.P)) * c.HD;
                    attention_tc_ld(hb, q, ldq, k, v, ldkv, m.prefix_k_h.ptr + l * lpre_h,
                                    m.prefix_v_h.ptr + l * lpre_h, ws.att.ptr, ws.attn_tc_f.ptr,
                                    ws.attn_tc_h.ptr, W, c.H, c.NH, c.HD, c.P, s);
                    break;
                }
                [[fallthrough]];       // fp32 (or HD not a multiple of 8): the v3b path
            case AttnKernel::V3B:
                attention_v3b_ld(q, ldq, k, v, ldkv, lpk, lpv, ws.att.ptr, ws.attn_part.ptr, W,
                                 c.H, c.NH, c.HD, c.P, s);
                break;
        }
        if (h16 && on(kPartConvert))
            convert(ws.att.ptr, ws.att_h.ptr, size_t(rows) * c.QD(), s);                // -> bf16
        if (on(kPartOProj))
            gemm(ws.att.ptr, ws.att_h.ptr, w.wo, w.wo_h, ws.x.ptr, c.D, c.QD(), 1.f);  // x += o @ wo
        // ---- MLP (GeGLU) ----
        if (on(kPartNorm)) {
            if (h16) rmsnorm(ws.x.ptr, w.mlp_norm.ptr, ws.xn_h.ptr, rows, c.D, c.eps, s);
            else     rmsnorm(ws.x.ptr, w.mlp_norm.ptr, ws.xn.ptr, rows, c.D, c.eps, s);
        }
        if (on(kPartGateUp))
            gemm(ws.xn.ptr, ws.xn_h.ptr, w.w_gu, w.w_gu_h, ws.gu.ptr, 2 * c.F, c.D, 0.f);  // [gate|up]
        if (on(kPartGeglu)) {
            if (h16) geglu(ws.gu.ptr, ws.gu.ptr + c.F, 2 * c.F, ws.act_h.ptr, rows, c.F, s);
            else     geglu(ws.gu.ptr, ws.gu.ptr + c.F, 2 * c.F, ws.act.ptr, rows, c.F, s);
        }
        if (on(kPartDown))
            gemm(ws.act.ptr, ws.act_h.ptr, w.w_down, w.w_down_h, ws.x.ptr, c.D, c.F, 1.f);  // x += ...
        if (trace) trace("layer" + std::to_string(l) + ".out", ws.x.ptr, size_t(rows) * c.D);
    }

    if (on(kPartOut)) {
        rmsnorm(ws.x.ptr, m.final_norm.ptr, ws.xn.ptr, rows, c.D, c.eps, s);
        gemm32(ws.xn.ptr, m.action_out_w.ptr, v_out, rows, c.A, c.D, 0.f);
        bias_act(v_out, m.action_out_b.ptr, rows, c.A, Act::None, s);
    }
    if (trace) trace("velocity", v_out, size_t(rows) * c.A);
}

// Kernel launches per forward(), counting each cuBLAS call as one
// (cuBLAS may launch more than one kernel internally).
// Per layer: 2 norms, q/k/v GEMM(s), RoPE, attention, o GEMM, gate|up GEMM, GeGLU,
// down GEMM = 9 with fused qkv, 11 with three separate GEMMs (+1 convert in bf16).
inline int launches_per_forward(const ModelConfig& c, bool fuse_qkv = true) {
    return 7 + (fuse_qkv ? 9 : 11) * c.L + 3;
}

// Sequential Euler sampler (reference/sampler.py):
//   x_{k+1} = x_k + dt * f(x_k, t_k),  dt = -1/d
// xs: [d+1, H, A] with xs[0] = noise already on the device; vs: [d, H, A].
inline void sample_euler(Model& m, Workspace& ws, float* xs, float* vs, cudaStream_t s = 0) {
    const ModelConfig& c = m.c;
    const int n = c.H * c.A;
    const float dt = -1.f / float(c.d);
    for (int k = 0; k < c.d; ++k) {
        float* xk = xs + size_t(k) * n;
        float* vk = vs + size_t(k) * n;
        forward(m, ws, xk, m.time_emb.ptr + size_t(k) * c.D, vk, 1, nullptr, s);
        CUDA_CHECK(cudaMemcpyAsync(xk + n, xk, n * sizeof(float), cudaMemcpyDeviceToDevice, s));
        axpy(xk + n, vk, dt, n, s);                                  // x_{k+1} = x_k + dt * v_k
    }
}

// ---------------------------------------------------------------------------
// CUDA Graphs.
// Normally the CPU issues ~98 launches per call, one at a time, and each costs
// a few microseconds of CPU work; when kernels are short the GPU waits for the
// CPU. A graph RECORDS the whole sequence once (capture), then REPLAYS it with
// a single CPU call: the GPU gets all the work up front.
// Catch: a graph replays the exact same kernels with the exact same pointers
// and sizes, so inputs must sit in fixed buffers and W is fixed per graph.
// ---------------------------------------------------------------------------
class CudaGraph {
public:
    CudaGraph() = default;
    ~CudaGraph() {
        if (exec_) cudaGraphExecDestroy(exec_);
    }
    CudaGraph(const CudaGraph&) = delete;
    CudaGraph& operator=(const CudaGraph&) = delete;

    // Record everything `issue` launches on stream s (nothing actually runs yet).
    template <class Issue>
    void capture(cudaStream_t s, Issue&& issue) {
        if (exec_) cudaGraphExecDestroy(exec_);
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        issue();
        CUDA_CHECK(cudaStreamEndCapture(s, &g));
        CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec_, g, 0));
        size_t nodes = 0;
        CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &nodes));
        nodes_ = int(nodes);
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    void launch(cudaStream_t s) const { CUDA_CHECK(cudaGraphLaunch(exec_, s)); }
    int nodes() const { return nodes_; }   // kernels + copies recorded (cuBLAS's real count)

private:
    cudaGraphExec_t exec_ = nullptr;
    int nodes_ = 0;
};
