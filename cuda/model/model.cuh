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
#include "kernels/axpy.cuh"
#include "kernels/elementwise.cuh"
#include "kernels/geglu.cuh"
#include "kernels/gemm_cublas.cuh"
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

struct LayerWeights {
    DeviceBuffer attn_norm, wq, wk, wv, wo, mlp_norm;
    DeviceBuffer w_gu;      // [D, 2F] = [w_gate | w_up], so gate and up are ONE GEMM
    DeviceBuffer w_down;
};

struct Model {
    ModelConfig c;
    DeviceBuffer action_in_w, action_in_b, time_in_w, time_in_b, time_out_w, time_out_b;
    std::vector<LayerWeights> layers;
    DeviceBuffer final_norm, action_out_w, action_out_b;
    // context
    DeviceBuffer prefix_k, prefix_v;   // [L, P, HD]
    DeviceBuffer time_emb;             // [d, D]
    DeviceBuffer rope_cos, rope_sin;   // [H, HD/2]
    cublasHandle_t cublas = nullptr;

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
            layers.push_back(std::move(w));
        }
        final_norm = up("final_norm");
        action_out_w = up("action_out.w");
        action_out_b = up("action_out.b");
        prefix_k = up("prefix_k");
        prefix_v = up("prefix_v");
        time_emb = up("time_emb");
        rope_cos = up("rope_cos");
        rope_sin = up("rope_sin");
        CUBLAS_CHECK(cublasCreate(&cublas));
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
    DeviceBuffer x, xn, h, h2, q, k, v, att, gu, act;
    Workspace(const ModelConfig& c, int max_W_)
        : max_W(max_W_),
          x(rows(c) * c.D), xn(rows(c) * c.D), h(rows(c) * c.D), h2(rows(c) * 2 * c.D),
          q(rows(c) * c.QD()), k(rows(c) * c.HD), v(rows(c) * c.HD), att(rows(c) * c.QD()),
          gu(rows(c) * 2 * c.F), act(rows(c) * c.F) {}
    size_t rows(const ModelConfig& c) const { return size_t(max_W) * c.H; }
};

// Optional hook to inspect intermediate activations (device pointer, element count).
using TraceFn = std::function<void(const std::string& name, const float* dev, size_t n)>;

// One network call for W stacked steps. temb points at W consecutive rows of
// the time-embedding table (step s of the stack uses temb row s).
inline void forward(Model& m, Workspace& ws, const float* x_t, const float* temb, float* v_out,
                    int W, const TraceFn& trace = nullptr) {
    const ModelConfig& c = m.c;
    if (W > ws.max_W) {
        std::fprintf(stderr, "forward: W=%d > workspace max_W=%d\n", W, ws.max_W);
        std::exit(1);
    }
    const int rows = W * c.H;
    cublasHandle_t hb = m.cublas;

    // ---- embedding: x = time_mlp_out(silu(time_mlp_in([action_in(x_t) | temb]))) ----
    gemm_cublas(hb, x_t, m.action_in_w.ptr, ws.h.ptr, rows, c.D, c.A);       // a = x_t @ W + b
    bias_act(ws.h.ptr, m.action_in_b.ptr, rows, c.D, Act::None);
    concat_temb(ws.h.ptr, temb, ws.h2.ptr, rows, c.H, c.D);                  // [a | temb]
    gemm_cublas(hb, ws.h2.ptr, m.time_in_w.ptr, ws.h.ptr, rows, c.D, 2 * c.D);
    bias_act(ws.h.ptr, m.time_in_b.ptr, rows, c.D, Act::Silu);
    gemm_cublas(hb, ws.h.ptr, m.time_out_w.ptr, ws.x.ptr, rows, c.D, c.D);
    bias_act(ws.x.ptr, m.time_out_b.ptr, rows, c.D, Act::None);
    if (trace) trace("embed", ws.x.ptr, size_t(rows) * c.D);

    for (int l = 0; l < c.L; ++l) {
        const LayerWeights& w = m.layers[l];
        // ---- attention ----
        rmsnorm(ws.x.ptr, w.attn_norm.ptr, ws.xn.ptr, rows, c.D, c.eps);
        gemm_cublas(hb, ws.xn.ptr, w.wq.ptr, ws.q.ptr, rows, c.QD(), c.D);
        gemm_cublas(hb, ws.xn.ptr, w.wk.ptr, ws.k.ptr, rows, c.HD, c.D);
        gemm_cublas(hb, ws.xn.ptr, w.wv.ptr, ws.v.ptr, rows, c.HD, c.D);
        rope_qk(ws.q.ptr, ws.k.ptr, m.rope_cos.ptr, m.rope_sin.ptr, rows, c.NH, c.HD, c.H);
        const size_t pre = size_t(l) * c.P * c.HD;
        attention_flash2(ws.q.ptr, ws.k.ptr, ws.v.ptr, m.prefix_k.ptr + pre, m.prefix_v.ptr + pre,
                         ws.att.ptr, W, c.H, c.NH, c.HD, c.P);
        gemm_cublas(hb, ws.att.ptr, w.wo.ptr, ws.x.ptr, rows, c.D, c.QD(), 1.f);   // x += o @ wo
        // ---- MLP (GeGLU) ----
        rmsnorm(ws.x.ptr, w.mlp_norm.ptr, ws.xn.ptr, rows, c.D, c.eps);
        gemm_cublas(hb, ws.xn.ptr, w.w_gu.ptr, ws.gu.ptr, rows, 2 * c.F, c.D);    // [gate | up]
        geglu(ws.gu.ptr, ws.gu.ptr + c.F, 2 * c.F, ws.act.ptr, rows, c.F);
        gemm_cublas(hb, ws.act.ptr, w.w_down.ptr, ws.x.ptr, rows, c.D, c.F, 1.f); // x += ...
        if (trace) trace("layer" + std::to_string(l) + ".out", ws.x.ptr, size_t(rows) * c.D);
    }

    rmsnorm(ws.x.ptr, m.final_norm.ptr, ws.xn.ptr, rows, c.D, c.eps);
    gemm_cublas(hb, ws.xn.ptr, m.action_out_w.ptr, v_out, rows, c.A, c.D);
    bias_act(v_out, m.action_out_b.ptr, rows, c.A, Act::None);
    if (trace) trace("velocity", v_out, size_t(rows) * c.A);
}

// Kernel launches per forward(), counting each cuBLAS call as one
// (cuBLAS may launch more than one kernel internally).
inline int launches_per_forward(const ModelConfig& c) { return 7 + 11 * c.L + 3; }

// Sequential Euler sampler (reference/sampler.py):
//   x_{k+1} = x_k + dt * f(x_k, t_k),  dt = -1/d
// xs: [d+1, H, A] with xs[0] = noise already on the device; vs: [d, H, A].
inline void sample_euler(Model& m, Workspace& ws, float* xs, float* vs) {
    const ModelConfig& c = m.c;
    const int n = c.H * c.A;
    const float dt = -1.f / float(c.d);
    for (int k = 0; k < c.d; ++k) {
        float* xk = xs + size_t(k) * n;
        float* vk = vs + size_t(k) * n;
        forward(m, ws, xk, m.time_emb.ptr + size_t(k) * c.D, vk, 1);
        CUDA_CHECK(cudaMemcpyAsync(xk + n, xk, n * sizeof(float), cudaMemcpyDeviceToDevice));
        axpy(xk + n, vk, dt, n);                                     // x_{k+1} = x_k + dt * v_k
    }
}
