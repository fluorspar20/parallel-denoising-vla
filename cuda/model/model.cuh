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
#include "kernels/convert.cuh"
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

// Precision of the 48 per-layer GEMMs (the 4 small embedding/output GEMMs,
// norms, attention and the residual stream x always stay fp32).
//   FP32: plain fp32 cuBLAS (no tensor cores).
//   BF16: bf16 weights AND bf16 GEMM inputs, fp32 accumulation and fp32 output,
//         on tensor cores. RMSNorm and GeGLU write their outputs directly in
//         bf16; attention's output is converted by a separate small kernel.
enum class Precision { FP32, BF16 };

inline const char* precision_name(Precision p) { return p == Precision::FP32 ? "fp32" : "bf16"; }

using bf16 = __nv_bfloat16;

struct LayerWeights {
    DeviceBuffer attn_norm, wq, wk, wv, wo, mlp_norm;
    DeviceBuffer w_gu;      // [D, 2F] = [w_gate | w_up], so gate and up are ONE GEMM
    DeviceBuffer w_down;
    // bf16 copies of the GEMM weights (rounded to nearest, like torch's .bfloat16())
    DeviceArray<bf16> wq_h, wk_h, wv_h, wo_h, w_gu_h, w_down_h;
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
    DeviceBuffer time_emb;             // [d, D]
    DeviceBuffer rope_cos, rope_sin;   // [H, HD/2]
    Precision prec = Precision::FP32;   // which GEMM path forward() takes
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
    DeviceArray<bf16> xn_h, att_h, act_h;   // bf16 GEMM inputs (BF16 path only)
    Workspace(const ModelConfig& c, int max_W_)
        : max_W(max_W_),
          x(rows(c) * c.D), xn(rows(c) * c.D), h(rows(c) * c.D), h2(rows(c) * 2 * c.D),
          q(rows(c) * c.QD()), k(rows(c) * c.HD), v(rows(c) * c.HD), att(rows(c) * c.QD()),
          gu(rows(c) * 2 * c.F), act(rows(c) * c.F),
          xn_h(rows(c) * c.D), att_h(rows(c) * c.QD()), act_h(rows(c) * c.F) {}
    size_t rows(const ModelConfig& c) const { return size_t(max_W) * c.H; }
};

// Optional hook to inspect intermediate activations (device pointer, element count).
using TraceFn = std::function<void(const std::string& name, const float* dev, size_t n)>;

// One network call for W stacked steps. temb points at W consecutive rows of
// the time-embedding table (step s of the stack uses temb row s).
// Everything is issued on `stream` (cuBLAS too), so the call can be captured
// into a CUDA Graph. `trace` copies to the host, so it must be empty while capturing.
inline void forward(Model& m, Workspace& ws, const float* x_t, const float* temb, float* v_out,
                    int W, const TraceFn& trace = nullptr, cudaStream_t s = 0) {
    const ModelConfig& c = m.c;
    if (W > ws.max_W) {
        std::fprintf(stderr, "forward: W=%d > workspace max_W=%d\n", W, ws.max_W);
        std::exit(1);
    }
    const int rows = W * c.H;
    cublasHandle_t hb = m.cublas;
    CUBLAS_CHECK(cublasSetStream(hb, s));

    // ---- embedding: x = time_mlp_out(silu(time_mlp_in([action_in(x_t) | temb]))) ----
    gemm_cublas(hb, x_t, m.action_in_w.ptr, ws.h.ptr, rows, c.D, c.A);       // a = x_t @ W + b
    bias_act(ws.h.ptr, m.action_in_b.ptr, rows, c.D, Act::None, s);
    concat_temb(ws.h.ptr, temb, ws.h2.ptr, rows, c.H, c.D, s);               // [a | temb]
    gemm_cublas(hb, ws.h2.ptr, m.time_in_w.ptr, ws.h.ptr, rows, c.D, 2 * c.D);
    bias_act(ws.h.ptr, m.time_in_b.ptr, rows, c.D, Act::Silu, s);
    gemm_cublas(hb, ws.h.ptr, m.time_out_w.ptr, ws.x.ptr, rows, c.D, c.D);
    bias_act(ws.x.ptr, m.time_out_b.ptr, rows, c.D, Act::None, s);
    if (trace) trace("embed", ws.x.ptr, size_t(rows) * c.D);

    const size_t layer_pre = size_t(c.P) * c.HD;
    for (int l = 0; l < c.L && m.prec == Precision::BF16; ++l) {
        const LayerWeights& w = m.layers[l];
        // Same layer as the fp32 loop below; GEMM inputs and weights in bf16.
        // gemm_bf16(A, B, C, M, N, K, beta): C (fp32) = A @ B (+ C if beta = 1)
        auto gemm_bf16 = [&](const bf16* A, const bf16* B, float* C, int M, int N, int K,
                             float beta) {
            gemm_cublas_ex(hb, A, B, C, M, N, K, CUDA_R_16BF, CUBLAS_COMPUTE_32F, beta);
        };
        // ---- attention ----
        rmsnorm(ws.x.ptr, w.attn_norm.ptr, ws.xn_h.ptr, rows, c.D, c.eps, s);      // -> bf16
        gemm_bf16(ws.xn_h.ptr, w.wq_h.ptr, ws.q.ptr, rows, c.QD(), c.D, 0.f);
        gemm_bf16(ws.xn_h.ptr, w.wk_h.ptr, ws.k.ptr, rows, c.HD, c.D, 0.f);
        gemm_bf16(ws.xn_h.ptr, w.wv_h.ptr, ws.v.ptr, rows, c.HD, c.D, 0.f);
        rope_qk(ws.q.ptr, ws.k.ptr, m.rope_cos.ptr, m.rope_sin.ptr, rows, c.NH, c.HD, c.H, s);
        attention_flash2(ws.q.ptr, ws.k.ptr, ws.v.ptr, m.prefix_k.ptr + l * layer_pre,
                         m.prefix_v.ptr + l * layer_pre, ws.att.ptr, W, c.H, c.NH, c.HD, c.P, s);
        convert(ws.att.ptr, ws.att_h.ptr, size_t(rows) * c.QD(), s);              // -> bf16
        gemm_bf16(ws.att_h.ptr, w.wo_h.ptr, ws.x.ptr, rows, c.D, c.QD(), 1.f);     // x += o @ wo
        // ---- MLP (GeGLU) ----
        rmsnorm(ws.x.ptr, w.mlp_norm.ptr, ws.xn_h.ptr, rows, c.D, c.eps, s);       // -> bf16
        gemm_bf16(ws.xn_h.ptr, w.w_gu_h.ptr, ws.gu.ptr, rows, 2 * c.F, c.D, 0.f);
        geglu(ws.gu.ptr, ws.gu.ptr + c.F, 2 * c.F, ws.act_h.ptr, rows, c.F, s);    // -> bf16
        gemm_bf16(ws.act_h.ptr, w.w_down_h.ptr, ws.x.ptr, rows, c.D, c.F, 1.f);    // x += ...
        if (trace) trace("layer" + std::to_string(l) + ".out", ws.x.ptr, size_t(rows) * c.D);
    }

    for (int l = 0; l < c.L && m.prec == Precision::FP32; ++l) {
        const LayerWeights& w = m.layers[l];
        // ---- attention ----
        rmsnorm(ws.x.ptr, w.attn_norm.ptr, ws.xn.ptr, rows, c.D, c.eps, s);
        gemm_cublas(hb, ws.xn.ptr, w.wq.ptr, ws.q.ptr, rows, c.QD(), c.D);
        gemm_cublas(hb, ws.xn.ptr, w.wk.ptr, ws.k.ptr, rows, c.HD, c.D);
        gemm_cublas(hb, ws.xn.ptr, w.wv.ptr, ws.v.ptr, rows, c.HD, c.D);
        rope_qk(ws.q.ptr, ws.k.ptr, m.rope_cos.ptr, m.rope_sin.ptr, rows, c.NH, c.HD, c.H, s);
        const size_t pre = size_t(l) * c.P * c.HD;
        attention_flash2(ws.q.ptr, ws.k.ptr, ws.v.ptr, m.prefix_k.ptr + pre, m.prefix_v.ptr + pre,
                         ws.att.ptr, W, c.H, c.NH, c.HD, c.P, s);
        gemm_cublas(hb, ws.att.ptr, w.wo.ptr, ws.x.ptr, rows, c.D, c.QD(), 1.f);   // x += o @ wo
        // ---- MLP (GeGLU) ----
        rmsnorm(ws.x.ptr, w.mlp_norm.ptr, ws.xn.ptr, rows, c.D, c.eps, s);
        gemm_cublas(hb, ws.xn.ptr, w.w_gu.ptr, ws.gu.ptr, rows, 2 * c.F, c.D);    // [gate | up]
        geglu(ws.gu.ptr, ws.gu.ptr + c.F, 2 * c.F, ws.act.ptr, rows, c.F, s);
        gemm_cublas(hb, ws.act.ptr, w.w_down.ptr, ws.x.ptr, rows, c.D, c.F, 1.f); // x += ...
        if (trace) trace("layer" + std::to_string(l) + ".out", ws.x.ptr, size_t(rows) * c.D);
    }

    rmsnorm(ws.x.ptr, m.final_norm.ptr, ws.xn.ptr, rows, c.D, c.eps, s);
    gemm_cublas(hb, ws.xn.ptr, m.action_out_w.ptr, v_out, rows, c.A, c.D);
    bias_act(v_out, m.action_out_b.ptr, rows, c.A, Act::None, s);
    if (trace) trace("velocity", v_out, size_t(rows) * c.A);
}

// Kernel launches per forward(), counting each cuBLAS call as one
// (cuBLAS may launch more than one kernel internally).
inline int launches_per_forward(const ModelConfig& c) { return 7 + 11 * c.L + 3; }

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
