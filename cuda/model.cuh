#pragma once
// Action expert forward pass (one velocity evaluation) + sequential Euler sampler. Batch = 1.
#include <algorithm>
#include "common.cuh"
#include "kernels.cuh"

struct LayerW { float *ln1, *wq, *wk, *wv, *wo, *ln2, *wg, *wu, *wd; };

enum GemmMode { GEMM_NAIVE, GEMM_TILED };

struct Model {
  Config c;
  GemmMode mode = GEMM_TILED;
  float *w_state, *b_state, *w_act, *b_act, *w_t1, *b_t1, *w_t2, *b_t2, *ln_f, *w_out, *b_out;
  std::vector<LayerW> L;
  std::vector<float*> Kc, Vc;  // per layer [P+S, hd]: prefix rows preloaded, suffix rows written each step
  float *state, *x, *ain, *cat, *t1, *h, *xn, *q, *o, *gate, *up, *vel;

  // ---- optional per-kernel profiling: brackets every launch with events (adds syncs, so use only for a breakdown pass) ----
  bool prof = false;
  std::map<std::string, std::pair<double, int>> acc;  // tag -> (total ms, launches)
  cudaEvent_t pe0, pe1;

  template <class F> void timed(const char* tag, F f) {
    if (!prof) { f(); return; }
    CK(cudaEventRecord(pe0)); f(); CK(cudaEventRecord(pe1)); CK(cudaEventSynchronize(pe1));
    float ms; CK(cudaEventElapsedTime(&ms, pe0, pe1));
    auto& a = acc[tag]; a.first += ms; a.second++;
  }

  // Prints per-chunk GPU time by kernel tag. `wall_ms` = normally timed (no profiling syncs) chunk latency, so
  // wall - sum(kernel) estimates launch gaps / idle time.
  void print_breakdown(int chunks, double wall_ms) {
    double sum = 0;
    for (auto& kv : acc) sum += kv.second.first / chunks;
    printf("BREAKDOWN per chunk (GPU time inside kernels, %d chunks averaged):\n", chunks);
    printf("  %-14s %8s %10s %7s %10s\n", "kernel", "launches", "ms/chunk", "%", "us/launch");
    std::vector<std::pair<double, std::string>> rows;
    for (auto& kv : acc) rows.push_back({kv.second.first / chunks, kv.first});
    std::sort(rows.rbegin(), rows.rend());
    for (auto& r : rows) {
      auto& a = acc[r.second];
      printf("  %-14s %8d %10.3f %6.1f%% %10.2f\n", r.second.c_str(), a.second / chunks, r.first, 100 * r.first / sum,
             1000 * a.first / a.second);
    }
    printf("  sum of kernel time %.3f ms | wall %.3f ms | gaps/overhead (wall - sum) %.3f ms (%.1f%% of wall)\n",
           sum, wall_ms, wall_ms - sum, 100 * (wall_ms - sum) / wall_ms);
  }

  void load(const std::string& dir) {
    c = load_config(dir);
    CK(cudaEventCreate(&pe0)); CK(cudaEventCreate(&pe1));
    const int D = c.hidden, hd = c.head_dim, nh = c.n_heads, A = c.action_dim, H = c.horizon, S = c.seq(), P = c.prefix_len;
    auto W = [&](const std::string& n, size_t cnt) { return to_device(load_bin(dir, "w." + n, cnt)); };
    w_state = W("w_state", (size_t)c.state_dim * D); b_state = W("b_state", D);
    w_act = W("w_act", (size_t)A * D);               b_act = W("b_act", D);
    w_t1 = W("w_t1", (size_t)2 * D * D);             b_t1 = W("b_t1", D);
    w_t2 = W("w_t2", (size_t)D * D);                 b_t2 = W("b_t2", D);
    ln_f = W("ln_f", D);
    w_out = W("w_out", (size_t)D * A);               b_out = W("b_out", A);
    for (int i = 0; i < c.layers; ++i) {
      std::string p = "layer" + std::to_string(i) + ".";
      LayerW l;
      l.ln1 = W(p + "ln1", D); l.wq = W(p + "wq", (size_t)D * nh * hd);
      l.wk = W(p + "wk", (size_t)D * hd); l.wv = W(p + "wv", (size_t)D * hd);
      l.wo = W(p + "wo", (size_t)nh * hd * D); l.ln2 = W(p + "ln2", D);
      l.wg = W(p + "w_gate", (size_t)D * c.mlp); l.wu = W(p + "w_up", (size_t)D * c.mlp);
      l.wd = W(p + "w_down", (size_t)c.mlp * D);
      L.push_back(l);
      // K/V cache: [prefix ; suffix]
      for (int kv = 0; kv < 2; ++kv) {
        std::vector<float> pre = load_bin(dir, std::string("in.") + (kv ? "v_pre" : "k_pre") + std::to_string(i), (size_t)P * hd);
        float* buf = dev_alloc((size_t)(P + S) * hd);
        CK(cudaMemcpy(buf, pre.data(), pre.size() * sizeof(float), cudaMemcpyHostToDevice));
        (kv ? Vc : Kc).push_back(buf);
      }
    }
    state = to_device(load_bin(dir, "in.state", c.state_dim));
    x = dev_alloc((size_t)H * A);       ain = dev_alloc((size_t)H * D);
    cat = dev_alloc((size_t)H * 2 * D); t1 = dev_alloc((size_t)H * D);
    h = dev_alloc((size_t)S * D);       xn = dev_alloc((size_t)S * D);
    q = dev_alloc((size_t)S * nh * hd); o = dev_alloc((size_t)S * nh * hd);
    gate = dev_alloc((size_t)S * c.mlp); up = dev_alloc((size_t)S * c.mlp);
    vel = dev_alloc((size_t)H * A);
  }

  void gemm(const float* A, const float* B, const float* bias, float* C, int M, int N, int K,
            int act = ACT_NONE, int accum = 0, const char* tag = "gemm") {
    timed(tag, [&] {
      if (mode == GEMM_TILED) {
        dim3 b(TS, TS), g((N + TS - 1) / TS, (M + TS - 1) / TS);
        gemm_tiled<<<g, b>>>(A, B, bias, C, M, N, K, act, accum);
      } else {
        dim3 b(16, 16), g((N + 15) / 16, (M + 15) / 16);
        gemm_naive<<<g, b>>>(A, B, bias, C, M, N, K, act, accum);
      }
    });
  }

  // vel = f(x, t). If dbg != null, h after embed and after each layer is copied to host (slow; validation only).
  void velocity(float t, std::vector<std::vector<float>>* dbg = nullptr) {
    const int D = c.hidden, hd = c.head_dim, nh = c.n_heads, A = c.action_dim, H = c.horizon, S = c.seq(), P = c.prefix_len;
    const int T = 256;
    // embed: rows 1..H = MLP([x@Wa+ba | time_emb]), row 0 = state@Ws+bs
    gemm(x, w_act, b_act, ain, H, D, A, ACT_NONE, 0, "gemm_embed");
    timed("time_emb", [&] { build_cat_kernel<<<dim3((D + T - 1) / T, H), T>>>(ain, cat, t, H, D); });
    gemm(cat, w_t1, b_t1, t1, H, D, 2 * D, ACT_SILU, 0, "gemm_embed");
    gemm(t1, w_t2, b_t2, h + D, H, D, D, ACT_NONE, 0, "gemm_embed");
    gemm(state, w_state, b_state, h, 1, D, c.state_dim, ACT_NONE, 0, "gemm_embed");
    if (dbg) { CK(cudaDeviceSynchronize()); dbg->push_back(to_host(h, (size_t)S * D)); }

    for (int i = 0; i < c.layers; ++i) {
      const LayerW& l = L[i];
      float* Ks = Kc[i] + (size_t)P * hd;
      float* Vs = Vc[i] + (size_t)P * hd;
      timed("rmsnorm", [&] { rmsnorm_kernel<<<S, T>>>(h, l.ln1, xn, D, c.eps); });
      gemm(xn, l.wq, nullptr, q, S, nh * hd, D, ACT_NONE, 0, "gemm_qkv");
      gemm(xn, l.wk, nullptr, Ks, S, hd, D, ACT_NONE, 0, "gemm_qkv");
      gemm(xn, l.wv, nullptr, Vs, S, hd, D, ACT_NONE, 0, "gemm_qkv");
      timed("rope", [&] { rope_kernel<<<(S * nh * (hd / 2) + T - 1) / T, T>>>(q, S, nh, hd, P, c.rope_theta); });
      timed("rope", [&] { rope_kernel<<<(S * (hd / 2) + T - 1) / T, T>>>(Ks, S, 1, hd, P, c.rope_theta); });
      timed("attention", [&] {
        attention_kernel<<<dim3(S, nh), 128, (hd + P + S) * sizeof(float)>>>(q, Kc[i], Vc[i], o, nh, hd, P + S); });
      gemm(o, l.wo, nullptr, h, S, D, nh * hd, ACT_NONE, 1, "gemm_wo");
      timed("rmsnorm", [&] { rmsnorm_kernel<<<S, T>>>(h, l.ln2, xn, D, c.eps); });
      gemm(xn, l.wg, nullptr, gate, S, c.mlp, D, ACT_NONE, 0, "gemm_gate_up");
      gemm(xn, l.wu, nullptr, up, S, c.mlp, D, ACT_NONE, 0, "gemm_gate_up");
      timed("geglu", [&] { geglu_kernel<<<(S * c.mlp + T - 1) / T, T>>>(gate, up, S * c.mlp); });
      gemm(gate, l.wd, nullptr, h, S, D, c.mlp, ACT_NONE, 1, "gemm_down");
      if (dbg) { CK(cudaDeviceSynchronize()); dbg->push_back(to_host(h, (size_t)S * D)); }
    }
    timed("rmsnorm", [&] { rmsnorm_kernel<<<S, T>>>(h, ln_f, xn, D, c.eps); });
    gemm(xn + D, w_out, b_out, vel, H, A, D, ACT_NONE, 0, "gemm_out");
  }

  // Baseline sampler: d sequential Euler steps from `noise` (device ptr, [H,A]); result left in x.
  void sample_sequential(const float* noise, int steps) {
    const int n = c.horizon * c.action_dim;
    CK(cudaMemcpy(x, noise, n * sizeof(float), cudaMemcpyDeviceToDevice));
    double t = 1.0;
    const float dt = -1.f / steps;
    for (int s = 0; s < steps; ++s) {
      velocity((float)t);
      timed("axpy", [&] { axpy_kernel<<<(n + 255) / 256, 256>>>(x, vel, dt, n); });
      t += dt;
    }
  }
};
