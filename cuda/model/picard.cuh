// Phase 3: the sliding-window Picard sampler on the GPU (port of
// reference/picard.py, picard_solve). Same rounds, same windows, same errors.
//
// One round, window start s (x_0..x_s final), window end e = min(s+W, d):
//   1. copy-init: states (filled, e] no round has produced yet <- x_filled
//                                                        broadcast_row     (1 launch)
//   2. v_j = f(x_j, t_j), j = s..e-1, one stacked call   forward(W = e-s)  (~100 launches)
//   3-5. scan + in-place update + err_k + window advance picard_update     (1 launch)
//   then the CPU reads the advance (4 bytes) and sets s += advance.
//
// This is the "eager" version: the CPU decides each round's window, so every
// round ends with a GPU -> CPU sync. That round trip (and launching ~100
// kernels per round) is overhead the sequential baseline avoids with one CUDA
// Graph; Part 6 removes it. This version is the correctness reference for those.
//
// Usage:
//   PicardSampler ps(m.c, W);                  // buffers for windows up to W
//   xs[0] = noise (device), and for PicardInit::Given also xs[1..d] = the guess
//   PicardStats st = ps.run(m, ws, xs, {W, tol}, stream);
//   xs[d] is the action chunk; st.rounds = R (batched network calls).
#pragma once

#include <algorithm>
#include <functional>
#include <vector>

#include "common.cuh"
#include "kernels/converge.cuh"
#include "kernels/picard_update.cuh"
#include "model/model.cuh"

// How states are guessed before a round has produced them (picard_solve's `init`):
//   Copy   x_k = the last produced state (ParaDiGMS default)
//   Given  xs[1..d] already holds a guess trajectory, e.g. the previous action
//          chunk's (warm start); nothing is overwritten before it is computed
// picard.py's "extrapolate" is not ported: Phase 2 found it no better than copy.
enum class PicardInit { Copy, Given };

struct PicardOptions {
    int W = 1;                       // states per batched call, 1 <= W <= d
    float tol = 1e-2f;               // max|change| / std(x_0) to accept a state
    PicardInit init = PicardInit::Copy;
    int max_rounds = 0;              // 0 = d (Picard always finishes in <= d rounds)
};

struct PicardStats {
    int rounds = 0;                  // R = batched network calls, incl. the confirming one
    int nfe = 0;                     // network evaluations = sum of window sizes
    bool converged = true;           // false if max_rounds stopped it before s reached d
};

// Passed to the optional per-round callback (tests, diagnostics). err is only
// downloaded when a callback is given, so the normal path stays one 4-byte read.
struct PicardRound {
    int r, s, e, advance;
    std::vector<float> err;          // err_k for k = s+1 .. e
};
using PicardRoundFn = std::function<void(const PicardRound&)>;

// One pinned host int: the GPU -> CPU copy of the advance can then be async
// on the stream (pageable memory would force an extra staging copy).
struct PinnedInt {
    int* ptr = nullptr;
    PinnedInt() { CUDA_CHECK(cudaMallocHost(&ptr, sizeof(int))); }
    ~PinnedInt() {
        if (ptr) cudaFreeHost(ptr);
    }
    PinnedInt(const PinnedInt&) = delete;
    PinnedInt& operator=(const PinnedInt&) = delete;
};

class PicardSampler {
public:
    // Buffers for windows of up to max_W states (all allocated here, none per run).
    PicardSampler(const ModelConfig& c, int max_W)
        : c_(c), max_W_(max_W), n_(c.H * c.A), d_v_(size_t(max_W) * c.H * c.A), d_err_(max_W),
          d_scale_(1), d_advance_(1) {}

    // xs: [d+1, H, A] on the device, xs[0] = noise. Runs on `stream`.
    // Returns after the last round (the CPU waits for every round's advance).
    PicardStats run(Model& m, Workspace& ws, float* xs, const PicardOptions& o,
                    cudaStream_t stream = 0, const PicardRoundFn& on_round = nullptr) {
        const int d = c_.d;
        if (o.W < 1 || o.W > d || o.W > max_W_ || o.W > ws.max_W) {
            std::fprintf(stderr, "PicardSampler: W=%d outside 1..min(d=%d, max_W=%d, ws=%d)\n",
                         o.W, d, max_W_, ws.max_W);
            std::exit(1);
        }
        const float dt = -1.f / float(d);
        const int max_rounds = o.max_rounds > 0 ? o.max_rounds : d;
        vector_std(xs, n_, d_scale_.ptr, stream);               // scale = std(x_0), as in torch

        PicardStats st;
        int s = 0, filled = 0;                                // x_0..x_filled produced
        while (s < d) {
            if (st.rounds == max_rounds) {
                st.converged = false;
                break;
            }
            const int e = std::min(s + o.W, d), w = e - s;
            float* x_s = xs + size_t(s) * n_;

            // 1. guess the stale states the window reads (x_s..x_{e-1}) or compares (x_e)
            if (o.init == PicardInit::Copy && e > filled)
                broadcast_row(xs + size_t(filled) * n_, xs + size_t(filled + 1) * n_, e - filled,
                              n_, stream);
            // 2. one stacked network call on x_s .. x_{e-1} at steps s .. e-1
            forward(m, ws, x_s, m.time_emb.ptr + size_t(s) * c_.D, d_v_.ptr, w, nullptr, stream);
            // 3-5. x_{s+1..e} <- x_s + dt * cumsum(v), err_k, advance
            picard_update(x_s, d_v_.ptr, dt, w, n_, d_scale_.ptr, o.tol, d_err_.ptr, d_advance_.ptr,
                          stream);
            CUDA_CHECK(cudaMemcpyAsync(host_advance_.ptr, d_advance_.ptr, sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const int adv = *host_advance_.ptr;

            if (on_round) {
                PicardRound info{st.rounds, s, e, adv, std::vector<float>(w)};
                CUDA_CHECK(cudaMemcpy(info.err.data(), d_err_.ptr, w * sizeof(float),
                                      cudaMemcpyDeviceToHost));
                on_round(info);
            }
            st.rounds += 1;
            st.nfe += w;
            filled = std::max(filled, e);
            s += adv;                                         // = min(first unconverged, e)
        }
        return st;
    }

private:
    ModelConfig c_;
    int max_W_, n_;
    DeviceBuffer d_v_, d_err_, d_scale_;   // velocities [max_W, H, A], err_k [max_W], std(x_0)
    DeviceArray<int> d_advance_;
    PinnedInt host_advance_;
};
