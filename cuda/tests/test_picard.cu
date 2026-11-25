// Phase 3 Picard sampler test (model/picard.cuh), fp32 unless stated.
//   [1] vs PyTorch, round by round, for every exported Picard reference
//       (reference/export_picard.py): same windows, same err_k (tol 1e-3),
//       same trajectory after every round (tol 1e-4), same R
//   [2] final trajectory vs PyTorch Picard (tol 1e-4), and how far Picard's
//       action chunk is from the sequential one (reported: set by tol, not a bug)
//   [3] W = 1 is exactly the sequential sampler: R = d, same trajectory as
//       sample_euler (tol 1e-6)
//   [4] warm start (PicardInit::Given) from the exact sequential trajectory:
//       nothing moves, so R = ceil(d / W) and the result is unchanged (tol 1e-5)
//   [5] max_rounds stops early and reports converged = false
//   [6] bf16 (the fast path): R per W and the action chunk vs PyTorch
//       sequential (tol 5e-2, the bf16 model tolerance)
//
// Usage: ./build/test_picard [data_dir]      (default data/small)

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "common.cuh"
#include "model/model.cuh"
#include "model/picard.cuh"
#include "picard_ref.cuh"

static bool check(const std::string& label, bool ok, const std::string& detail) {
    std::printf("  %-24s %s  %s\n", label.c_str(), detail.c_str(), ok ? "PASS" : "FAIL");
    return ok;
}

// max |got - want| / max |want| (the metric compare() prints).
static double rel_err(const float* got, const float* want, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        num = std::fmax(num, std::fabs(double(got[i]) - want[i]));
        den = std::fmax(den, std::fabs(double(want[i])));
    }
    return den > 0.0 ? num / den : num;
}

// Rounds and windows as text, e.g. "R=6: (0,5) (1,6) ...".
static std::string windows_text(const std::vector<std::pair<int, int>>& w) {
    std::string t = "R=" + std::to_string(w.size()) + ":";
    for (const auto& [s, e] : w) t += " (" + std::to_string(s) + "," + std::to_string(e) + ")";
    return t;
}

// [1] + [2] for one exported W.
static bool check_vs_pytorch(Model& m, Workspace& ws, PicardSampler& ps, const Dataset& ds,
                             const PicardRef& ref, cudaStream_t stream) {
    const ModelConfig& c = m.c;
    const int n = c.H * c.A;
    const size_t traj_n = size_t(c.d + 1) * n;
    const HostTensor noise = ds.load("noise");
    const HostTensor ref_actions = ds.load("ref.actions");
    if (ref.init != "copy") {
        std::printf("  W=%d: init=%s not ported, skipped\n", ref.W, ref.init.c_str());
        return true;
    }

    DeviceBuffer xs(traj_n);
    xs.upload(noise.data.data(), n);
    std::vector<std::pair<int, int>> windows;
    std::vector<float> got_err, want_err, got_x, want_x;
    bool same_windows = true, same_advance = true;
    int filled = 0;                                // furthest state any round has produced
    auto on_round = [&](const PicardRound& rd) {
        windows.push_back({rd.s, rd.e});
        if (rd.r >= ref.R || rd.s != ref.s(rd.r) || rd.e != ref.e(rd.r)) {
            same_windows = false;                  // later rounds would compare different states
            return;
        }
        const int want_adv = (rd.r + 1 < ref.R ? ref.s(rd.r + 1) : c.d) - rd.s;
        same_advance &= rd.advance == want_adv;
        got_err.insert(got_err.end(), rd.err.begin(), rd.err.end());
        want_err.insert(want_err.end(), ref.err(rd.r), ref.err(rd.r) + rd.err.size());
        // Only x_0 .. x_filled are defined: with copy-init the sampler never
        // reads or writes states no round has reached (PyTorch fills them
        // with the noise up front; the values never matter).
        filled = std::max(filled, rd.e);
        const size_t defined = size_t(filled + 1) * n;
        const std::vector<float> x = xs.download();
        got_x.insert(got_x.end(), x.begin(), x.begin() + defined);
        want_x.insert(want_x.end(), ref.snapshot(rd.r), ref.snapshot(rd.r) + defined);
    };
    const PicardStats st = ps.run(m, ws, xs.ptr, {ref.W, ref.tol}, stream, on_round);

    std::vector<std::pair<int, int>> want_windows;
    for (int r = 0; r < ref.R; ++r) want_windows.push_back({ref.s(r), ref.e(r)});
    const std::string tag = "W=" + std::to_string(ref.W);
    bool ok = true;
    ok &= check(tag + " windows", same_windows && windows == want_windows && st.converged,
                windows_text(windows) + (windows == want_windows ? "" : "  torch " +
                                                                         windows_text(want_windows)));
    ok &= check(tag + " advance", same_advance, "matches the next window every round");
    if (!got_err.empty()) {
        ok &= compare(tag + " err_k, all rounds", got_err.data(), want_err.data(), got_err.size(),
                      1e-3).ok;
        ok &= compare(tag + " xs after each round", got_x.data(), want_x.data(), got_x.size(),
                      1e-4).ok;
    }
    const std::vector<float> x = xs.download();
    ok &= compare(tag + " final xs", x.data(), ref.xs.data.data(), traj_n, 1e-4).ok;
    // Not a pass/fail check: Picard stops at tol, so it differs from sequential
    // (PyTorch, data/small: 6e-4 at tol 1e-2, 1e-2 at tol 1e-1).
    std::printf("  %-24s max_rel=%.3e  (reported only: the price of stopping at tol=%.0e)\n",
                (tag + " vs sequential").c_str(),
                rel_err(x.data() + size_t(c.d) * n, ref_actions.data.data(), n), ref.tol);
    return ok;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    print_device_info();
    std::printf("data: %s\n", dir.c_str());
    const Dataset ds(dir);
    Model m(ds);
    const ModelConfig& c = m.c;
    const int n = c.H * c.A, d = c.d;
    const size_t traj_n = size_t(d + 1) * n;
    Workspace ws(c, d);
    PicardSampler ps(c, d);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    const HostTensor noise = ds.load("noise");
    const HostTensor ref_actions = ds.load("ref.actions");
    bool ok = true;

    std::printf("\n[1-2] vs PyTorch Picard, round by round (err 1e-3, states 1e-4)\n");
    int found = 0;
    for (int W = 1; W <= d; ++W) {
        if (!PicardRef::exists(ds, W)) continue;
        ok &= check_vs_pytorch(m, ws, ps, ds, PicardRef(ds, W), stream);
        ++found;
    }
    if (found == 0) {
        std::printf("  no Picard reference found: run reference/export_picard.py --W 5 --tol 1e-2\n");
        ok = false;
    }

    // Sequential CUDA trajectory, used by [3] and [4].
    DeviceBuffer seq(traj_n), vs(size_t(d) * n);
    seq.upload(noise.data.data(), n);
    sample_euler(m, ws, seq.ptr, vs.ptr, stream);
    const std::vector<float> seq_h = seq.download();

    std::printf("\n[3] W = 1 equals the sequential sampler (tol 1e-6)\n");
    {
        DeviceBuffer xs(traj_n);
        xs.upload(noise.data.data(), n);
        const PicardStats st = ps.run(m, ws, xs.ptr, {1, 1e-2f}, stream);
        ok &= check("W=1 rounds", st.rounds == d && st.nfe == d,
                    "R=" + std::to_string(st.rounds) + " nfe=" + std::to_string(st.nfe));
        ok &= compare("W=1 xs vs sample_euler", xs.download().data(), seq_h.data(), traj_n, 1e-6).ok;
    }

    std::printf("\n[4] warm start from the exact trajectory: R = ceil(d/W), unchanged (tol 1e-5)\n");
    for (int W : {2, 5, d}) {
        DeviceBuffer xs(seq_h);
        const PicardStats st = ps.run(m, ws, xs.ptr, {W, 1e-2f, PicardInit::Given}, stream);
        const int want_R = (d + W - 1) / W;
        const std::string tag = "W=" + std::to_string(W);
        ok &= check(tag + " rounds", st.rounds == want_R,
                    "R=" + std::to_string(st.rounds) + " (want " + std::to_string(want_R) + ")");
        ok &= compare(tag + " xs", xs.download().data(), seq_h.data(), traj_n, 1e-5).ok;
    }

    std::printf("\n[5] max_rounds stops early\n");
    {
        DeviceBuffer xs(traj_n);
        xs.upload(noise.data.data(), n);
        PicardOptions o{2, 0.f};                        // tol 0: needs all d rounds
        o.max_rounds = 3;
        const PicardStats st = ps.run(m, ws, xs.ptr, o, stream);
        ok &= check("W=2 tol=0 max_rounds=3", st.rounds == 3 && !st.converged,
                    "R=" + std::to_string(st.rounds) +
                        (st.converged ? " converged" : " not converged"));
    }

    std::printf("\n[6] bf16: R and the action chunk vs PyTorch sequential (tol 5e-2)\n");
    m.prec = Precision::BF16;
    for (float tol : {1e-1f, 1e-2f}) {
        for (int W : {1, 2, 5, d}) {
            DeviceBuffer xs(traj_n);
            xs.upload(noise.data.data(), n);
            const PicardStats st = ps.run(m, ws, xs.ptr, {W, tol}, stream);
            char tag[64];
            std::snprintf(tag, sizeof(tag), "tol=%.0e W=%-2d R=%-2d nfe=%-3d", tol, W, st.rounds,
                          st.nfe);
            const std::vector<float> x = xs.download();
            ok &= st.converged &&
                  compare(tag, x.data() + size_t(d) * n, ref_actions.data.data(), n, 5e-2).ok;
        }
    }
    m.prec = Precision::FP32;

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
