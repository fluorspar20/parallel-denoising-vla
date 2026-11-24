// Phase 3 benchmark: time per action chunk, eager Picard vs the sequential
// baseline (not a test; scripts/run_tests.sh skips bench_*).
//
//   [1] network time per call for every window size w = 1..d (one CUDA Graph
//       per w): c(w) = t(w) / t(1)
//   [2] per action chunk, median of repeats, all variants timed in turn:
//         seq graph   sample_euler as one CUDA Graph   (the baseline of record)
//         seq eager   sample_euler launched kernel by kernel
//         picard      PicardSampler (eager: CPU sync per round), per tol and W
//       For Picard also:
//         ideal     sum over its rounds of the graph time of a w-state call:
//                   the time if the rounds cost nothing but the network
//         formula   d / (R c(W)), the Phase 1/2 prediction
//       and the action chunk's distance to the sequential bf16 one (sanity:
//       a fast but wrong run must not be reported).
//   [3] where an eager round's time goes, per window size w:
//         launch    eager call - graph call (CPU launching ~100 kernels)
//         init      broadcast_row of w stale states (copy-init guess)
//         update    picard_update (scan + states + err + advance)
//         sync      reading the advance back to the CPU (copy + wait)
//       and a check that the parts add up: sum over each case's rounds of a
//       full eager round vs that case's measured time in [2].
//
// Usage: ./build/bench_picard [data_dir] [fp32|bf16] [repeats] [out.csv]
//        (defaults: data/small bf16 11, no CSV). The CSV has one row per
//        Picard case of [2], with both baselines repeated on every row.
//        Normally run via scripts/run_picard_bench.sh.

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "common.cuh"
#include "model/model.cuh"
#include "model/picard.cuh"
#include "timing.cuh"

struct Variant {
    std::string name;
    std::function<void()> run;       // one action chunk (or one network call in [1])
    int iters;                       // calls per sample
    std::vector<float> samples;      // us per call, one per repeat
};

// Takes `repeats` samples of every variant, interleaved (A B C A B C ...).
static void measure(std::vector<Variant>& vs, cudaStream_t stream, int repeats) {
    for (auto& v : vs) v.run();      // warm-up: cuBLAS heuristics, first-launch costs
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int r = 0; r < repeats; ++r)
        for (auto& v : vs) v.samples.push_back(sample_us(stream, v.run, v.iters));
}

static double rel_err(const std::vector<float>& got, const std::vector<float>& want) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        num = std::fmax(num, std::fabs(double(got[i]) - want[i]));
        den = std::fmax(den, std::fabs(double(want[i])));
    }
    return den > 0.0 ? num / den : num;
}

struct PicardCase {
    float tol;
    int W;
    PicardStats st;
    std::vector<int> widths;         // window size of every round (last ones may be < W)
    double err_vs_seq = 0.0;
};

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    const std::string prec = argc > 2 ? argv[2] : "bf16";
    const int repeats = argc > 3 ? std::atoi(argv[3]) : 11;
    const std::string csv_path = argc > 4 ? argv[4] : "";
    print_device_info();
    const Dataset ds(dir);
    Model m(ds);
    m.prec = prec == "fp32" ? Precision::FP32 : Precision::BF16;
    const ModelConfig& c = m.c;
    const int n = c.H * c.A, d = c.d;
    const size_t traj_n = size_t(d + 1) * n;
    Workspace ws(c, d);
    PicardSampler ps(c, d);
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));
    std::printf("data: %s | %s | d = %d | %d repeats, median reported\n", dir.c_str(),
                precision_name(m.prec), d, repeats);

    const HostTensor noise = ds.load("noise");

    // ------------------------------------------------------------- [1]
    std::vector<Variant> calls;
    DeviceBuffer xin(size_t(d) * n), vout(size_t(d) * n), temb(size_t(d) * c.D);
    fill_uniform(xin.ptr, xin.n, 1);
    fill_uniform(temb.ptr, temb.n, 2);
    std::vector<CudaGraph> fwd(d + 1);
    for (int w = 1; w <= d; ++w) {
        auto issue = [&, w] { forward(m, ws, xin.ptr, temb.ptr, vout.ptr, w, nullptr, s); };
        issue();                                        // warm-up before capture
        fwd[w].capture(s, issue);
        calls.push_back({"w=" + std::to_string(w), [&, w] { fwd[w].launch(s); }, 20, {}});
    }
    measure(calls, s, repeats);
    std::vector<float> t_call(d + 1);
    std::printf("\n[1] one network call, w stacked states (CUDA Graph)\n");
    std::printf("  %-4s %10s %8s %8s\n", "w", "us", "spread", "c(w)");
    for (int w = 1; w <= d; ++w) {
        const Summary sm = summarize(calls[w - 1].samples);
        t_call[w] = sm.median;
        std::printf("  %-4d %10.1f %7.0f%% %8.2f\n", w, sm.median, 100.f * sm.spread(),
                    sm.median / t_call[1]);
    }

    // ------------------------------------------------------------- [2]
    DeviceBuffer seq_xs(traj_n), seq_vs(size_t(d) * n), pic_xs(traj_n);
    seq_xs.upload(noise.data.data(), n);
    pic_xs.upload(noise.data.data(), n);               // Copy init: only xs[0] is ever read
    sample_euler(m, ws, seq_xs.ptr, seq_vs.ptr, s);    // warm-up + reference chunk
    CUDA_CHECK(cudaStreamSynchronize(s));
    const std::vector<float> seq_h = seq_xs.download();
    const std::vector<float> seq_actions(seq_h.begin() + size_t(d) * n, seq_h.end());
    CudaGraph seq_graph;
    seq_graph.capture(s, [&] { sample_euler(m, ws, seq_xs.ptr, seq_vs.ptr, s); });

    std::vector<PicardCase> cases;
    for (float tol : {1e-1f, 1e-2f})
        for (int W : {1, 2, 3, 4, 5, 8, d})
            if (W <= d) cases.push_back({tol, W, {}, {}, 0.0});
    // One untimed run per case: rounds, window widths, and the result's accuracy.
    for (auto& pc : cases) {
        pc.st = ps.run(m, ws, pic_xs.ptr, {pc.W, pc.tol}, s,
                       [&](const PicardRound& r) { pc.widths.push_back(r.e - r.s); });
        const std::vector<float> x = pic_xs.download();
        pc.err_vs_seq = rel_err(std::vector<float>(x.begin() + size_t(d) * n, x.end()), seq_actions);
    }

    std::vector<Variant> chunks;
    chunks.push_back({"seq graph", [&] { seq_graph.launch(s); }, 5, {}});
    chunks.push_back({"seq eager", [&] { sample_euler(m, ws, seq_xs.ptr, seq_vs.ptr, s); }, 5, {}});
    for (auto& pc : cases)
        chunks.push_back({"picard", [&, W = pc.W, tol = pc.tol] {
                              ps.run(m, ws, pic_xs.ptr, {W, tol}, s);
                          }, 5, {}});
    measure(chunks, s, repeats);

    const Summary seq_g = summarize(chunks[0].samples), seq_e = summarize(chunks[1].samples);
    std::printf("\n[2] per action chunk (ms, median of %d)\n", repeats);
    std::printf("  seq graph  %7.3f ms (spread %2.0f%%)   <- baseline of record\n",
                seq_g.median / 1000.f, 100.f * seq_g.spread());
    std::printf("  seq eager  %7.3f ms (spread %2.0f%%)\n", seq_e.median / 1000.f,
                100.f * seq_e.spread());
    std::printf("\n  %-5s %-3s %-3s %-4s %9s %7s %9s %9s %9s %9s %10s\n", "tol", "W", "R", "nfe",
                "picard ms", "spread", "ideal ms", "formula", "vs graph", "vs eager",
                "err vs seq");
    for (size_t i = 0; i < cases.size(); ++i) {
        const PicardCase& pc = cases[i];
        const Summary sm = summarize(chunks[2 + i].samples);
        double ideal = 0.0;
        for (int w : pc.widths) ideal += t_call[w];
        const double formula = double(d) / (pc.st.rounds * (t_call[pc.W] / t_call[1]));
        std::printf("  %-5.0e %-3d %-3d %-4d %9.3f %6.0f%% %9.3f %8.2fx %8.2fx %8.2fx %10.1e%s\n",
                    pc.tol, pc.W, pc.st.rounds, pc.st.nfe, sm.median / 1000.f,
                    100.f * sm.spread(), ideal / 1000.0, formula, seq_g.median / sm.median,
                    seq_e.median / sm.median, pc.err_vs_seq, pc.st.converged ? "" : "  NOT CONVERGED");
    }
    std::printf("\n  ideal = sum of the rounds' graph call times (no launch, update or sync cost);\n"
                "  formula = d / (R c(W)); vs graph / vs eager = measured speedup over that baseline.\n");
    if (!csv_path.empty()) {
        std::ofstream f(csv_path);
        if (!f) {
            std::fprintf(stderr, "cannot write %s\n", csv_path.c_str());
            return 1;
        }
        cudaDeviceProp p;
        CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
        f << "gpu,precision,d,repeats,tol,W,R,nfe,converged,picard_ms,picard_spread,ideal_ms,"
             "formula_speedup,seq_graph_ms,seq_eager_ms,speedup_vs_graph,speedup_vs_eager,"
             "err_vs_seq\n";
        for (size_t i = 0; i < cases.size(); ++i) {
            const PicardCase& pc = cases[i];
            const Summary sm = summarize(chunks[2 + i].samples);
            double ideal = 0.0;
            for (int w : pc.widths) ideal += t_call[w];
            char row[512];
            std::snprintf(row, sizeof(row),
                          "\"%s\",%s,%d,%d,%g,%d,%d,%d,%d,%.4f,%.3f,%.4f,%.3f,%.4f,%.4f,%.3f,%.3f,%.3e\n",
                          p.name, precision_name(m.prec), d, repeats, pc.tol, pc.W, pc.st.rounds,
                          pc.st.nfe, int(pc.st.converged), sm.median / 1000.f, sm.spread(),
                          ideal / 1000.0, double(d) / (pc.st.rounds * (t_call[pc.W] / t_call[1])),
                          seq_g.median / 1000.f, seq_e.median / 1000.f, seq_g.median / sm.median,
                          seq_e.median / sm.median, pc.err_vs_seq);
            f << row;
        }
        std::printf("  wrote %s\n", csv_path.c_str());
    }

    // ------------------------------------------------------------- [3]
    // Same pieces as one PicardSampler round, on scratch buffers: trajectory
    // rows x_0..x_w (pic_xs), velocities vout, scale 1, the stale guess = all w.
    DeviceBuffer scale(std::vector<float>{1.f}), err(d);
    DeviceArray<int> adv(1);
    PinnedInt host_adv;
    auto init = [&](int w) { broadcast_row(pic_xs.ptr, pic_xs.ptr + n, w, n, s); };
    auto eager_call = [&](int w) {
        forward(m, ws, pic_xs.ptr, m.time_emb.ptr, vout.ptr, w, nullptr, s);
    };
    auto update = [&](int w) {
        picard_update(pic_xs.ptr, vout.ptr, -1.f / d, w, n, scale.ptr, 1e-2f, err.ptr, adv.ptr, s);
    };
    auto readback = [&] {
        CUDA_CHECK(cudaMemcpyAsync(host_adv.ptr, adv.ptr, sizeof(int), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
    };
    std::vector<Variant> parts;                           // 5 per w, in this order
    for (int w = 1; w <= d; ++w) {
        parts.push_back({"eager", [&, w] { eager_call(w); }, 20, {}});
        parts.push_back({"init", [&, w] { init(w); }, 50, {}});
        parts.push_back({"update", [&, w] { update(w); }, 50, {}});
        parts.push_back({"update+sync", [&, w] { update(w); readback(); }, 50, {}});
        parts.push_back({"round", [&, w] { init(w); eager_call(w); update(w); readback(); }, 20, {}});
    }
    measure(parts, s, repeats);
    std::vector<float> t_round(d + 1);
    std::printf("\n[3] one eager round, by part (us, median of %d)\n", repeats);
    std::printf("  %-4s %9s %9s %9s %9s %9s %9s %11s\n", "w", "graph", "eager", "launch", "init",
                "update", "sync", "full round");
    for (int w = 1; w <= d; ++w) {
        const Variant* p = &parts[size_t(w - 1) * 5];
        const float eager = summarize(p[0].samples).median, ini = summarize(p[1].samples).median,
                    upd = summarize(p[2].samples).median, upd_sync = summarize(p[3].samples).median;
        t_round[w] = summarize(p[4].samples).median;
        std::printf("  %-4d %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f %11.1f\n", w, t_call[w], eager,
                    eager - t_call[w], ini, upd, upd_sync - upd, t_round[w]);
    }
    std::printf("\n  do the parts add up?  sum of full rounds vs measured Picard (ms)\n"
                "  (sum counts an init in every round and leaves out the one std(x_0) per chunk)\n");
    std::printf("  %-5s %-3s %10s %10s %8s\n", "tol", "W", "sum", "measured", "diff");
    for (size_t i = 0; i < cases.size(); ++i) {
        double sum = 0.0;
        for (int w : cases[i].widths) sum += t_round[w];
        const float meas = summarize(chunks[2 + i].samples).median;
        std::printf("  %-5.0e %-3d %10.3f %10.3f %7.0f%%\n", cases[i].tol, cases[i].W,
                    sum / 1000.0, meas / 1000.0, 100.0 * (meas - sum) / meas);
    }

    CUDA_CHECK(cudaStreamDestroy(s));
    return 0;
}
