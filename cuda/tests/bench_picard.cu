// Phase 3 benchmark: time per action chunk, Picard (eager and graph mode) vs
// the sequential baseline (not a test; scripts/run_tests.sh skips bench_*).
//
//   [1] network time per call for every window size w = 1..d (one CUDA Graph
//       per w): c(w) = t(w) / t(1)
//   [2] per action chunk, median of repeats, all variants timed in turn:
//         seq graph   sample_euler as one CUDA Graph   (the baseline of record)
//         seq eager   sample_euler launched kernel by kernel
//         picard      PicardSampler, eager (kernels launched one by one), per tol and W
//         graph       PicardSampler graph mode (one CUDA Graph replay per round;
//                     same rounds, bit-identical result), per tol and W
//       For Picard also:
//         ideal     sum over its rounds of the graph time of a w-state call:
//                   the time if the rounds cost nothing but the network
//         formula   d / (R c(W)), the Phase 1/2 prediction
//       and the action chunk's distance to the sequential bf16 one (sanity:
//       a fast but wrong run must not be reported).
//       Warm start (graph mode, PicardInit::Given from the previous chunk's
//       trajectory, here the sequential one: the "scene did not change" best
//       case of reference/study_warm_start.py). The time includes copying the
//       guess into the trajectory buffer.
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
//        Picard case of [2] (eager and graph columns), with both baselines
//        repeated on every row.
//        Normally run via scripts/run_picard_bench.sh.

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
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

// Same, on the first `dims` of the A action dims of every row (pi0: the 7 real dims out of 32).
static double rel_err_dims(const std::vector<float>& got, const std::vector<float>& want, int A,
                           int dims) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (int(i % A) >= dims) continue;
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
    double err_vs_seq = 0.0;         // all A dims, vs the sequential bf16/fp32 chunk of this run
    double err_real_vs_seq = 0.0;    // first `real` dims only
    double err_real_vs_ref = 0.0;    // first `real` dims vs PyTorch's fp32 sequential chunk (ref.actions)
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
    // pi0 exports record how many action dims are real (7 of 32 on LIBERO); other data: all of them.
    const int real = ds.has_config("real_action_dims") ? ds.config_int("real_action_dims") : c.A;
    const HostTensor ref_actions = ds.load("ref.actions");     // [H, A], PyTorch fp32 sequential
    std::printf("error columns: 'err' = all %d dims vs this run's sequential chunk; 'real' = first %d dims "
                "vs the sequential chunk; 'ref' = first %d dims vs PyTorch fp32\n", c.A, real, real);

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
    for (float tol : {1e-1f, 3e-2f, 1e-2f})
        for (int W : {1, 2, 3, 4, 5, 8, d})
            if (W <= d) cases.push_back({tol, W, {}, {}, 0.0});
    // One untimed run per case: rounds, window widths, and the result's accuracy.
    for (auto& pc : cases) {
        pc.st = ps.run(m, ws, pic_xs.ptr, {pc.W, pc.tol}, s,
                       [&](const PicardRound& r) { pc.widths.push_back(r.e - r.s); });
        const std::vector<float> x = pic_xs.download();
        const std::vector<float> act(x.begin() + size_t(d) * n, x.end());
        pc.err_vs_seq = rel_err(act, seq_actions);
        pc.err_real_vs_seq = rel_err_dims(act, seq_actions, c.A, real);
        pc.err_real_vs_ref = rel_err_dims(act, ref_actions.data, c.A, real);
    }

    // Graph mode: one sampler per case, so each keeps its own captured graphs
    // (one shared sampler would recapture whenever W or tol changes, and the
    // interleaved timing would include capture). One untimed run each captures
    // the graphs and checks the rounds match eager mode.
    std::vector<std::unique_ptr<PicardSampler>> gps;
    std::vector<DeviceBuffer> gxs;
    for (auto& pc : cases) {
        gps.push_back(std::make_unique<PicardSampler>(c, d));
        gxs.emplace_back(traj_n);
        gxs.back().upload(noise.data.data(), n);
        PicardOptions o{pc.W, pc.tol};
        o.graphs = true;
        const PicardStats st = gps.back()->run(m, ws, gxs.back().ptr, o, s);
        if (st.rounds != pc.st.rounds || st.nfe != pc.st.nfe) {
            std::fprintf(stderr, "graph mode took different rounds (tol %g W %d)\n", pc.tol, pc.W);
            return 1;
        }
    }

    // chunks: [0] seq graph, [1] seq eager, then per case i: [2+2i] eager, [3+2i] graph
    std::vector<Variant> chunks;
    chunks.push_back({"seq graph", [&] { seq_graph.launch(s); }, 5, {}});
    chunks.push_back({"seq eager", [&] { sample_euler(m, ws, seq_xs.ptr, seq_vs.ptr, s); }, 5, {}});
    for (size_t i = 0; i < cases.size(); ++i) {
        const int W = cases[i].W;
        const float tol = cases[i].tol;
        chunks.push_back({"picard eager", [&, W, tol] { ps.run(m, ws, pic_xs.ptr, {W, tol}, s); }, 5, {}});
        chunks.push_back({"picard graph", [&, i, W, tol] {
                              PicardOptions o{W, tol};
                              o.graphs = true;
                              gps[i]->run(m, ws, gxs[i].ptr, o, s);
                          }, 5, {}});
    }
    // Warm start: chunks [2 + 2 * cases.size() + j]
    const size_t warm0 = chunks.size();
    const std::vector<int> warm_W = {2, 5, d};
    const float warm_tol = 1e-2f;
    DeviceBuffer guess(seq_h);
    std::vector<std::unique_ptr<PicardSampler>> wps;
    std::vector<DeviceBuffer> wxs;
    std::vector<PicardStats> wst;
    std::vector<double> werr;
    for (size_t j = 0; j < warm_W.size(); ++j) {
        wps.push_back(std::make_unique<PicardSampler>(c, d));
        wxs.emplace_back(traj_n);
    }
    auto warm_run = [&](size_t j) {
        CUDA_CHECK(cudaMemcpyAsync(wxs[j].ptr, guess.ptr, traj_n * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s));
        PicardOptions o{warm_W[j], warm_tol, PicardInit::Given};
        o.graphs = true;
        return wps[j]->run(m, ws, wxs[j].ptr, o, s);
    };
    for (size_t j = 0; j < warm_W.size(); ++j) {          // untimed: capture + check
        wst.push_back(warm_run(j));
        const std::vector<float> x = wxs[j].download();
        werr.push_back(rel_err(std::vector<float>(x.begin() + size_t(d) * n, x.end()), seq_actions));
        chunks.push_back({"picard warm", [&, j] { warm_run(j); }, 5, {}});
    }
    measure(chunks, s, repeats);
    auto eager_of = [&](size_t i) { return summarize(chunks[2 + 2 * i].samples); };
    auto graph_of = [&](size_t i) { return summarize(chunks[3 + 2 * i].samples); };

    const Summary seq_g = summarize(chunks[0].samples), seq_e = summarize(chunks[1].samples);
    std::printf("\n[2] per action chunk (ms, median of %d)\n", repeats);
    std::printf("  seq graph  %7.3f ms (spread %2.0f%%)   <- baseline of record\n",
                seq_g.median / 1000.f, 100.f * seq_g.spread());
    std::printf("  seq eager  %7.3f ms (spread %2.0f%%)\n", seq_e.median / 1000.f,
                100.f * seq_e.spread());
    const double seq_floor = rel_err_dims(seq_actions, ref_actions.data, c.A, real);
    std::printf("  this precision's sequential chunk vs PyTorch fp32, first %d dims: %.2e "
                "(the floor for the 'ref' column)\n", real, seq_floor);
    std::printf("\n  %-5s %-3s %-3s %-4s %9s %9s %9s %9s %10s %10s %10s %10s %10s\n", "tol", "W", "R",
                "nfe", "eager ms", "graph ms", "ideal ms", "formula", "eager/seq", "graph/seq",
                "err vs seq", "real vs seq", "real vs ref");
    for (size_t i = 0; i < cases.size(); ++i) {
        const PicardCase& pc = cases[i];
        const Summary se = eager_of(i), sg = graph_of(i);
        double ideal = 0.0;
        for (int w : pc.widths) ideal += t_call[w];
        const double formula = double(d) / (pc.st.rounds * (t_call[pc.W] / t_call[1]));
        std::printf("  %-5.0e %-3d %-3d %-4d %9.3f %9.3f %9.3f %8.2fx %9.2fx %9.2fx %10.1e %10.1e %10.1e%s\n",
                    pc.tol, pc.W, pc.st.rounds, pc.st.nfe, se.median / 1000.f, sg.median / 1000.f,
                    ideal / 1000.0, formula, seq_g.median / se.median, seq_g.median / sg.median,
                    pc.err_vs_seq, pc.err_real_vs_seq, pc.err_real_vs_ref,
                    pc.st.converged ? "" : "  NOT CONVERGED");
    }
    std::printf("\n  ideal = sum of the rounds' graph call times (no launch, update or sync cost);\n"
                "  formula = d / (R c(W)); eager/seq, graph/seq = speedup over the seq graph baseline.\n");
    std::printf("\n  warm start from the previous chunk's trajectory (scene unchanged), graph mode, "
                "tol %.0e\n", warm_tol);
    std::printf("  %-3s %-3s %-4s %9s %7s %10s %10s\n", "W", "R", "nfe", "graph ms", "spread",
                "graph/seq", "err vs seq");
    for (size_t j = 0; j < warm_W.size(); ++j) {
        const Summary sw = summarize(chunks[warm0 + j].samples);
        std::printf("  %-3d %-3d %-4d %9.3f %6.0f%% %9.2fx %10.1e\n", warm_W[j], wst[j].rounds,
                    wst[j].nfe, sw.median / 1000.f, 100.f * sw.spread(), seq_g.median / sw.median,
                    werr[j]);
    }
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
             "err_vs_seq,picard_graph_ms,picard_graph_spread,graph_speedup_vs_graph,"
             "err_real_vs_seq,err_real_vs_ref,seq_floor_real_vs_ref,real_dims,frame\n";
        for (size_t i = 0; i < cases.size(); ++i) {
            const PicardCase& pc = cases[i];
            const Summary sm = eager_of(i), sg = graph_of(i);
            double ideal = 0.0;
            for (int w : pc.widths) ideal += t_call[w];
            char row[800];
            std::snprintf(row, sizeof(row),
                          "\"%s\",%s,%d,%d,%g,%d,%d,%d,%d,%.4f,%.3f,%.4f,%.3f,%.4f,%.4f,%.3f,%.3f,%.3e,"
                          "%.4f,%.3f,%.3f,%.3e,%.3e,%.3e,%d,\"%s\"\n",
                          p.name, precision_name(m.prec), d, repeats, pc.tol, pc.W, pc.st.rounds,
                          pc.st.nfe, int(pc.st.converged), sm.median / 1000.f, sm.spread(),
                          ideal / 1000.0, double(d) / (pc.st.rounds * (t_call[pc.W] / t_call[1])),
                          seq_g.median / 1000.f, seq_e.median / 1000.f, seq_g.median / sm.median,
                          seq_e.median / sm.median, pc.err_vs_seq, sg.median / 1000.f, sg.spread(),
                          seq_g.median / sg.median, pc.err_real_vs_seq, pc.err_real_vs_ref, seq_floor,
                          real, dir.c_str());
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
        const float meas = eager_of(i).median;
        std::printf("  %-5.0e %-3d %10.3f %10.3f %7.0f%%\n", cases[i].tol, cases[i].W,
                    sum / 1000.0, meas / 1000.0, 100.0 * (meas - sum) / meas);
    }

    CUDA_CHECK(cudaStreamDestroy(s));
    return 0;
}
