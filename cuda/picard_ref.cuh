// The PyTorch Picard reference for one window size W, as written by
// reference/export_picard.py (run it once per W after export.py):
//
//   ref.picard.W<W>.snapshots  [R, d+1, H, A]  trajectory after each round
//   ref.picard.W<W>.windows    [R, 2]          window (s, e) of each round
//   ref.picard.W<W>.errs       [R, W]          err_k for k = s+1..e (-1 = unused)
//   ref.picard.W<W>.xs         [d+1, H, A]     final trajectory
//   picard_W<W>.txt            W, tol, init, rounds, nfe
//
// Used by the Phase 3 tests to check the CUDA kernels and sampler round by round.
#pragma once

#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "host_data.h"

struct PicardRef {
    int W = 0, R = 0;
    float tol = 0.f;
    std::string init;            // "copy" or "extrapolate"
    HostTensor snapshots, windows, errs, xs;

    static std::string tag(int W) { return "ref.picard.W" + std::to_string(W); }
    static bool exists(const Dataset& ds, int W) { return ds.has(tag(W) + ".snapshots"); }

    PicardRef(const Dataset& ds, int W_) : W(W_) {
        const std::string path = ds.dir() + "/picard_W" + std::to_string(W) + ".txt";
        std::ifstream f(path);
        if (!f) {
            std::fprintf(stderr, "PicardRef: cannot open %s\n", path.c_str());
            std::exit(1);
        }
        std::map<std::string, std::string> kv;
        std::string key, value;
        while (f >> key >> value) kv[key] = value;
        tol = std::stof(kv.at("tol"));
        init = kv.at("init");
        R = std::stoi(kv.at("rounds"));
        snapshots = ds.load(tag(W) + ".snapshots");
        windows = ds.load(tag(W) + ".windows");
        errs = ds.load(tag(W) + ".errs");
        xs = ds.load(tag(W) + ".xs");
        if (int(snapshots.shape[0]) != R || int(windows.shape[0]) != R) {
            std::fprintf(stderr, "PicardRef: W=%d tensors do not have R=%d rounds\n", W, R);
            std::exit(1);
        }
    }

    // Window of round r: states x_{s+1} .. x_e were updated, from velocities at x_s .. x_{e-1}.
    int s(int r) const { return int(windows.data[size_t(2) * r]); }
    int e(int r) const { return int(windows.data[size_t(2) * r + 1]); }
    // Trajectory after round r, [d+1, H*A] row-major.
    const float* snapshot(int r) const {
        return snapshots.data.data() + size_t(r) * snapshots.shape[1] * snapshots.shape[2] *
                                           snapshots.shape[3];
    }
    // err_k of round r, k = 0 .. e-s-1 (state x_{s+1+k}).
    const float* err(int r) const { return errs.data.data() + size_t(r) * W; }
};
