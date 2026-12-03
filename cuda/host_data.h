// Host-only helpers shared by the CUDA tests and the CPU (OpenMP) code. No CUDA
// includes, so plain g++/clang++ can use it; cuda/common.cuh includes it.
//   Dataset           read the .bin files written by reference/export.py
//   compare           max error vs. the PyTorch reference, PASS/FAIL
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Reading the exported reference data
// ---------------------------------------------------------------------------

struct HostTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;   // row-major (C order), like the .bin file

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t s : shape) n *= s;
        return n;
    }
};

class Dataset {
public:
    explicit Dataset(std::string dir) : dir_(std::move(dir)) {
        // manifest.txt: "<name> <ndim> <dim0> <dim1> ..."
        std::ifstream m(dir_ + "/manifest.txt");
        if (!m) fail("cannot open " + dir_ + "/manifest.txt (run reference/export.py first)");
        std::string line;
        while (std::getline(m, line)) {
            std::istringstream ss(line);
            std::string name;
            int ndim = 0;
            ss >> name >> ndim;
            std::vector<int64_t> shape(ndim);
            for (auto& s : shape) ss >> s;
            shapes_[name] = shape;
        }
        // config.txt: "<key> <value>"
        std::ifstream c(dir_ + "/config.txt");
        if (!c) fail("cannot open " + dir_ + "/config.txt");
        std::string key, value;
        while (c >> key >> value) config_[key] = value;
    }

    HostTensor load(const std::string& name) const {
        auto it = shapes_.find(name);
        if (it == shapes_.end()) fail("tensor not in manifest: " + name);
        HostTensor t{name, it->second, {}};
        t.data.resize(t.numel());

        std::ifstream f(dir_ + "/" + name + ".bin", std::ios::binary | std::ios::ate);
        if (!f) fail("cannot open " + name + ".bin");
        const std::streamsize bytes = f.tellg();
        if (bytes != std::streamsize(t.numel() * sizeof(float)))
            fail(name + ".bin has wrong size for its manifest shape");
        f.seekg(0);
        f.read(reinterpret_cast<char*>(t.data.data()), bytes);
        return t;
    }

    // True if the manifest lists `name` (optional tensors, e.g. Picard references).
    bool has(const std::string& name) const { return shapes_.count(name) > 0; }
    const std::string& dir() const { return dir_; }

    bool has_config(const std::string& key) const { return config_.count(key) > 0; }
    int config_int(const std::string& key) const { return std::stoi(config(key)); }
    float config_float(const std::string& key) const { return std::stof(config(key)); }

private:
    const std::string& config(const std::string& key) const {
        auto it = config_.find(key);
        if (it == config_.end()) fail("key not in config.txt: " + key);
        return it->second;
    }
    [[noreturn]] static void fail(const std::string& msg) {
        std::fprintf(stderr, "Dataset error: %s\n", msg.c_str());
        std::exit(1);
    }

    std::string dir_;
    std::map<std::string, std::vector<int64_t>> shapes_;
    std::map<std::string, std::string> config_;
};

// ---------------------------------------------------------------------------
// Checking against the reference
// ---------------------------------------------------------------------------

struct CompareResult {
    double max_abs;
    double max_rel;   // max |got - want| / max |want|  (same metric as export.py)
    bool ok;
};

inline CompareResult compare(const std::string& label, const float* got, const float* want,
                             size_t n, double tol) {
    double max_abs = 0.0, max_ref = 0.0;
    bool finite = true;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) finite = false;
        max_abs = std::fmax(max_abs, std::fabs(double(got[i]) - double(want[i])));
        max_ref = std::fmax(max_ref, std::fabs(double(want[i])));
    }
    const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
    const bool ok = finite && rel <= tol;
    std::printf("  %-24s max_abs=%.3e  max_rel=%.3e  %s\n", label.c_str(), max_abs, rel,
                ok ? "PASS" : (finite ? "FAIL" : "FAIL (nan/inf)"));
    return {max_abs, rel, ok};
}
