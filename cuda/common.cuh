#pragma once
// Shared helpers: error checking, config + .bin loading (format written by python/export.py).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#define CK(x)                                                                          \
  do {                                                                                 \
    cudaError_t e_ = (x);                                                              \
    if (e_ != cudaSuccess) {                                                           \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
      exit(1);                                                                         \
    }                                                                                  \
  } while (0)

struct Config {
  int hidden, layers, n_heads, head_dim, mlp, horizon, action_dim, state_dim, prefix_len, steps;
  float eps, rope_theta;
  int seq() const { return horizon + 1; }  // state token + action tokens
};

inline Config load_config(const std::string& dir) {
  std::ifstream f(dir + "/config.txt");
  if (!f) { fprintf(stderr, "cannot open %s/config.txt (run python/export.py)\n", dir.c_str()); exit(1); }
  std::map<std::string, double> m;
  std::string k; double v;
  while (f >> k >> v) m[k] = v;
  Config c;
  c.hidden = m["hidden"]; c.layers = m["layers"]; c.n_heads = m["n_heads"]; c.head_dim = m["head_dim"];
  c.mlp = m["mlp"]; c.horizon = m["horizon"]; c.action_dim = m["action_dim"]; c.state_dim = m["state_dim"];
  c.prefix_len = m["prefix_len"]; c.steps = m["steps"]; c.eps = m["eps"]; c.rope_theta = m["rope_theta"];
  return c;
}

// Reads <dir>/<name>.bin (raw float32). Exits if the element count differs from `expect`.
inline std::vector<float> load_bin(const std::string& dir, const std::string& name, size_t expect) {
  std::string p = dir + "/" + name + ".bin";
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
  size_t n = (size_t)f.tellg() / sizeof(float);
  if (n != expect) { fprintf(stderr, "%s: %zu floats, expected %zu\n", p.c_str(), n, expect); exit(1); }
  std::vector<float> v(n);
  f.seekg(0);
  f.read((char*)v.data(), n * sizeof(float));
  return v;
}

inline float* dev_alloc(size_t n) {
  float* p; CK(cudaMalloc(&p, n * sizeof(float))); CK(cudaMemset(p, 0, n * sizeof(float))); return p;
}
inline float* to_device(const std::vector<float>& v) {
  float* p = dev_alloc(v.size());
  CK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
  return p;
}
inline std::vector<float> to_host(const float* d, size_t n) {
  std::vector<float> v(n);
  CK(cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
  return v;
}
