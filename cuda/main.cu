// Baseline driver: validates the CUDA model/sampler against the PyTorch export, then times it.
// Usage: ./baseline <data_dir> [--gemm naive|tiled] [--iters N] [--steps d] [--no-check]
#include <algorithm>
#include <cstring>
#include <cuda_profiler_api.h>
#include "model.cuh"

static double rel_err(const std::vector<float>& a, const std::vector<float>& ref, double* maxabs) {
  double mx = 0, rm = 1e-12;
  for (size_t i = 0; i < a.size(); ++i) { mx = std::max(mx, (double)fabsf(a[i] - ref[i])); rm = std::max(rm, (double)fabsf(ref[i])); }
  *maxabs = mx;
  return mx / rm;  // max abs error normalised by max |ref|
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s <data_dir> [--gemm naive|tiled] [--iters N] [--steps d] [--no-check] [--no-breakdown]\n", argv[0]); return 1; }
  std::string dir = argv[1];
  int iters = 50, steps = -1;
  GemmMode mode = GEMM_TILED;
  bool check = true, breakdown = true;
  for (int i = 2; i < argc; ++i) {
    if (!strcmp(argv[i], "--gemm") && i + 1 < argc) {
      const char* g = argv[++i];
      if (!strcmp(g, "naive")) mode = GEMM_NAIVE;
      else if (!strcmp(g, "tiled")) mode = GEMM_TILED;
      else { fprintf(stderr, "unknown --gemm %s (naive|tiled)\n", g); return 1; }
    }
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--no-check")) check = false;
    else if (!strcmp(argv[i], "--no-breakdown")) breakdown = false;
  }

  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  Model m; m.mode = mode; m.load(dir);
  const char* mode_names[] = {"naive", "tiled"};
  const Config& c = m.c;
  if (steps < 0) steps = c.steps;
  const size_t nx = (size_t)c.horizon * c.action_dim;
  printf("config: D=%d L=%d heads=%d hd=%d mlp=%d H=%d P=%d steps=%d | gemm=%s\n", c.hidden, c.layers, c.n_heads,
         c.head_dim, c.mlp, c.horizon, c.prefix_len, steps, mode_names[mode]);
  float* noise = to_device(load_bin(dir, "in.noise", nx));

  int status = 0;
  if (check) {
    // 1) one velocity evaluation at t=1 vs reference (embed + each layer + output)
    CK(cudaMemcpy(m.x, noise, nx * sizeof(float), cudaMemcpyDeviceToDevice));
    std::vector<std::vector<float>> dbg;
    m.velocity(1.0f, &dbg);
    CK(cudaDeviceSynchronize());
    const size_t sd = (size_t)c.seq() * c.hidden;
    for (size_t i = 0; i < dbg.size(); ++i) {
      std::string nm = i == 0 ? "embed" : "layer" + std::to_string(i - 1);
      double ma; double r = rel_err(dbg[i], load_bin(dir, "ref.act_" + nm, sd), &ma);
      printf("  %-8s max|err|=%.3e  rel=%.3e\n", nm.c_str(), ma, r);
    }
    double ma; double r = rel_err(to_host(m.vel, nx), load_bin(dir, "ref.v0", nx), &ma);
    printf("  v(t=1)   max|err|=%.3e  rel=%.3e %s\n", ma, r, r < 1e-3 ? "OK" : "FAIL");
    if (r >= 1e-3) status = 1;
    // 2) full sampler vs reference (only meaningful when steps == exported steps)
    if (steps == c.steps) {
      m.sample_sequential(noise, steps);
      CK(cudaDeviceSynchronize());
      r = rel_err(to_host(m.x, nx), load_bin(dir, "ref.final", nx), &ma);
      printf("  sampler  max|err|=%.3e  rel=%.3e %s\n", ma, r, r < 1e-3 ? "OK" : "FAIL");
      if (r >= 1e-3) status = 1;
    } else printf("  (sampler check skipped: steps != exported %d)\n", c.steps);
  }

  // timing: whole action chunk (all steps), warmup then per-iteration cudaEvent times
  for (int i = 0; i < 5; ++i) m.sample_sequential(noise, steps);
  CK(cudaDeviceSynchronize());
  std::vector<float> ts(iters);
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  cudaProfilerStart();  // lets `nsys --capture-range=cudaProfilerApi` capture only the timed loop
  for (int i = 0; i < iters; ++i) {
    CK(cudaEventRecord(e0));
    m.sample_sequential(noise, steps);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    CK(cudaEventElapsedTime(&ts[i], e0, e1));
  }
  cudaProfilerStop();
  std::sort(ts.begin(), ts.end());
  printf("TIMING chunk(%d steps): median %.3f ms  p95 %.3f ms  min %.3f ms  => %.3f ms/step\n", steps,
         ts[iters / 2], ts[(int)(iters * 0.95)], ts[0], ts[iters / 2] / steps);

  if (breakdown) {  // per-kernel GPU time (event-bracketed launches; separate pass so it does not disturb the timing above)
    const int PI = 10;
    m.acc.clear(); m.prof = true;
    for (int i = 0; i < PI; ++i) m.sample_sequential(noise, steps);
    CK(cudaDeviceSynchronize());
    m.prof = false;
    m.print_breakdown(PI, ts[iters / 2]);
  }
  return status;
}
