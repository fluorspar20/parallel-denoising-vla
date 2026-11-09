// Measures this GPU's achievable DRAM bandwidth and fp32 FMA throughput, and the resulting roofline ridge point.
// Usage: ./roofline            (takes a few seconds)
#include <algorithm>
#include "common.cuh"

__global__ void read_kernel(const float4* in, float* out, size_t n4) {
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
    float4 v = in[i];
    a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
  }
  float s = a.x + a.y + a.z + a.w;
  if (s == 1.2345e-30f) out[0] = s;  // never true for zero data; stops the compiler removing the loads
}

__global__ void copy_kernel(const float4* in, float4* out, size_t n4) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x)
    out[i] = in[i];
}

// 8 independent FMA chains per thread to hide FMA latency.
__global__ void fma_kernel(float* out, float a, float b, int iters) {
  float x0 = threadIdx.x, x1 = x0 + 1, x2 = x0 + 2, x3 = x0 + 3, x4 = x0 + 4, x5 = x0 + 5, x6 = x0 + 6, x7 = x0 + 7;
  for (int i = 0; i < iters; ++i) {
    x0 = fmaf(x0, a, b); x1 = fmaf(x1, a, b); x2 = fmaf(x2, a, b); x3 = fmaf(x3, a, b);
    x4 = fmaf(x4, a, b); x5 = fmaf(x5, a, b); x6 = fmaf(x6, a, b); x7 = fmaf(x7, a, b);
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
}

template <class F> static float best_ms(F f, int reps) {
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  f(); CK(cudaDeviceSynchronize());  // warmup
  float best = 1e30f;
  for (int r = 0; r < reps; ++r) {
    CK(cudaEventRecord(a)); f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); best = std::min(best, ms);
  }
  return best;
}

int main() {
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  int memClkKHz = 0, busBits = 0, smClkKHz = 0;
  CK(cudaDeviceGetAttribute(&memClkKHz, cudaDevAttrMemoryClockRate, 0));
  CK(cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, 0));
  CK(cudaDeviceGetAttribute(&smClkKHz, cudaDevAttrClockRate, 0));
  printf("GPU: %s | SMs %d | L2 %.1f MB | mem %.1f GB | bus %d bit\n", p.name, p.multiProcessorCount,
         p.l2CacheSize / 1048576.0, p.totalGlobalMem / 1073741824.0, busBits);
  printf("theoretical DRAM BW ~ %.0f GB/s (from clocks; check against spec)\n", 2.0 * memClkKHz * 1e3 * busBits / 8 / 1e9);

  // ---- DRAM bandwidth: buffers far larger than L2 ----
  const size_t bytes = 512ull << 20, n4 = bytes / sizeof(float4);
  float4 *in, *out; float* sink;
  CK(cudaMalloc(&in, bytes)); CK(cudaMalloc(&out, bytes)); CK(cudaMalloc(&sink, 4));
  CK(cudaMemset(in, 0, bytes)); CK(cudaMemset(out, 0, bytes));
  int blocks = p.multiProcessorCount * 8;
  float ms_r = best_ms([&] { read_kernel<<<blocks, 256>>>(in, sink, n4); }, 10);
  float ms_c = best_ms([&] { copy_kernel<<<blocks, 256>>>(in, out, n4); }, 10);
  double bw_read = bytes / (ms_r * 1e-3) / 1e9, bw_copy = 2.0 * bytes / (ms_c * 1e-3) / 1e9;
  printf("measured read BW  : %.1f GB/s   (%.0f MB read)\n", bw_read, bytes / 1048576.0);
  printf("measured copy BW  : %.1f GB/s   (read+write)\n", bw_copy);

  // ---- fp32 FMA throughput ----
  const int iters = 200000, fblocks = p.multiProcessorCount * 4, fthreads = 256;
  float* fo; CK(cudaMalloc(&fo, (size_t)fblocks * fthreads * sizeof(float)));
  float ms_f = best_ms([&] { fma_kernel<<<fblocks, fthreads>>>(fo, 0.999f, 0.001f, iters); }, 5);
  double flops = 2.0 * 8 * iters * (double)fblocks * fthreads;
  double gflops = flops / (ms_f * 1e-3) / 1e9;
  printf("measured fp32 FMA : %.0f GFLOP/s\n", gflops);

  double ridge = gflops / bw_read;  // FLOP/byte
  printf("ridge point (fp32): %.1f FLOP/B  -> an fp32 GEMM with M rows has ~M/2 FLOP/B, so it turns compute-bound near M ~ %.0f rows (~%.1f denoising steps of 51 rows)\n",
         ridge, 2 * ridge, 2 * ridge / 51.0);
  return 0;
}
