#pragma once
// All baseline kernels. Layout: row-major [rows, features]. Linear weights are [in, out] (K x N).
#include <cuda_runtime.h>

enum { ACT_NONE = 0, ACT_GELU = 1, ACT_SILU = 2 };

__device__ __forceinline__ float gelu_tanh(float x) {
  return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }

// C[m,n] = act(sum_k A[m,k]*B[k,n] + bias[n]);  if accum: C += that (residual add) instead of overwrite.
__device__ __forceinline__ float epilogue(float s, const float* bias, int n, int act, float old, int accum) {
  if (bias) s += bias[n];
  if (act == ACT_GELU) s = gelu_tanh(s);
  else if (act == ACT_SILU) s = silu(s);
  return accum ? old + s : s;
}

// ---- GEMM v0: one thread per output element (correctness anchor) ----
__global__ void gemm_naive(const float* A, const float* B, const float* bias, float* C,
                           int M, int N, int K, int act, int accum) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y * blockDim.y + threadIdx.y;
  if (m >= M || n >= N) return;
  float s = 0.f;
  for (int k = 0; k < K; ++k) s += A[(size_t)m * K + k] * B[(size_t)k * N + n];
  C[(size_t)m * N + n] = epilogue(s, bias, n, act, C[(size_t)m * N + n], accum);
}

// ---- GEMM v1: 32x32 shared-memory tiling ----
#define TS 32
__global__ void gemm_tiled(const float* A, const float* B, const float* bias, float* C,
                           int M, int N, int K, int act, int accum) {
  __shared__ float As[TS][TS];
  __shared__ float Bs[TS][TS];
  int tx = threadIdx.x, ty = threadIdx.y;
  int n = blockIdx.x * TS + tx, m = blockIdx.y * TS + ty;
  float s = 0.f;
  for (int k0 = 0; k0 < K; k0 += TS) {
    As[ty][tx] = (m < M && k0 + tx < K) ? A[(size_t)m * K + k0 + tx] : 0.f;
    Bs[ty][tx] = (k0 + ty < K && n < N) ? B[(size_t)(k0 + ty) * N + n] : 0.f;
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < TS; ++kk) s += As[ty][kk] * Bs[kk][tx];
    __syncthreads();
  }
  if (m < M && n < N) C[(size_t)m * N + n] = epilogue(s, bias, n, act, C[(size_t)m * N + n], accum);
}

// ---- block reductions (every thread receives the result) ----
__device__ __forceinline__ float block_sum(float v) {
  __shared__ float sh[32];
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  v = lane < nw ? sh[lane] : 0.f;
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float block_max(float v) {
  __shared__ float sh[32];
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  v = lane < nw ? sh[lane] : -INFINITY;
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// out[r,:] = x[r,:] * rsqrt(mean(x^2)+eps) * w      (one block per row)
__global__ void rmsnorm_kernel(const float* x, const float* w, float* out, int D, float eps) {
  const float* xr = x + (size_t)blockIdx.x * D;
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
  ss = block_sum(ss);
  float r = rsqrtf(ss / D + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) out[(size_t)blockIdx.x * D + i] = xr[i] * r * w[i];
}

// cat[r, 0:D] = ain[r,:];  cat[r, D:2D] = [sin | cos] time embedding (same for every row)
__global__ void build_cat_kernel(const float* ain, float* cat, float t, int rows, int D) {
  int r = blockIdx.y;
  int half = D / 2;
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < D; j += gridDim.x * blockDim.x) {
    cat[(size_t)r * 2 * D + j] = ain[(size_t)r * D + j];
    int i = j < half ? j : j - half;
    float freq = 4e-3f * powf(4.0f / 4e-3f, (float)i / (float)(half - 1));
    float arg = 6.283185307179586f * t / freq;
    cat[(size_t)r * 2 * D + D + j] = j < half ? sinf(arg) : cosf(arg);
  }
}

// rotate-half RoPE in place. x: [rows, nheads, hd]; position of row r = pos0 + r.
__global__ void rope_kernel(float* x, int rows, int nheads, int hd, int pos0, float theta) {
  int half = hd / 2;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * nheads * half) return;
  int i = idx % half;
  int rh = idx / half;  // row*nheads + head
  int r = rh / nheads;
  float inv = 1.f / powf(theta, (float)i / (float)half);
  float ang = (float)(pos0 + r) * inv;
  float c = cosf(ang), s = sinf(ang);
  float* p = x + (size_t)rh * hd;
  float x1 = p[i], x2 = p[i + half];
  p[i] = x1 * c - x2 * s;
  p[i + half] = x2 * c + x1 * s;
}

// Multi-query attention. q,o: [S, nh*hd]; K,V: [Ktot, hd] shared by all heads. grid = (S, nh).
// Dynamic smem: hd + Ktot floats.
__global__ void attention_kernel(const float* q, const float* K, const float* V, float* o,
                                 int nh, int hd, int Ktot) {
  extern __shared__ float sm[];
  float* qs = sm;        // hd
  float* sc = sm + hd;   // Ktot
  int row = blockIdx.x, head = blockIdx.y;
  const float* qp = q + ((size_t)row * nh + head) * hd;
  for (int d = threadIdx.x; d < hd; d += blockDim.x) qs[d] = qp[d];
  __syncthreads();
  float scale = rsqrtf((float)hd), mx = -INFINITY;
  for (int k = threadIdx.x; k < Ktot; k += blockDim.x) {
    const float* kp = K + (size_t)k * hd;
    float s = 0.f;
    for (int d = 0; d < hd; ++d) s += qs[d] * kp[d];
    s *= scale;
    sc[k] = s;
    mx = fmaxf(mx, s);
  }
  mx = block_max(mx);
  float sum = 0.f;
  for (int k = threadIdx.x; k < Ktot; k += blockDim.x) {
    float e = expf(sc[k] - mx);
    sc[k] = e;
    sum += e;
  }
  sum = block_sum(sum);
  __syncthreads();  // sc[] fully written before PV
  float inv = 1.f / sum;
  for (int d = threadIdx.x; d < hd; d += blockDim.x) {
    float a = 0.f;
    for (int k = 0; k < Ktot; ++k) a += sc[k] * V[(size_t)k * hd + d];
    o[((size_t)row * nh + head) * hd + d] = a * inv;
  }
}

// gate[i] = gelu(gate[i]) * up[i]
__global__ void geglu_kernel(float* gate, const float* up, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) gate[i] = gelu_tanh(gate[i]) * up[i];
}

// x += a * v
__global__ void axpy_kernel(float* x, const float* v, float a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += a * v[i];
}
