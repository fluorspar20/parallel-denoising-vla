# Phase 4 Deep Dive — OpenMP CPU baseline

_Last updated 2026-11-30. Team summary: [summary.md](summary.md). Plan: [openmp-plan.md](openmp-plan.md)._

## 1. What is computed

Steps 3–4 of a Picard round (`reference/picard.py`, `PLAN.md` "Definitions"), with the same
arguments, layout and results as the GPU kernels (`cuda/kernels/scan.cuh`, `converge.cuh`):

| CPU function | GPU kernel | Computes |
| --- | --- | --- |
| `scan_steps_{serial,omp}(x_s, v, dt, out, W, n)` | `scan_steps` | `out[k][i] = x_s[i] + dt·(v[0][i] + … + v[k][i])`, k = 0..W-1 |
| `vector_std_{serial,omp}(x, n)` | `vector_std` | `std(x_0)`, unbiased (n − 1), like `torch.std` |
| `step_max_change_{serial,omp}(a, b, W, n, scale, err)` | `step_max_change` | `err[k] = max_i |a[k][i] − b[k][i]| / scale`; NaN difference = +inf |

`v`, `a`, `b`, `out` are `[W, n]` row-major; n = H·A = 1600 for our model. The fused GPU update
(`picard_update`) is not ported: it is a Phase 3 GPU kernel, outside the `PLAN.md` requirement.

## 2. Design

**Scan.** The n columns are independent and the step axis is short (W ≤ 32), so threads split the
**columns**: each thread takes one contiguous range (`thread_range`), walks it in blocks of 512
columns, and inside a block loops steps outer, columns inner. The inner loop is unit-stride and
vectorises; the block's running sums (2 KB) stay in L1. The per-column summation order is the same
as the serial version, the GPU kernel and `torch.cumsum`, so results match to FMA rounding.
The serial reference walks one column at a time down its W steps (the GPU thread's algorithm): its
inner loop is strided by n, so it does not vectorise and, at large n, misses the cache (§5).

**`vector_std`.** Two passes (mean, then squared deviations), accumulated in double; per-thread
partial sums with `omp simd reduction(+)`, combined with `omp atomic`, a barrier between passes.

**`step_max_change`.** One parallel region for all W steps (one fork/join per call, not W): each
thread computes the max of its column range for every step, combined with an OpenMP 4.5
array-section reduction (`reduction(max : m[:W])`).

**NaN.** `|a − b|` is mapped to +inf when it is NaN, so a broken state can never look converged
(a plain max drops NaNs). No `-ffast-math`: it lets the compiler assume there are no NaNs.

**SIMD switch.** `PICARD_SIMD(...)` expands to `#pragma omp simd ...`, or to nothing with
`-DPICARD_NO_SIMD`; the scalar build also passes `-fno-tree-vectorize -fno-tree-slp-vectorize`.
Same source, two binaries: `build/cpu/test_picard_cpu{,_novec}`.

**Reusing the data loader.** `Dataset`, `HostTensor` and `compare` were in `cuda/common.cuh`, which
includes `cuda_runtime.h`. They moved unchanged into `cuda/host_data.h` (no CUDA includes);
`common.cuh` and `picard_ref.cuh` include it. Verified: the 91 moved lines are identical, every
CUDA file using them still includes them, and all 16 CUDA tests rebuild and pass (job 135435).

## 3. Correctness

`build/cpu/test_picard_cpu data/small` (both builds ALL PASS on Euler, job 135434; also on macOS):

| Check | Reference | Tolerance | Result |
| --- | --- | --- | --- |
| Scan rebuilds `ref.xs` from `ref.vs` (window x1..x10, and x4..x8 mid-way) | PyTorch | 1e-5 | max_rel ≤ 1.3e-7 |
| Scan, W ∈ {1,2,3,5,10,16,32} × n ∈ {1, 33, 1600, 1601} | CPU double | 1e-5 | ≤ 1.2e-7 |
| Scan, OpenMP vs serial at 1, 2, 4, 8, 16 threads | serial | 1e-6 | 0 (identical) |
| `vector_std` on the noise and on n ∈ {2, 33, 1601, 5000}, every thread count | CPU double | 1e-6 | pass |
| `step_max_change`, every round of the exported Picard runs W = 2, 5, 10 (tol 1e-2) | PyTorch `errs` | 1e-5 | exact (0) |
| `step_max_change`, W ∈ {1,3,16} × n ∈ {1, 33, 1601} | CPU double | 1e-6 | pass |
| `step_max_change`, OpenMP vs serial at every thread count | serial | bitwise | identical |
| NaN in one element of step 1 | — | err = [0, inf, 0] | pass (serial and OpenMP) |

The Picard replay uses the same rule as `test_converge.cu`: "old" is the previous round's snapshot,
except states no round had produced yet, which the copy-init guess sets to `x_filled`.

## 4. Timing setup

- Node `euler01.engr.wisc.edu`, 2026-11-30: AMD EPYC 9254, 2 sockets × 24 cores (2 threads/core),
  2 NUMA nodes, L3 256 MB (8 × 32 MB). Job 135434 had 16 cores (`-c 16`). GCC 14.3.1,
  `-O3 -march=native -fopenmp`. `OMP_PROC_BIND=close OMP_PLACES=cores`.
- CPU: one untimed warm-up call (starts the thread pool), then the **median of 7 repeats** of the
  average over `iters` calls (2000 at n = 1600, 10 at n = 2^20), `omp_get_wtime`. Inputs are filled
  with the column partition the kernels use (first touch) and the same hash as `fill_uniform`.
- GPU: `test_scan` / `test_converge` in job 135435 on the same node (regular RTX 4000 Ada,
  CUDA 13.0): **average** of 200 back-to-back launches with CUDA events. Both are time per call;
  the GPU figure is a throughput average (launches overlap), the CPU figure a median.
- The two jobs ran at the same time on `euler01` (the GPU job used 1 CPU core). Cores are
  reserved per job, memory bandwidth and L3 are shared.
- GB/s = minimum bytes moved / best time: scan `(2W + 1)·n·4` (read x_s, v; write out), max change
  `2W·n·4`, std `2n·4`. Above ~300 GB/s on this CPU the data is coming from cache, not DRAM.

## 5. Full tables (µs per call, job 135434)

### SIMD build (`build/cpu/test_picard_cpu`)

| | serial | t=1 | t=2 | t=4 | t=8 | t=16 | best GB/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scan W=1 n=1600 | 0.97 | **0.52** | 0.79 | 0.80 | 1.94 | 3.08 | 37.0 |
| scan W=2 n=1600 | 1.55 | **0.74** | 0.89 | 0.85 | 2.03 | 3.13 | 43.2 |
| scan W=4 n=1600 | 2.33 | **0.88** | 1.02 | **0.88** | 2.10 | 3.20 | 65.7 |
| scan W=5 n=1600 | 2.78 | 0.99 | 1.12 | **0.95** | 2.18 | 3.27 | 74.0 |
| scan W=8 n=1600 | 4.15 | 1.61 | **1.49** | 1.68 | 2.46 | 3.93 | 72.9 |
| scan W=10 n=1600 | 5.05 | 1.91 | **1.70** | 2.54 | 3.00 | 4.51 | 78.9 |
| scan W=16 n=1600 | 7.92 | 3.11 | **2.83** | 4.63 | 12.91 | 8.80 | 74.6 |
| max_change W=1 n=1600 | 0.92 | **0.45** | 0.79 | 0.85 | 3.20 | 6.10 | 28.1 |
| max_change W=2 n=1600 | 1.81 | **0.57** | 0.85 | 0.87 | 3.14 | 6.08 | 45.1 |
| max_change W=5 n=1600 | 4.59 | **0.88** | 0.97 | 0.95 | 3.23 | 6.03 | 72.5 |
| max_change W=10 n=1600 | 8.97 | 1.41 | 1.32 | **1.22** | 3.34 | 6.33 | 105.1 |
| max_change W=16 n=1600 | 14.25 | 2.00 | 1.63 | **1.37** | 3.83 | 6.98 | 149.4 |
| vector_std n=1600 | 2.36 | **1.03** | 1.22 | 1.29 | 3.17 | 4.80 | 12.5 |
| scan W=4 n=2^20 | 2220.94 | 708.12 | 378.64 | 193.50 | 91.11 | **81.83** | 461.3 |
| scan W=16 n=2^20 | 96373.86 | 7170.24 | 3768.63 | 2278.16 | 1263.57 | **1227.38** | 112.8 |
| scan W=32 n=2^20 | 222810.95 | 16179.49 | 8514.96 | 6666.07 | 3865.48 | **3484.49** | 78.2 |
| max_change W=4 n=2^20 | 2216.11 | 550.22 | 254.77 | 127.62 | 50.73 | **49.86** | 673.0 |
| max_change W=16 n=2^20 | 9537.48 | 2922.08 | 1747.32 | 1606.99 | **867.00** | 867.44 | 154.8 |
| max_change W=32 n=2^20 | 19758.83 | 6147.79 | 4001.04 | 3824.53 | **2423.63** | 2450.49 | 110.8 |

### Scalar build (`build/cpu/test_picard_cpu_novec`)

| | serial | t=1 | t=2 | t=4 | t=8 | t=16 | best GB/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scan W=1 n=1600 | 1.08 | 1.22 | 1.10 | **0.98** | 2.12 | 3.24 | 19.6 |
| scan W=5 n=1600 | 2.92 | 4.42 | 3.86 | **1.98** | 2.90 | 5.03 | 35.5 |
| scan W=10 n=1600 | **5.22** | 8.36 | 8.41 | 7.18 | 11.21 | 9.96 | 25.7 |
| scan W=16 n=1600 | **8.04** | 13.19 | 13.06 | 11.05 | 29.16 | 18.57 | 26.3 |
| max_change W=5 n=1600 | 4.71 | 5.49 | 3.32 | **2.12** | 3.80 | 6.49 | 30.2 |
| max_change W=16 n=1600 | 14.96 | 16.37 | 8.87 | **4.92** | 5.36 | 8.83 | 41.6 |
| vector_std n=1600 | 2.37 | 3.09 | 2.22 | **1.75** | 3.13 | 4.69 | 7.3 |
| scan W=4 n=2^20 | 2163.95 | 2244.04 | 1141.40 | 582.31 | 305.65 | **296.85** | 127.2 |
| scan W=16 n=2^20 | 91838.94 | 13705.74 | 6976.63 | 3606.51 | **1879.93** | 2113.07 | 73.6 |
| scan W=32 n=2^20 | 209811.48 | 32277.09 | 16796.77 | 8674.80 | 4534.21 | **4330.19** | 63.0 |
| max_change W=4 n=2^20 | 2350.76 | 2546.70 | 1276.44 | 677.14 | 344.67 | **337.09** | 99.5 |
| max_change W=16 n=2^20 | 9702.66 | 12947.76 | 6528.65 | 3308.55 | 1619.21 | **1483.48** | 90.5 |
| max_change W=32 n=2^20 | 20061.01 | 32760.10 | 16518.42 | 8579.43 | 4691.45 | **3916.11** | 68.5 |

(Remaining rows in `results/phase4/cpu_euler01_135434.txt`.)

### GPU, same node (job 135435)

| | n = 1600 | n = 2^20 |
| --- | --- | --- |
| scan W = 1 / 2 / 4 / 5 / 8 / 10 / 16 | 1.70 / 1.67 / 1.69 / 1.71 / 1.69 / 1.96 / 1.82 µs | |
| scan W = 4 / 16 / 32 | | 18.06 / 452.30 / 883.47 µs |
| step_max_change W = 1 / 2 / 5 / 10 / 16 | 2.57 / 2.56 / 2.60 / 2.60 / 2.61 µs | |
| vector_std | 2.31 µs | |

## 6. Reading the numbers

**n = 1600: overhead, not work.** The GPU time is flat in W (1.7–2.6 µs): it is the fixed cost of
a launch. On the CPU, W = 16 is ~210 KB in and out, which fits in one core's 1 MB L2; one AVX-512 core does it
in 0.5–3 µs. Threads add a fork/join and a barrier (≈ 0.3–0.8 µs each at 2–4 threads, 2–6 µs at
8–16 on this node), which is more than the work, so 1–4 threads is best. The CPU-side conclusion
mirrors Phase 3's GPU one (fusing the scan, reduction and advance into one launch): at this size
the cost is fixed overhead per call, not computation.

**This is not a case for offloading to the CPU.** In the sampler the velocities come out of the
GPU forward pass; copying W·1600 floats to the host and syncing costs more than either kernel, and
the update is ≤ 2% of a round (Phase 3: one network call ≥ 535 µs, fused update 2.5–11.5 µs).

**n = 2^20: the GPU wins by 3–4.5x** (scan W = 4: 82 vs 18 µs; W = 32: 3484 vs 883 µs). At W = 4
the data (~36 MB) sits in the CPU's L3 and the GPU's 48 MB L2, so both report cache bandwidth
(CPU 461 GB/s scan, 673 GB/s max change; GPU 2090 GB/s). At W = 32 (~260 MB) both go to DRAM.

**Scaling.** Cache-resident work scales nearly linearly (scan W = 4: 8.7x at 16 threads; max change
W = 4: 11x, flat after 8). Memory-bound work stops at ~8 threads (scan W = 32: 4.6x; max change
W = 32: 2.5x): extra cores only queue for the same memory bandwidth. The max change reads 2W·n and
writes nothing, so it saturates earlier than the scan.

**Vectorisation.** On one core SIMD gives 2–8x (max change W = 16 at n = 1600: 8.2x; scan W = 32 at
n = 2^20: 2.0x). With 16 threads it shrinks to 1.2–1.6x on memory-bound sizes: when every core waits
for memory, computing faster does not help.

**Loop order.** In the scalar build, the serial scan (column outer, step inner, stride n) takes
92 ms at W = 16, n = 2^20; the blocked loop order takes 13.7 ms on one thread (6.7x), with no SIMD
and no threads. At n = 1600 the order hardly matters (everything is in cache) and the blocked
scalar version is even a bit slower (W = 16: 13.2 vs 8.0 µs) because it stores and reloads the
running sums; SIMD then makes it 2.5x faster than serial (3.11 vs 7.92 µs).

## 7. Vectorisation report

`make cpu-vecreport` (GCC: `-fopt-info-vec-all`), lines for `cpu/picard_cpu.h`, job 135434:

| Loop | Line | Result |
| --- | --- | --- |
| scan inner loop (OpenMP) | 100 | vectorised, 64-byte (and 32-byte) vectors |
| `vector_std` passes (OpenMP) | 133–134, 140–142 | vectorised, 64-byte |
| `step_max_change` inner loop (OpenMP) | 203–205 | vectorised, 64-byte (and 32-byte) |
| per-step combine / divide | 195, 211 | vectorised |
| serial scan | 67–71 | not vectorised (strided by n) — the reference, as intended |
| serial `vector_std` | 116–120 | not vectorised (an fp sum may not be reordered without `-ffast-math`) |
| serial max change | 161 | not vectorised (fp max without `-ffast-math`) |

`omp simd reduction(...)` is what allows the OpenMP versions to reorder the sums and maxima.

## 8. Pitfalls

- **clang does not vectorise a float max reduction** without `-ffast-math` (it must keep NaN
  semantics), even under `omp simd reduction(max:)`: "value that could not be identified as
  reduction". Fix: take the max over the float's **bit pattern as `uint32_t`**. Every value is ≥ 0
  or +inf (NaN is mapped to +inf first), and non-negative floats order like their bit patterns, so
  the result is bitwise identical; integer max vectorises everywhere (GCC and clang).
- **`omp_get_max_threads()` changes after `omp_set_num_threads`.** The test's thread list is fixed
  once at start-up; reading it after setting 1 thread silently timed only t = 1.
- **Cache vs DRAM.** Repeating a call on the same buffers keeps them in cache when they fit; the
  W = 4, n = 2^20 rows (CPU 461–673 GB/s) are cache figures, not memory bandwidth.
- **macOS is for correctness only.** Apple clang needs `-Xpreprocessor -fopenmp` + Homebrew
  `libomp` (handled by the Makefile); its performance + efficiency cores make thread timings uneven
  (8–10 threads: 25–55 µs per call at n = 1600 on an M-series Mac vs 3–7 µs on the EPYC).
- **`sbatch: Socket timed out on send/recv`** (2026-11-30) is the Slurm controller being slow, not a
  script error: check `squeue` before resubmitting (the job may have been queued anyway).

## 9. Reproduce

```bash
# data (once; CPU-only torch): or copy data/small from another checkout
python reference/export.py --preset small
for W in 2 5 10; do python reference/export_picard.py --preset small --W $W --tol 1e-2; done
# Euler
sbatch scripts/run_cpu.sh                    # → pdvla-cpu-<jobid>.out   (sbatch -c N for N cores)
EXPECT_GPU= sbatch scripts/run_tests.sh      # GPU numbers + CUDA build check
# locally (correctness only)
make cpu && ./build/cpu/test_picard_cpu data/small
```

Raw outputs: `results/phase4/cpu_euler01_135434.txt` (full CPU log incl. vectorisation report),
`results/phase4/gpu_scan_converge_euler01_135435.txt` (GPU `test_scan` / `test_converge`).
