# Phase 4 Deep Dive — OpenMP CPU baseline, c(W) sweep, own tensor-core GEMM

_Last updated 2026-12-03. Team summary: [summary.md](summary.md). Part 1 (§1–10): OpenMP CPU
baseline, scan + reduction (jobs 138363, 135434/135435). Part 2 (§11–16): c(W) sweep and our own
bf16 tensor-core GEMM (job 139662)._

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
inner loop is strided by n, so it does not vectorise and, at large n, misses the cache (§6).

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
The Makefile's header list now includes `cuda/*.h`, so editing `host_data.h` rebuilds the tests.

## 3. Correctness

`build/cpu/test_picard_cpu data/small`: both builds ALL PASS on Euler at 1–48 threads, and the
SIMD build at 1–96 threads with SMT (job 138363; also job 135434 and on macOS):

| Check | Reference | Tolerance | Result |
| --- | --- | --- | --- |
| Scan rebuilds `ref.xs` from `ref.vs` (window x1..x10, and x4..x8 mid-way) | PyTorch | 1e-5 | max_rel ≤ 1.3e-7 |
| Scan, W ∈ {1,2,3,5,10,16,32} × n ∈ {1, 33, 1600, 1601} | CPU double | 1e-5 | ≤ 1.2e-7 |
| Scan, OpenMP vs serial at every thread count | serial | 1e-6 | 0 (identical) |
| `vector_std` on the noise and on n ∈ {2, 33, 1601, 5000}, every thread count | CPU double | 1e-6 | pass |
| `step_max_change`, every round of the exported Picard runs W = 2, 5, 10 (tol 1e-2) | PyTorch `errs` | 1e-5 | exact (0) |
| `step_max_change`, W ∈ {1,3,16} × n ∈ {1, 33, 1601} | CPU double | 1e-6 | pass |
| `step_max_change`, OpenMP vs serial at every thread count | serial | bitwise | identical |
| NaN in one element of step 1 | — | err = [0, inf, 0] | pass (serial and OpenMP) |

The Picard replay uses the same rule as `test_converge.cu`: "old" is the previous round's snapshot,
except states no round had produced yet, which the copy-init guess sets to `x_filled`.

## 4. Timing setup

**Job 138363 (the numbers of record).** `euler01.engr.wisc.edu`, 2026-12-02,
`sbatch --exclusive scripts/run_cpu_gpu.sh`: the whole node, 0 other jobs.

- AMD EPYC 9254: 2 sockets × 24 cores, 2 threads per core (96 logical CPUs, 48 physical cores),
  2 NUMA nodes, AVX-512, L3 256 MB as 8 groups of 32 MB (6 cores share one group, 4 groups per socket).
- GCC 14.3.1, `-O3 -march=native -fopenmp`. `OMP_PROC_BIND=close`; `OMP_DISPLAY_ENV=TRUE` prints
  the places each run used (in the log).
  - (A) `OMP_PLACES=cores`: 48 places `{0,48},{1,49},…`, one thread per physical core, threads
    1, 2, 4, 8, 16, 32, 48. With `close`, threads 1–24 sit on socket 0, 32 and 48 span both.
  - (B) `OMP_PLACES=threads`: 96 places `{0},{48},{1},{49},…`, so thread 2k and 2k+1 share one core;
    threads 1, 2, 4, 8, 16, 32, 64, 96, i.e. B with 2t threads uses the same t cores as A with t.
- CPU: one untimed warm-up call (starts the thread pool), then the **median of 7 repeats** of the
  average over `iters` calls (2000 at n = 1600, 10 at n = 2^20), `omp_get_wtime`. Inputs are filled
  with the column partition the kernels use (first touch) and the same hash as `fill_uniform`.
- GPU: the regular RTX 4000 Ada in the same node (48 SMs, L2 40 MiB, CUDA 13.0), `test_scan` /
  `test_converge` run after the CPU runs finished: **average** of 200 back-to-back launches with
  CUDA events. Both are time per call; the GPU figure is a throughput average (launches overlap),
  the CPU figure a median.
- GB/s = minimum bytes moved / best time: scan `(2W + 1)·n·4` (read x_s, v; write out), max change
  `2W·n·4`, std `2n·4`. Above ~300 GB/s on this CPU the data is coming from cache, not DRAM.

**Job 135434 (first run, 2026-11-30): 8 cores, not 16.** `sbatch scripts/run_cpu.sh` with `-c 16`
and `OMP_PLACES=cores`, while the GPU job 135435 ran on the same node. On Euler, `-c` counts logical
CPUs; a later allocation of the same size (checked with `scripts/cpu_placement.sh`) was CPUs
16-19,22-23,32-33,64-67,70-71,80-81 = **8 physical cores, both SMT threads of each, on both sockets**.
Job 135434 did not record its own placement, but it had the same request, so its 16 threads were
8 cores × 2: threads 9–16 shared the 8 cores' places. Its tables are in
`results/phase4/cpu_euler01_135434.txt`; §7 re-reads them as an 8-core run.

## 5. Full tables (µs per call, job 138363)

### (A) SIMD build, one thread per core

| | serial | t=1 | t=2 | t=4 | t=8 | t=16 | t=32 | t=48 | best GB/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scan W=1 n=1600 | 0.98 | **0.53** | 0.81 | 0.81 | 2.06 | 3.60 | 7.82 | 12.35 | 36.2 |
| scan W=2 n=1600 | 1.43 | **0.73** | 0.88 | 0.85 | 2.07 | 3.63 | 7.83 | 12.06 | 44.0 |
| scan W=4 n=1600 | 2.43 | 1.06 | 1.19 | **1.04** | 2.22 | 3.62 | 7.91 | 12.23 | 55.6 |
| scan W=5 n=1600 | 2.90 | 1.18 | 1.21 | **1.02** | 2.19 | 3.55 | 8.05 | 12.33 | 69.0 |
| scan W=8 n=1600 | 4.29 | 1.56 | **1.53** | 1.58 | 2.37 | 3.71 | 8.06 | 12.55 | 71.2 |
| scan W=10 n=1600 | 5.20 | 1.85 | **1.68** | 2.12 | 2.70 | 3.86 | 8.37 | 12.71 | 80.0 |
| scan W=16 n=1600 | 8.01 | 2.92 | **2.43** | 3.35 | 4.20 | 4.25 | 9.43 | 13.87 | 86.7 |
| max_change W=1 n=1600 | 0.93 | **0.47** | 0.80 | 0.84 | 3.22 | 6.63 | 21.29 | 33.74 | 27.4 |
| max_change W=2 n=1600 | 1.86 | **0.58** | 0.85 | 0.87 | 3.18 | 6.81 | 20.88 | 33.42 | 44.4 |
| max_change W=5 n=1600 | 4.64 | **0.94** | 1.08 | 0.96 | 3.22 | 6.88 | 20.99 | 33.80 | 67.9 |
| max_change W=10 n=1600 | 9.03 | 1.43 | 1.30 | **1.19** | 3.30 | 7.18 | 21.06 | 33.35 | 107.9 |
| max_change W=16 n=1600 | 14.38 | 2.04 | 1.65 | **1.34** | 3.34 | 6.90 | 20.82 | 32.62 | 153.3 |
| vector_std n=1600 | 2.41 | **1.02** | 1.25 | 1.28 | 2.82 | 5.47 | 12.47 | 18.16 | 12.5 |
| scan W=4 n=2^20 | 2194.86 | 608.94 | 318.77 | 166.74 | 82.64 | 49.59 | **42.53** | 49.19 | 887.6 |
| scan W=16 n=2^20 | 94665.86 | 6733.68 | 3570.40 | 2140.31 | 1405.54 | 685.47 | 545.81 | **418.08** | 331.1 |
| scan W=32 n=2^20 | 217969.49 | 15123.54 | 8054.76 | 6252.33 | 4110.44 | 2230.19 | 1682.35 | **1456.78** | 187.1 |
| max_change W=4 n=2^20 | 2108.31 | 459.65 | 233.03 | 122.63 | 50.76 | 36.54 | **34.86** | 42.12 | 962.7 |
| max_change W=16 n=2^20 | 9518.45 | 2758.96 | 1662.06 | 1518.91 | 1045.67 | 420.76 | 336.02 | **293.85** | 456.8 |
| max_change W=32 n=2^20 | 19536.51 | 5841.16 | 3783.55 | 3695.08 | 2765.07 | 1412.93 | 1267.83 | **1246.38** | 215.4 |

### (A) Scalar build (`build/cpu/test_picard_cpu_novec`), one thread per core

| | serial | t=1 | t=2 | t=4 | t=8 | t=16 | t=32 | t=48 | best GB/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scan W=1 n=1600 | 1.07 | 1.19 | 1.13 | **0.99** | 2.26 | 3.67 | 7.78 | 12.01 | 19.3 |
| scan W=5 n=1600 | 2.96 | 4.44 | 3.74 | **2.50** | 2.90 | 3.97 | 8.74 | 12.80 | 28.1 |
| scan W=10 n=1600 | 5.27 | 8.41 | 7.82 | 7.01 | 13.13 | **4.98** | 9.43 | 13.38 | 27.0 |
| scan W=16 n=1600 | 8.11 | 13.22 | 12.44 | 10.65 | 27.97 | **7.04** | 11.95 | 16.45 | 30.0 |
| max_change W=5 n=1600 | 4.58 | 5.54 | 3.39 | **2.11** | 3.80 | 7.40 | 21.50 | 33.35 | 30.4 |
| max_change W=16 n=1600 | 15.10 | 16.10 | 8.78 | **4.91** | 5.31 | 8.12 | 21.84 | 33.74 | 41.7 |
| vector_std n=1600 | 2.42 | 3.10 | 2.27 | **1.76** | 2.94 | 5.10 | 12.18 | 18.63 | 7.3 |
| scan W=4 n=2^20 | 2206.66 | 2264.93 | 1151.19 | 581.25 | 306.57 | 186.84 | 129.22 | **115.63** | 326.5 |
| scan W=16 n=2^20 | 92076.01 | 13737.38 | 7042.87 | 3655.14 | 1904.65 | 1020.88 | 704.59 | **536.18** | 258.1 |
| scan W=32 n=2^20 | 214067.65 | 31697.05 | 16269.58 | 8405.92 | 4392.55 | 2661.48 | 2335.15 | **2086.86** | 130.6 |
| max_change W=4 n=2^20 | 2299.13 | 2627.21 | 1328.65 | 667.93 | 333.71 | 198.25 | 119.20 | **99.43** | 337.5 |
| max_change W=16 n=2^20 | 9641.53 | 13864.04 | 6997.38 | 3610.79 | 1804.33 | 1022.10 | 575.51 | **417.13** | 321.8 |
| max_change W=32 n=2^20 | 19825.75 | 31583.43 | 16387.37 | 8492.32 | 4755.49 | 2761.81 | 2026.86 | **1912.75** | 140.3 |

(Remaining rows in `results/phase4/cpu_gpu_euler01_138363.txt`.)

### (B) SIMD build, SMT: two threads per core (`OMP_PLACES=threads`)

t threads use ⌈t/2⌉ cores: t = 2 is one core, t = 16 is 8 cores, t = 96 is all 48.

| | serial | t=1 | t=2 | t=4 | t=8 | t=16 | t=32 | t=64 | t=96 | best GB/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scan W=1 n=1600 | 0.98 | **0.54** | 0.76 | 0.88 | 1.02 | 2.99 | 5.75 | 14.99 | 26.93 | 35.7 |
| scan W=16 n=1600 | 7.99 | **2.76** | 2.92 | 2.94 | 3.25 | 9.08 | 9.31 | 21.39 | 37.15 | 76.5 |
| max_change W=1 n=1600 | 0.94 | **0.46** | 0.70 | 0.92 | 1.51 | 5.94 | 16.66 | 55.75 | 98.48 | 27.8 |
| max_change W=16 n=1600 | 14.38 | 2.01 | 2.16 | **1.68** | 2.08 | 6.08 | 16.58 | 56.85 | 97.90 | 122.2 |
| scan W=4 n=2^20 | 2201.36 | 671.51 | 604.12 | 328.25 | 165.72 | 81.07 | 50.74 | **45.31** | 68.72 | 833.2 |
| scan W=16 n=2^20 | 93957.89 | 6755.72 | 5239.64 | 2796.50 | 2133.18 | 1510.06 | 792.73 | 629.43 | **471.40** | 293.6 |
| scan W=32 n=2^20 | 217888.68 | 15116.94 | 11169.65 | 6043.50 | 5837.95 | 3693.16 | 2123.15 | 1765.69 | **1541.01** | 176.9 |
| max_change W=4 n=2^20 | 2115.84 | 453.75 | 373.93 | 194.51 | 98.43 | 47.82 | **38.87** | 71.02 | 105.86 | 863.3 |
| max_change W=16 n=2^20 | 9475.61 | 2755.97 | 2529.15 | 1536.66 | 1511.05 | 1044.95 | 438.32 | 378.10 | **342.17** | 392.3 |
| max_change W=32 n=2^20 | 19500.19 | 5838.11 | 5287.52 | 3654.93 | 3678.01 | 2776.43 | 1444.27 | 1307.23 | **1195.10** | 224.6 |

### GPU, same node, after the CPU runs (job 138363)

| | n = 1600 | n = 2^20 |
| --- | --- | --- |
| scan (serial kernel) W = 1 / 2 / 4 / 5 / 8 / 10 / 16 | 1.98 / 1.96 / 1.96 / 1.96 / 1.96 / 2.08 / 1.96 µs | |
| scan (serial kernel) W = 4 / 16 / 32 | | 19.12 / 454.08 / 884.29 µs (1975 / 305 / 308 GB/s) |
| step_max_change W = 1 / 2 / 5 / 10 / 16 | 2.67 µs at every W | |
| vector_std | 2.37 µs | |

Job 135435 (first run, CPU busy on the same node) measured 1.67–1.96 µs for the small scans and
2.56–2.61 µs for the max change: the ~0.1–0.3 µs difference is run-to-run noise in launch cost.

## 6. Reading the numbers

**n = 1600: overhead, not work.** The GPU time is flat in W (2.0–2.7 µs): the fixed cost of a launch.
On the CPU, W = 16 is ~210 KB in and out, which fits in one core's 1 MB L2; one AVX-512 core does it
in 0.5–3 µs. Threads add a fork/join and a barrier, which is more than the work, so 1–4 threads is best.
That cost grows with the distance between the threads, not only with their number:

| max change W = 1, n = 1600 | threads | cores | L3 groups spanned | µs |
| --- | --- | --- | --- | --- |
| A t=4 | 4 | 4 | 1 | 0.84 |
| B t=8 | 8 | 4 (SMT) | 1 | 1.51 |
| A t=8 | 8 | 8 | 2 | 3.22 |
| B t=16 | 16 | 8 (SMT) | 2 | 5.94 |
| A t=16 | 16 | 16 | 3 | 6.63 |
| A t=48 | 48 | 48 | 8, both sockets | 33.74 |

Eight threads on one L3 group cost half as much as eight threads on two. (The group count assumes
Linux numbers cores 0–5, 6–11, … per group, as is usual on EPYC; we did not print the L3 map.)
The CPU-side conclusion mirrors Phase 3's GPU one (fusing the scan, reduction and advance into one
launch): at this size the cost is fixed overhead per call, not computation.

**This is not a case for offloading to the CPU.** In the sampler the velocities come out of the
GPU forward pass; copying W·1600 floats to the host and syncing costs more than either kernel, and
the update is ≤ 2% of a round (Phase 3: one network call ≥ 535 µs, fused update 2.5–11.5 µs).

**n = 2^20: which memory the data lives in decides the winner.**

| | bytes | GPU (L2 40 MiB) | CPU best (L3 256 MB) | faster |
| --- | --- | --- | --- | --- |
| scan W = 4 | 38 MB | 19.1 µs, 1975 GB/s (L2) | 42.5 µs, 888 GB/s (L3) | GPU 2.2x |
| scan W = 16 | 138 MB | 454 µs, 305 GB/s (DRAM) | 418 µs, 331 GB/s (L3) | CPU 1.09x |
| scan W = 32 | 273 MB | 884 µs, 308 GB/s (DRAM) | 1457 µs, 187 GB/s (DRAM) | GPU 1.65x |

The benchmark repeats the call on the same buffers, so whatever fits in the last-level cache stays
there. 138 MB fits in the CPU's 8 L3 groups together (only when threads run on all of them: at
16 threads, i.e. 3 groups, the scan W = 16 runs at 202 GB/s) but not in the GPU's L2. When both
stream from DRAM (W = 32) the GPU's ~308 GB/s beats the CPU's ~190–215 GB/s by 1.65x. Against
8 cores, the GPU is 4.3x (W = 4), 3.1x (W = 16) and 4.6x (W = 32) faster.

**Scaling.** One thread per core, 1 → 48:

| | 1 → 8 | 8 → 16 | 1 → best |
| --- | --- | --- | --- |
| scan W = 4 | 7.4x | 1.67x | 14.3x (t=32) |
| max change W = 4 | 9.1x | 1.39x | 13.2x (t=32) |
| scan W = 16 | 4.8x | 2.05x | 16.1x (t=48) |
| max change W = 16 | 2.6x | 2.49x | 9.4x (t=48) |
| scan W = 32 | 3.7x | 1.84x | 10.4x (t=48) |
| max change W = 32 | 2.1x | 1.96x | 4.7x (t=48) |

- The W = 4 cases fit in cache; they scale until the fork/join cost above (12–34 µs at 48 threads)
  is a large part of a 35–50 µs call, so 32 threads beat 48.
- The memory-bound cases scale in steps that follow the hardware, not the thread count: the max
  change W = 32 (pure DRAM) runs at 46 GB/s on 1 core, 71–73 GB/s on 2 and 4 cores (one L3 group),
  97 GB/s on 8 (two groups), 190 GB/s on 16, and ~212–215 GB/s on 32 and 48. A single L3 group's
  path to memory saturates at 2 cores; more groups add more paths, until the sockets' memory
  bandwidth (~215 GB/s here) is the limit. The 8 → 16 step is close to or above 2x for every
  memory-bound row because the work also gains a third L3 group.
- The first run's "memory-bound work stops at ~8 threads" was the end of its 8 physical cores.

**SMT.** Two threads per core vs one, on the same cores (B with 2t threads vs A with t):

| | 1 core | 8 cores | 48 cores |
| --- | --- | --- | --- |
| scan W = 4 | 1.01x | 1.02x | 0.72x |
| scan W = 16 | 1.29x | 0.93x | 0.89x |
| scan W = 32 | 1.35x | 1.11x | 0.95x |
| max change W = 4 | 1.23x | 1.06x | 0.40x |
| max change W = 16 | 1.09x | 1.00x | 0.86x |
| max change W = 32 | 1.10x | 0.99x | 1.04x |

(Speed ratio: > 1 means the second thread helped.) On one core a second thread keeps more memory
requests in flight and the DRAM-bound scans gain 29–35%. With 8 or more cores the memory system is
already busy, and the extra threads only add fork/join cost (worst at 96 threads on cache-resident
work: 2.5x slower). One thread per core is the right setting; at n = 1600 SMT only adds overhead.

**Vectorisation.** On one core SIMD gives 2–8x (max change W = 16 at n = 1600: 7.9x; scan W = 32
at n = 2^20: 2.1x). With 48 threads it shrinks to 1.4–1.5x on DRAM-bound sizes: when every core
waits for memory, computing faster does not help.

**Loop order.** In the scalar build, the serial scan (column outer, step inner, stride n) takes
92.1 ms at W = 16, n = 2^20; the blocked loop order takes 13.7 ms on one thread (6.7x), with no SIMD
and no threads. At n = 1600 the order hardly matters (everything is in cache) and the blocked scalar
version is even a bit slower (W = 16: 13.2 vs 8.1 µs) because it stores and reloads the running
sums; SIMD then makes it 2.7x faster than serial (2.92 vs 8.01 µs).

**Scalar build at 8 threads (not explained).** Scan W = 10 / 16 at n = 1600 takes 13.1 / 28.0 µs at
8 threads in the scalar build, vs 7.0 / 10.7 at 4 and 5.0 / 7.0 at 16 threads; job 135434 showed
the same (11.2 / 29.2 µs). Possibly false sharing at the 200-column boundaries (800 bytes is not a
whole number of 64-byte lines), but 16 threads (100 columns, 400 bytes) do not show it, so this is
not confirmed. The SIMD build is normal at 8 threads (2.70 / 4.20 µs), so no conclusion depends on it.

## 7. The first run (job 135434), re-read as 8 cores

Same node, 2026-11-30, `-c 16` = 8 physical cores × 2 SMT threads on both sockets (§4); the GPU
job 135435 ran at the same time. One thread per core up to t = 8, then SMT:

| | 1 → 8 cores | 8 → 16 threads (SMT) |
| --- | --- | --- |
| scan W = 4, n = 2^20 | 7.8x | +11% |
| max change W = 4 | 10.8x | +2% |
| scan W = 16 | 5.7x | +3% |
| max change W = 16 | 3.4x | 0% |
| scan W = 32 | 4.2x | +11% |
| max change W = 32 | 2.5x | −1% |

The 1 → 8 core speedups are somewhat higher than job 138363's (7.4x, 9.1x, 4.8x, 2.6x, 3.7x, 2.1x),
consistent with those 8 cores being spread over more L3 groups and both sockets, where job 138363's
first 8 cores sit in two adjacent groups. The 8 → 16 step is SMT and gains 0–11%, matching §6.
The old outlier (SIMD scan W = 16, n = 1600, 8 threads: 12.9 µs) is 4.20 µs on the idle node: it
came from sharing the node with the GPU job.

## 8. Vectorisation report

`make cpu-vecreport` (GCC: `-fopt-info-vec-all`), lines for `cpu/picard_cpu.h`, job 135434
(identical in job 138363):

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

## 9. Pitfalls

- **Slurm's `-c` counts logical CPUs, not cores.** On Euler `-c 16` gave 8 cores × 2 SMT threads
  over both sockets. `OMP_PLACES=cores` then has only 8 places, so threads 9–16 double up on them
  silently. Record placement (`scripts/cpu_placement.sh`, `OMP_DISPLAY_ENV=TRUE`) in every CPU job,
  and use `--exclusive` for scaling runs.
- **clang does not vectorise a float max reduction** without `-ffast-math` (it must keep NaN
  semantics), even under `omp simd reduction(max:)`: "value that could not be identified as
  reduction". Fix: take the max over the float's **bit pattern as `uint32_t`**. Every value is ≥ 0
  or +inf (NaN is mapped to +inf first), and non-negative floats order like their bit patterns, so
  the result is bitwise identical; integer max vectorises everywhere (GCC and clang).
- **`omp_get_max_threads()` changes after `omp_set_num_threads`.** The test's thread list is fixed
  once at start-up; reading it after setting 1 thread silently timed only t = 1.
- **Cache vs DRAM.** Repeating a call on the same buffers keeps them in cache when they fit; the
  CPU's 256 MB L3 holds far more than the GPU's 40 MiB L2, which is why the CPU "wins" scan W = 16.
- **Shared node.** The first run's 8-thread outliers came from the GPU job on the same node; the
  rerun took the whole node (`--exclusive`) and ran the GPU tests after the CPU ones.
- **macOS is for correctness only.** Apple clang needs `-Xpreprocessor -fopenmp` + Homebrew
  `libomp` (handled by the Makefile); its performance + efficiency cores make thread timings uneven
  (8–10 threads: 25–55 µs per call at n = 1600 on an M-series Mac vs 3–7 µs on the EPYC).
- **`sbatch: Socket timed out on send/recv`** (2026-11-30) is the Slurm controller being slow, not a
  script error: check `squeue` before resubmitting (the job may have been queued anyway).

## 10. Reproduce

```bash
# data (once; CPU-only torch): or copy data/small from another checkout
python reference/export.py --preset small
for W in 2 5 10; do python reference/export_picard.py --preset small --W $W --tol 1e-2; done
# Euler: CPU (one thread per core, SMT) and GPU in one job on the whole node
sbatch --exclusive scripts/run_cpu_gpu.sh    # → pdvla-cpugpu-<jobid>.out
sbatch scripts/run_cpu.sh                    # CPU only (sbatch -c N: N logical CPUs)
# locally (correctness only)
make cpu && ./build/cpu/test_picard_cpu data/small
```

Raw outputs: `results/phase4/cpu_gpu_euler01_138363.txt` (job 138363: placement, CPU A/B, GPU),
`results/phase4/cpu_euler01_135434.txt` (first run, incl. vectorisation report),
`results/phase4/gpu_scan_converge_euler01_135435.txt` (GPU `test_scan` / `test_converge`, first run).

---

# Part 2 — c(W) sweep and our own tensor-core GEMM (job 139662)

Team summary: [summary.md](summary.md), Part 1.

## 11. What was built

**`gemm_tc_bf16` (`cuda/kernels/gemm_tc.cuh`).** `C[M,N] (fp32) = A[M,K] @ B[K,N] (+ beta·C)`, A and B
bf16 row-major, fp32 accumulation. Needs K % 8 = 0, N % 8 = 0 and 16-byte aligned A, B (true for
every model GEMM); any M.

- A block of 128 threads (4 warps) computes a 64 × 64 tile of C; each warp owns 32 × 32 = 2 × 2
  WMMA fragments of 16 × 16 × 16.
- K is walked in steps of 32. Each thread moves two 16-byte vectors (8 bf16) of A and two of B per
  step into shared memory (rows padded by 8 bf16 against bank conflicts); the next step's vectors
  are loaded into registers while the warps run their 2 × 2 × 2 `mma_sync` on the current tile.
- Epilogue: fragments are stored to a shared fp32 tile, then written row by row (coalesced,
  bounds-checked): `C = val` (beta = 0, never reads C) or `C = val + beta·C` (residual add).
- **Split-K.** At W = 1 a GEMM has M = 50 rows, so 64 × 64 tiles give only 8–64 blocks for 48 SMs.
  The launcher then splits K over `splits = max(1, min(⌈2·SMs / tiles⌉, K / 64))` blocks (about two
  blocks per SM, at least two K steps per split); each split `atomicAdd`s its partial tile into C,
  which is zeroed first with `cudaMemsetAsync` when beta = 0 (legal inside graph capture). Split-K
  is used only for beta ∈ {0, 1}.
- Atomic adds make the low bits depend on the order blocks finish (~1 ulp run to run). Only the
  `Own` configuration uses it; the default cuBLAS path is bitwise unchanged.

**Model switch (`cuda/model/model.cuh`).** `m.gemm_impl = GemmImpl::Own` sends every GEMM to our
kernels: Phase 1's `gemm_tiled<16>` (now with `beta`) for the fp32 GEMMs (embedding and output
projections in every precision; the layer GEMMs in fp32), `gemm_tc_bf16` for the bf16 layer GEMMs
(qkv, o_proj, gate_up, down). Default `CuBLAS`: `cublasSgemm` / `cublasGemmEx` as before.

**Per-kernel timing.** `forward(..., parts)` takes a bit mask (`FwdPart`: embed, norm, qkv, rope,
attn, convert, o_proj, gate_up, geglu, down, out) and launches only those kinds of kernel, over all
layers, with the same arguments and buffers as the full call. Default `kPartAll`.

## 12. Correctness

All 16 CUDA test programs pass with the new code (`scripts/run_cw.sh` runs every `build/test_*`
first and stops on a failure): job 139662 on the regular card, job 139650 on the SFF card.

`test_gemm_tc` [1], each case vs a CPU double GEMM on the same bf16-rounded inputs and vs
`cublasGemmEx` (bf16 in, fp32 compute), tolerance 1e-5:

| Cases | Result |
| --- | --- |
| qkv (640 × 512, beta 0), o_proj (512 × 512, beta 1), gate_up (4096 × 512, beta 0), down (512 × 2048, beta 1) at W = 1 and 16 (M = 50, 800), automatic split-K and no split | pass |
| uneven split (M = 50, N = K = 512, 3 splits) | pass |
| M ∈ {1, 17, 63, 65, 129} × (N, K) ∈ {(72, 8), (136, 72)} × beta ∈ {0, 1}; M = 33, N = 136, K = 520, beta 1 | pass |

`bench_cw` [1], vs PyTorch (velocity of one call, a stacked call of W = d steps on the true
trajectory, and the sampler's final actions):

| | velocity max_rel | stacked W = d | actions |
| --- | --- | --- | --- |
| fp32, cuBLAS | 3.6e-6 | 3.4e-6 | 1.0e-6 |
| fp32, own | 2.4e-6 | 2.1e-6 | 1.1e-6 |
| bf16, cuBLAS | 1.06e-2 | 1.06e-2 | 4.3e-3 |
| bf16, own | 1.03e-2 | 1.22e-2 | 3.5e-3 |

## 13. Timing setup

- `euler01`, 2026-12-03, job 139662: `sbatch --gres=gpu:rtx4000ada:2 scripts/run_cw.sh`. The job got
  GPU 0 = regular RTX 4000 Ada, GPU 1 = SFF; the script set `CUDA_VISIBLE_DEVICES` to the regular
  one (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, so CUDA and `nvidia-smi` agree on the numbering), and every
  program printed the regular card. CUDA 13.0, `-O3 -arch=sm_89`.
- `bench_cw` [2] whole call: 4 configurations × {graph, eager} × W = 1..16 = 128 variants. Each
  sample is the average of 20 back-to-back calls (`timing.cuh` `sample_us`); 7 samples per variant,
  all variants interleaved (A B C … A B C …) so drift hits all of them alike; the median is reported.
  One warm-up call per variant first. Graph = one `cudaGraphLaunch` of the captured `forward`;
  eager = the ~100 kernel launches of `forward` one by one.
- `bench_cw` [3] per part: each kind of kernel captured into its own graph (all 8 layers), same
  method, graph mode only. Each part is replayed 20 times in a row, so its weights stay in the
  40 MiB L2 (largest: gate_up, 8 × 4 MiB = 32 MiB bf16); in the full call the 57 MiB of layer weights
  do not fit. The parts therefore sum to less than the call (bf16 cuBLAS: 82% at W = 1, 94–95% at
  W = 8–16).
- `test_gemm_tc` [2]: one GEMM at a time, `time_us` (average of ≥ 200 back-to-back launches), with
  the weights cycled through enough copies (≥ 160 MiB) that they come from DRAM, as in the model.
  Inputs M = 50·W rows.
- c(W) = t(W) / t(1) within the same configuration. Best-case Picard ceiling d / (R·c(W)) with
  R = max(2, ⌈d / W⌉) (Phase 1's definition: at least two rounds, one per window).

## 14. Full tables (job 139662)

### Whole call, µs (median of 7)

| W | fp32 cuBLAS g | fp32 own g | bf16 cuBLAS g | bf16 own g | fp32 cuBLAS e | fp32 own e | bf16 cuBLAS e | bf16 own e |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 821.2 | 2726.2 | **529.1** | 620.9 | 996.6 | 2372.8 | 633.9 | 677.7 |
| 2 | 1085.8 | 3655.3 | **596.4** | 749.3 | 1289.6 | 3709.6 | 696.8 | 783.0 |
| 3 | 1445.1 | 5282.0 | **726.1** | 996.0 | 1538.4 | 5351.5 | 794.5 | 1058.5 |
| 4 | 1922.1 | 6342.0 | **786.1** | 1121.1 | 1953.1 | 6406.4 | 849.7 | 1183.7 |
| 5 | 2127.8 | 7712.0 | **887.6** | 1251.7 | 2173.1 | 7796.3 | 950.6 | 1313.2 |
| 6 | 2650.1 | 9043.7 | **1006.5** | 1436.0 | 2670.0 | 9124.8 | 1055.7 | 1498.0 |
| 7 | 2816.7 | 10430.7 | **1118.1** | 1631.5 | 2854.2 | 10498.0 | 1156.0 | 1688.8 |
| 8 | 3321.1 | 11758.4 | **1298.2** | 1855.9 | 3352.0 | 11827.2 | 1338.3 | 1908.9 |
| 9 | 3642.1 | 13547.4 | **1318.4** | 1980.3 | 3693.4 | 13618.9 | 1364.7 | 2029.5 |
| 10 | 3979.3 | 14943.6 | **1494.7** | 2187.8 | 4019.8 | 15005.9 | 1531.0 | 2233.7 |
| 11 | 4085.9 | 16287.6 | **1572.8** | 2337.3 | 4105.8 | 16351.4 | 1614.6 | 2373.9 |
| 12 | 4707.8 | 17601.5 | **1660.6** | 2681.5 | 4741.2 | 17661.8 | 1709.1 | 2716.7 |
| 13 | 5394.7 | 18940.1 | **1780.8** | 2843.8 | 5394.7 | 19020.6 | 1827.1 | 2874.8 |
| 14 | 5651.3 | 20327.5 | **1932.1** | 3001.9 | 5665.1 | 20376.1 | 1965.5 | 3040.9 |
| 15 | 6004.8 | 21687.9 | **2122.9** | 3221.8 | 6026.0 | 21742.5 | 2175.0 | 3254.4 |
| 16 | 6522.1 | 22983.7 | **2268.0** | 3433.5 | 6541.0 | 23026.9 | 2298.7 | 3476.8 |

g = graph, e = eager. Largest spread (max − min) / median over all variants: 12%.

### c(W) and the best-case ceiling

| W | R | c bf16 cuBLAS g | c bf16 own g | c fp32 cuBLAS g | c fp32 own g | c bf16 cuBLAS e | ceiling bf16 cuBLAS g | ceiling bf16 own g | ceiling fp32 cuBLAS g | own / cuBLAS, bf16 g |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00x | 1.00x | 1.00x | 1.17 |
| 2 | 5 | 1.13 | 1.21 | 1.32 | 1.34 | 1.10 | 1.77x | 1.66x | 1.51x | 1.26 |
| 3 | 4 | 1.37 | 1.60 | 1.76 | 1.94 | 1.25 | 1.82x | 1.56x | 1.42x | 1.37 |
| 4 | 3 | 1.49 | 1.81 | 2.34 | 2.33 | 1.34 | 2.24x | 1.85x | 1.42x | 1.43 |
| 5 | 2 | 1.68 | 2.02 | 2.59 | 2.83 | 1.50 | **2.98x** | 2.48x | 1.93x | 1.41 |
| 6 | 2 | 1.90 | 2.31 | 3.23 | 3.32 | 1.67 | 2.63x | 2.16x | 1.55x | 1.43 |
| 8 | 2 | 2.45 | 2.99 | 4.04 | 4.31 | 2.11 | 2.04x | 1.67x | 1.24x | 1.43 |
| 10 | 2 | 2.83 | 3.52 | 4.85 | 5.48 | 2.42 | 1.77x | 1.42x | 1.03x | 1.46 |
| 12 | 2 | 3.14 | 4.32 | 5.73 | 6.46 | 2.70 | 1.59x | 1.16x | 0.87x | 1.61 |
| 16 | 2 | 4.29 | 5.53 | 7.94 | 8.43 | 3.63 | 1.17x | 0.90x | 0.63x | 1.51 |

(Every W in `results/phase4/cw/cw_139662_calls.csv` and the log.)

### Per part, bf16, graph, µs per call (8 layers)

| W | embed | norm | qkv | rope | attn | convert | o_proj | gate_up | geglu | down | out | 4 GEMMs | sum | call |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cuBLAS 1 | 32.3 | 29.1 | 43.4 | 11.6 | 118.4 | 8.4 | 43.7 | 64.6 | 16.7 | 57.0 | 11.3 | 208.6 | 436.5 | 529.1 |
| cuBLAS 2 | 45.9 | 31.5 | 39.5 | 13.3 | 162.8 | 9.5 | 61.2 | 105.4 | 23.3 | 84.2 | 10.4 | 290.3 | 587.1 | 596.4 |
| cuBLAS 4 | 54.6 | 30.4 | 41.9 | 15.0 | 248.4 | 11.3 | 38.9 | 165.1 | 33.3 | 105.6 | 9.6 | 351.5 | 754.1 | 786.1 |
| cuBLAS 8 | 123.4 | 45.5 | 55.3 | 20.8 | 431.5 | 14.8 | 54.4 | 252.0 | 60.8 | 155.3 | 11.9 | 517.1 | 1225.7 | 1298.2 |
| cuBLAS 16 | 149.6 | 69.0 | 96.5 | 34.7 | 811.6 | 21.9 | 104.4 | 454.2 | 118.6 | 275.9 | 16.1 | 931.0 | 2152.3 | 2268.0 |
| own 1 | 74.1 | 28.3 | 42.4 | 11.3 | 115.0 | 8.1 | 34.6 | 101.2 | 15.5 | 58.7 | 15.8 | 236.9 | 505.1 | 620.9 |
| own 2 | 110.3 | 29.2 | 54.2 | 12.2 | 149.5 | 8.8 | 41.6 | 147.2 | 21.6 | 88.7 | 15.8 | 331.7 | 679.1 | 749.3 |
| own 4 | 175.3 | 29.9 | 71.2 | 14.7 | 242.8 | 11.1 | 56.1 | 263.2 | 33.5 | 144.0 | 15.4 | 534.5 | 1057.3 | 1121.1 |
| own 8 | 320.2 | 45.9 | 100.0 | 21.0 | 436.5 | 15.0 | 85.2 | 445.6 | 60.4 | 266.8 | 20.9 | 897.5 | 1817.5 | 1855.9 |
| own 16 | 649.2 | 67.8 | 150.9 | 33.9 | 736.6 | 19.5 | 157.4 | 818.5 | 116.1 | 535.6 | 29.0 | 1662.4 | 3314.6 | 3433.5 |

fp32 (cuBLAS / own) per part and every W: `results/phase4/cw/cw_139662_parts.csv`. fp32 cuBLAS at
W = 1 → 16: gate_up 276 → 2324 µs, down 154 → 1276, attn 144 → 886, qkv 84 → 512, o_proj 83 → 401.

### Each model GEMM alone (`test_gemm_tc` [2], weights from DRAM), µs

| W (M) | qkv own | qkv cuBLAS | o_proj own | o_proj cuBLAS | gate_up own | gate_up cuBLAS | down own | down cuBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 (50) | 7.94 | 6.79 | 6.04 | 9.24 | 20.62 | 15.92 | 12.20 | 12.41 |
| 2 (100) | 8.47 | 5.25 | 6.25 | 7.41 | 19.59 | 16.88 | 14.23 | 13.94 |
| 4 (200) | 10.31 | 5.91 | 8.24 | 5.48 | 34.60 | 22.09 | 20.51 | 14.51 |
| 8 (400) | 13.56 | 7.51 | 11.12 | 7.45 | 60.67 | 33.51 | 33.83 | 20.71 |
| 10 (500) | 18.57 | 8.28 | 11.44 | 7.75 | 66.71 | 34.20 | 35.03 | 19.45 |
| 12 (600) | 17.68 | 11.54 | 16.06 | 8.73 | 85.57 | 45.13 | 52.43 | 23.55 |
| 15 (750) | 18.60 | 11.82 | 19.19 | 16.78 | 101.66 | 48.09 | 58.12 | 28.47 |
| 16 (800) | 18.60 | 11.95 | 19.79 | 11.94 | 108.48 | 58.25 | 66.16 | 33.24 |

Splits chosen by our launcher (W = 1 / 4 / 8 / 16): qkv 8 / 3 / 2 / 1, o_proj 8 / 3 / 2 / 1,
gate_up 2 / 1 / 1 / 1, down 12 / 3 / 2 / 1. Our best rates: 303 GB/s (gate_up W = 2), 33 TFLOP/s
(down W = 11); cuBLAS reaches ~58 TFLOP/s (gate_up W = 16).

## 15. Reading the numbers

**Stacking cost.** In the best configuration (bf16, cuBLAS, graph) each extra stacked step adds
~90 µs for W ≤ 5 and ~116 µs on average up to W = 16: 0.17–0.22 of the 529 µs single call. The
single call is mostly fixed costs (weights read once, launch and small-kernel latency), which
stacking shares; the per-step work (attention, elementwise, the math of the GEMMs) grows with W.

**Picard break-even.** speedup = d / (R·c(W)) ≥ 1 needs R ≤ d / c(W): 8.8 rounds at W = 2 (but a
W = 2 window needs ≥ 5), 5.9 at W = 5, 3.5 at W = 10. Phase 2/3 measured R = 5–8 at usable
tolerances, so plain Picard at d = 10 is at best ~1.2x (W = 5, R = 5) and slower at W = 10.

**Attention.** It is the largest part at W = 1 (118 µs, 15 µs per layer for 50 queries against
178 keys) and grows almost linearly (c(16) = 6.9): each stacked step brings its own queries, keys and
values, and nothing is shared between steps except the prefix's keys and values. It causes 40% of
the growth from W = 1 to 16. Removing that growth entirely would give c(10) ≈ 2.0 (call 1495 µs − 422
µs of attention growth), still a break-even at R = 5.

**GEMMs.** The four layer GEMMs grow from 209 to 931 µs (c(16) = 4.5) while M grows 16x, because the
weights (7.1 MiB per layer) are read once for all W steps. The small ones (qkv, o_proj: 0.5–0.6 MiB of
weights per layer) take only ~5 µs per layer at W = 1, mostly fixed latency, so extra rows are nearly
free (c(16) ≈ 2.2–2.4). gate_up and down are 4–8x larger: at W = 16 their total math, not their
weight reads, sets the time, and they grow to c(16) = 7.0 and 4.8.

**A slow kernel stacks worse.** fp32 with our own tiled GEMM (CUDA cores) runs gate_up at only
~1.6 TFLOP/s at W = 1 (129 µs per GEMM): it is already math-bound there, so it grows almost linearly
(c(16) = 11.5). cuBLAS fp32 runs the same GEMM in 35 µs at W = 1, close to reading its 8 MiB of
weights at DRAM speed (~240 GB/s), and grows less (c(16) = 8.4). c(W) depends on how far from its
limit a kernel is at W = 1: an efficient memory-bound kernel has room to absorb more rows.

**Graphs vs eager.** Graphs remove ~105 µs of launch overhead at W = 1 (bf16 cuBLAS: 634 → 529 µs)
and ~31 µs at W = 16. That lowers t(1) more than t(16), so c(W) is higher with graphs (4.29 vs 3.63
at W = 16), and the best-case ceiling ratio is lower (2.98x vs 3.33x at W = 5), yet graph mode is
faster at every W (best-case Picard 1.78 vs 1.90 ms per chunk). The same trap as Phase 1 §10: judge
by absolute time per chunk, not by c(W) or the ratio alone.

**Our GEMM vs cuBLAS.** At W = 1 the GEMMs are memory-bound; ours reads weights at 105–250 GB/s and
is within 30% of cuBLAS (o_proj 0.65x, down 0.98x, qkv 1.17x, gate_up 1.29x). In the model at W = 1
our four layer GEMMs take 237 µs vs 209 µs (1.13x). From W ≈ 3 the GEMMs become math-bound and
cuBLAS does ~2x our math rate. Likely reasons, not profiled: cuBLAS kernels for sm_89 use larger
tiles per warp, multi-stage `cp.async` pipelines and tuned instruction schedules; ours uses
64 × 64 tiles, a single register prefetch stage, and the WMMA API with a shared-memory fp32
epilogue. Next steps if this mattered: 3-stage `cp.async` pipeline, 128 × 64 tiles with 8 warps,
`mma.sync` + `ldmatrix`, and a tuned split-K rule.

**Split-K steps.** Our rule (≈ 2 blocks per SM) causes visible steps: qkv jumps at W = 9 (13.6 →
17.9 µs) when the split changes, and o_proj at W = 12 (11.5 → 16.1 µs). A per-shape table would
smooth them; the rule was kept simple.

**cuBLAS heuristics are not monotone either.** o_proj (N = K = 512): 9.24 µs at W = 1 but 5.48 µs at
W = 4 (isolated), and in the model 43.7 µs at W = 1 vs 38.9 µs at W = 4; at W = 15 it jumps to
16.8 µs isolated and 137.7 µs in the model (72.5 at W = 14, 104.4 at W = 16). Both benchmarks agree,
so these are cuBLAS's kernel choices for those shapes, not noise. Our o_proj beats cuBLAS's at W = 1
by 1.5x, worth ~9 µs (1.7%) of a sequential call if we used it there alone.

**Not explained: fp32 own graph at W = 1.** 2726 µs with a graph vs 2373 µs eager (all 7 samples,
min 2682 vs max 2374), while every other W and configuration has graph ≤ eager. The parts sum to
2321 µs. Not investigated further: fp32 with our own GEMMs is not a configuration we would use.

## 16. Reproduce and pitfalls

```bash
# Euler: all CUDA tests, then the sweep (~3 min of timing; ~10 min with a fresh build)
sbatch --gres=gpu:rtx4000ada:2 scripts/run_cw.sh   # → pdvla-cw-<jobid>.out, results/phase4/cw/cw_<jobid>_*.csv
sbatch -w euler04 scripts/run_cw.sh                 # one GPU on a chosen node
# by hand
./build/test_gemm_tc data/small
./build/bench_cw data/small 7 results/phase4/cw/cw_local
```

- **Mixed GPU models on one node.** Euler nodes hold both regular and SFF RTX 4000 Ada cards under the
  same gres name: euler01 gave the regular card on 2026-12-02 and the SFF card on 2026-12-03, and so
  did euler03. Asking for two GPUs and choosing by name in the job (`run_cw.sh`) got the regular card
  at once. `check_gpu.sh` now checks the GPU CUDA will use (the first of `CUDA_VISIBLE_DEVICES`), not
  the first one `nvidia-smi` lists.
- **A wrong card no longer wastes the run.** `run_cw.sh` still builds and runs every correctness test
  on the SFF card (same sm_89 architecture) and skips only the timing.
- **Per-part timing is L2-warm** (§13): use it to rank kernels and see their growth, and the whole
  call for absolute numbers.

Raw outputs: `results/phase4/cw/cw_139662.txt` (full log: all tests, `test_gemm_tc`, `bench_cw`),
`results/phase4/cw/cw_139662_calls.csv`, `results/phase4/cw/cw_139662_parts.csv`.
