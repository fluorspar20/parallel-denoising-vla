# Phase 4 Summary — OpenMP CPU baseline

_Last updated 2026-11-30. Status: OpenMP CPU baseline done on branch `openmp` (scan + reduction,
the required option in `PLAN.md`). The rest of Phase 4 (c(W) sweep, precision) is not part of
this branch._

**In one line:** at our model's size (n = 1600) one CPU core with AVX-512 runs the Picard scan
and reduction in 0.5–3 µs, as fast as or faster than one GPU launch (1.7–2.6 µs), and OpenMP
threads do not help; at a large size (n = 2^20) the GPU is 3–4.5x faster and OpenMP scales up
to 8.7–11x before memory bandwidth stops it. Vectorisation gives 2–8x on one core.

Details, every table and the pitfalls: [deep-dive.md](deep-dive.md). Plan: [openmp-plan.md](openmp-plan.md).

## What was built

`PLAN.md`, Phase 4: *"OpenMP CPU baseline (proposal lists OpenMP/vectorisation as a course topic):
at least the sequential sampler or the scan + reduction on the CPU with OpenMP, compared with the
GPU version."* This is the scan + reduction option: the CPU versions of Picard round steps 3–4,
with the same arguments and results as the GPU kernels.

| File | What |
| --- | --- |
| `cpu/picard_cpu.h` | `scan_steps`, `vector_std`, `step_max_change`: a serial reference and an OpenMP + SIMD version of each |
| `cpu/test_picard_cpu.cpp` | Checks (vs PyTorch, CPU double, the exported Picard rounds, NaN, OpenMP == serial at every thread count), then timing |
| `cuda/host_data.h` | `Dataset`, `HostTensor`, `compare` moved out of `common.cuh` (no CUDA includes), so g++ can use them; `common.cuh` includes it |
| `Makefile` (`make cpu`, `make cpu-vecreport`) | SIMD build, scalar build (`-DPICARD_NO_SIMD -fno-tree-vectorize`), compiler vectorisation report |
| `scripts/run_cpu.sh` | Euler job: node info, both builds, vectorisation report, both test runs |
| `results/phase4/` | Raw outputs of the runs below |

## Correctness (all passing on Euler)

- Scan rebuilds PyTorch's trajectory to ≤ 1.3e-7; the max change reproduces every round of the
  exported Picard runs (W = 2, 5, 10) exactly; a NaN gives err = +inf (never converged).
- OpenMP equals serial at every thread count (1, 2, 4, 8, 16): bitwise for the max change.
- Both builds (SIMD and scalar): **ALL PASS** (job 135434).
- The `host_data.h` split does not change the CUDA code: all 16 CUDA tests rebuilt and **ALL PASS**
  on the regular RTX 4000 Ada (job 135435, 551 checks, 0 failures).

## Setup

Euler `euler01`, 2026-11-30: AMD EPYC 9254 (2 × 24 cores, AVX-512, 256 MB L3), 16 cores allocated,
GCC 14.3.1, `OMP_PROC_BIND=close OMP_PLACES=cores`; the GPU numbers come from the RTX 4000 Ada in
the same node (`test_scan`, `test_converge`). CPU: median of 7 repeats; GPU: average of 200 launches.
Commands: `sbatch scripts/run_cpu.sh` (job 135434) and `EXPECT_GPU= sbatch scripts/run_tests.sh` (job 135435).

## Result 1: our model's size (n = 1600) — the CPU keeps up with one GPU launch

Best CPU time over all thread counts (threads in brackets) vs the GPU kernel:

| | CPU best | GPU | faster |
| --- | --- | --- | --- |
| scan W = 1 | 0.52 µs (1) | 1.70 µs | CPU 3.3x |
| scan W = 5 | 0.95 µs (4) | 1.71 µs | CPU 1.8x |
| scan W = 10 | 1.70 µs (2) | 1.96 µs | ~equal |
| scan W = 16 | 2.83 µs (2) | 1.82 µs | GPU 1.6x |
| max change W = 5 | 0.88 µs (1) | 2.60 µs | CPU 3.0x |
| max change W = 16 | 1.37 µs (4) | 2.61 µs | CPU 1.9x |
| `vector_std` | 1.03 µs (1) | 2.31 µs | CPU 2.2x |

- At this size the GPU kernel's time is its fixed launch cost (flat at 1.7–2.6 µs for any W), and the
  work fits in one CPU core's caches. **More threads hurt**: 8–16 threads are 2–6x slower than 1–4,
  because starting and joining the threads costs more than the work.
- This does **not** mean the sampler should run these steps on the CPU: the velocities are on the
  GPU, and copying them over and syncing would cost more than the kernel. And the whole update is
  ≤ 2% of a Picard round (one network call ≥ 535 µs, Phase 3). It is the CPU side of the Phase 3
  finding that these small kernels are overhead-bound, not compute-bound.

## Result 2: large size (n = 2^20) — the GPU wins once there is real work

| | CPU, 16 threads | GPU | GPU faster |
| --- | --- | --- | --- |
| scan W = 4 | 82 µs | 18 µs | 4.5x |
| scan W = 16 | 1227 µs | 452 µs | 2.7x |
| scan W = 32 | 3484 µs | 883 µs | 3.9x |

At W = 4 both run largely from cache (~36 MB: CPU L3 256 MB, GPU L2 48 MB), so their GB/s are
cache figures; W = 32 (~260 MB) is the memory-bound comparison.

## Result 3: OpenMP scaling (large n, 1 → 16 threads)

| | speedup at 16 threads | stops improving at |
| --- | --- | --- |
| scan W = 4 (cache-resident) | 8.7x | still improving at 16 |
| max change W = 4 (cache-resident) | 11x | ~8 threads |
| scan W = 32 (memory-bound) | 4.6x | ~8 threads |
| max change W = 32 (memory-bound) | 2.5x | ~8 threads |

Cache-resident work keeps scaling; memory-bound work stops at ~8 threads because memory bandwidth,
not the core count, is the limit.

## Result 4: vectorisation

GCC vectorised every OpenMP kernel loop with 512-bit AVX-512 vectors (report in `results/phase4/`).

| | 1 thread: scalar → SIMD | 16 threads: scalar → SIMD |
| --- | --- | --- |
| max change W = 16, n = 1600 | 16.37 → 2.00 µs, **8.2x** | |
| scan W = 16, n = 1600 | 13.19 → 3.11 µs, **4.2x** | |
| max change W = 32, n = 2^20 | 32760 → 6148 µs, **5.3x** | 3916 → 2450 µs, 1.6x |
| scan W = 32, n = 2^20 | 32277 → 16179 µs, **2.0x** | 4330 → 3484 µs, 1.2x |

SIMD pays off while a core is compute-bound and fades once all threads wait on memory.
**Loop order matters more:** the column-by-column serial scan takes 92 ms at W = 16, n = 2^20; the same
scalar code with steps outer and columns inner (unit stride) takes 13.7 ms, **6.7x** from loop order alone.

## Conclusions

1. The Picard scan and reduction are tiny at our size: one CPU core with SIMD does them in about the
   time of one GPU launch, and OpenMP threads cannot help. On the GPU they are overhead, not work,
   which is why Phase 3 fuses them into one kernel.
2. With enough data, the textbook picture holds: the GPU is 3–4.5x faster, OpenMP scales until memory
   bandwidth saturates (~8 threads), and SIMD helps most when a core is not waiting on memory.

## Open

- CPU and GPU jobs ran at the same time on `euler01`; a few 8-thread readings at n = 1600 are outliers
  (e.g. scan W = 16: 12.9 µs), likely from that. A rerun on an idle node would confirm them.
- Optional in `PLAN.md`, not done: the full sequential sampler on the CPU (end-to-end CPU latency).
