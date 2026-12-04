# Phase 4 Summary — c(W) sweep, own tensor-core GEMM, OpenMP CPU baseline

_Last updated 2026-12-03. Status: every non-optional Phase 4 item in `PLAN.md` is done.
Part 1: c(W) sweep and our own bf16 tensor-core GEMM (job 139662). Part 2: OpenMP CPU baseline,
scan + reduction (whole-node job 138363). Not done (optional): fused attention/norm kernels, the
full sampler on the CPU._

Details, every table and the pitfalls: [deep-dive.md](deep-dive.md).

## Part 1: c(W) sweep and our own tensor-core GEMM

**In one line:** stacking W denoising steps into one call costs c(W) = 1.13 (W = 2), 1.68 (W = 5),
2.83 (W = 10) and 4.29 (W = 16) times a single call in our best configuration (bf16, cuBLAS, CUDA
Graphs): each extra step costs ~0.2 of a call. Attention causes 40% of that growth, the four layer
GEMMs 42% together. Our own bf16 tensor-core GEMM is correct and within 13% of cuBLAS at W = 1 in the
model, but 1.4–2x slower once W ≥ 3, so cuBLAS stays the GEMM of record; bf16 stays the precision.

### What was built

| File | What |
| --- | --- |
| `cuda/kernels/gemm_tc.cuh` | Our bf16 tensor-core GEMM (WMMA 16×16×16, fp32 accumulation): 64×64 tile per block of 4 warps, 32-wide K steps through shared memory with the next tile prefetched into registers, split-K with `atomicAdd` when M is small, `C = A·B + beta·C` for the residual adds |
| `cuda/kernels/gemm.cuh` | Phase 1's fp32 tiled GEMM gained `beta` (residual adds), so the whole model can run on our own GEMMs |
| `cuda/model/model.cuh` | `m.gemm_impl` (`CuBLAS` default / `Own`: tiled fp32 GEMM + `gemm_tc` for the bf16 layer GEMMs); `forward(..., parts)` runs only the chosen kinds of kernel, for per-kernel timing. The default call is unchanged |
| `cuda/tests/test_gemm_tc.cu` | Checks `gemm_tc` vs a CPU double GEMM and vs cuBLAS (1e-5): the 4 model GEMMs at W = 1 and 16, split-K on/off, uneven splits, awkward M/N/K, beta 0/1; then times each model GEMM vs cuBLAS, W = 1..16, weights from DRAM |
| `cuda/tests/bench_cw.cu` | Checks 4 configurations ({fp32, bf16} × {cuBLAS, own}) vs PyTorch, then times the whole call (×{graph, eager}) and each kind of kernel, W = 1..16 → `results/phase4/cw/*.csv` |
| `scripts/run_cw.sh` | Euler job: every CUDA test (stops at the first failure), then `bench_cw`. Picks the regular RTX 4000 Ada when given two GPUs; on the SFF card it runs the tests and skips the timing |

### Correctness

All 16 CUDA test programs **ALL PASS** with the new code (job 139662; also job 139650 on the SFF
card), including `test_gemm_tc` (every case ≤ 1e-5 vs CPU double and vs cuBLAS). `bench_cw` [1]: all
4 configurations match PyTorch (fp32 ≤ 3.6e-6, bf16 ≤ 1.2e-2 relative, the usual bf16 level).

### Setup

Euler `euler01`, 2026-12-03, job 139662, regular RTX 4000 Ada (48 SMs, L2 40 MiB, CUDA 13.0); the
job asked for two GPUs, got one regular and one SFF card, and used the regular one.
Command: `sbatch --gres=gpu:rtx4000ada:2 scripts/run_cw.sh`. Model: `data/small` (8 layers, width
512, MLP 2048, 8 heads, horizon 50, prefix 128; 57 MiB of bf16 layer weights). Whole calls: median
of 7 samples, each the average of 20 back-to-back calls, all 128 variants interleaved; largest
spread (max − min) / median 12%.

### Result 1: c(W) — the cost of stacking

| W | 1 | 2 | 3 | 4 | 5 | 8 | 10 | 12 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **bf16, cuBLAS, graph: µs** | **529** | 596 | 726 | 786 | 888 | 1298 | 1495 | 1661 | 2268 |
| **bf16, cuBLAS, graph: c(W)** | **1.00** | **1.13** | **1.37** | **1.49** | **1.68** | **2.45** | **2.83** | **3.14** | **4.29** |
| bf16, own GEMM, graph: c(W) | 1.00 | 1.21 | 1.60 | 1.81 | 2.02 | 2.99 | 3.52 | 4.32 | 5.53 |
| fp32, cuBLAS, graph: c(W) | 1.00 | 1.32 | 1.76 | 2.34 | 2.59 | 4.04 | 4.85 | 5.73 | 7.94 |
| bf16, cuBLAS, eager: c(W) | 1.00 | 1.10 | 1.25 | 1.34 | 1.50 | 2.11 | 2.42 | 2.70 | 3.63 |

- It reproduces Phase 1: 529 µs per call = 5.29 ms per action chunk, c(5) = 1.68 (Phase 1: 1.70).
- Each extra stacked step adds ~90 µs (W 1→5) to ~116 µs (W 1→16): **0.17–0.22 of a whole call**.
- **What it means for Picard** (speedup = d / (R·c(W)), d = 10): Picard breaks even at
  R = d / c(W) rounds: **5.9 rounds at W = 5, 3.5 at W = 10**. With the R = 5–8 that Phase 2/3
  measured, the best is 10 / (5 · 1.68) = 1.19x at W = 5, the same as Phase 2's prediction
  (≤ ~1.2–1.3x). The best case Phase 1 defined (R = 2, W = 5) is 2.98x (1.78 ms per chunk).

### Result 2: where the growth comes from (per kind of kernel)

bf16, cuBLAS, graph; each kind of kernel timed on its own over all 8 layers:

| part | W = 1 µs | W = 16 µs | c(16) | share of the call W = 1 → 16 | share of the growth |
| --- | --- | --- | --- | --- | --- |
| attention | 118 | 812 | 6.86 | 22% → 36% | **40%** |
| gate_up GEMM | 65 | 454 | 7.04 | 12% → 20% | 23% |
| down GEMM | 57 | 276 | 4.84 | 11% → 12% | 13% |
| embed (time/action in-projection) | 32 | 150 | 4.64 | 6% → 7% | 7% |
| geglu | 17 | 119 | 7.08 | 3% → 5% | 6% |
| o_proj GEMM | 44 | 104 | 2.39 | 8% → 5% | 4% |
| qkv GEMM | 43 | 97 | 2.22 | 8% → 4% | 3% |
| norm, rope, convert, out | 60 | 142 | 1.4–3.0 | 11% → 7% | 5% |
| (four layer GEMMs together) | 209 | 931 | 4.46 | 39% → 41% | 42% |

- **Attention grows the most.** Its work is per stacked step, with no weights to share, so it grows
  almost linearly (c(16) = 6.9); it is already the largest part at W = 1 and is 36% of the call at
  W = 16. Alone it causes as much growth as all four layer GEMMs together.
- **The GEMMs grow less than W**, because the weights are read once for all W steps: qkv and o_proj
  are small and barely grow (c(16) ≈ 2.2–2.4); gate_up and down are 4–8x larger, so their math
  becomes the limit sooner and they grow more.
- **No single kernel rescues plain Picard at d = 10:** even if attention cost nothing extra when
  stacked, c(10) would be ~2.0 (1495 − 422 µs = 1072 µs), and R = 5 rounds would only break even
  (10 / (5 · 2.03) = 0.99x). Fused attention (optional in `PLAN.md`, not done) is still the largest
  single lever on c(W).
- Caveat: a part timed alone is replayed 20 times in a row, so its weights stay in the 40 MiB L2
  (one part's weights ≤ 32 MiB; the whole model's 57 MiB do not fit). The parts add up to 82% of
  the call at W = 1 and 95% at W = 16; the per-part numbers are slightly optimistic, mostly for the
  GEMMs at small W.

### Result 3: CUDA Graphs — lower absolute time, higher c(W)

| bf16, cuBLAS | W = 1 | W = 5 | W = 16 |
| --- | --- | --- | --- |
| graph | 529 µs | 888 µs | 2268 µs |
| eager (~100 launches) | 634 µs | 951 µs | 2299 µs |
| graphs save | 105 µs (20%) | 63 µs (7%) | 31 µs (1%) |

Launch overhead is a fixed cost per call, so graphs help most at small W. That makes eager mode look
*better* at stacking (c(16) 3.63 vs 4.29; best-case ceiling at W = 5 3.33x vs 2.98x) while being
slower at every W (best-case Picard 1.90 vs 1.78 ms per chunk). A lower ratio is not a faster sampler;
compare absolute times.

### Result 4: our tensor-core GEMM vs cuBLAS

Each model GEMM alone, weights from DRAM (`test_gemm_tc`), µs, own / cuBLAS:

| GEMM (N × K) | W = 1 (M = 50) | W = 4 (M = 200) | W = 16 (M = 800) |
| --- | --- | --- | --- |
| qkv (640 × 512) | 7.94 / 6.79 = 1.17 | 10.31 / 5.91 = 1.74 | 18.60 / 11.95 = 1.56 |
| o_proj (512 × 512) | 6.04 / 9.24 = **0.65** | 8.24 / 5.48 = 1.50 | 19.79 / 11.94 = 1.66 |
| gate_up (4096 × 512) | 20.62 / 15.92 = 1.29 | 34.60 / 22.09 = 1.57 | 108.48 / 58.25 = 1.86 |
| down (512 × 2048) | 12.20 / 12.41 = **0.98** | 20.51 / 14.51 = 1.41 | 66.16 / 33.24 = 1.99 |

In the model (bf16, graph), the four layer GEMMs take 237 vs 209 µs at W = 1 (**1.13x**) and 1662 vs
931 µs at W = 16 (1.79x); the whole call is 1.17x slower at W = 1 and 1.51x at W = 16. (The "own"
configuration also runs Phase 1's fp32 tiled GEMM for the embedding and output projections, which
adds ~45 µs at W = 1 and ~510 µs at W = 16; the layer GEMMs are the fair comparison.)

- **At W = 1 a GEMM is mostly reading its weights** (50 rows of activations); ours reads them at
  105–250 GB/s and is within 30% of cuBLAS: equal for down, faster for o_proj, where cuBLAS's W = 1
  choice (9.2 µs) is slower than its own W = 4 time (5.5 µs).
- **As W grows the GEMM becomes math-bound** and cuBLAS does about twice the math per second (gate_up
  W = 16: cuBLAS ~58 TFLOP/s, ours ~31). Likely reasons (not profiled): cuBLAS uses larger tiles,
  several stages of asynchronous copies and hand-tuned instruction scheduling; ours has 64 × 64 tiles,
  one prefetch stage and the portable WMMA API. Our split-K choice is a simple rule, not tuned: the
  steps at W = 9 and W = 12 in qkv and o_proj follow its choices.
- **fp32:** Phase 1's own tiled GEMM (CUDA cores, no tensor cores) is 3.3–4.0x slower than cuBLAS at
  every W.

### Decisions this supports

- **GEMM of record: cuBLAS.** It is faster at every W in the whole call (1.17x at W = 1, up to 1.6x
  at larger W). Our tensor-core GEMM shows the technique and matches cuBLAS where the sequential baseline
  runs (W = 1), but would need a multi-stage pipeline and tuning to compete for stacked calls.
- **Main precision: bf16 weights and inputs with fp32 accumulation.** It is 1.55x faster than fp32
  at W = 1 (529 vs 821 µs) and 2.9x at W = 16, and it stacks better (c(16) 4.29 vs 7.94), so the
  best-case Picard ceiling rises from 1.93x to 2.98x. The accuracy cost is known from Phase 1
  (~1e-2 in velocity).

### Conclusions (c(W))

1. Stacking is cheap but not free: each extra step costs ~0.2 of a call. Picard at d = 10 must
   converge in ≤ 3.5 rounds at W = 10 (≤ 5.9 at W = 5) just to break even; Phase 2/3's R = 5–8 does not.
2. Attention is the largest and fastest-growing kernel; the GEMMs stack well because their weights
   are shared across the W steps.
3. cuBLAS and bf16 are the right defaults. Graphs always help in absolute time, even though they
   raise c(W).

---

## Part 2: OpenMP CPU baseline

**In one line:** at our model's size (n = 1600) one CPU core with AVX-512 runs the Picard scan and
reduction in 0.5–2.5 µs, mostly faster than one GPU launch (2.0–2.7 µs), and more than 4 threads
make it slower; at a large size (n = 2^20) the GPU is 1.65–2.2x faster than all 48 cores, except
where the data fits in the CPU's 256 MB L3 but not the GPU's 40 MiB L2. OpenMP scales 4.7–16x on
48 cores, one thread per core is best (SMT does not help), and SIMD gives 2–8x on one core.

### What was built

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
| `scripts/run_cpu.sh` | Euler job, CPU only: node info, CPU placement, both builds, vectorisation report, both test runs |
| `scripts/run_cpu_gpu.sh` | Euler job, CPU and GPU in one job: (A) one thread per core, SIMD and scalar; (B) two threads per core (SMT); (C) GPU `test_scan` / `test_converge` after the CPU runs |
| `scripts/cpu_placement.sh` | Prints which CPUs the job got and how they map to physical cores, sockets and NUMA nodes |
| `results/phase4/` | Raw outputs of the runs below |

### Correctness (all passing on Euler)

- Scan rebuilds PyTorch's trajectory to ≤ 1.3e-7; the max change reproduces every round of the
  exported Picard runs (W = 2, 5, 10) exactly; a NaN gives err = +inf (never converged).
- OpenMP equals serial at every thread count (1–48 threads, and 1–96 with SMT): bitwise for the
  max change.
- SIMD build, scalar build, SMT run, GPU `test_scan` and `test_converge`: **ALL PASS** (job 138363;
  also job 135434).
- The `host_data.h` split does not change the CUDA code: all 16 CUDA tests rebuilt and **ALL PASS**
  on the regular RTX 4000 Ada (job 135435, 551 checks, 0 failures).

### Setup

Euler `euler01`, 2026-12-02, job 138363: the **whole node** (`--exclusive`, no other jobs): AMD EPYC
9254, 2 sockets × 24 cores, 2 threads per core (96 logical CPUs), AVX-512, L3 256 MB in 8 groups of
32 MB (6 cores share one). GCC 14.3.1, `OMP_PROC_BIND=close`, `OMP_PLACES=cores` (one thread per
physical core) unless stated. GPU: the regular RTX 4000 Ada in the same node (L2 40 MiB), run after
the CPU runs finished. CPU: median of 7 repeats; GPU: average of 200 launches.
Command: `sbatch --exclusive scripts/run_cpu_gpu.sh`.

**Correction to the first run (job 135434, 2026-11-30).** It asked for `-c 16`, which we reported
as 16 cores. On Euler, `-c` counts logical CPUs: an allocation of that size turned out to be
**8 physical cores × 2 SMT threads**, spread over both sockets (checked with `cpu_placement.sh`; the
first job did not record its own placement). So its "8 → 16 threads" step was SMT, not more cores,
and its "memory-bound work stops at ~8 threads" was the end of the real cores, not of memory
bandwidth. Its numbers stay valid as "8 cores"; the tables below come from the whole-node run.

### Result 5: our model's size (n = 1600) — one CPU core keeps up with one GPU launch

Best CPU time over all thread counts (threads in brackets) vs the GPU kernel:

| | CPU best | GPU | faster |
| --- | --- | --- | --- |
| scan W = 1 | 0.53 µs (1) | 1.98 µs | CPU 3.7x |
| scan W = 5 | 1.02 µs (4) | 1.96 µs | CPU 1.9x |
| scan W = 10 | 1.68 µs (2) | 2.08 µs | CPU 1.2x |
| scan W = 16 | 2.43 µs (2) | 1.96 µs | GPU 1.2x |
| max change W = 5 | 0.94 µs (1) | 2.67 µs | CPU 2.8x |
| max change W = 16 | 1.34 µs (4) | 2.67 µs | CPU 2.0x |
| `vector_std` | 1.02 µs (1) | 2.37 µs | CPU 2.3x |

- At this size the GPU kernel's time is its fixed launch cost (flat at 2.0–2.7 µs for any W), and
  the work fits in one core's caches. **More than 4 threads hurt**: the cost of starting and joining
  the threads grows with how far apart they are. Max change W = 1 takes 0.5 µs on 1 thread, 3.2 µs on
  8, 6.6 µs on 16 and 34 µs on 48 threads. Eight threads on 4 cores (SMT, one L3 group) take
  1.0–1.5 µs; eight threads on 8 cores (two L3 groups) take 2.1–3.2 µs. So the cost grows with how
  far apart the threads are, not only with how many there are.
- This does **not** mean the sampler should run these steps on the CPU: the velocities are on the
  GPU, and copying them over and syncing would cost more than the kernel. And the whole update is
  ≤ 2% of a Picard round (one network call ≥ 535 µs, Phase 3). It is the CPU side of the Phase 3
  finding that these small kernels are overhead-bound, not compute-bound.

### Result 6: large size (n = 2^20) — the GPU wins by 1.65–2.2x, except from cache

| | data | CPU, best (threads) | CPU, 8 cores | GPU | faster |
| --- | --- | --- | --- | --- | --- |
| scan W = 4 | 38 MB | 42.5 µs (32) | 82.6 µs | 19.1 µs | GPU 2.2x |
| scan W = 16 | 138 MB | 418 µs (48) | 1406 µs | 454 µs | CPU 1.09x |
| scan W = 32 | 273 MB | 1457 µs (48) | 4110 µs | 884 µs | GPU 1.65x |

- W = 4 fits in both caches (GPU L2 40 MiB, CPU L3 256 MB): both report cache bandwidth (GPU
  1974 GB/s, CPU 888 GB/s).
- W = 16 fits in the CPU's L3 (all 8 groups together, i.e. with threads on every group) but not in
  the GPU's L2: the GPU streams from DRAM at 305 GB/s, the CPU reaches 331 GB/s and wins slightly.
  This happens because the benchmark repeats the call on the same buffers; it is a cache effect, not
  a faster CPU.
- W = 32 is larger than both caches: GPU 308 GB/s, CPU 187 GB/s, GPU 1.65x faster.
- Against 8 cores (the first run's allocation) the GPU is 3.1–4.6x faster; the first run's
  "GPU 3–4.5x faster" holds for 8 cores, not for the CPU.

### Result 7: OpenMP scaling (large n, 1 → 48 cores, one thread per core)

| | 1 → 8 cores | 1 → 48 cores (best) | where it stops |
| --- | --- | --- | --- |
| scan W = 4 (cache) | 7.4x | 14.3x (32 threads, 888 GB/s) | 32 threads; 48 is slower |
| max change W = 4 (cache) | 9.1x | 13.2x (32 threads, 963 GB/s) | 32 threads; 48 is slower |
| scan W = 16 (fits in L3) | 4.8x | 16.1x (48, 331 GB/s) | still improving at 48 |
| max change W = 16 (fits in L3) | 2.6x | 9.4x (48, 457 GB/s) | still improving at 48 |
| scan W = 32 (DRAM) | 3.7x | 10.4x (48, 187 GB/s) | still improving at 48 |
| max change W = 32 (DRAM) | 2.1x | 4.7x (48, 215 GB/s) | flat from 32 threads |

- Work that fits in cache scales until the thread start-up cost (Result 5) catches up with it.
- Memory-bound work does not stop at a fixed core count: it scales when new cores bring more L3 and
  more memory paths. The pure DRAM case (max change W = 32) is flat from 2 to 4 threads (one L3
  group, 71–73 GB/s), reaches 97 GB/s on 8 cores and 190 GB/s on 16, and saturates at ~215 GB/s
  from 32 threads.

### Result 8: SMT (two threads per core) does not help

Same cores, one thread vs two threads per core (`OMP_PLACES=threads`):

| | 8 cores: 8 → 16 threads | 48 cores: 48 → 96 threads |
| --- | --- | --- |
| scan W = 16, n = 2^20 | 7% slower | 13% slower |
| scan W = 32, n = 2^20 | 11% faster | 6% slower |
| max change W = 16, n = 2^20 | same | 16% slower |
| max change W = 32, n = 2^20 | same | 4% faster |
| max change W = 4, n = 2^20 | 6% faster | 2.5x slower |

SMT only helps a core that cannot keep its own memory requests going (one core: scan W = 16/32 is
29–35% faster with 2 threads); once many cores share the memory system, the second thread only adds
start-up and contention cost. Use one thread per core (`OMP_PLACES=cores`).

### Result 9: vectorisation

GCC vectorised every OpenMP kernel loop with 512-bit AVX-512 vectors (report in `results/phase4/`).

| | 1 thread: scalar → SIMD | 48 threads: scalar → SIMD |
| --- | --- | --- |
| max change W = 16, n = 1600 | 16.10 → 2.04 µs, **7.9x** | |
| scan W = 16, n = 1600 | 13.22 → 2.92 µs, **4.5x** | |
| max change W = 32, n = 2^20 | 31583 → 5841 µs, **5.4x** | 1913 → 1246 µs, 1.5x |
| scan W = 32, n = 2^20 | 31697 → 15124 µs, **2.1x** | 2087 → 1457 µs, 1.4x |

SIMD pays off while a core is compute-bound and fades once all cores wait on memory.
**Loop order matters more:** the column-by-column serial scan takes 92 ms at W = 16, n = 2^20; the
same scalar code with steps outer and columns inner (unit stride) takes 13.7 ms, **6.7x** from loop
order alone.

### Conclusions (OpenMP)

1. The Picard scan and reduction are tiny at our size: one CPU core with SIMD does them in about the
   time of one GPU launch, and more than 4 threads only add cost. On the GPU they are overhead, not
   work, which is why Phase 3 fuses them into one kernel.
2. With enough data the GPU is 1.65–2.2x faster than the whole 48-core CPU (3–4.6x faster than 8
   cores), unless the data fits in the CPU's much larger L3 but not the GPU's L2.
3. OpenMP scales 4.7–16x on 48 cores; memory-bound work scales with the L3 groups and memory paths
   it gets, not up to a fixed core count. One thread per core; SIMD 2–8x on one core.

## Open

- fp32 with our own GEMMs: the graph is 15% slower than eager at W = 1 (2726 vs 2373 µs, in all 7
  samples), not at W ≥ 2. Not explained; not a configuration we would use.
- The scalar build is slow at exactly 8 threads for scan W = 10/16 at n = 1600 (13 / 28 µs, vs
  5 / 7 µs at 16 threads), in both runs. Not explained (possibly false sharing at the 200-column
  split); the SIMD build does not show it, so no conclusion depends on it.
- Optional in `PLAN.md`, not done: the full sequential sampler on the CPU (end-to-end CPU latency).
