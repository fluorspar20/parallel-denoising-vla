# Phase 1 Deep Dive — Parallel Denoising VLA

_Last updated 2026-11-15. Repo copy of the Phase 1 deep-dive Claude Doc (https://claude.ai/artifact/8ch7qYEQJ7pS4kxhwGxvgv); the two charts there are tables here. Short version: [summary.md](summary.md)._

## 1. Background: why denoising is sequential, and how Picard breaks that

The action expert integrates an ordinary differential equation (ODE) with d = 10 Euler steps; each step needs the previous one, so the steps run in series. Picard iteration turns that series into a few batched rounds.

### Flow matching and the Euler sampler

In π0-style flow matching, the network f predicts a velocity: the direction in which a noisy action chunk x should move to become a clean one. Time t runs from 1 (pure noise) to 0 (clean action). The sampler (`reference/sampler.py`) takes d equal steps:

```latex
x_{k+1} = x_k + \Delta t \, f(x_k, t_k), \qquad \Delta t = -\tfrac{1}{d}, \quad t_k = 1 - \tfrac{k}{d}
```

Each x is an action chunk of H = 50 time steps × A = 32 action dimensions. Step k+1 cannot start until f(x_k) is known: d network calls in a strict chain.

### The prefix-sum view

Unrolling the recurrence gives every state as the start plus a running sum of velocities:

```latex
x_k = x_0 + \Delta t \sum_{j<k} f(x_j, t_j)
```

If we had a *guess* for all states x_0 … x_{d-1}, we could evaluate all d velocities in parallel (one batched call), then recompute every state at once with a prefix sum (cumulative sum). That gives a better guess. Repeating this is **Picard iteration**. After at most d rounds it reproduces the sequential answer exactly; the hope is that it settles in far fewer.

In practice we work on a **window** of W steps at a time: stack W states into one network call ("W-stacked call"), update them with the prefix sum, and slide the window forward as early steps converge.

### Cost model

```latex
\text{speedup} = \frac{d}{R \cdot c(W)}
```

- **d**: number of steps (10).
- **R**: Picard rounds until convergence. Measured in Phase 2.
- **c(W)**: time of one W-stacked call divided by the time of a 1-step call. Measured in Phase 1.

If stacking were free (c(W) = 1) and one round sufficed, the speedup would be d. In reality c(W) grows with W and R ≥ 2.

### How the "ceiling" numbers in this doc are computed

We report a best-case ceiling with R = max(2, ⌈d/W⌉): covering d steps with windows of W takes at least ⌈d/W⌉ rounds, and any window needs at least 2 rounds (one to compute, one to confirm nothing changed). This is optimistic; the real R from Phase 2 can only be equal or larger. For d = 10 this makes W = 5 special: it is the smallest W that reaches R = 2.

## 2. Hardware, environment and the roofline

Our GPU reads memory at about 300 GB/s and computes ~11–13.5 TFLOP/s in fp32, so at one denoising step (50 rows) every matrix multiply is limited by memory, not arithmetic. That single fact explains most of Phase 1.

### The machine

| Item | Value | How we know |
| --- | --- | --- |
| Cluster | Euler, Slurm partition `instruction`, nodes euler01–04 | sinfo |
| GPU | NVIDIA RTX 4000 Ada Generation (sm_89), 48 SMs | print_device_info |
| GPU memory | 19.5 GiB | print_device_info |
| L2 cache | 40 MiB | print_device_info |
| DRAM bandwidth (measured) | ~302 GB/s | test_gemm \[2\], copy kernel |
| L2 bandwidth (measured, lower bound) | ≥ 1.4 TB/s | test_geglu \[3a\] |
| fp32 throughput (measured, cuBLAS) | ~11–13.5 TFLOP/s | test_gemm \[4\] |
| bf16 tensor-core throughput (measured) | ≥ 53 TFLOP/s | test_gemm_precision, W = 16 |
| Kernel launch, GPU side | ~1.7–2 µs per small kernel | test_axpy, test_rmsnorm |
| Kernel launch, CPU side | ~3.6 µs per cudaLaunchKernel | nsys cuda_api_sum |
| CUDA module | `module load nvidia/cuda`; Nsight Systems 2025.3.2 | on Euler |

**Two GPU models under one name.** Slurm labels both the regular RTX 4000 Ada (~130 W, ~302 GB/s) and the RTX 4000 SFF Ada (~70 W, ~240 GB/s) as `gpu:rtx4000ada`. The SFF card ran ~30% slower. `scripts/check_gpu.sh` aborts any benchmark run that lands on the wrong card; all reported timings are from the regular card. Run-to-run variation is 5–15%: differences under ~5% are noise, and final numbers still need medians over repeated runs (section 10).

### Compute-bound vs memory-bound (the roofline)

Analogy: a chef (the arithmetic units) and a delivery truck (memory). If each delivered ingredient feeds only a little cooking, the chef waits for the truck: memory-bound. If each ingredient feeds a lot of cooking, the truck waits for the chef: compute-bound.

The dividing line is the **ridge point** = peak FLOP/s ÷ bandwidth:

```latex
\text{ridge}_{\text{fp32}} \approx \frac{13.5 \times 10^{12}\ \text{FLOP/s}}{302 \times 10^{9}\ \text{B/s}} \approx 45\ \text{FLOP/byte}
```

A layer GEMM multiplies M activation rows by a weight matrix. When reading the weights dominates the traffic, every weight is used once per row for one multiply-add (2 FLOP), so its arithmetic intensity is about 2M FLOP per weight:

- fp32 (4 bytes per weight): about M/2 FLOP/byte. One step (M = 50) gives ~25 FLOP/byte, under the ridge: memory-bound. At W = 2 (M = 100) it reaches ~50, the ridge, and stacking stops being free. This matches the fp32 c(W) we measured.
- bf16 (2 bytes per weight): about M FLOP/byte, against a ridge of ≥ 175 FLOP/byte (≥ 53 TFLOP/s ÷ 302 GB/s). Stacking stays nearly free up to M ≈ 150–175 rows (W ≈ 3–4). This is why bf16 raised the Picard ceiling.

**The L2 cache matters.** Activations (a few MB) stay in the 40 MiB L2 between kernels, so small kernels read them at ≥ 1.4 TB/s, not 302 GB/s. Weights do not fit: the small preset's 117 MiB of fp32 weights stream from DRAM on every call, which sets the per-call floor of ~410 µs (fp32) and ~210 µs (bf16).

## 3. Step 1a: the PyTorch reference model

We wrote a π0-style action expert in plain PyTorch (`reference/model.py`) as the answer key for every CUDA test, with random but well-scaled weights and an exact export of every input, weight and intermediate result.

### Architecture (one network call: x_t → velocity)

1. **Embedding.** `a = x_t · W_action_in + b` (32 → 512), concatenated with the step's sinusoidal time embedding (512), then `silu(· W_time_in + b)` and `· W_time_out + b` → x \[H = 50, D = 512\].
2. **8 transformer layers**, each pre-norm with residual connections:
   1. RMSNorm (Gemma style: `x / sqrt(mean(x²) + eps) · (1 + w)`).
   2. Projections: q = 8 heads × 64, but only ONE k head and ONE v head shared by all query heads (**multi-query attention, MQA**).
   3. **RoPE** (split-half rotary embedding) on q and k, positions P … P+H−1.
   4. Attention: each action token attends to all P = 128 prefix tokens plus all 50 action tokens, no mask. The prefix K/V stand in for the vision-language model's image and text tokens (random, treated as already rotated).
   5. `x += o · W_o`.
   6. RMSNorm, then **GeGLU** MLP: `gelu_tanh(xn·W_gate) ⊙ (xn·W_up)`, 512 → 2048, then `x += · W_down`.
3. **Output.** Final RMSNorm, `v = x · W_action_out + b` (512 → 32).

Weights are stored \[in, out\] and scaled by 1/√fan_in so activations stay O(1); layer output std grows only from 0.86 to 2.0 over 8 layers. RMSNorm weights are nonzero on purpose so the tests exercise the (1 + w) term.

### Model sizes (presets)

| Preset | Width | Depth | MLP | Heads × head dim | Prefix P | H × A | Steps d | Parameters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tiny (debugging) | 32 | 2 | 64 | 2 × 16 | 8 | 8 × 4 | 4 | a few thousand |
| small (used in Phase 1) | 512 | 8 | 2048 | 8 × 64 | 128 | 50 × 32 | 10 | 30.7M (117 MiB fp32) |
| pi0 (Phase 5) | 1024 | 18 | 4096 | 8 × 256 | 816 | 50 × 32 | 10 | ~310M (~1.2 GB fp32) |

H = action-chunk length, A = action dimensions. The small preset's 117 MiB of weights is deliberately larger than the 40 MiB L2 cache, so weights stream from DRAM on every call, as they would for a real model.

### Export format

`reference/export.py` writes each tensor as raw little-endian fp32 `<name>.bin`, plus `manifest.txt` (name, rank, shape) and `config.txt` (key value). It exports the weights, the inputs (`noise`, `prefix_k`, `prefix_v`, `time_emb`, `rope_cos`, `rope_sin`), and references: `ref.xs` (all 11 states), `ref.vs` (all 10 velocities), `ref.actions`, and `ref.step0.*`, every intermediate of the first call (embed, each sub-op of layer 0, every layer's output, velocity). These per-op traces let each kernel be tested alone.

**Tables are computed in fp64, then rounded once to fp32**, so CUDA and PyTorch use bit-identical sine/cosine values (different math libraries disagree on sin/cos of large angles).

### The precision floor

The exporter reruns everything in fp64. PyTorch fp32 differs from fp64 by 1.57e-6 (relative, velocity) and 5.25e-7 (actions). A correct CUDA fp32 implementation should land at about this distance from the reference, not at zero; anything near 1e-2 or worse is a bug.

## 4. Step 1b: CUDA scaffolding and how we test

Every kernel is checked twice (against PyTorch's exported values and against a CPU double-precision version on awkward shapes) before it is timed, and every timing run first checks it is on the right GPU.

### Code layout

| Path | What it holds |
| --- | --- |
| `cuda/common.cuh` | `CUDA_CHECK`, `Dataset` (reads the export), `HostTensor`, `DeviceArray<T>` (owns GPU memory, upload/download), `fill_uniform`, `compare`, `GpuTimer`, `time_us` |
| `cuda/kernels/*.cuh` | One header per kernel family: axpy, gemm, gemm_cublas, convert, reduce, rmsnorm, rope, attention, geglu, elementwise |
| `cuda/model/model.cuh` | `Model`, `Workspace`, `forward()`, `sample_euler()`, `CudaGraph` |
| `cuda/tests/test_*.cu` | One test program per step; `bench_forward.cu` (nsys) and bench_attention.cu (ncu) are profiling drivers |
| `Makefile` | Builds every `cuda/tests/*.cu` into `build/` with `-O3 -arch=sm_89 -lineinfo`, links cuBLAS |
| `scripts/run_tests.sh` | sbatch: load CUDA, check GPU, build, run all tests |
| `scripts/check_gpu.sh` | Aborts if the card is not the regular RTX 4000 Ada |
| `scripts/profile_nsys.sh` | nsys profile + compact per-call tables (profile_ncu.sh + ncu_summary.py: Nsight Compute study of the attention kernels) |

### The comparison metric

`compare(got, want)` reports `max_abs = max |got − want|` and `max_rel = max_abs / max |want|`, the same metric as the Python exporter. Normalizing by the largest reference value (not element by element) avoids huge "relative errors" on values near zero. Tolerances: 1e-5 per kernel and 1e-4 for the whole model in fp32; 5e-2 for bf16 (only to catch real bugs).

Two kinds of test per kernel:

- **vs PyTorch** on the exported intermediates (e.g. RMSNorm: `ref.step0.embed` in, `ref.step0.layer0.attn_norm` out).
- **vs CPU double** on awkward random shapes: 1×1, sizes not a multiple of the block size, batches of 16 stacked steps, π0-size heads. These catch boundary bugs PyTorch's single shape would miss.

### Timing

`GpuTimer` uses CUDA events, which are timestamps placed in the GPU's own work queue, so they measure when the GPU ran the work, not when the CPU asked. `time_us` does one warm-up launch (first launches pay one-time setup), then averages many launches. For memory-bound kernels we also report achieved GB/s.

### Running on Euler

Code is written on a laptop and run only on Euler. Typical session:

```
srun -p instruction -w euler01 --gres=gpu:rtx4000ada:1 -t 15 --pty bash
bash scripts/check_gpu.sh || exit
module load nvidia/cuda
make && ./build/test_X data/small
```

The Python venv (`~/pdvla-venv`, CPU-only torch) exports `data/small` once; `data/` is not in git.

## 5. Matrix multiply (GEMM): our kernels, cuBLAS, and precision

cuBLAS runs the model's GEMMs within 1.3–1.4x of the memory-bound ideal while our tiled kernel is 5–6x off, so cuBLAS is our proposed GEMM of record; and bf16 GEMMs stack far more cheaply than fp32 ones.

A GEMM computes C\[M,N\] = A\[M,K\] · B\[K,N\]. In our model A is the activations (M = 50 rows per step, 50W when W steps are stacked) and B is a weight matrix (e.g. 512 × 2048). There are 6 GEMMs per layer, so GEMMs are most of the work.

### Three implementations

- **Naive** (`gemm_naive`): one thread per output element, blocks of 32 × 8 threads. Each thread reads a full row of A and column of B from global memory. Neighbouring threads (along the x dimension) read neighbouring columns of B, so a warp's 32 loads merge into one wide memory transaction (**coalescing**).
- **Tiled** (`gemm_tiled<TILE>`): the block loads a TILE × TILE piece of A and of B into **shared memory** (fast on-chip scratchpad), synchronizes, and every thread reuses those values TILE times. Out-of-range elements are padded with zeros instead of returning early, so `__syncthreads` is always reached by all threads.
- **cuBLAS** (`gemm_cublas`): NVIDIA's library. cuBLAS assumes column-major storage; a row-major matrix read as column-major is its transpose, so we compute Cᵀ = BᵀAᵀ by passing B first and swapping M and N. No data moves.

All three pass the correctness checks; naive and all tiled sizes give bit-identical results (same summation order), cuBLAS is closer to PyTorch.

### Results (fp32, regular card)

| Kernel | Model-size GEMMs vs memory-bound ideal | Notes |
| --- | --- | --- |
| cuBLAS | 1.3–1.4x on the large GEMMs; 2.9x on 512 × 512 | small GEMMs cannot fill 48 SMs |
| our tiled (TILE = 16) | 5–6x | only ~10% faster than naive; limited by instructions and shared-memory traffic at ~60 GB/s |
| our naive | ~6x |  |

**Tile sweep.** TILE = 16 is the best overall. TILE = 32 is slower at M = 50 because of **occupancy**: an SM holds at most 1536 threads, so only one 1024-thread block fits per SM and there is little else to run while it waits. TILE = 8 ties at M = 50 but is 43% slower at M = 800 (less reuse per load).

**Why our tiled kernel lost.** Each thread computes one output, so every multiply-add needs two shared-memory loads. cuBLAS computes many outputs per thread from registers (register tiling), uses vector loads, and picks split-K for skinny matrices. Matching it is a project of its own; the team decision is whether to try an improved kernel or report cuBLAS as the experiment of record with ours as a comparison.

### c(W) in fp32: stacking is not free

cuBLAS fp32, gate/up GEMM: c(2) = 1.57, c(4) = 2.55, c(8) = 3.58, c(16) = 6.84. My early guess that stacking is free up to W ≈ 3 was too optimistic: the measured fp32 peak (~11–13.5 TFLOP/s) puts the ridge at ~45 FLOP/byte, which M = 100 (W = 2) already reaches (section 2).

### Precision study: fp32, tf32, fp16, bf16

16-bit formats halve the bytes per weight, and only 16-bit (or tf32) inputs run on **tensor cores**, the GPU's matrix-multiply units. fp16 helps only together with tensor cores; the byte saving alone is not the whole story. All variants accumulate in fp32 (`cublasGemmEx`).

| Format | Bits (exp/mantissa) | Error vs fp32 reference (max_rel) | Time at W = 1 | Best-case ceiling for this GEMM |
| --- | --- | --- | --- | --- |
| fp32 | 8 / 23 | 3.5e-7 | 18.6 µs | 1.29x |
| tf32 | 8 / 10 (inputs) | 3.07e-4 | — | 2.36x |
| fp16 | 5 / 10 | 3.07e-4 | — | 2.83x |
| bf16 | 8 / 7 | 2.3e-3 | 10.8 µs | 3.03x |

c(W) for the gate/up GEMM (512 → 2048, cuBLAS; time with W stacked steps / time with 1 step), from `test_gemm_precision` on euler01:

| W | fp32 | tf32 | fp16 | bf16 |
| --- | --- | --- | --- | --- |
| 1 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | 1.57 | 0.99 | 0.97 | 0.94 |
| 4 | 2.58 | 1.41 | 1.18 | **1.10** |
| 8 | 4.12 | 2.83 | 1.95 | 1.99 |
| 16 | 8.41 | 4.10 | 2.89 | 2.93 |

bf16 stacks 4 steps for 1.10x the cost of one; fp32 needs 2.58x. (c = W would mean stacking saves nothing.)

bf16 is 1.7x faster than fp32 at one step and barely slows down until W = 4, reaching 53 TFLOP/s at W = 16. Its error (0.23% per GEMM) is the largest but it keeps fp32's exponent range, so nothing overflows. The SFF card gave the same ranking, ~30% slower (bf16 best 2.72x). **Proposed main configuration: bf16 weights and inputs, fp32 accumulation.**

## 6. The small kernels: RMSNorm, RoPE, GeGLU

At one step every small kernel takes ~2 µs, which is almost entirely launch overhead, so they are nearly free to stack (c(16) ≈ 2–2.5) and the right optimization for them is fusion or CUDA Graphs, not cleverer code.

### First lesson: the launch floor (axpy)

`axpy` (`x += a·v`, the Euler update) matched PyTorch to one rounding step but took 1.68 µs per launch for 6.4 KB of work that the memory system could move in ~0.05 µs. A launch has a fixed cost of ~1.7–2 µs on this GPU, so a model with ~100 launches per call pays ~0.2 ms of overhead before doing any work.

### Reductions and RMSNorm

RMSNorm needs the sum of squares of each 512-element row: a **reduction**. One block of 256 threads handles one row; each thread first sums its own elements in a strided loop (`i = tid, tid+256, …`, so a warp reads 32 neighbouring floats: coalesced), then the block combines the 256 partial sums.

- **Version 1, shared-memory tree:** write partials to shared memory, then halve the active threads each round (128, 64, …, 1) with a `__syncthreads` between rounds: 9 barriers.
- **Version 2, warp shuffle:** `__shfl_down_sync` lets the 32 lanes of a warp read each other's registers directly, summing a warp in 5 steps with no shared memory and no barrier. Then lane 0 of each warp publishes its total and warp 0 adds the 8 totals: 3 barriers. These helpers (`warp_reduce_sum`, `block_reduce_sum`, later `block_reduce_max`, `warp_allreduce_*`) are reused by softmax.

| rows × D | tree (µs) | warp shuffle (µs) | warp GB/s |
| --- | --- | --- | --- |
| 50 × 512 (1 step) | 2.57 | 2.39 | 86 |
| 800 × 512 (16 steps) | 6.84 | 5.05 | 649 |
| 50 × 1024 | 2.51 | 2.94 (noise) | 139 |
| 800 × 1024 | 7.84 | 7.58 | 864 |

Both match PyTorch to ~1.5e-7 (one rounding step; the GPU sums in a different order). The warp version wins by 26% only at 800 × 512, where the reduction is a large share of a short kernel; at D = 1024 there is more memory work per block and the reduction matters less. Throughput above DRAM speed (864 GB/s) means the data came from L2, as activations do in the real model.

### RoPE

Rotary position embedding rotates each pair (x\[j\], x\[j + HD/2\]) of a head vector by an angle that depends on the token's position and on j. After rotation, the dot product q·k depends only on the *distance* between two tokens. One thread per pair, in place, no synchronization. With W stacked steps, row r uses table row r % H: every step puts its tokens at the same positions. A W = 16 test against a CPU double version checks that index.

The kernel comes in two versions: separate (q then k, 2 launches) and fused (k treated as a 9th head, 1 launch). Fusing saved a fixed ~1.5–1.8 µs:

| rows × heads × HD | separate (µs) | fused (µs) | fused GB/s |
| --- | --- | --- | --- |
| 50 × 9 × 64 | 3.73 | 1.96 | 118 |
| 800 × 9 × 64 | 6.32 | 4.85 | 759 |
| 50 × 9 × 256 (π0 heads) | 4.20 | 2.50 | 369 |
| 800 × 9 × 256 | 15.11 | 14.43 | 1022 |

Fused RoPE has c(16) = 2.5 for our model but 5.8 at π0's head size, where 16 steps of work no longer hide behind launch overhead: **the smaller the model, the more Picard stacking helps.**

### GeGLU

`out = gelu_tanh(gate) · up`, one thread per element. A row stride lets it read either two separate buffers or the output of one fused GEMM with weights `[w_gate | w_up]`. Fusing the two GEMMs saved 4.7 µs (13%) at W = 1 and 11.7 µs at W = 2, nothing measurable from W = 8 on. The kernel alone reached **1406 GB/s** at 16 steps, which showed that L2 delivers at least 1.4 TB/s (RoPE and RMSNorm topped out lower because of their own overheads).

**The fusion rule from these three kernels:** a fused launch saves a fixed ~1.5–2 µs, which is half the time of a small kernel and noise on a large one.

## 7. Attention: five kernels, from 34 µs to 15.7 µs

The model now uses attention v3b: 15.7 µs per layer at one step (flash2 took 34 µs) and about 2x faster than the earlier kernels when steps are stacked. This section follows the five kernels in order, with the measurement that motivated each change.

### What attention computes here

For each action token and each of the 8 query heads: scores = q·k / √64 against S = P + H = 178 keys (128 prefix + 50 action tokens), softmax over the scores, then a weighted sum of the 178 value vectors. All 8 heads share ONE key and ONE value vector per token (multi-query attention).

**The batching trap.** With W stacked Picard steps, a token in step s must see the prefix plus the 50 action keys of *its own* step only, never another step's. `key_row()` maps key index t to the prefix (t < P) or to row s·H + (t − P). Tests feed each stacked step different keys and compare with a CPU double reference; all versions pass on 4 stacked steps, on awkward shapes (21 queries, head size 40, head size 16) and at π0 size (head 256, prefix 816).

### Kernel 0: naive

One block per (token, head). Scores for all keys go to shared memory; a block max (for numerical safety), exp, a block sum, then each thread computes some output dimensions. Simple, but every (token, head) re-reads all keys and values: 8x more K/V traffic than necessary.

### Kernel 1: flash (online softmax, warp per query)

One warp per (token, head), 8 warps per block, all from the same step, so the block loads K/V tiles into shared memory ONCE and all 8 warps reuse them (the MQA saving). **Online softmax** keeps a running max m and running sum l and rescales the accumulator when m grows, so it never stores all scores and works for any number of keys:

```latex
m' = \max(m, s), \quad l' = l\,e^{m - m'} + e^{s - m'}, \quad \text{acc}' = \text{acc}\,e^{m - m'} + e^{s - m'} v
```

It was 1.5–4.6x faster than naive, but still slow: for every (query, key) pair it does a 5-step shuffle reduction plus 2 exponentials in one dependent chain, and at one step there are only ~8 warps per SM to hide that waiting.

### Kernel 2: flash2, one lane per key ("attention v2")

Each of a warp's 32 lanes scores a different key (no shuffles), softmax rescaling happens once per 32-key tile, and P·V broadcasts each key's weight with one shuffle. K rows in shared memory are padded to HD + 1 floats: shared memory has 32 banks, and with a row stride of 64 all 32 lanes would hit the same bank and queue up; with stride 65 they hit 32 different banks.

| Shape | naive (µs) | flash (µs) | flash2 (µs) | flash2 GFLOP/s |
| --- | --- | --- | --- | --- |
| our model, W = 1 | 65.3 | 42.7 | **33.9** | 538 |
| our model, W = 4 | 222.1 | 88.8 | **69.9** | 1043 |
| our model, W = 16 | 814.4 | 266.9 | **214.1** | 1362 |
| π0 size, W = 1 | 1149.3 | **499.8** | 670.8 | 529 |
| π0 size, W = 16 | 14776.0 | **3255.9** | 5601.0 | 1013 |

flash2 won only 1.26x at our size and *lost* at π0 size. My first explanation named two side effects (the ncu study below confirmed the first only for stacked calls, and showed the second was not the cause):

1. **q moved from registers to shared memory.** With one lane per key, every lane needs the whole query, so each multiply-add in the score loop now needs two shared-memory loads instead of one.
2. **Occupancy at π0 size.** flash2 needs ~73 KB of shared memory per block at head size 256, so only one block (8 warps) fits per SM, vs three for flash.

flash2's c(4) = 2.06 is acceptable, but c(16) = 6.3 stacks poorly.

### What Nsight Compute showed

At one step attention is starved of parallel work (latency-bound); only stacked calls (W ≥ 4) are limited by shared memory. `scripts/profile_ncu.sh` profiled one launch of each kernel with all hardware counters (`--set full`). ncu locks the GPU at a lower clock, so its durations run ~1.3–1.5x above normal timings; compare them only with each other.

| Launch | Duration (µs) | SM busy | L1/shared busy | Achieved / theoretical occupancy | Top stall (share) |
| --- | --- | --- | --- | --- | --- |
| naive, W = 1 | 93.5 | 17% | 82% | 57% / 100% | mio_throttle (34%), lg_throttle (19%) |
| flash, W = 1 | 62.0 | 32% | 34% | 17% / 100% | short_scoreboard (29%), long_scoreboard (24%) |
| flash2, W = 1 | 49.9 | 34% | 39% | 18% / 83% | long_scoreboard (35%), wait (21%) |
| flash, W = 4 | 124.7 | 64% | 76% | 60% / 100% | short_scoreboard (30%) |
| flash2, W = 4 | 100.3 | 68% | 80% | 55% / 83% | mio_throttle (28%) |
| flash2, W = 16 | 309.9 | 88% | 91% | 75% / 83% | mio_throttle (34%) |
| flash, π0 heads | 729.3 | 33% | 33% | 17% / 50% | long_scoreboard (39%), wait (21%) |
| flash2, π0 heads | 1184.5 | 24% | 41% | 17% / 17% | long_scoreboard (43%), wait (20%) |

Stall reasons: `long_scoreboard` = waiting for global memory/L2; `short_scoreboard` = waiting for shared memory or exp; `mio_throttle` = shared-memory/shuffle queue full; `wait` = back-to-back dependent instructions; `lg_throttle` = global load queue full.

- **Padding works.** Shared-memory load bank conflicts are 0% in every launch (a few store conflicts at W = 4/16, 0.6% of accesses, harmless).
- **W = 1 is latency-bound, not throughput-bound.** One step gives only 50 blocks × 8 warps for 48 SMs: ~8 warps per SM out of 48 (17% achieved, while 83% would fit). Nothing is busy (SM, memory, shared memory all ~35%). Each warp loads a K/V tile from global memory, waits at `__syncthreads`, computes, and repeats, with no other warps to run during the waits; and each lane's dot product is one chain of dependent FMAs into a single accumulator.
- **W ≥ 4 is shared-memory-bound.** L1/shared is 80–91% busy and the top stall is `mio_throttle`. Here the "q moved into shared memory" explanation holds.
- **π0 size: occupancy was not the cause.** flash2 is limited to 1 block per SM by its 74 KB of shared memory (16.7% theoretical occupancy), but flash reaches the same 17% achieved occupancy simply because there are only 50 blocks. flash2 executes fewer instructions (41.8M vs 58.2M) yet is slower: it waits on 64 KB tile loads with nothing overlapping them (43% long_scoreboard) and on 256-long dot-product chains (20% wait).
- **naive** has enough blocks (400, 57% occupancy) but floods the load queues: each thread reads a whole key row, 64 floats away from its neighbour's, so loads cannot be coalesced (memory 74% busy).

### Plan for attention v3

Attention v3 must fix two different problems, and the fix for one makes the other worse if applied alone.

| Regime | Problem | Fix |
| --- | --- | --- |
| W = 1 (sequential baseline) | too few warps, latency-bound | more parallelism: split the 178 keys across several warps or blocks and merge their partial softmax results (m, l, acc) at the end ("flash-decoding"); overlap the next tile's load with the current tile's compute (double buffering); several accumulators per dot product to break the FMA chain |
| W ≥ 4 (Picard) | shared-memory throughput | reuse: one warp covers all 8 heads of a token, so each K value loaded from shared memory feeds 8 multiply-adds; float4 loads |

The trap: putting all 8 heads in one warp gives 8x fewer warps, which makes W = 1 worse. v3 therefore needs head reuse *and* a split over keys. The alternative remains a cuBLAS path (scores = one \[400 × 64\] · \[64 × 178\] GEMM per step, softmax kernel, second GEMM), which gets split-K and bf16 tensor cores for free.

### Attention v3a: split the keys, then merge

v3a tackles the W = 1 problem first: each block handles only one chunk of the keys (`blockIdx.z`), so one step launches ~6x more blocks (50 → 300, aiming at ~6 blocks per SM). Each block writes its partial online-softmax state (m, l, acc) to a scratch buffer, and `attention_merge_kernel` combines the chunks exactly:

```latex
M = \max_i m_i, \quad L = \sum_i l_i\, e^{m_i - M}, \quad o_d = \frac{1}{L} \sum_i \text{acc}_{i,d}\, e^{m_i - M}
```

The per-lane dot product now uses 4 accumulators (4 independent FMA chains instead of one). With enough blocks already (large W) there is no split and no merge. The scratch buffer is allocated in the Workspace before any graph capture. v3a was the model default until v3b replaced it.

**Result: 1.57x faster at one step, 107–158 µs off every bf16 call, and the most accurate of the four kernels.**

| Shape | flash | flash2 | v3a | splits |
| --- | --- | --- | --- | --- |
| our model, W = 1 | 42.7 µs | 34.0 µs | **21.6 µs** | 6 |
| our model, W = 4 | 88.8 µs | 69.5 µs | **62.9 µs** | 2 |
| our model, W = 16 | 267.1 µs | 214.4 µs | **210.5 µs** | 1 |
| π0 heads, W = 1 | 475.1 µs | 667.3 µs | **388.5 µs** | 6 |
| π0 heads, W = 4 | **1018.1 µs** | 1666.5 µs | 1546.8 µs | 2 |
| π0 heads, W = 16 | **3330.2 µs** | 5768.4 µs | 5860.6 µs | 1 |

- **Accuracy improved** (vs CPU double, 4 stacked steps: 3.0e-7 vs flash2's 8.4e-7; π0 size: 5.4e-7 vs 1.4e-6): chunks and 4 accumulators make every running sum shorter, so less rounding piles up. The merge is exact.
- **The ncu diagnosis held:** ~6 blocks per SM instead of ~1 hides the memory waits at W = 1 (predicted 12–20 µs, got 21.6).
- **π0 heads at large W are still slower than flash.** With hundreds of blocks, flash2/v3a's 74 KB of shared memory per block now really limits each SM to 1 block (flash fits 3). v3b does not cover these head sizes (it falls back to v3a); smaller key tiles or bf16 K/V are left for Phase 5.
- **In the full model** (test_attn_model, graphs): bf16 one call 676–726 → 568 µs, sampler 6.77 → 5.69 ms; fp32 one call 958 → 838 µs, sampler 9.58 → 8.52 ms. bf16 v3a and flash2 outputs differ by 6.2e-3 (attention differs by ~1e-7, but its bf16 rounding before the W_o GEMM flips some roundings), the same size as the stacking noise.

### Attention v3b: one warp serves all heads

v3b targets stacked calls, where ncu found shared-memory traffic is the limit. All heads of a token share the same keys and values (MQA), so a v3b warp handles all 8 heads of one token:

- **Scores:** lane = key; per 4 dimensions it loads the key once as a float4 and the 8 queries as float4 broadcasts: 32 multiply-adds per 9 shared-memory loads, vs about 4 per 5 in v3a. The 8 heads are 8 independent FMA chains.
- **P·V:** each lane owns contiguous output dimensions; each V value loaded once feeds all 8 heads.
- **Padding:** K rows are padded to HD + 4 floats so float4 reads stay 16-byte aligned and conflict-free.
- **Parallelism:** one warp per token means 8x fewer warps, which would starve W = 1 again, so v3b keeps v3a's key split and merge.
- **Limits:** HD must be a multiple of 32 and at most 128; otherwise (e.g. π0's 256) it falls back to v3a.

**Result: v3b beats v3a at every W for our model, 1.4x at one step and 1.8–2.2x on stacked calls, so it is now the default at every W.**

| W (our model) | flash2 (µs) | v3a (µs) | v3b (µs) | v3b speedup vs v3a | splits v3a / v3b | v3b GFLOP/s |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 33.95 | 21.71 | **15.68** | 1.38x | 6 / 6 | 1162 |
| 2 | 45.59 | 36.23 | **20.13** | 1.80x | 3 / 6 | 1811 |
| 4 | 69.92 | 63.12 | **33.71** | 1.87x | 2 / 6 | 2163 |
| 5 | 82.33 | 75.96 | **42.43** | 1.79x | 2 / 6 | 2148 |
| 8 | 118.45 | 115.45 | **58.08** | 1.99x | 1 / 6 | 2511 |
| 16 | 213.46 | 209.90 | **94.23** | 2.23x | 1 / 3 | 3095 |

- **Prediction miss at W = 1.** I expected v3b to lose there (only 42 blocks even with 6 splits). It won: each warp now runs 8 independent dot products (one per head) side by side, so it rarely waits on its own previous instruction, and it needs far fewer shared-memory loads. Fewer, busier warps beat many mostly-waiting ones.
- **Stacked calls:** v3b's c(5) is 2.71 vs v3a's 3.50, and it reaches 3.1 TFLOP/s at W = 16 (2.2x v3a): head reuse removed the shared-memory limit ncu had found.
- **Accuracy:** all shapes pass (1, 2, 4 and 8 heads per warp; HD = 32, 64, 128). π0 heads fall back to v3a, as designed.
- **Full model (graphs):** bf16 one call 568.6 → 528.2 µs, sampler 5.69 → 5.29 ms; fp32 one call 839 → 806 µs (1.96x the 410 µs floor), sampler 8.52 → 8.08 ms.
- **A trap in the test output.** A "mixed" setting (v3a at W < 4, v3b from W = 4) showed a 3.17x ceiling, but it compares fast v3b stacked calls against a slower v3a baseline: the flattering-baseline mistake again. The honest number is v3b everywhere: 2.94x. The model default is now v3b at every W (`attn_small = attn_large = V3B`).

## 8. Step 1d: the full forward pass and sampler

The whole fp32 model runs on the GPU, matches PyTorch to 2.3e-6 (the same gap PyTorch fp32 has to fp64), and one stacked call on the true trajectory reproduces all 10 velocities: the Picard primitive works end to end.

### Structure (`cuda/model/model.cuh`)

- **Model** loads every weight and the context (prefix K/V, time embeddings, RoPE tables) onto the GPU, builds concatenated weights for fused GEMMs (`[w_gate | w_up]`, later `[wq | wk | wv]`), and keeps bf16 copies of the layer weights.
- **Workspace** holds every activation buffer, sized for up to 16 stacked steps, so Picard reuses the same memory.
- **forward(x_t, temb, W)** runs one network call for W stacked steps. temb points at W consecutive time-embedding rows, one per stacked step (`concat_temb` gives each step's tokens their own time). Residual adds are folded into cuBLAS by accumulating into the output (`beta = 1`), so `x += o·W_o` is one GEMM, no extra kernel.
- **sample_euler** = 10 × (forward with W = 1, copy, axpy).
- A **trace hook** copies chosen intermediates to the host, so the test can compare after the embedding, after every layer, and at the output.

### Validation

| Check | max_rel | Meaning |
| --- | --- | --- |
| embedding | 4.7e-7 |  |
| after layer 0 → layer 7 | 7.1e-7 → 1.8e-6 | grows steadily: rounding noise accumulates in the residual stream; a bug would show as a jump at one layer |
| velocity, step 0 | 2.3e-6 | same order as PyTorch fp32 vs fp64 (1.6e-6) |
| each of the 10 velocities in the sampler | ~2e-6, flat | no drift from feeding outputs back in |
| final actions | 6.2e-7 | velocity errors are scaled by dt = 0.1 |
| ONE stacked call (W = 10) on x₀…x₉ vs all 10 velocities | 2.2e-6 | per-step time embeddings, per-step keys and positions all correct |

### First timings (fp32, plain launches)

One call took 1147 µs, 2.8x the 410 µs needed just to read the 117 MiB of weights at 300 GB/s; the sampler took 11.2 ms per action chunk. I had predicted 500–700 µs and was too optimistic on three counts: attention adds ~25% on top of the weight read, the 32 small q/k/v/o GEMMs run far below memory speed, and ~100 launches of ~2 µs kernels leave the GPU waiting for the CPU. Whole-network c(W): 1.21 (W = 2), 1.87 (W = 4), 3.16 (W = 8), giving a best-case ceiling of 1.79x at W = 4.

That ceiling turned out to be flattering: part of the one-step time was fixed overhead that stacking shares for free. Making the baseline faster removes some of it (next section).

## 9. Step 1e: profiling and optimization

The profile showed the GPU, not the CPU, is the bottleneck, so CUDA Graphs saved only 7% while bf16 saved 29%; at that point the bf16 call spent 36% of its time in attention and 22% in small, inefficient matrix multiplies (both fixed later: fused q/k/v below, attention v3a/v3b in section 7).

### nsys: where the time goes

Nsight Systems records every kernel with its start and end time. `scripts/profile_nsys.sh` records only the 20 timed calls (`--capture-range=cudaProfilerApi`), and prints per-call tables.

**fp32, plain launches (per call):** `ampere_sgemm_128x32` (cuBLAS, 34 launches) 545 µs = 51%; attention 280 µs = 26%; `splitKreduce` (44 launches) 95 µs = 9%; k/v GEMMs 65 µs; RMSNorm 39 µs; everything else 48 µs. 142 kernels, 1072 µs of GPU work, 1147 µs wall time: the GPU sat idle ~75 µs per call.

- **Split-K.** With only 50 rows, a GEMM has too few output tiles for 48 SMs, so cuBLAS splits the long inner dimension across extra blocks and adds the partial results in a second kernel. 44 of 52 GEMMs did this, costing 95 µs per call just for the additions.
- **The big GEMMs are near the limit.** The \[gate|up\] GEMM reads 8 MiB and took 33.5 µs against a 28 µs floor: ~85% of DRAM bandwidth.
- **CPU side.** Each `cudaLaunchKernel` costs the CPU 3.6 µs; ~510 µs per call, less than the GPU's 1072 µs, so the CPU mostly stays ahead.

### CUDA Graphs

A graph records the whole sequence of GPU operations once (`cudaStreamBeginCapture`) and replays it with one CPU call. Requirements we had to meet: every operation on one explicit stream (including cuBLAS via `cublasSetStream`), a cuBLAS workspace we allocate ourselves (no allocation is allowed during capture), and fixed input buffers (a graph replays the same pointers and the same W).

Results: bit-identical to eager mode; one call 1142 → 1065 µs (−7%); sampler 11.20 → 10.25 ms. The graph holds 254 nodes per call (150 real operations plus ~100 bookkeeping nodes cuBLAS appears to add during capture; unverified); the whole sampler is one graph of 2560 nodes. The CPU cost per call fell from ~510 µs to one 28–48 µs `cudaGraphLaunch`, but the GPU barely sped up because it was already busy ~93% of the time. Whole-network fp32 c(4) rose from 1.87 to 2.05 and the ceiling fell from 1.79x to 1.62x, as expected when fixed overhead disappears.

### bf16 in the full model

The 48 per-layer GEMMs run with bf16 weights and bf16 inputs, fp32 accumulation and fp32 output, on tensor cores (`cublasGemmEx`, `CUDA_R_16BF`, `CUBLAS_COMPUTE_32F`). RMSNorm and GeGLU are templated on their output type and write bf16 directly (math in fp32, one rounding at the store); attention's output goes through a small convert kernel. The residual stream, attention, RoPE and the 4 small embedding/output GEMMs stay fp32. The weight-read floor drops from 410 to ~210 µs.

GPU time per network call at one step, with CUDA Graphs (nsys, top 12 kernels), before the q/k/v fusion and the new attention kernels:

| Part | fp32 (µs) | bf16 (µs) |
| --- | --- | --- |
| Matrix multiplies (incl. split-K) | 707 | 418 |
| Attention (flash2, fp32 in both) | 282 | 282 |
| Other kernels | 74 | 75 |
| **Total** | **1064** | **775** |

bf16 cut matrix-multiply time by 41%, which left attention as the largest single part.

|  | fp32 + Graphs | bf16 + Graphs |
| --- | --- | --- |
| One call | 1075 µs | 761 µs (1.41x faster) |
| Sampler, per action chunk | 10.76 ms | 7.53 ms |
| vs weight-read floor | 2.62x | 3.62x |

**What the bf16 profile shows.** The large GEMMs run at 87% (\[gate|up\], 16 µs vs 14 µs floor) and 77% (down, 9.1 vs 7 µs) of DRAM bandwidth. The 32 small q/k/v/o GEMMs took 173 µs against a ~31 µs floor: cuBLAS picked a small-tile CUTLASS kernel (`wmma_tensorop_s161616gemm_bf16_32x32`) that never runs under ~4.8 µs, even for the 64 KB k and v weights. Split-K fell to 12 reductions (22 µs).

**bf16 accuracy.** Against fp32 PyTorch: 3.1e-3 after layer 0, growing to 9.4e-3 after layer 7 but flattening from layer 3 on (rounding errors partly cancel); 1.2e-2 in velocity; ~1–1.3e-2 for every one of the 10 velocities with no drift; 3.2e-3 in final actions. This matches ~2.3e-3 per bf16 GEMM times 6 GEMMs × 8 layers with partial cancellation.

**Batching noise, a floor for Phase 2.** A stacked bf16 call (W = 10) on bf16's own trajectory differs from the sequential bf16 velocities by 7.4e-3, nearly as much as bf16 vs fp32 (in fp32 the same test gave ~1e-6). A different number of rows makes cuBLAS choose different kernels, which round differently. So Picard's final answer can never match sequential bf16 closer than ~1% in velocity (~0.3% in actions). Picard's own stopping test (round vs previous round, same W, same kernels) should see much less noise; Phase 2 must measure it.

### Fused q/k/v projection

Fusing the three projections saved 117 µs per bf16 call (15%) and 120 µs per fp32 call (11%), about twice the prediction, with bf16 outputs bit-identical to the unfused path.

`[wq | wk | wv]` = a \[512, 640\] weight gives q, k and v in one GEMM; each output row is \[q (512) | k (64) | v (64)\]. RoPE (`rope_qk_ld`) and attention (`attention_flash2_ld`) take row strides so they read q/k/v in place, with no copy. The fp32 and bf16 layer loops were merged into one loop with a precision switch. `Model::fuse_qkv` switches the fusion off for the ablation.

|  | Unfused | Fused | Saved |
| --- | --- | --- | --- |
| fp32 one call (Graphs) | 1075.1 µs | 955.6 µs | 119.5 µs (11%) |
| fp32 sampler | 10.72 ms | 9.56 ms |  |
| bf16 one call (Graphs) | 791.7 µs | 675.0 µs | 116.8 µs (15%) |
| bf16 sampler | 7.47 ms | 6.76 ms |  |
| fp32 plain launches, one call (test_forward) | 1147 µs (earlier run) | 1012 µs |  |

Accuracy: fp32 fused vs unfused differ by 1.1e-6 (cuBLAS picks a different kernel for N = 640, which sums in a different order); the fused fp32 model still matches PyTorch to 2.2e-6 at every layer and step. bf16 fused vs unfused are bit-identical, presumably because each output element is the same K = 512 dot product in the same tensor-core order whatever N is.

I had predicted 60–80 µs (bf16) and 20–40 µs (fp32), counting only the 16 vanished k/v GEMMs. The extra ~40 µs probably comes from the q GEMM no longer needing split-K (the fused GEMM is wide enough to fill 48 SMs); a profile would confirm it. At that point attention (~282 µs) was ~42% of the bf16 call; v3b later cut it to ~126 µs (~24%).

## 10. Results reference

Best sequential baseline: 5.29 ms per action chunk (bf16 + CUDA Graphs + fused q/k/v + attention v3b), with a best-case Picard ceiling of 2.56–2.94x at W = 5 across two runs, i.e. a best-case Picard time of ~1.8–2.1 ms. All numbers below are from the regular RTX 4000 Ada card.

### Ablation ladder (sequential sampler, 10 steps)

| Rung | One call | Per action chunk | Source |
| --- | --- | --- | --- |
| fp32, plain launches | 1142–1147 µs | 11.2 ms | test_forward, test_graph |
| fp32 + CUDA Graphs | 1065–1075 µs | 10.25–10.76 ms | test_graph, test_bf16 |
| fp32 + Graphs + fused q/k/v | 956 µs | 9.56 ms | test_fusion |
| fp32 + … + attention v3a | 838 µs | 8.52 ms | test_attn_model |
| fp32 + … + attention v3b | 806 µs | 8.08 ms | test_attn_model |
| bf16 + CUDA Graphs | 752–792 µs | 7.47–7.53 ms | test_bf16, test_fusion |
| bf16 + Graphs + fused q/k/v | 675 µs | 6.76 ms | test_fusion |
| bf16 + … + attention v3a | 568 µs | 5.69 ms | test_attn_model |
| **bf16 + Graphs + fused q/k/v + attention v3b** | **528 µs** | **5.29 ms** | test_attn_model |
| Picard (Phase 3) | — | — | needs R from Phase 2 |

### Whole network: stacking cost and best-case ceiling (with Graphs)

Ceiling = d / (R · c(W)) with R = max(2, ⌈d/W⌉); each precision against its own sequential baseline.

| W | R | fp32 call (µs) | bf16 call (µs) | c(W) fp32 | c(W) bf16 | ceiling fp32 | ceiling bf16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 1047.6 | 752.1 | 1.00 | 1.00 | 1.00x | 1.00x |
| 2 | 5 | 1351.6 | 891.0 | 1.29 | 1.18 | 1.55x | 1.69x |
| 3 | 4 | 1601.6 | 1021.0 | 1.53 | 1.36 | 1.64x | 1.84x |
| 4 | 3 | 2145.3 | 1132.5 | 2.05 | 1.51 | 1.63x | 2.21x |
| 5 | 2 | 2304.7 | 1400.1 | 2.20 | 1.86 | 2.27x | **2.69x** |
| 8 | 2 | 3611.5 | 1903.5 | 3.45 | 2.53 | 1.45x | 1.98x |
| 10 | 2 | 4177.5 | 2226.1 | 3.99 | 2.96 | 1.25x | 1.69x |
| 16 | 2 | 7119.2 | 3356.2 | 6.80 | 4.46 | 0.74x | 1.12x |

The table above is from test_bf16 (euler04), before the q/k/v fusion. After the fusion (test_fusion, euler01), stacking costs a little more relative to the faster one-step call:

| W | R | bf16 fused call (µs) | c(W) bf16 fused | ceiling bf16 unfused (same run) | ceiling bf16 fused | ceiling fp32 fused |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 675.6 | 1.00 | 1.00x | 1.00x | 1.00x |
| 2 | 5 | 794.2 | 1.18 | 1.69x | 1.70x | 1.52x |
| 3 | 4 | 926.2 | 1.37 | 1.84x | 1.82x | 1.53x |
| 4 | 3 | 1060.1 | 1.57 | 2.21x | 2.12x | 1.50x |
| 5 | 2 | 1199.5 | 1.78 | 2.95x | **2.82x** | 1.98x |
| 8 | 2 | 1735.0 | 2.57 | 2.05x | 1.95x | 1.32x |
| 10 | 2 | 1967.6 | 2.91 | 1.83x | 1.72x | 1.08x |
| 16 | 2 | 3063.1 | 4.53 | 1.19x | 1.10x | 0.66x |

Run-to-run noise: unfused bf16 at W = 5 gave 2.95x here but 2.69x in test_bf16 (1268 vs 1400 µs for the stacked call), so ceilings move ~10% between runs. Compare only within one run; final numbers need medians over several runs.

After attention v3a (test_attn_model, euler01, same run for both columns), bf16:

| W | R | flash2 call (µs) | v3a call (µs) | c(W) v3a | ceiling flash2 | ceiling v3a | best-case Picard time, v3a |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 675.8 | 568.6 | 1.00 | 1.00x | 1.00x | 5.69 ms (sequential) |
| 2 | 5 | 795.2 | 711.8 | 1.25 | 1.70x | 1.60x | 3.56 ms |
| 3 | 4 | 926.9 | 864.3 | 1.52 | 1.82x | 1.64x | 3.46 ms |
| 4 | 3 | 1059.7 | 1003.0 | 1.76 | 2.13x | 1.89x | 3.01 ms |
| 5 | 2 | 1201.5 | 1131.3 | 1.99 | 2.81x | **2.51x** | **2.26 ms** |
| 8 | 2 | 1738.0 | 1720.4 | 3.03 | 1.94x | 1.65x | 3.44 ms |
| 10 | 2 | 1977.0 | 1985.4 | 3.49 | 1.71x | 1.43x | 3.97 ms |
| 16 | 2 | 3078.3 | 3078.4 | 5.41 | 1.10x | 0.92x | 6.16 ms |

The ceiling (a ratio) fell from 2.81x to 2.51x because v3a sped up the one-step call far more than the stacked ones, but the best-case Picard time still improved (W = 5: 2 × 1201.5 = 2.40 ms → 2 × 1131.3 = 2.26 ms). Absolute time against the best baseline is what the report should state.

After attention v3b (test_attn_model, euler01), bf16, each variant against its own W = 1 baseline:

| W | R | v3a call (µs) | v3b call (µs) | c(W) v3b | ceiling v3a | ceiling v3b | best-case Picard time, v3b |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 568.8 | 528.2 | 1.00 | 1.00x | 1.00x | 5.28 ms (sequential) |
| 2 | 5 | 711.7 | 599.2 | 1.13 | 1.60x | 1.76x | 3.00 ms |
| 3 | 4 | 862.2 | 730.8 | 1.38 | 1.65x | 1.81x | 2.92 ms |
| 4 | 3 | 1002.2 | 792.5 | 1.50 | 1.89x | 2.22x | 2.38 ms |
| 5 | 2 | 1129.0 | 897.0 | 1.70 | 2.52x | **2.94x** | **1.79 ms** |
| 8 | 2 | 1716.5 | 1280.8 | 2.42 | 1.66x | 2.06x | 2.56 ms |
| 10 | 2 | 1998.9 | 1463.0 | 2.77 | 1.42x | 1.81x | 2.93 ms |
| 16 | 2 | 3075.0 | 2203.1 | 4.17 | 0.92x | 1.20x | 4.41 ms |

v3b is the first optimization that both sped up the sequential baseline and raised the ceiling: the best-case Picard time fell from 2.26 ms (v3a) to 1.79 ms.

**Confirmation run and run-to-run noise.** test_bf16 rebuilt on the v3b default (euler01) reproduced the baseline (bf16 one call 529.8 µs, sampler 5.28 ms; fp32 800 µs = 1.95x the floor, sampler 8.04 ms) but measured the stacked calls 3–15% slower than test_attn_model did with identical kernels and splits:

| W | test_attn_model (µs) | test_bf16 (µs) | difference |
| --- | --- | --- | --- |
| 4 | 792.5 | 817.9 | +3% |
| 5 | 897.0 | 1030.1 | +15% |
| 8 | 1280.8 | 1445.4 | +13% |
| 16 | 2203.1 | 2481.2 | +13% |

So the W = 5 ceiling is 2.56x in one run and 2.94x in the other. The likely cause is GPU clock or temperature variation (test_bf16 alternates heavy fp32 runs with bf16 ones); we cannot lock clocks without admin rights. Final numbers need a benchmark harness that interleaves configurations, repeats them, and reports medians with spread.

### Accuracy summary (max_rel)

| Comparison | fp32 | bf16 |
| --- | --- | --- |
| velocity, one call, vs PyTorch fp32 | 2.3e-6 | 1.2e-2 |
| final actions after 10 steps | 6.2e-7 | 3.2e-3 |
| stacked (W = 10) vs sequential, same precision | 2.2e-6 | 7.4e-3 |
| PyTorch fp32 vs fp64 (reference floor) | 1.6e-6 (velocity) | — |

### Phase 1 checklist (from PLAN.md)

| Item | Status |
| --- | --- |
| PyTorch reference, Euler sampler, .bin export | Done |
| CUDA kernels (naive/tiled GEMM, RMSNorm, RoPE, MQA attention, GeGLU), validated per layer and end to end | Done |
| nsys profile | Done |
| ncu profile | Done for attention (section 7) |
| Roofline: bandwidth, fp32 FLOP/s, ridge | Measured (302 GB/s, ~11–13.5 TFLOP/s, ~45 FLOP/byte); write-up in this doc |
| CUDA Graphs | Done |
| Fusion of small kernels | Done for now: RoPE q+k, gate+up, residual into GEMM, q/k/v (−117 µs bf16) |
| GEMM of record | Team decision open; proposal cuBLAS |
| Exit: within ~2x of memory-bound ideal, or a profile-backed explanation | Met: fp32 at 1.96x the 410 µs floor (806 µs), bf16 at 2.5x the 210 µs floor (528 µs); the remaining bf16 gap is explained by the small GEMMs and attention |

Not in the original Phase 1 plan but done early: bf16 (planned for Phase 4), because the precision test showed it decides the Picard ceiling.

## 11. Pitfalls we hit, and a glossary

Most lost time in Phase 1 came from tooling on a shared cluster, not from CUDA bugs; each fix below is now in the scripts.

### Pitfalls and fixes

| Problem | Symptom | Fix (where) |
| --- | --- | --- |
| Two GPU models share one Slurm label | ~30% slower, non-comparable timings on SFF cards | `scripts/check_gpu.sh` aborts on the wrong model |
| sbatch from inside an srun session | job nested in an allocation | exit the interactive session first |
| nsys scratch dir `/tmp/nvidia` owned by another user | "Permission denied" | `export TMPDIR=/tmp/$USER` in profile_nsys.sh |
| nsys default `--capture-range-end=stop-shutdown` | program killed at cudaProfilerStop, no timing printed | `--capture-range-end=stop` |
| `ls a.nsys-rep a.qdrep \| head` under `set -e` + `pipefail` | script ended silently | test with `[[ -f ]]` instead |
| graphs traced as one item | empty kernel table in graph mode | `--cuda-graph-trace=node` |
| `nsys stats` keeps existing CSVs | identical, stale numbers printed | delete old CSVs, `--force-overwrite=true` |
| cuBLAS allocates during graph capture | capture would fail | own workspace via `cublasSetWorkspace` |
| graph capture on the legacy default stream | not allowed | explicit stream for every kernel and cuBLAS |
| huge kernel names in nsys output | unreadable tables | `--format csv` + awk per-call tables |

### Prediction misses worth remembering

- Stacking is free up to W ≈ 3 (fp32): wrong, the ridge is reached at W ≈ 2.
- flash2 would be 2–4x faster than flash: it was 1.26x, and slower at π0 size.
- Full fp32 call 500–700 µs: it was 1147 µs.
- Graphs would save 100–200 µs: they saved 78 µs.
- L2 tops out at ~1 TB/s: GeGLU reached 1.4 TB/s.
- Fused q/k/v would save 60–80 µs (bf16) and 20–40 µs (fp32): it saved 117 and 120 µs (under-predicted; split-K on the q GEMM likely also disappeared).
- flash2 is limited by shared memory, and by occupancy at π0 size: only true for stacked calls (W ≥ 4). At W = 1 it is latency-bound for lack of warps, and at π0 size both kernels had the same occupancy (ncu).
- Attention v3a at W = 1: predicted 12–20 µs, got 21.6 µs; model saving predicted 100–170 µs, got 107–158 µs (bf16). Close: the first prediction made after an ncu diagnosis.
- Attention v3b would lose to v3a at W = 1 (fewer blocks): it won, 15.7 vs 21.7 µs, because 8 independent per-head chains per warp hide latency better than more warps did. Predicted ceiling ~2.7–2.8x; got 2.94x.

### Glossary

| Term | Meaning |
| --- | --- |
| Action chunk | The 50 × 32 block of future robot actions one sampler run produces |
| Kernel | A function that runs on the GPU, launched by the CPU |
| Thread / warp / block | One GPU worker / 32 threads that execute in lockstep / a group of threads sharing shared memory |
| SM | Streaming multiprocessor: one of the GPU's 48 independent cores |
| Occupancy | How many warps an SM holds at once; more warps hide more waiting |
| Coalescing | Neighbouring threads reading neighbouring addresses, merged into one wide memory access |
| Shared memory | Fast on-chip scratchpad shared by a block; split into 32 banks |
| Bank conflict | Several lanes hitting the same bank at once, so their reads queue up |
| L2 / DRAM | 40 MiB on-chip cache / the 19.5 GiB main GPU memory (~300 GB/s) |
| Roofline, ridge point | Model of compute- vs memory-bound; ridge = peak FLOP/s ÷ bandwidth |
| Tensor cores | Matrix-multiply units used by 16-bit (and tf32) GEMMs |
| bf16 | 16-bit float with fp32's range and ~3 significant digits |
| Split-K | Splitting a GEMM's inner dimension across blocks, then adding the parts |
| Fusion | Doing two operations in one kernel or one GEMM to save launches and memory trips |
| CUDA Graph | A recorded sequence of GPU work replayed with one CPU call |
| MQA | Multi-query attention: many query heads share one key/value head |
| Online softmax | Softmax computed in one pass with a running max and running sum |
| W, c(W), R, d | Steps stacked per call, its relative cost, Picard rounds, total steps |

## 12. Open questions and next steps

The largest open question is R, the number of Picard rounds; Phase 1's kernels are done; what remains is the write-up and two team decisions. π0-size heads (HD = 256) move to Phase 5.

### Open questions

- **R on real weights.** Does Picard settle in 2–3 rounds for W = 4–5? Random weights may behave differently from a trained SmolVLA or π0 expert.
- **Picard's stopping noise in bf16.** How small is the round-to-round difference when both rounds use the same W? It sets the tightest usable tolerance.
- **Why flash2 is slow.** Answered by ncu: latency-bound at W = 1 (too few warps), shared-memory-bound at W ≥ 4 (section 7).
- **cuBLAS bookkeeping nodes.** What are the ~100 extra graph nodes per call? (Low priority; they cost little.)
- **Larger models.** At π0 size attention stacks worse; how much of the ceiling survives at 300M parameters (Phase 5)?

### Next steps

- [x] Run `test_fusion` and `test_forward` on Euler; record the fused q/k/v gain in both docs.
- [x] ncu profile of the attention kernels (utilization, occupancy, bank conflicts, stall reasons).
- [x] Attention v3a: split the keys across blocks with a softmax merge (W = 1): 34.0 → 21.6 µs, bf16 sampler 6.77 → 5.69 ms.
- [x] Attention v3b: head reuse and float4 loads: 15.7 µs at W = 1, 1.8–2.2x faster than v3a when stacked; bf16 sampler 5.29 ms; ceiling 2.94x.
- [ ] Benchmark harness: interleaved, repeated runs reporting median and spread (stacked-call timings vary up to 15% between runs). The v3b default is committed and verified (test_forward, test_bf16 pass; bf16 529.8 µs, 5.28 ms).
- [ ] Attention for π0-size heads (HD = 256): smaller tiles or bf16 K/V (Phase 5).
- [ ] Team decisions: GEMM of record (proposal: cuBLAS), main precision (proposal: bf16 with fp32 accumulation).
- [ ] Phase 2: Picard in PyTorch on CPU, measuring R vs tolerance, W, d and initial guess; then on trained weights.
- [ ] Phase 3: Picard sampler in CUDA on top of `forward(W)` plus a prefix-sum (scan) kernel and a convergence-check reduction.
