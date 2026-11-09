# Running denoising steps in parallel for a robot action model (ECE/CS 759 project)

Flow-matching VLA action experts (pi0, SmolVLA) generate an action chunk by running `d` denoising steps one after another.
This project tests whether several steps can be evaluated in one batched network call and fixed with a parallel prefix sum
(Picard iteration), using our own CUDA kernels. See `hpc_project_proposal.pdf` for the proposal and `PLAN.md` for the 5-phase plan
(including how the reviewer feedback in `feedback.txt` is addressed).

**Status:** Phase 1 (sequential baseline) is validated and profiled; remaining Phase 1 work is a GEMM-only row-count sweep, an attention fix and (low value, see below) CUDA Graphs. Picard / batching kernels are not started.
**Key finding so far:** the baseline's tiled GEMM runs at only ~6-8% of DRAM bandwidth (limited by its own inner loop, not by memory), so it is *not* in the memory-bound regime the Picard idea relies on. See "Results".

## The model and the baseline sampler
A small pi0-style action expert with random, seeded weights (config in `python/ref_model.py`):
hidden 512, 6 layers, 8 query heads sharing 1 KV head (MQA), head dim 64, GeGLU MLP 2048, RMSNorm, RoPE,
50 action tokens (x 32 dims) + 1 state token, a fixed random 256-token prefix K/V cache standing in for the VLM, `d = 10` steps.

Sequential Euler sampler: `x_1 ~ N(0,I)`, then for `t = 1 .. 0`: `v = f(x_t, t)`, `x += dt * v`, `dt = -1/d`.
Simplifications versus real pi0: no attention mask (the state token is visible to action tokens), random weights, no real vision/language prefix.

## Layout
```
python/ref_model.py     PyTorch ground-truth model (fp32); weights stored [in,out] so y = x@W + b
python/sampler_ref.py   sequential Euler sampler (can record every x_t, v_t)
python/export.py        dumps weights, inputs, per-layer activations, per-step x/v, final actions to data/*.bin + config.txt
cuda/common.cuh         error macros, config + .bin loaders
cuda/kernels.cuh        naive GEMM, 32x32 shared-memory tiled GEMM, RMSNorm, time embedding, RoPE, MQA attention, GeGLU, axpy
cuda/model.cuh          one velocity evaluation (batch = 1) + sequential sampler; --gemm naive|tiled; optional per-kernel event timing (tags gemm_qkv, attention, ...)
cuda/main.cu            validates against the PyTorch export, times a whole action chunk, prints a per-kernel breakdown (--no-breakdown to skip)
cuda/roofline.cu        measures this GPU's DRAM bandwidth, fp32 FMA throughput and the roofline ridge point
cuda/Makefile           builds `baseline` and `roofline`; nvcc, ARCH=sm_89 (RTX 4000 Ada) by default
run_baseline.sbatch     Slurm job for the `instruction` partition (loads nvhpc + gcc/12.2.0, builds, runs naive and tiled)
run_profile.sbatch      Slurm job: roofline + timing/breakdown + nsys (timed loop only) + ncu speed-of-light for GEMM and attention
data/                   exported tensors (~90 MB, regenerate with export.py)
PLAN.md                 5-phase project plan
```
Conventions the CUDA code relies on: row-major `[rows, features]` activations (rows = state + 50 action tokens), linear weights `[K, N]`,
attention keys = `[prefix ; suffix]`, RoPE on suffix q/k with positions `P .. P+50`.

## How to run
**Reference + export (any machine with PyTorch; local env was `conda activate hpc759`):**
```bash
python python/export.py --out data        # also prints PyTorch CPU eager latency (~250 ms/chunk on the dev Mac)
```
**CUDA baseline on Euler (the login node has no GPU; only the `instruction` partition is usable):**
```bash
scp -r cuda data run_baseline.sbatch vagolu@euler.engr.wisc.edu:~/project/
ssh vagolu@euler.engr.wisc.edu 'cd ~/project && sbatch run_baseline.sbatch'   # then: cat baseline_<jobid>.out
```
Notes: CUDA 12.4 from `module load nvidia/nvhpc/24.5` rejects gcc > 13, hence `module load gcc/12.2.0`.
`nvcc` is not available on macOS, so CUDA code can only be built and run on Euler.
Manual run: `./cuda/baseline data --gemm tiled --iters 100` (`--steps d`, `--no-check`, `--no-breakdown` also available).
Profiling: `sbatch run_profile.sbatch` (writes `profile_<jobid>.out`, `prof_tiled.nsys-rep`). `nsys`/`ncu` live under `/opt/apps/nvhpc/24.5/Linux_x86_64/24.5/compilers/bin/`.

## Results so far
**Correctness (all GEMM modes):** CUDA output vs PyTorch, error as max-abs-error / max|reference|:
embedding 2.5e-6, every layer <= 1.1e-5, first velocity 8.7e-6, final 10-step action 3.1e-6. The program exits non-zero if the velocity or the final action exceeds 1e-3.

**Latency of one action chunk (10 sequential steps), RTX 4000 SFF Ada, 100 timed iterations, median:**

| GEMM | ms / chunk | ms / step |
|---|---|---|
| naive (one thread per output) | 32.1 | 3.21 |
| tiled (32x32 shared memory) | 29.2 | 2.92 |

A later job (same GPU model, different node) gave tiled 29.0 / naive 31.4 ms per chunk. An earlier run on a plain "RTX 4000 Ada" node gave naive 28.2 / tiled 28.8, so timings differ by node type; always record the GPU name.
A cuBLAS `Sgemm` variant (code since removed, to be re-added in Phase 4) ran at 13.9 ms / chunk (1.39 ms/step), ~2x faster than tiled.

**Measured roofline (RTX 4000 SFF Ada, `cuda/roofline.cu`):** read bandwidth 266 GB/s (theoretical ~280), copy 247 GB/s, fp32 FMA 15.6 TFLOP/s, L2 40 MB.
Ridge point 58.7 FLOP/B, so an fp32 GEMM with M rows (~M/2 FLOP/B) turns compute-bound near M ~ 117 rows = ~2.3 denoising steps of 51 rows.
One step reads ~90 MB of weights => memory-bound ideal ~0.34 ms/step (~3.4 ms/chunk). Tiled is ~8.5x off that, cuBLAS ~4x.

**Per-kernel breakdown (tiled, per 10-step chunk, `nsys` and built-in event timing agree):**

| Kernel | ms / chunk | share |
|---|---|---|
| MLP gate+up GEMMs | 9.2 | 30% |
| MLP down GEMM | 6.4 | 21% |
| attention | 5.5 | 18% |
| QKV GEMMs | 5.2 | 17% |
| output-proj GEMM | 1.8 | 6% |
| embed GEMMs | 1.0 | 3% |
| rmsnorm + rope + geglu + time-emb + axpy | ~1.3 | ~4% |

(`nsys`: `gemm_tiled` 79% of kernel time, `attention_kernel` 19%.)

**What this shows**
- **Launch overhead is not the bottleneck at this size.** Wall time ~= sum of kernel time (gaps ~0); `cudaLaunchKernel` ~3 us/call, ~2.7 ms CPU per chunk vs ~29 ms GPU. CUDA Graphs / fusion of the small kernels could save at most ~5% here. Worth reporting as a measured result; it matters more once the GEMM gets faster.
- **The tiled GEMM is not memory-bound.** `ncu`: only ~6-8% of DRAM throughput; limited by L1/shared-memory and SM throughput (L1 ~82-85%, SM ~53-75%) with grids that are too small (16x2 or 64x2 blocks, 0.7 waves). (`ncu` locks clocks to base, so its durations are ~3x longer than real runs; treat percentages as indicative.)
- **Attention is L1-bound** (DRAM <1%): uncoalesced K reads (each thread reads a different 256-byte-strided key row) and only half the threads active in the P*V phase.
- **Implication for Picard:** the idea needs a W-step call to cost about the same as a 1-step call, i.e. a weight-bandwidth-bound GEMM. A kernel that is bound by its own inner loop will likely scale ~linearly with rows (c(W) ~ W) and show no gain for reasons unrelated to the algorithm. cuBLAS (closer to memory-bound) is the fairer kernel for the experiment; the own GEMM would need register blocking / split-K to compete. Even an ideal fp32 GEMM only has room for ~2 steps per call, so an fp16/bf16 tensor-core path is needed for larger windows.

**Picard probe (PyTorch, random weights, full window, d = 10, 3 seeds):** relative error of the final action vs the sequential sampler by round:
~2e-1 (round 1), 8e-2, 2e-2, 5e-3, 8e-4 (round 5), 1e-4 (round 6), ~1e-5 (round 7), ~1e-6 (round 8). So R is about 5-6 for a 1e-3..1e-4 tolerance,
which caps the ideal speedup `d / (R c)` near 2x at c = 1. This is for random weights; trained weights (SmolVLA / pi0) must be measured. The probe script is not in the repo yet (it lives in the session scratchpad).

## Known limitations / next steps
- Batch size is hard-wired to 1; Picard needs W independent steps per call (per-sequence attention over own suffix + shared prefix) - Phase 3.
- fp32 CUDA cores only; measured ridge puts the GEMM compute-bound after only ~2 stacked steps, so fp16/bf16 tensor-core paths are planned (Phase 4).
- Next measurement: a GEMM-only sweep over M = 51..816 for every layer shape (achieved GB/s and GFLOP/s, tiled vs cuBLAS) to see whether c(W) can be flat *before* building batching.
- CUDA Graphs / fusion not yet applied (expected gain <= ~5% on the current kernels); attention kernel not yet optimised.
- Model is small (~90 MB weights); a realistic ~300M-parameter expert is a Phase 5 goal.
- The CUDA sources were written without a local compiler and validated only through the Euler runs above.
