# Parallel Denoising for a Robot Action Model

**Running the denoising steps of π0's action expert in parallel on a GPU with Picard iteration, in our own CUDA kernels.**

ECE/CS 759 (High Performance Computing), UW–Madison, Fall 2026.
Team: Amogh Dixit, Khyathi Vagolu, Lekha Ravichandran, Maithil Mehta, Shivam Mittal.

| Result | Number |
|---|---|
| Sequential action expert, our CUDA engine vs our first version (small model) | **11.2 → 5.29 ms per chunk (2.12x)** |
| Sequential action expert at full π0 size, with our tensor-core attention | **93.3 → 30.0 ms per chunk (3.1x)** |
| Plain Picard iteration vs the best sequential baseline (same kernels) | **up to 1.28x** (small model), **1.24x** (π0 size) |
| Picard with a warm start from the previous action chunk, measured on GPU | **3.65x** (W = 10, R = 1) |
| Warm start on trained π0 with every action within 1% of the sequential answer | **1.25x** |
| Our reference model vs LeRobot's π0 | max difference **7.8e-6** |

The full write-up is in [`report/report.tex`](report/report.tex) (IEEE format) and [`docs/final-report.md`](docs/final-report.md).

---

## Contents

1. [Motivation](#motivation)
2. [Problem](#problem)
3. [Approach](#approach)
4. [Implementation](#implementation)
5. [Experimental setup](#experimental-setup)
6. [Results](#results)
7. [Takeaways](#takeaways)
8. [Repository layout](#repository-layout)
9. [Reproducing the results](#reproducing-the-results)
10. [Team and contributions](#team-and-contributions)
11. [References](#references)

---

## Motivation

Vision-language-action (VLA) models such as **π0** look at camera images and a text instruction and output the next
50 robot actions (an *action chunk*). The part that produces actions is a small transformer called the **action expert**.
It uses flow matching: it starts from random noise and refines it in **d = 10 denoising steps**.

Each step is a full pass through the network, and step k+1 needs the result of step k. So the 10 passes run strictly one
after another. At batch size 1, each pass is too small to fill a modern GPU, and most of the hardware sits idle while the
robot waits. Robots need actions fast, so this latency matters.

The question we ask: **can the 10 sequential steps be turned into a few batched GPU calls, so the idle hardware does
useful work?**

## Problem

The sampler integrates an ODE with Euler steps from t = 1 (noise) to t = 0 (actions):

```
x_{k+1} = x_k + dt · v(x_k, t_k),     dt = -1/d,   k = 0 … d-1
```

Here `v` is the action expert and `x` is a 50 × 32 action chunk.

**Picard iteration** rewrites the whole trajectory as a fixed point. Given a guess for every state, all velocities can be
computed *at once*, and a prefix sum updates the whole trajectory:

```
x_k^(r+1) = x_s + dt · Σ_{j=s}^{k-1} v(x_j^(r), t_j)
```

We use a **sliding window** of W steps: one stacked network call evaluates W states together, a prefix sum fixes them,
and steps whose values stop changing (two rounds agree within a tolerance) are accepted so the window slides forward.

If the window needs R rounds to cover all d steps and one W-stacked call costs c(W) single calls, then

```
speedup = d / (R · c(W))
```

So the method wins when **R is small** (few rounds) and **c(W) is small** (stacking is cheap). The project measures both,
in our own CUDA code, against the fastest sequential baseline we could build.

## Approach

![Sequential vs sliding-window Picard](report/figures/fig_schematic.png)

*Real windows from one LIBERO frame (W = 5, tol 1e-2). Each orange row is one stacked network call. Blue steps are
accepted. The goal is fewer rounds than the 10 sequential calls, with each round costing little more than one call.*

We built the project in five phases:

| Phase | Goal | Outcome |
|---|---|---|
| 1 | A fast, fair, profiled sequential baseline in CUDA | 5.29 ms per chunk, 2.12x faster than our first version |
| 2 | Picard in PyTorch: measure rounds R on random and trained π0 | R = 5–8 from noise, warm start up to 3.6x predicted |
| 3 | Picard in CUDA: scan, convergence check, fused update, graphs | 1.28x plain, 3.65x warm start, within 3% of the network-only ideal |
| 4 | Stacking cost c(W), own tensor-core GEMM, OpenMP CPU baseline | c(5) = 1.68, own GEMM 1.13x cuBLAS at W = 1 |
| 5 | Full π0 size on real LIBERO data, tensor-core attention | 3.1x faster sequential, Picard 1.24x |

## Implementation

**PyTorch reference** (`reference/`)
- `model.py`: the action expert (RMSNorm, RoPE, multi-query attention, GeGLU, time embedding) in three sizes:
  tiny, small (width 512, 8 layers) and π0 (width 1024, 18 layers).
- `picard.py`: sliding-window Picard for any velocity function, with tests.
- `trained_pi0.py`, `warmstart.py`: hook LeRobot's trained `pi0_libero_base` to measure R and warm starts on real robot data.

**CUDA inference engine** (`cuda/`), every kernel checked against PyTorch and a CPU double version before it is timed
- GEMM: naive, tiled, cuBLAS, and **our own bf16 tensor-core GEMM** (`gemm_tc`).
- Attention: naive, flash-style (v1, v2), v3a / v3b tuned for our shapes, and **tensor-core attention** (`attention_tc.cuh`) for π0 size.
- RMSNorm, RoPE, GeGLU, bf16 conversion, fused q/k/v projection.
- Whole forward pass with **stacked W states in one call**, captured as a **CUDA Graph**.
- bf16 weights and inputs with fp32 accumulation (fp32 kept as the accuracy reference).

**Picard on the GPU** (`cuda/model/picard.cuh`)
- Parallel **prefix sum (scan)** over the window, a **max-change reduction** for the stopping test, and a fused update kernel.
- `PicardSampler` runs in eager or CUDA Graph mode and matches the PyTorch rounds step by step.

**CPU baseline** (`cpu/`)
- OpenMP + SIMD versions of the scan and reductions, with the same interface as the GPU kernels.

```
for each round r:
    stacked forward:  v[s..s+W) = model(x[s..s+W), t[s..s+W))     # one GPU call, W states
    prefix sum:       x[k] = x[s] + dt · Σ v[s..k)                  # parallel scan
    convergence:      err[k] = max |Δx[k]| / std(x0)                # parallel reduction
    accept the leading steps with err < tol, slide the window
```

## Experimental setup

- **Hardware:** NVIDIA RTX 4000 Ada (Euler cluster, UW–Madison), batch size 1. CPU runs on a 48-core node.
- **Model:** our CUDA action expert at small and π0 size. Real weights from LeRobot's `lerobot/pi0_libero_base`.
- **Data:** the LIBERO robot manipulation benchmark (`lerobot/libero`, 40 tasks, 10 frames per second).
- **Baseline:** the fastest sequential sampler on the *same* kernels, with CUDA Graphs, so Picard is never compared against a slow baseline.
- **Timing:** medians of repeated runs. Profiled with Nsight Systems and Nsight Compute.
- **Accuracy:** every Picard result is compared against the sequential answer, frame by frame.

## Results

### 1. A fast sequential baseline: 2.12x from kernel work

![Optimization ladder](report/figures/fig_ladder.png)

Each step is measured on the same GPU. CUDA Graphs remove launch overhead, the fused q/k/v projection cuts three GEMMs
to one, our attention kernels are tuned to the action expert's shapes, and bf16 roughly doubles throughput. The final
model runs at **5.29 ms per chunk**. Every step was profiled with Nsight and checked against the GPU's measured roofline
(302 GB/s DRAM, 11–13.5 TFLOP/s fp32, 53+ TFLOP/s bf16).

### 2. Stacking is cheap: W steps for much less than W times the cost

![Cost of a stacked call](report/figures/fig_cw.png)

c(W) is the cost of one call with W stacked states divided by the cost of one single call. A value well below the dotted
c(W) = W line means the GPU was idle and stacking uses that idle capacity.
- Small model with cuBLAS: **5 steps cost 1.68 calls, 10 steps cost 2.83 calls**.
- At π0 size, our **tensor-core attention cut c(5) from 3.1 to 1.7** and made the sequential model **3.1x faster** (93 → 30 ms).

### 3. Rounds to converge on trained π0

![Rounds and predicted speedup](report/figures/fig_rounds.png)

On the trained π0 with real LIBERO frames, Picard from noise converges in **5 to 8 rounds** instead of 10 sequential
calls. Combined with the measured c(W), the best setting predicts **1.2–1.3x** at tolerance 1e-1.

### 4. Measured Picard speedup on the GPU

| Setting | Speedup over the best sequential baseline |
|---|---|
| Small model, plain Picard, W = 5, tol 1e-1 (CUDA Graphs) | **1.28x** |
| π0 size, plain Picard, W = 3, tol 1e-1, tensor-core attention | **1.24x** |
| Small model, warm start from the previous chunk, W = 10 | **3.65x** (R = 1, 1.44 ms per chunk) |

The CUDA sampler matches the PyTorch rounds step by step and runs **within 3% of the network-only ideal**, so the
prefix sum, reduction and bookkeeping add almost no overhead.

![Measured speedup at pi0 size](report/figures/fig_phase5.png)

At π0 size, the old attention kernel made stacking too expensive and Picard lost (orange-yellow line). The new tensor-core
attention turned this into a **1.24x win** at W = 3.

### 5. Warm start: reusing the previous action chunk

![Warm start](report/figures/fig_warmstart.png)

A robot calls the model again and again, and consecutive chunks are similar. Starting Picard from the previous
trajectory instead of from noise gives a median of **3.61x when re-planning every frame and 1.79x every 5 frames**
(predicted, trained π0 on LIBERO). With the strict requirement that **every action on every frame stays within 1%** of
the sequential answer, the gain is **1.25x** (every frame) and **1.08x** (every 5 frames).

### 6. Whole model

![Whole model time](report/figures/fig_amdahl.png)

Our kernels cut the action expert's share of a full π0 call from 93 ms to 30 ms, which takes the **whole model from
261 ms to 197 ms per chunk (1.32x)**. The vision-language prefix still runs in PyTorch and is now most of the time,
so it is the next target.

### 7. OpenMP CPU baseline

![OpenMP vs GPU](report/figures/fig_openmp.png)

At our size (1600 values per step), one AVX-512 CPU core runs the scan and reductions in 0.5–2.5 µs, comparable to a
single GPU kernel launch. At large sizes OpenMP scales **up to 16x on 48 cores**, SIMD gives **2–8x per core**, and the
GPU is still **1.65–2.2x faster** than the full CPU node.

## Takeaways

- **Kernel engineering gave the largest wins.** A carefully built bf16 CUDA engine (CUDA Graphs, fused projections,
  custom and tensor-core attention) made the sequential action expert **2.1x faster** at small size and **3.1x faster**
  at π0 size.
- **Stacking denoising steps is cheap on a GPU at batch size 1.** Ten steps in one call cost under three single calls,
  which is what makes parallel-in-time sampling possible at all.
- **Picard iteration works and gives a real speedup.** Up to **1.28x** from noise and **3.65x** with a warm start,
  with the CUDA sampler matching PyTorch round for round and adding under 3% overhead.
- **Warm starts are the most promising direction.** Robots re-plan often, consecutive chunks are close, and a good
  initial guess cuts the rounds sharply. Keeping every action within 1% still gives **1.25x**.
- **What would make it larger:** more denoising steps (Picard's predicted gain grows from 1.11x at d = 10 to 1.26x at d = 20), cheaper attention for stacked states, and
  moving the vision-language prefix into the same CUDA engine.

## Repository layout

| Path | What |
|---|---|
| `reference/` | PyTorch ground truth: model, sequential and Picard samplers, convergence and warm-start studies, π0 export |
| `cuda/kernels/` | GEMM (incl. own tensor-core GEMM), attention (naive to tensor-core), RMSNorm, RoPE, GeGLU, scan, reductions, Picard update |
| `cuda/model/` | Forward pass, sequential sampler, CUDA Graph wrapper, `PicardSampler` |
| `cuda/tests/` | One test per kernel and stage (checked vs PyTorch and CPU double), plus `bench_*` benchmark drivers |
| `cpu/` | OpenMP + SIMD CPU baseline for the scan and reductions |
| `scripts/` | Slurm job scripts for tests, benchmarks, c(W) sweep, π0 runs and profiling |
| `results/` | CSVs and tables behind every number |
| `docs/` | Per-phase summaries and deep dives, and the consolidated `final-report.md` |
| `report/` | IEEE report (`report.tex`), figures, and `make_figures.py` to rebuild them |
| `PLAN.md` | The five-phase plan |
| `hpc_project_proposal.pdf` | Original proposal |

## Reproducing the results

CUDA runs need an NVIDIA GPU (we used an RTX 4000 Ada, `sm_89`). The scripts target the Euler cluster's Slurm setup.

```bash
# Python reference (CPU is enough)
python -m venv .venv && .venv/bin/pip install -r reference/requirements.txt
.venv/bin/python reference/export.py --preset small        # weights + reference outputs -> data/small/
(cd reference && ../.venv/bin/python -m pytest -q)          # Picard tests

# CUDA (on a GPU node)
module load nvidia/cuda
make                                   # builds every cuda/tests/*.cu into build/
./build/test_forward data/small        # model vs PyTorch, then timing
./build/bench_picard data/small        # Picard vs sequential
sbatch scripts/run_tests.sh            # all tests as a job
sbatch scripts/run_cw.sh               # c(W) sweep

# OpenMP CPU baseline (no GPU)
make cpu && bash scripts/run_cpu.sh

# Figures for the report and this README
.venv/bin/python report/make_figures.py
```

π0-size runs on LIBERO use `scripts/export_pi0.sh` and `scripts/run_phase5_*.sh`. The trained-π0 convergence and
warm-start studies use `reference/trained_pi0.py` and `reference/warmstart.py`. See `CLAUDE.md` for the full layout and
the rules we used to keep timings honest.

## Team and contributions

| Member | Phase | Work |
|---|---|---|
| **Maithil Mehta** | 1 | PyTorch reference and export, all CUDA kernels of the sequential model, forward pass and sampler, CUDA Graphs, bf16 path, fused q/k/v, Nsight profiling, roofline |
| **Amogh Dixit** | 2 | Picard iteration in PyTorch with tests, convergence study, R on trained π0 with LIBERO data, warm-start experiment, stricter stopping rules |
| **Shivam Mittal** | 3 | Scan, reduction and fused Picard update kernels, CUDA Picard sampler (eager and graph), tests vs PyTorch rounds, GPU benchmarks, warm start on GPU |
| **Lekha Ravichandran** | 4 | OpenMP + SIMD CPU baseline and scaling study, c(W) sweep with per-kernel breakdown, own bf16 tensor-core GEMM |
| **Khyathi Vagolu** | 5 | Proposal and plan, matching our model to π0, real weight and prefix export, π0-size CUDA runs, tensor-core attention, whole-model timing, consolidated results |

## References

- K. Black et al., *π0: A Vision-Language-Action Flow Model for General Robot Control*, arXiv:2410.24164, 2024.
- A. Shih et al., *Parallel Sampling of Diffusion Models* (ParaDiGMS), NeurIPS 2023.
- Y. Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023.
- B. Liu et al., *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*, NeurIPS 2023.
- LeRobot: https://github.com/huggingface/lerobot
