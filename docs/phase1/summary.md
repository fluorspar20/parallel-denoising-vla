# Phase 1 Summary — Parallel Denoising VLA

_Last updated 2026-11-15. Repo copy of the Phase 1 summary Claude Doc (https://claude.ai/artifact/3yLSTTu3iDtJJfE4vLPZYu). Every number and step in detail: [deep-dive.md](deep-dive.md)._

## The project in one page

Phase 1 is done: we have a correct, profiled GPU version of a robot-policy "action expert" that produces one action chunk in 5.3 ms (bf16, 2.1x faster than our first version), and a best-case estimate that our parallel trick could make it about 2.6–2.9x faster still.

**What the model does.** A VLA (vision-language-action) model such as π0 looks at a camera image and an instruction, then outputs the next 50 robot actions (an "action chunk"). The part that outputs actions is a small transformer called the action expert. It starts from random noise and cleans it up in d = 10 small steps ("denoising"). Each step is one full pass through the network.

**Why it is slow.** Step k+1 needs the result of step k, so the 10 network calls run one after another. On a GPU each call is small, so most of the GPU sits idle. Think of a kitchen that cooks 10 dishes in a strict queue even though it has room for many at once.

**Our idea.** Instead of waiting, *guess* all W upcoming steps, evaluate them in ONE batched network call ("stacking"), fix the guesses with a running sum (a parallel prefix sum), and repeat until the guesses stop changing (Picard iteration). If the guesses settle in R rounds, we replace d sequential calls by R batched calls.

**The one formula to remember.**

```
speedup = d / (R · c(W))
```

- d = number of denoising steps (10).
- R = number of Picard rounds until the answer stops changing. Unknown yet; Phase 2 measures it.
- c(W) = how much longer one call with W stacked steps takes than a call with 1 step. If stacking 4 steps costs only 1.5x one step, c(4) = 1.5.

Phase 1 measured c(W) on the real GPU. Phase 2 measures R.

## What Phase 1 had to deliver

Phase 1's job was a fair, profiled sequential baseline: the normal 10-step sampler, running on the GPU as fast as we can reasonably make it, and an explanation of where every microsecond goes.

**Why "fair" matters.** Any speedup we report is "Picard time vs sequential time". If the sequential version is sloppy, Picard looks great for the wrong reason. We saw this happen: on our first, unoptimized baseline the best-case Picard speedup looked like 1.79x; after making the baseline faster with CUDA Graphs it dropped to 1.62x. A reviewer would rightly reject a speedup over a weak baseline.

**Why "profiled".** We need to know which parts of the network are expensive and which parts get cheaper per step when we stack steps. That decides where optimization effort pays off, and it is the data behind c(W).

The plan's exit rule: get within ~2x of the memory-bound ideal, *or* explain the gap with a profile. We now meet both: fp32 runs at 1.95x the memory-bound ideal, and the profile explains the rest.

## What we did, and why each step

We built the model bottom-up, testing every piece against a PyTorch "ground truth" before trusting it, then profiled and optimized the whole thing.

1. **PyTorch reference model (1a).** A small π0-style action expert (8 layers, width 512, 30.7M parameters) plus the 10-step sampler, exported as raw files. *Why:* every CUDA result needs an answer key to be checked against.
2. **CUDA scaffolding (1b).** Helpers to load data, compare results, and time kernels; Slurm scripts for Euler; a check that we got the right GPU model. *Why:* Euler mixes two GPU models under one name, and their timings are not comparable.
3. **Matrix multiply (GEMM).** Our own naive and tiled versions, plus NVIDIA's cuBLAS. *Why:* GEMMs are most of the work. cuBLAS was 4-5x faster than ours, so we use it for headline numbers and keep ours as a comparison.
4. **Precision test.** Same GEMM in fp32, tf32, fp16 and bf16. *Why:* 16-bit numbers halve the bytes to read and unlock tensor cores. bf16 made stacking much cheaper (raising the best-case speedup ceiling from 1.3x to 3x for one GEMM) at ~0.2% error per GEMM.
5. **The other kernels.** RMSNorm, RoPE, attention, GeGLU, each checked against PyTorch. *Why:* we need the full network on the GPU. Lesson: small kernels cost a fixed ~2 microseconds just to launch, so they are nearly free to stack.
6. **Full model and sampler (1d).** All kernels wired together and checked layer by layer; one stacked call reproduces 10 sequential calls. *Why:* this is the real baseline, and the stacked call is exactly what Picard will use.
7. **Profiling (nsys).** A timeline of every kernel. *Why:* to replace guesses with measurements. It showed GEMMs at 67% and attention at 26% of the fp32 call.
8. **CUDA Graphs.** Record all ~150 GPU operations once, replay them with one command. *Why:* to remove CPU launch overhead. It saved only 7%, which proved the GPU (not the CPU) was the bottleneck.
9. **bf16 in the full model.** *Why:* the profile said weight reading dominates, and bf16 halves it. Result: 1.41x faster, and the Picard ceiling went up.
10. **Fused q/k/v projection.** Three small GEMMs per layer merged into one. *Why:* the bf16 profile showed each small GEMM costs ~5 microseconds no matter how tiny. Result: 117 µs saved per bf16 call (15%), twice what we predicted, with identical outputs.
11. **Attention v3a.** Each step's keys are split into chunks handled by separate groups of GPU threads, then the partial results are merged exactly. *Why:* the ncu profiler showed attention at one step used only ~8 of 48 possible warps per GPU core. Result: attention 1.57x faster, bf16 sampler 6.77 → 5.69 ms.
12. **Attention v3b.** One warp now serves all 8 attention heads of a token, which share the same keys, so each key read from fast memory is used 8 times. *Why:* ncu showed stacked steps were limited by fast-memory traffic. Result: 1.4x faster than v3a at one step and ~2x when stacked; bf16 sampler 5.29 ms, and the best-case Picard speedup rose to 2.94x.

## Key numbers

The best sequential baseline produces an action chunk in 5.29 ms, 2.12x faster than where we started, and the best-case Picard speedup on top of it is 2.6–2.9x (about 1.8–2.1 ms per chunk). Stacked-call timings varied up to 15% between runs, so final numbers need medians over repeated runs.

| Version (sequential unless noted) | Time per action chunk | Speedup vs start |
| --- | --- | --- |
| fp32, plain launches | 11.2 ms | 1.00x |
| fp32 + CUDA Graphs | 10.3–10.8 ms | ~1.07x |
| fp32 + Graphs + fused q/k/v | 9.56 ms | 1.17x |
| fp32 + … + attention v3b | 8.08 ms | 1.39x |
| bf16 + CUDA Graphs | 7.47–7.53 ms | 1.49x |
| bf16 + Graphs + fused q/k/v | 6.76 ms | 1.66x |
| bf16 + … + attention v3a | 5.69 ms | 1.97x |
| **bf16 + Graphs + fused q/k/v + attention v3b (best baseline)** | **5.29 ms** | **2.12x** |
| Picard bf16, W = 5 (best case, if R = 2) | ~1.8–2.1 ms (estimate) | ~5.3–6.2x |

**Where one bf16 network call spent its time before the q/k/v fusion (782 µs of GPU work):** attention 36%, the small q/k/v/o matrix multiplies 22%, the large matrix multiplies 25% (already at 77–87% of memory speed), everything else 17%. Both big items were fixed afterwards.

**Stacking cost and best-case Picard ceiling with the current model** (bf16 + Graphs + fused q/k/v + attention v3b, `test_attn_model`, euler01). Ceiling = d / (R · c(W)) with the fewest possible rounds R = max(2, ⌈d/W⌉):

| W | R | One call (µs) | c(W) | Ceiling | Best-case Picard time per chunk |
| --- | --- | --- | --- | --- | --- |
| 1 | 10 | 528 | 1.00 | 1.00x | 5.28 ms (sequential) |
| 2 | 5 | 599 | 1.13 | 1.76x | 3.00 ms |
| 3 | 4 | 731 | 1.38 | 1.81x | 2.92 ms |
| 4 | 3 | 793 | 1.50 | 2.22x | 2.38 ms |
| **5** | **2** | **897** | **1.70** | **2.94x** | **1.79 ms** |
| 8 | 2 | 1281 | 2.42 | 2.06x | 2.56 ms |
| 10 | 2 | 1463 | 2.77 | 1.81x | 2.93 ms |
| 16 | 2 | 2203 | 4.17 | 1.20x | 4.41 ms |

Stacking pays off most at W = 5 because 10 steps then split into exactly 2 rounds. A second run measured the W = 5 call at 1030 µs (ceiling 2.56x), hence the 2.6–2.9x range. These are ceilings: the real speedup depends on R, which Phase 2 measures.

## What it means for the project

The parallel idea is still alive, and Phase 1 told us exactly what limits it.

- **bf16 helps twice.** It makes the sequential baseline 1.4x faster *and* makes stacking cheaper (4 stacked steps cost 1.51x one step, vs 2.05x in fp32). Most optimizations shrink Picard's advantage; this one grew it.
- **Attention was the anchor.** It was the biggest single cost (~42% of a bf16 call before attention v3a) and stacked poorly, so speeding it up raised both the baseline and the ceiling. The ncu profiler showed why: at one step there was too little parallel work (only ~8 of 48 possible warps per GPU core, all mostly waiting for memory), while with 4+ stacked steps it was limited by shared-memory traffic. Attention v3a fixed the one-step case and v3b the stacked case; attention is now ~24% of a bf16 call and stacks far better (5 steps cost 2.7x one step, was 3.5x).
- **R is the deciding unknown.** All ceilings above assume Picard settles in the fewest possible rounds. If W = 5 needs 3 rounds instead of 2, the 2.6–2.9x ceiling drops to about 1.7–2.0x. Phase 2 measures R.
- **bf16 sets a noise floor.** bf16 answers differ from fp32 by about 1% in velocity and 0.3% in final actions, and simply stacking steps changes bf16 results by ~0.7%. Picard's "close enough to the sequential answer" threshold must sit above that, or it will never count as converged.
- **Smaller models benefit more.** At π0's larger head size, attention stacks much worse (c(16) went from 2.5 to 5.8 for RoPE, and attention behaves similarly). Our speedup is partly a property of model size, worth stating in the report.

## Open decisions and next steps

Two team decisions and one small task remain before Phase 1 is closed.

**Decisions for the team**

- [ ] GEMM of record for headline numbers. Proposal: cuBLAS for headline results, our own tiled GEMM reported as a comparison (it was 4–5x slower).
- [ ] Main precision. Proposal: bf16 weights and GEMMs with fp32 accumulation, fp32 kept as the accuracy reference.

**Remaining Phase 1 work**

- [x] Run test_fusion on Euler and record the fused q/k/v gain. Done: 117 µs saved per bf16 call (675 µs), 120 µs per fp32 call (956 µs).
- [x] Profile attention with ncu to find out why it is slow. Done: starved of parallel work at one step; limited by shared memory when steps are stacked. No bank conflicts.
- [x] Attention v3a and v3b. Done: attention 34 → 15.7 µs per layer at one step and ~2x faster when stacked; bf16 sampler 5.29 ms; best-case Picard ceiling 2.94x. Phase 1's exit target (within ~2x of the memory-bound ideal) is met in fp32 (1.95x).
- [x] Write up the roofline numbers (302 GB/s, ~11–13.5 TFLOP/s fp32, ridge ~45 FLOP/byte) in PLAN.md. Done.
- [ ] Benchmark harness: repeated, interleaved runs reporting medians (timings vary up to 15% between runs). Large π0-size attention heads move to Phase 5.

**Then Phase 2:** the Picard algorithm in PyTorch on CPU (no GPU queue needed) to measure R, ideally also on trained SmolVLA / π0 weights, since R on random weights may differ.
