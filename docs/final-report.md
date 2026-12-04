# Parallel denoising for a VLA action expert — consolidated report (Phases 1–5)

_ECE/CS 759 team project. 2026-12-03. Sources: `docs/phase{1..5}/summary.md` (team summaries), the deep dives, `docs/phase5/report.md`
and the CSVs in `results/`. Every number below is taken from those files; the command and node for each are in them._

## 1. Problem statement

A vision-language-action (VLA) model such as π0 looks at camera images and an instruction and outputs the next 50 robot
actions (an action chunk). The part that outputs actions is a small transformer, the **action expert**. It starts from random
noise and cleans it up in **d = 10 denoising steps**; each step is a full pass through the network, and step k+1 needs step k's
result, so the 10 calls run in a strict sequence. At batch size 1 each call is small and the GPU is mostly idle.

**Hypothesis.** The 10 steps can be run as a few **batched** network calls:
- guess the next W states and evaluate all of them in one **stacked** call (W states, shared prefix);
- fix the guesses with a **prefix sum** over the per-step updates;
- repeat until the guesses stop changing (**Picard iteration**, with a sliding window).

If the guesses settle in R rounds and a W-stacked call costs c(W) single calls, then

```
speedup = d / (R · c(W))
```

**Goals.** Implement this in our own CUDA kernels; measure c(W) and R; compare against the **best sequential baseline running the same
kernels**; report absolute time per chunk, the error against the sequential answer, and the whole-model effect. Be honest if the
speedup is small or absent. Course topics covered: CUDA kernels (GEMM, attention, scan, reductions), profiling, CUDA Graphs,
OpenMP/SIMD on the CPU.

**Setup common to all phases.** Euler cluster, `instruction` partition, RTX 4000 Ada (the "SFF" variant under the same Slurm
label is slower and is used for correctness only; `scripts/check_gpu.sh` aborts timing runs on it). bf16 weights with fp32 accumulation
(fp32 as accuracy reference), cuBLAS as GEMM of record, CUDA Graphs for model-level timings, batch size 1.

## 2. Headline results

| | Small model (width 512, 8 layers; Phases 1–4) | π0 size on real data (width 1024, 18 layers; Phase 5) |
|---|---|---|
| Sequential chunk, bf16, best kernels | **5.29 ms** (2.12x faster than our first version) | 93.3 ms first; **30.0 ms** after the tensor-core attention |
| Stacking cost c(5) | 1.70 | 3.08 (old attention) → **1.70** (tensor-core attention) |
| Rounds R from noise, d = 10 | 5–8 (random and trained weights) | 5–8 |
| Plain Picard from noise, loose tol (1e-1) | **1.28x** | 0.89x → **1.24x** after the attention fix |
| Plain Picard, error-safe tolerance | 1.02–1.07x | ~1.0x (0.94–1.09x) |
| Warm start from previous chunk, best case | **3.65x** (W = 10, R = 1) | 2–3x (W = 5–10), own-trajectory guess |
| Warm start with ≤ 1% worst-case error (Phase 2, trained π0) | 1.1–1.25x | not re-measured |
| Whole model (PyTorch PaliGemma prefix included) | n/a | ~1.03x |

**One-paragraph conclusion.** At d = 10, plain Picard iteration gives **at most ~1.2–1.3x and about 1.0x once the answer must stay at
the bf16 precision floor on every frame**; a warm start from the previous chunk can reach 2–3.6x when consecutive chunks are
within ~1% of each other, but its safe gain is ~1.1–1.25x. The largest practical speedup in the project came from the **kernels**
(the sequential baseline got 2.1x faster in Phase 1 and 3.1x faster at π0 size in Phase 5), not from the Picard algorithm. The method
is not a robust win at d = 10; it is a modest gain at loose tolerance and a large one only with a nearly correct initial guess.

## 3. What was done, phase by phase

### Phase 1 — a fair, profiled sequential baseline (done)

Why it matters: any Picard speedup is "Picard time ÷ sequential time", so a sloppy baseline flatters the method (we saw 1.79x on our
first baseline fall to 1.62x once CUDA Graphs were added).

Built bottom-up, each piece checked against a PyTorch "answer key" (`reference/model.py`) before it was timed: GEMM (own naive and
tiled, plus cuBLAS: ours was 4–5x slower, so cuBLAS is the GEMM of record), RMSNorm, RoPE, multi-query attention, GeGLU, the
full model and the Euler sampler. Then profiled (nsys, ncu) and optimised:

| Step | Effect (bf16, small model, one chunk) |
|---|---|
| fp32, plain launches | 11.2 ms |
| + CUDA Graphs | 10.3–10.8 ms (only 7%: GPU, not CPU, was the limit) |
| + fused q/k/v projection | 9.56 ms |
| bf16 weights (fp32 accumulate) | 7.5 ms (1.41x; halves the weight bytes) |
| + fused q/k/v | 6.76 ms |
| + attention v3a (key chunks split over thread groups, exact merge) | 5.69 ms |
| + attention v3b (one warp serves all 8 heads sharing the keys) | **5.29 ms** (2.12x total) |

Measured roofline: 302 GB/s DRAM, ~11–13.5 TFLOP/s fp32, ≥ 53 TFLOP/s bf16 tensor cores. fp32 ran at 1.95x the memory-bound ideal.
Measured c(W) with the best kernels: c(2) = 1.13, c(5) = 1.70, c(10) = 2.77, giving a best-case ceiling of 2.94x at W = 5 *if* R = 2.
Lessons: bf16 helps both the baseline and stacking; attention was the anchor (35–40% of a call, stacked poorly); small kernels cost a
fixed ~2 µs launch so stacking them is nearly free; bf16 noise floor ≈ 0.7% in velocity from stacking alone.

### Phase 2 — how many rounds? Picard in PyTorch (done)

`reference/picard.py` (sliding-window Picard for any velocity function; 24 tests), swept over tolerance, W, d and initial guess, on
random weights and on **trained π0** (`lerobot/pi0_libero_base`, 16 LIBERO frames, Euler job 122813).

- **R = 5–8 at d = 10 on both random and trained weights.** Predicted speedup at most ~1.2–1.3x (tol 1e-1) and ~1.0–1.1x at usable
  tolerances: **plain Picard is a no-go at d = 10.**
- **Correction to Phase 1's ceiling:** because a state is accepted only after two rounds agree on it, even a velocity field that
  ignores x needs R = 4 at W = 5. The real ceiling is ~1.6–1.9x, not 2.94x.
- **Why:** trained paths are straighter than random ones (velocity sensitivity 0.66 vs 1.98) but straightness does not predict R; what
  matters is how strongly v depends on x over the whole interval (error after r rounds ~ (L·T)^r / r!, L·T ≈ 1). Picard pays off when
  d is large (hundreds of steps); flow-matching VLAs use ~10 steps on purpose.
- **Warm start** (previous call's trajectory as the first guess): median R drops to 1–3 and the predicted speedup is 1.8–3.6x when the policy
  is re-run every ≤ 5 frames; gone beyond 10 frames (LeRobot's default re-plans every 50). But under a **1% worst-case action-error limit**
  only **~1.1–1.25x** remains: the stopping test measures change, not error, and accepts warm guesses that barely move.
  Stricter rules (real dims only, two-round confirmation) did not rescue it.

### Phase 3 — Picard in CUDA (done, pending review)

Scan (serial and Hillis–Steele), convergence reductions, a fused scan + update + converge + advance kernel, and `PicardSampler` (copy or
warm-start init; eager or graph mode with one 4-byte host sync per round). Validated round by round against PyTorch (windows, errors and advances
identical, states within 5e-6); graph mode bit-identical to eager.

- Plain Picard (bf16, regular card): **1.28x** at tol 1e-1 (W = 5, R = 5), **1.07x** at tol 1e-2 (W = 2, R = 8), vs the 5.23 ms sequential graph.
  Graph mode is within ~3% of the network-only ideal, so the limit is R and c(W) — the algorithm — not the implementation.
- Warm start, scene unchanged: **3.65x** (W = 10, R = 1), 2.89x (W = 5), 1.72x (W = 2). The gain fades with chunk-to-chunk change:
  ~3.5x at 0%, ~1.5x at 1%, ~1.1x at 3%, none at 33%.
- fp32 is worse (c(10) = 4.4 instead of 2.7): best 1.14x.

### Phase 4 — OpenMP / SIMD CPU baseline for scan and reduction (done, branch `openmp`)

The course-topic deliverable. CPU versions of the Picard scan and reductions with OpenMP + AVX-512, same interface and results as the GPU kernels
(all checks pass; OpenMP equals serial at every thread count).

- At our size (n = 1600) one AVX-512 core (0.5–3 µs) **keeps up with one GPU launch (1.7–2.6 µs)** and more threads hurt (8–16 threads 2–6x slower).
  The GPU's time there is its fixed launch cost, which is why Phase 3 fuses these kernels. It does not mean running them on the CPU (the data is on the GPU).
- At n = 2^20 the **GPU is 3–4.5x faster**; OpenMP scales 2.5–11x on 16 cores and stops at ~8 threads when memory-bound; SIMD gives 2–8x per core.
  Loop order alone gave 6.7x (column-by-column vs steps-outer, unit stride).

### Phase 5 — the real π0 size on real data (done; this report's focus)

1. **Match the real model.** Our reference expert equals LeRobot's π0 denoise step and sampler (worst rel err 7.8e-6 on 4 real frames, tol 1e-4):
   the robot-state token's K/V are computed once and appended to the prefix, padded prompt tokens are dropped, RoPE positions follow the valid
   prefix (`docs/phase5/model-diff.md`). 174/174 expert weights equal the checkpoint.
2. **Export** real weights and per-frame prefix K/V, noise and reference trajectories (`reference/export_pi0.py`; 4 frames, prefix 526–534 tokens).
3. **CUDA at π0 size.** The CUDA model loads the export unchanged; all CUDA tests pass on frame_00.
4. **First measurement: a no-go.** 9.3 ms per call, 93 ms per chunk, c(5) = 3.08; plain Picard 0.4–0.94x.
5. **Profile and fix.** nsys: attention was 73% of a W = 1 call and 86% at W = 5 (existing kernels all ran at 0.6–0.9 TFLOP/s at head dim 256).
   We wrote a **tensor-core attention** from cuBLAS GEMMs plus a softmax kernel (`cuda/kernels/attention_tc.cuh`, `PDVLA_ATTN=tc`, bf16): the
   prefix scores of all W steps and 8 heads are one GEMM, the own-step scores a batched GEMM, P@V two GEMMs; 11–24x faster in isolation;
   whole-model bf16 error within the 5e-2 tolerance; 17/17 CUDA tests pass with it.
6. **Re-measure** on the regular RTX 4000 Ada (`euler04`), 4 frames, `tc` vs the old kernel (`results/phase5/{tc,v3a}`).

## 4. Phase 5 results in detail

**Calls** (bf16; c(W) = W-stacked call / single call):

| W | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| old kernel, us | 9341 | 14244 | 19606 | 24312 | 28810 | 35461 | 40095 | 46062 | 49912 | 54400 |
| old c(W) | 1.00 | 1.52 | 2.10 | 2.60 | 3.08 | 3.80 | 4.29 | 4.93 | 5.34 | 5.82 |
| tc, us | 3059 | 3490 | 4085 | 4741 | 5196 | 6060 | 6814 | 9155 | 8976 | 9398 |
| tc c(W) | 1.00 | 1.14 | 1.34 | 1.55 | 1.70 | 1.98 | 2.23 | 2.99 | 2.93 | 3.07 |

(The jump at W = 8 is a cuBLAS algorithm switch.) The weight-streaming floor is ~2 ms; a tc W = 1 call is 3.06 ms.

**Plain Picard from noise** (sequential graph: 30.0 ms with tc, 93.3 ms with the old kernel; each uses its own kernel as baseline; median over 4 frames):

| tol | W = 2 | W = 3 | W = 5 | W = 10 | old kernel, W = 2 / 5 |
|---|---|---|---|---|---|
| 1e-1 | 1.15x (R 8) | **1.24x** (R 6) | 1.17x (R 6) | 0.85x | 0.89x / 0.71x |
| 3e-2 | 1.09x | 1.01x | 1.06x | 0.76x | 0.85x / 0.65x |
| 1e-2 | 1.02x | 0.95x | 0.95x | 0.67x | 0.79x / 0.58x |

`d / (R·c(W))` matches the measurement within 10% for W ≤ 5.

**Error on the 7 real action dims.** Sequential bf16 is itself 3.6e-3 off LeRobot fp32 (the precision floor; 2.5e-3 with the old attention, because
`tc` rounds the attention probabilities to bf16). Median Picard error stays at the floor, but **one frame (`frame_02`, dataset frame 1733) drifts
at loose tolerance** (1.2e-1 at tol 1e-1, W = 3; 5.9e-2 at tol 3e-2, W = 5; 2.1e-2 at tol 1e-2, W = 5), identically with the old kernel. Error-safe settings
(tol 1e-2 with W = 2–3, or tol 3e-2 with W = 3) give **0.94–1.09x**.

**Warm start, best case** (guess = the frame's own sequential trajectory, tol 1e-2): W = 2 1.38–1.66x (median 1.41x), W = 5 1.98–2.90x (median 2.47x), W = 10 2.30–3.27x (median 3.22x, R = 1–2).
The old kernel gave 1.14–1.46x.

**Whole model.** The PaliGemma prefix (LeRobot PyTorch, untuned) takes 167 ms (bf16) to 361 ms (fp32) against 30 ms for our denoising loop, so Picard's 1.24x
changes the whole chunk by 1.02–1.03x. The kernel change alone shortens the whole bf16 chunk 260.7 → 197.5 ms (1.32x).

## 5. Interpretation: what the five phases tell us

1. **The cost formula works.** In Phase 3 (graph mode within ~3% of the network-only ideal) and Phase 5 (within 10% for W ≤ 5), measured speedups
   match `d / (R·c(W))`. The overheads of Picard (scan, update, sync) are ≤ 2% of a round; they are not the problem.
2. **R is set by the dynamics, c(W) by the kernels.** R ≈ 5–8 at d = 10 whatever the model size or weights (Phase 2, again in Phase 5). c(W) is a property of
   how well our kernels use the GPU: with slow attention it was ~0.6 W (stacking saves little); with a fast call it is 1.14–1.7 for W = 2–5 because the
   call is bound by streaming weights, which stacked states share.
3. **Break-even needs R·c(W) < 10.** The best points are R = 6 with c(3) = 1.34 (8.0) and R = 8 with c(2) = 1.14 (9.1): about 1.2x. A tighter tolerance raises R by
   1–3 rounds and removes the gain.
4. **The accuracy trade-off decides the headline.** A loose tolerance gives the 1.24–1.28x, but Picard's stopping test measures how much the answer changed, not how
   wrong it is. On some observations it stops with a 10% error (Phase 2 on trained π0; Phase 5 on `frame_02`). At error-safe settings the gain is about 1.0x.
5. **A good first guess is the only large lever, and it is fragile.** From the previous chunk, R falls to 1–3 and speedups reach 2–3.6x, but only when consecutive
   chunks differ by ≲ 1% and the stopping rule accepts a guess that barely moves; under a 1% worst-case error limit Phase 2 measured 1.1–1.25x. LeRobot's default re-plan
   interval (50 frames) is where it gives nothing.
6. **Kernel work paid more than the algorithm.** Sequential chunk: 11.2 → 5.29 ms (Phase 1, small model); 93 → 30 ms (Phase 5, π0 size). Picard on top added ≤ 1.3x. Comparing
   Picard with the old 93 ms baseline would have shown a misleading "3.9x"; the fair figure uses the same kernels on both sides.
7. **Model size changes the picture through the kernels, not the method.** Phase 2 warned that π0-size heads stack worse, and with our old kernels they did (c(5) 3.1 vs 1.7);
   a better attention kernel restored the small-model result (c(5) = 1.70 in both).
8. **Whole-model benefit is small** while the vision-language prefix dominates; it is outside Picard's reach.
9. **CPU vs GPU for the small pieces (Phase 4):** the scan and reductions are launch-bound at our size and fit one CPU core's cache; the GPU only wins with ≥ 10^6 elements.

## 6. Limits and threats to validity

- Batch size 1, one GPU model (RTX 4000 Ada), bf16 with fp32 accumulation; fp32 numbers are the older kernels (`tc` is bf16 only).
- Phase 5: 4 LIBERO frames (from different episodes, not independent), one noise seed; tests ran on `frame_00`; medians hide `frame_02`.
- The Phase 5 warm start uses the same frame's own trajectory (best case); the realistic previous-chunk case was only measured in Phase 2 (PyTorch, fp32, trained π0).
- Phase 2's and Phase 5's error metrics differ (Phase 2: all 32 dims and 7 real dims against fp32; Phase 5: real dims against LeRobot fp32 and against our sequential bf16).
- The whole-model table mixes separately timed jobs (PyTorch prefix vs our CUDA loop). The prefix is not implemented in CUDA (out of scope).
- Timing noise is 5–15% between runs; medians of repeats are reported and comparisons are within one run or on the same node.
- Phase 4's CPU and GPU jobs shared a node; a few 8-thread outliers need an idle-node rerun.

## 7. What is not done

- Realistic previous-chunk warm start inside the CUDA sampler at π0 size (time-shifted guess, closed loop).
- A stopping rule that bounds the error, not the change (Phase 2 showed the cheap fixes do not work).
- 16 frames at π0 size; a mid-size model; re-profile with `tc`; making `tc` the default; the full sequential sampler on the CPU. See `docs/phase5/todo.md`.
- A tuned PaliGemma prefix (the dominant whole-model cost).

## 8. Where everything is

| What | Where |
|---|---|
| Per-phase summaries / details | `docs/phase{1..5}/summary.md`, `docs/phase{1..4}/deep-dive.md`, `docs/phase5/report.md` |
| Plan and definitions | `PLAN.md`, `CLAUDE.md` (layout, rules, model API) |
| PyTorch reference, Picard, π0 adapter, export | `reference/` |
| CUDA kernels, model, Picard sampler, tests | `cuda/` (kernels in `cuda/kernels/`, model in `cuda/model/`, tests in `cuda/tests/`) |
| CPU (OpenMP) baseline | `cpu/` |
| Slurm jobs | `scripts/` |
| Results | `results/phase{2,3,4,5}/` (Phase 5: `results/phase5/README.md` lists jobs and nodes) |

Rules followed throughout: correct before fast (kernel vs PyTorch and CPU double, then timed); timing only on the regular RTX 4000 Ada; Picard compared
with the best sequential baseline using the same kernels; absolute time per chunk reported alongside ratios.
