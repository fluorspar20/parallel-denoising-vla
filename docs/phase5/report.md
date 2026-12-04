# Phase 5 Report — Picard denoising at real pi0 size on real data

_2026-12-03. Team-facing detail for [summary.md](summary.md). Numbers are from `results/phase5/` (see its README for jobs
and nodes). Todo list: [todo.md](todo.md)._

## 1. Question

Phases 1-3 showed on a small model that the d = 10 denoising steps of a pi0-style action expert can be run as a few
stacked network calls (Picard iteration + prefix sum), with `speedup = d / (R · c(W))`: R = rounds, c(W) = cost of a call
with W stacked states relative to one. At the small size c(W) was far below W and plain Picard reached 1.28x. Phase 5 asks
whether this survives at **real pi0 size on real data**: width 1024, depth 18, 8 query heads sharing one K/V head of
dimension 256, a ~530-token prefix, LeRobot's `pi0_libero_base` weights, LIBERO observations.

## 2. What was done

| Step | Result |
|---|---|
| A. Match the real model | Our reference expert (`reference/model.py`) equals LeRobot's pi0 denoise step and 10-step sampler: worst rel err **7.8e-6** on 4 real frames, real 7 action dims 2.2e-5 (tolerance 1e-4). Needed: robot-state token (its K/V do not depend on x_t, so they are computed once and appended to the prefix), padded prefix tokens dropped, RoPE positions after the valid prefix. Details: [model-diff.md](model-diff.md). |
| B. Export | `reference/export_pi0.py` writes real weights once and, per frame, the prefix K/V, noise, time tables and a reference trajectory (4 frames: dataset frames 0, 866, 1733, 2599; valid prefix 526-534 tokens). Our sampler vs LeRobot's `sample_actions` on the export: 1.6e-6..5.9e-6. |
| C. CUDA at pi0 size | The CUDA model loads the export unchanged; all CUDA tests pass on `frame_00` (16/16 with the old kernels; 17/17 with `tc`). |
| D. Measure | c(W), Picard vs the sequential graph (3 tolerances x 7 window sizes), predicted vs measured, error on the 7 real action dims, warm start, PaliGemma prefix timing (Amdahl). |
| E. Profile and fix | nsys showed attention dominating; a tensor-core attention (`tc`) was written, tested and re-benchmarked. |

## 3. First result: a no-go, and why

With the existing kernels (bf16, regular RTX 4000 Ada): one call 9.3 ms, **sequential chunk 93 ms**, and
c(2) = 1.52, c(5) = 3.08, c(10) = 5.82 — a stacked call cost ~0.6 W single calls, so stacking saved only ~40%. Plain
Picard from noise was 0.94x at best (tol 1e-1, W = 2) and 0.4-0.8x elsewhere; the formula matched the measurement.

nsys (bf16, regular card):

| | W = 1 | W = 5 |
|---|---|---|
| attention kernel (`attention_v3a`) | 6977 us (73%) | 24844 us (86%) |
| everything else (GEMMs, norms, RoPE) | ~2.6 ms | ~4.2 ms |

Weights per call are ~0.6 GB, i.e. ~2 ms at the card's ~300 GB/s. Without attention a call is close to that floor and
c(5) would be ~1.6. Attention at head dim 256 ran at 0.6-0.9 TFLOP/s in every existing kernel (flash, flash2, v3a, v3b), so
there was no cheap swap. **Interpretation: the Phase 3 result did not fail to transfer; our attention kernel was the
problem, and it scales linearly with W.**

## 4. The fix: tensor-core attention (`cuda/kernels/attention_tc.cuh`)

For W stacked states, 8 query heads share one K/V head, so the prefix scores of all steps and heads are one matrix product
`[W·50·8, 256] x [256, P]`. `tc` packs q/k/v to bf16, computes the prefix scores with one cuBLAS GEMM, the own-step
scores with a batched GEMM, runs a softmax over P+50 keys (bf16 probabilities), then two GEMMs for P@V; accumulation is fp32.
Enable with `PDVLA_ATTN=tc` (bf16 only; fp32 falls back to v3b).

- Isolated, pi0 shapes (SFF card, us): W = 1 / 5 / 10 -> v3a 397 / 1330 / 2645, tc 36 / 62 / 112 (11-24x).
- Correctness: vs a CPU double reference 2e-3..7e-3 (tol 2e-2) on 18 shapes; whole model bf16 velocity 8.2e-3, stacked 1.2e-2,
  actions 3.0e-3 (tol 5e-2).
- Cost: rounding the probabilities to bf16 raises the sequential bf16 error floor against fp32 from 2.5e-3 to 3.6e-3 on the
  real dims (the whole-run error below is relative to that floor).

## 5. Results with `tc` (regular RTX 4000 Ada, `euler04`, bf16, 4 frames, medians)

Both sides use the same kernel: the sequential baseline is also `tc`.

**Calls.** c(W) = 1.00 / 1.14 / 1.34 / 1.55 / 1.70 / 1.98 / 2.23 / 2.99 / 2.93 / 3.07 for W = 1..10 (was 1.00 / 1.52 / ... / 5.82). One
W = 1 call is 3.06 ms (was 9.34), ~1.5x the weight-streaming floor. The jump at W = 8 (and c(8) > c(9)) is a cuBLAS algorithm
switch, not physics.

**Sequential chunk:** 93.3 ms -> **30.0 ms** (3.1x), by the kernel alone.

**Plain Picard from noise** (speedup vs the 30.0 ms graph; full grid in `results/phase5/tc/summary_tables.md`):

| tol | W = 2 | W = 3 | W = 5 | W = 10 |
|---|---|---|---|---|
| 1e-1 | 1.15x (R 8) | **1.24x** (R 6) | 1.17x (R 6) | 0.85x |
| 3e-2 | 1.09x | 1.01x | 1.06x | 0.76x |
| 1e-2 | 1.02x | 0.95x | 0.95x | 0.67x |

The old kernel gave 0.89x / 0.85x / 0.71x / 0.50x at tol 1e-1. The measured value matches `d / (R c(W))` within 10% for
W <= 5 (e.g. W = 3, R = 6: 10 / (6 · 1.34) = 1.24x).

**Error (7 real action dims vs LeRobot fp32).** Sequential bf16 itself is 3.6e-3 [3.3e-3, 4.1e-3] off fp32. Median Picard error
stays 2.6e-3..7.3e-3. But `frame_02` (dataset frame 1733) is far worse at loose tolerance: 1.2e-1 at tol 1e-1 (W = 3),
5.9e-2 at tol 3e-2 (W = 5), 2.1e-2 at tol 1e-2 (W = 5), against 2-3e-3 on the other frames; the old kernel shows the same on the
same frame, so it is a property of Picard on that observation. Error-safe settings (all four frames within ~1e-2 of the floor):
tol 1e-2 at W = 2-3, or tol 3e-2 at W = 3: **0.94-1.09x**.

**Warm start, best case** (guess = the same frame's own sequential trajectory, tol 1e-2): W = 2 1.38-1.66x (median 1.41x, R 5-6), W = 5
1.98-2.90x (median 2.47x, R 2-3), W = 10 2.30-3.27x (median 3.22x, R 1-2). Old kernel: 1.14-1.46x. Errors 0.5-3.3e-3.

**Whole model** (PaliGemma prefix in PyTorch, timed in a separate job): fp32 prefix 361 ms, bf16 167 ms, versus 30 ms for our
denoising. Picard's 1.24x moves the whole chunk by 1.02-1.03x; the faster attention alone moves the whole bf16 chunk
260.7 -> 197.5 ms (1.32x).

## 6. Interpretation

1. **The method is limited by R · c(W), and Phase 5 shows c(W) is set by the kernels, not by the model.** With slow attention
   c(W) ≈ 0.6 W and nothing helps. With a fast call c(2..5) = 1.14..1.70, stacking is nearly free up to W ≈ 7 (the call is
   weight-bandwidth bound), as at the small size.
2. **From noise, R stays 5-8 at pi0 size** (Phase 2: 5-8). Break-even needs R · c(W) < 10; the best points are R = 6,
   c(3) = 1.34 (8.0) and R = 8, c(2) = 1.14 (9.1). That caps plain Picard near 1.2-1.3x at a loose tolerance, and ~1.0x
   where the answer must stay at the bf16 floor on every frame. This agrees with Phase 2/3's "no-go for plain Picard at tight
   accuracy".
3. **The real gain is from a good initial guess.** With the previous trajectory given, R drops to 1-3 and the same kernel gives
   2-3x. The bench's guess is the frame's own answer, so this is a ceiling. Phase 2 measured how close real consecutive chunks
   are (~1.1-1.25x under a 1% action-error limit); Phase 5 has not re-measured it with the real kernel (todo item 7).
4. **Most of the practical speedup came from the kernel, not the algorithm:** 3.1x on the sequential baseline versus 1.0-1.24x
   from Picard. Reporting only Picard against the old baseline (93 ms -> 24 ms would read as "3.9x") would be misleading;
   the fair figure is against the sequential run with the same kernel.
5. **Whole-model effect is small** because the prefix (PyTorch, untuned) dominates. A tuned prefix would raise the share of
   denoising; that is outside this project.
6. **Accuracy trade-off.** A loose tolerance gives the biggest speedup but one of four frames drifts by ~10% of the action range.
   A stopping rule based on the tolerance alone is not safe; Phase 2's stricter rules (confirm with an extra round) were
   not ported to CUDA (todo item 9).

## 7. Threats to validity

- Four frames, one noise seed, batch 1, one GPU model; frames are from different episodes but not independent samples.
- Timing counted only on the regular RTX 4000 Ada; the SFF card is ~1.3-1.5x slower and was used for correctness runs only.
- Warm start is a best case (same-frame trajectory). Medians hide `frame_02`.
- `tc` is bf16 only and uses cuBLAS; fp32 numbers are the old kernel and gave 0.94x at best.
- The Amdahl table mixes a separately timed PyTorch prefix with our CUDA loop (different jobs).
- Correctness tests ran on `frame_00`; other frames are covered by the bench's error columns.
- The c(W) table comes from the bench's own timing of W stacked states; the formula uses median R, so measured/formula
  ratios up to 1.4x at W >= 8 mean the formula is a lower bound there.

## 8. What would change the conclusion

- A realistic previous-chunk warm start (seed frame i from frame i-1): this decides whether the 2-3x ceiling is reachable.
- 16 frames: whether `frame_02` is an outlier or a tail.
- A tuned prefix or a larger denoising share (not in scope).
- Re-profiling with `tc` to see what dominates now (likely GEMMs and weight streaming, near the 2 ms floor).

## 9. Provenance

Jobs and nodes: `results/phase5/README.md`. Key ones: export 137513; reference match 137339; old-kernel tests 137997, `tc` tests 139010;
bench `tc` 138973 and `v3a` 138977 (both `euler04`, regular card); prefix timing 137999; old profile 138425/138426.
Code: `cuda/kernels/attention_tc.cuh`, `cuda/model/model.cuh`, `cuda/tests/{test_attention_tc,bench_picard,test_attn_model}.cu`,
`reference/{pi0_adapter,export_pi0,summarize_phase5}.py`, `scripts/run_phase5_*.sh`.
