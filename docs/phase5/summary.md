# Phase 5 Summary — the whole pipeline at pi0 size, on real data

_2026-12-03. Status: parts A-D done on Euler; a tensor-core attention kernel (`tc`) was added after the profile
showed attention dominating. Still pending: a re-profile with `tc`, a realistic previous-chunk warm start, 16 frames._

Full report with interpretation: [report.md](report.md). Plan and scope: [plan.md](plan.md). How our reference model was matched to LeRobot's pi0: [model-diff.md](model-diff.md).

## Result in one paragraph

At the real pi0 action-expert size (width 1024, 18 layers, 8 heads x 256, prefix ~530 tokens), the first
Phase 5 measurement was a **no-go**: sequential 93 ms per chunk, plain Picard 0.5-0.9x, because a stacked call cost
almost W times a single call (c(5) = 3.1). The profile showed why: the attention kernel was 73-86% of every call and ran
at ~0.7 TFLOP/s. We replaced it with a **tensor-core attention built from cuBLAS GEMMs + a softmax kernel (`tc`)**.
That made the **sequential sampler 3.1x faster (93.3 -> 30.0 ms per chunk)** and c(5) fall from 3.1 to 1.7. With
both sides on the same kernel, **plain Picard from noise reaches 1.24x (median over 4 frames, tol 1e-1, W = 3, R = 6)**
and 1.05-1.09x at tol 3e-2, but **~1.0x at tol 1e-2**. The gain at loose tolerance comes with a larger worst-case error
on one frame (see Error). Whole-model (with PaliGemma's prefix in PyTorch) the denoising speedup is diluted to 1.02-1.03x;
the new kernel by itself shortens the whole bf16 chunk by ~1.3x.

## What was done

| Part | What | Status |
|---|---|---|
| A | Reference model equals LeRobot's pi0 (state token, prefix mask, RoPE positions) on random weights and the real checkpoint | **done**, worst rel err 7.8e-6 on 4 real frames (tol 1e-4) |
| B | Export real weights + per-frame prefix K/V, noise, reference trajectory | **done**, 4 LIBERO frames |
| C | CUDA model loads the export unchanged; all 16 CUDA tests run on it | **done**, 16/16 PASS on `frame_00` (17/17 with `tc`, job 139010) |
| D1-D3 | c(W), Picard vs sequential, predicted vs measured, error on the 7 real action dims | **done**, 4 frames bf16 + 1 frame fp32, both kernels, regular card |
| D4 | PaliGemma prefix timing (Amdahl) | **done** (prefix measured in a separate job) |
| E | Profile (nsys) -> tensor-core attention `cuda/kernels/attention_tc.cuh` | **done**: unit test 18/18 PASS, model test PASS (bf16 5e-2) |

## The kernel change (why the result moved)

nsys on the old default (`v3a`, bf16, regular card): attention was 6977 us of a 9.6 ms call at W = 1 (73%) and
24844 us at W = 5 (86%); the GEMM/norm/RoPE part scaled only as c(5) ~ 1.6. No existing attention kernel
(flash, flash2, v3a, v3b) exceeded ~0.9 TFLOP/s at head dim 256.

`tc` packs q/k/v to bf16, gets all prefix scores of all W steps and 8 heads from **one GEMM**, the own-step scores from a
batched GEMM, runs a softmax kernel, then two GEMMs for P@V (fp32 accumulation). Isolated kernel, W = 1 / 5 / 10, P = 534:
397 / 1330 / 2645 us (v3a) -> 36 / 62 / 112 us (tc), 11-24x. Whole call (SFF card, `test_attn_model`): 10.3 -> 3.6 ms (W = 1),
32.5 -> 6.7 ms (W = 5). Accuracy: attention vs a CPU double reference 2e-3..7e-3 (tol 2e-2); whole model bf16 velocity
8.2e-3, stacked 1.2e-2, actions 3.0e-3 (tol 5e-2). fp32 still uses v3b (tc is bf16-only).
Select with `PDVLA_ATTN=tc|v3a|v3b|flash2`; the code default is still v3b (**decision pending: make tc the bf16 default**).

## Results

All timings: **RTX 4000 Ada, regular card, node `euler04`** (`check_gpu.sh` confirmed), bf16 weights with fp32
accumulation, CUDA Graphs, 4 frames. Baseline = the sequential sampler as one graph **with the same attention kernel**
as the Picard run. Jobs: `tc` 138973, `v3a` 138977 (`scripts/run_phase5_bench.sh`, `PDVLA_ATTN=...`). CSVs in
`results/phase5/{tc,v3a}/`. Tables: `reference/summarize_phase5.py --results results/phase5/<kernel> --bench-log <log>`.

### One network call, W stacked states (frame_00)

| W | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| v3a us | 9341 | 14244 | 19606 | 24312 | 28810 | 35461 | 40095 | 46062 | 49912 | 54400 |
| v3a c(W) | 1.00 | 1.52 | 2.10 | 2.60 | 3.08 | 3.80 | 4.29 | 4.93 | 5.34 | 5.82 |
| tc us | 3059 | 3490 | 4085 | 4741 | 5196 | 6060 | 6814 | 9155 | 8976 | 9398 |
| tc c(W) | 1.00 | 1.14 | 1.34 | 1.55 | 1.70 | 1.98 | 2.23 | 2.99 | 2.93 | 3.07 |

A W = 1 call is now 3.06 ms (was 9.34 ms); the weight-streaming floor is ~2 ms. c(8) > c(9) is a cuBLAS algorithm
switch (M = 50 W = 400 -> 450 rows); worth tuning but not needed for the result.

### Picard from noise vs the sequential graph, median [min, max] over 4 frames

Sequential graph: **tc 30.0 ms** [29.96, 30.03]; v3a 93.3 ms [92.4, 93.6].

| tol | W | R (tc) | tc speedup | tc graph ms | v3a speedup |
|---|---|---|---|---|---|
| 1e-1 | 2 | 8 [7, 8] | 1.15x [1.08, 1.25] | 26.1 | 0.89x |
| 1e-1 | 3 | 6 [6, 7] | **1.24x** [1.10, 1.27] | 24.2 | 0.85x |
| 1e-1 | 4 | 6 [5, 6] | 1.21x [1.13, 1.31] | 25.0 | 0.77x |
| 1e-1 | 5 | 6 [5, 6] | 1.17x [1.05, 1.30] | 25.7 | 0.71x |
| 1e-1 | 10 | 6 [4, 6] | 0.85x [0.77, 1.00] | 35.4 | 0.50x |
| 3e-2 | 2 | 8 | 1.09x [1.08, 1.09] | 27.6 | 0.85x |
| 3e-2 | 5 | 6 [6, 7] | 1.06x [0.88, 1.08] | 28.4 | 0.65x |
| 1e-2 | 2 | 8 [8, 9] | 1.02x [0.96, 1.09] | 29.6 | 0.79x |
| 1e-2 | 5 | 6 [6, 8] | 0.95x [0.78, 1.03] | 31.7 | 0.58x |
| 1e-2 | 10 | 6 [5, 8] | 0.67x [0.57, 0.76] | 45.1 | 0.40x |

(All W and tol rows are in `results/phase5/*/summary_tables.md`.) fp32 (frame_00, tc falls back to v3b): 0.94x at best
(tol 1e-1, W = 2), 119 ms sequential: unchanged by this work. W = 1 reproduces the sequential time (1.00-1.01x).

**Predicted vs measured.** `d / (R c(W))` matches the measurement within 10% for W <= 5 (ratio 0.98-1.10). For W >= 8 the
measurement is 1.3-1.4x better than the formula; the formula uses the median R and a per-call c(W) from separate runs, so
this gap is probably the round-to-round W the sampler actually uses (the window is not full in early rounds), not a
bug. The ranking of settings is the same. Take the measured column.

### Error (real 7 action dims, vs LeRobot fp32 and vs our bf16 sequential chunk)

- Sequential bf16 vs PyTorch fp32 on the real dims is the **precision floor**: tc 3.6e-3 [3.3e-3, 4.1e-3], v3a 2.5e-3
  [2.0e-3, 5.6e-3]. `tc` rounds the attention probabilities to bf16, which costs ~1e-3 of extra floor.
- Picard median error vs fp32 stays at the floor: 2.6e-3..7.3e-3 at every W and tol. **But the worst frame is much
  worse at loose tolerances:** tol 1e-1: up to 8.6e-2 (W = 2), 1.1e-1..1.4e-1 (W >= 3); tol 3e-2: up to 2.4e-2..5.9e-2;
  tol 1e-2: up to 5.7e-3 (W = 2) .. 2.1e-2 (W = 5). **The odd frame is `frame_02`** (dataset frame 1733): e.g. tol 1e-1, W = 3: 1.2e-1 vs 4.8e-3..2.4e-2 on the others; tol 3e-2, W = 5: 5.9e-2 vs 2-3e-3. The old kernel (v3a) shows the same frame with the same errors (1.2e-1, 5.5e-2), so it is a property of Picard on that observation, not of `tc`. Its R is also 1 higher than the others (R = 7-9).
- So the **1.24x at tol 1e-1 is a loose-tolerance number**: on one frame the chunk is off by ~10% of its range. At
  tolerances where all four frames stay near the floor (tol 1e-2, W = 2: 1.02x, worst error 5.7e-3), plain Picard is
  ~1.0x. fp32 (1 frame): real-dim error 1.1e-4..5.2e-4 at tol 1e-2, up to 4.9e-3 at tol 1e-1.

### Whole model (Amdahl), PaliGemma prefix vs denoising loop

| prefix precision | prefix ms (PyTorch) | sequential whole chunk, v3a / tc | with Picard (tc, best) | whole-model Picard speedup |
|---|---|---|---|---|
| fp32 | 361.5 | 454.8 / 391.5 | 385.7 | 1.02x |
| bf16 | 167.4 | 260.7 / 197.5 | 191.6 | 1.03x |

The prefix (LeRobot PyTorch, untuned, timed in a separate job) is 4-12x the denoising time, so Picard's 1.24x on the loop
moves the whole chunk by 3%; the faster kernel alone moves it by 1.3-1.16x. A fast CUDA prefix is out of scope; it would
raise the denoising share. The table mixes a separately timed prefix with our CUDA loop.

### Warm start (previous chunk's trajectory given, best case: scene unchanged)

tol 1e-2, graph mode, vs the sequential graph with the same kernel (frames 0 / 1 / 2 / 3 of `pdvla-p5-bench-138973.out`; median over the 4: W = 2 1.41x, W = 5 2.47x, W = 10 3.22x):

| W | tc speedup (R) | err vs seq | v3a (frame 0, old kernel) |
|---|---|---|---|
| 2 | 1.39x (6) / 1.42x (6) / 1.66x (5) / 1.38x (6) | 3.3e-3 / 2.5e-3 / 5.7e-4 / 3.2e-3 | 1.16x |
| 5 | 1.98x (3) / 2.06x (3) / 2.90x (2) / 2.88x (2) | 3.2e-3 / 2.7e-3 / 5.0e-4 / 2.3e-3 | 1.14x |
| 10 | 3.27x (1) / 3.23x (1) / 3.20x (1) / 2.30x (2) | 1.9e-3 / 2.1e-3 / 4.9e-4 / 2.3e-3 | 1.46x |

This is the **best case**: the initial guess is the same frame's own sequential trajectory, so the answer is already in
the guess (W = 10, R = 1 is one batched call of 9.2 ms against 30 ms). It is an upper bound, not a prediction. Real
consecutive chunks differ; Phase 2 measured ~1.1-1.25x under a 1% action-error limit, and Phase 3 showed the gain fading
beyond a few percent of change between chunks. The kernel fix more than doubled the best case (1.14x -> 1.98x at W = 5).

## Limits

- 4 LIBERO frames from different episodes (not independent), one noise seed, batch size 1, one GPU model, bf16 weights.
- `frame_02` has much larger Picard error at loose tolerances; with 4 frames the median hides it. More frames (16) would
  show whether it is an outlier or a tail. Error-safe settings (all 4 frames within ~1e-2 of the precision floor) are tol 1e-2 with
  W = 2-3, or tol 3e-2 with W = 3: speedup 0.94-1.09x, i.e. **~1.0x**. Only tol 1e-1 gives >1.2x, and it is not error-safe on `frame_02`.
- The warm start in the bench uses the same frame's own sequential trajectory: a best case, not a previous chunk.
- Prefix timing is PyTorch, not our kernels; the prefix is not in CUDA (out of scope).
- Correctness: all CUDA tests (now 17, including `test_attention_tc`) pass on `frame_00` with `PDVLA_ATTN=tc` (job 139010, euler01),
  after passing with the old kernels (job 137997). Tests ran on `frame_00` only; the other three frames are covered by the bench's error columns.
- `tc` is bf16 only and needs HD % 8 == 0; it uses cuBLAS (the project's proposed GEMM of record).

## Reproduce

```bash
sbatch scripts/export_pi0.sh --num-obs 4                  # data/pi0/{shared,frame_00..03}   (job 137513)
sbatch scripts/run_phase5_cuda.sh                         # all tests on frame_00             (job 137997; with tc: PDVLA_ATTN=tc, job 139010)
sbatch scripts/run_phase5_tc.sh                           # tc unit test + model test + call timing (job 138837, SFF card)
for n in euler01 euler02 euler03 euler04; do PDVLA_ATTN=tc sbatch -w $n scripts/run_phase5_bench.sh; done
                                                          # first job whose log says "RTX 4000 Ada Generation" counts; cancel the rest
                                                          # (tc job 138973, v3a job 138977, euler04)
python reference/summarize_phase5.py --results results/phase5/tc --bench-log pdvla-p5-bench-138973.out
sbatch scripts/run_phase5_timing.sh                       # PaliGemma prefix timing           (job 137999)
sbatch scripts/run_pi0_match.sh --num-obs 4               # Part A check on the real checkpoint (job 137339)
```

Euler gives either the regular or the SFF card under the same Slurm label, on every node; `check_gpu.sh` aborts the wrong one.
