# Phase 3 Summary — Picard in CUDA

_Last updated 2026-12-02. Status: done, pending team review. The CUDA Picard sampler matches PyTorch round by round,
and its graph mode is within ~3% of the network-only ideal. Plain Picard: **1.28x** at tol 1e-1,
**1.07x** at tol 1e-2. Warm start from the previous chunk: **3.65x measured** when consecutive chunks
are nearly identical, which confirms the timing behind Phase 2's trained-pi0 prediction (3.61x at a
1-frame gap); but Phase 2 Result 4 shows the stopping test is unsafe for warm starts, so under a 1%
worst-case error limit only ~1.1–1.25x is left._

Details, every table, kernel decisions and pitfalls: [deep-dive.md](deep-dive.md).

## What Phase 3 does

Phase 1 built the sequential sampler (5.24–5.29 ms per action chunk, bf16, one CUDA Graph).
Phase 2 measured in PyTorch how many Picard rounds R are needed (5–8 at d = 10). Phase 3 runs
Picard itself on the GPU, in our kernels, and times it against that baseline on the same GPU:

```
round (window x_s .. x_e, e = min(s + W, d)):
  1. guess states no round has reached yet       broadcast_row             1 launch
  2. v_j = f(x_j, t_j) for all W states          forward(W)                one stacked call
  3. x_k = x_s + dt * (v_s + ... + v_{k-1})      ┐
  4. err_k = max |x_k^new - x_k^old| / std(x_0)  ├ picard_update (fused)   1 launch
  5. advance = first k with err_k > tol, else W  ┘
  6. CPU reads `advance` (4 bytes), s += advance
```

## Code

| File | What |
| --- | --- |
| `cuda/kernels/scan.cuh` | Prefix sum over the step axis: serial per column, and Hillis–Steele (W ≤ 32) |
| `cuda/kernels/converge.cuh` | `vector_std` (error scale), `step_max_change` (per-state max change; NaN counts as not converged) |
| `cuda/kernels/picard_update.cuh` | Fused scan + in-place update + convergence + window advance (one block, one launch); `broadcast_row` |
| `cuda/model/picard.cuh` | `PicardSampler::run(m, ws, xs, {W, tol, init, max_rounds, graphs}, stream)`; init Copy or Given (warm start); eager or graph mode |
| `cuda/timing.cuh` | Median-of-repeats timing (`sample_us`, `summarize`) |
| `cuda/picard_ref.cuh` | Loader for `reference/export_picard.py`'s round-by-round PyTorch trajectories |
| `cuda/tests/test_scan.cu`, `test_converge.cu`, `test_picard_update.cu`, `test_picard.cu` | Correctness (vs PyTorch, CPU double, edge cases), then timing |
| `cuda/tests/bench_picard.cu` | Time per chunk: sequential vs eager / graph / warm-start Picard, plus a per-round cost breakdown |
| `scripts/run_picard_bench.sh` | Slurm job: the four tests first (stop on failure), then the benchmark in bf16 and fp32 → `results/phase3/small/*.csv` |
| `reference/study_warm_start.py` | Warm-start study on our model (CPU) → `results/phase3/warm_start/` |

## Correctness (all passing on Euler)

- Scan, reductions and the fused update agree with PyTorch's exported trajectories to ≤ 2.4e-7
  and with CPU double on awkward shapes; NaNs never count as converged.
- The sampler takes **the same windows, errors and advances as PyTorch in every round** (W = 1,
  2, 5, 10, tol 1e-2), states within 5e-6 after each round. W = 1 equals `sample_euler`
  bit for bit; a warm start from the exact trajectory finishes in ceil(d/W) rounds.
- Graph mode is **bit-identical** to eager mode (18 cases: fp32/bf16, two tolerances, four W,
  warm start).

## Result 1: plain Picard (copy init), bf16, regular RTX 4000 Ada

Jobs 130290 (euler03) and 130291 (euler04), `scripts/run_picard_bench.sh`, median of 11, the
nodes agree within ~1.5%. Speedup over the sequential graph (5.23 ms):

| tol (action error) | W | R | eager Picard | **graph Picard** | ideal (network only) |
| --- | --- | --- | --- | --- | --- |
| 1e-1 (~1%) | 5 | 5 | 4.42 ms, 1.18x | **4.08 ms, 1.28x** | 3.95 ms, 1.32x |
| 1e-1 | 2 | 7 | 4.70 ms, 1.11x | 4.22 ms, 1.24x | 4.12 ms, 1.27x |
| 1e-2 (~0.3%) | 2 | 8 | 5.45 ms, 0.96x | **4.90 ms, 1.07x** | 4.78 ms, 1.09x |
| 1e-2 | 5 | 6 | 5.57 ms, 0.94x | 5.16 ms, 1.02x | 4.99 ms, 1.05x |
| 1e-2 | 10 | 6 | 7.05 ms, 0.74x | 6.65 ms, 0.79x | 6.53 ms, 0.80x |

- **Where eager time goes** (per round, measured part by part; the parts add up to the measured
  times within 1%): ~65 µs CPU kernel launches, ~10 µs sync, 3–12 µs update, 2 µs init.
- **Graph mode removes the launch cost** and lands within ~3% of "ideal"; the rest (~25 µs per
  round) is not worth device-side control flow. What limits Picard now is R and c(W) — the
  algorithm, not the implementation. This confirms Phase 2's no-go for plain Picard with real
  GPU timings.
- fp32 is worse (stacking costs c(10) = 4.4 instead of 2.7): best 1.14x.

## Result 2: previous-chunk warm start

Start Picard from the previous chunk's denoising trajectory (same noise) instead of from the noise.

**On the GPU** (jobs 130292/130293, graph mode, tol 1e-2, scene unchanged — the best case):

| W | R | time | speedup | action error |
| --- | --- | --- | --- | --- |
| 10 | 1 | 1.44 ms | **3.65x** | 2.0e-3 |
| 5 | 2 | 1.82 ms | 2.89x | 2.5e-3 |
| 2 | 5 | 3.05 ms | 1.72x | 2.4e-3 |

**How fast the gain fades** (`reference/study_warm_start.py`, our model, 4 seeds; the next
observation is the previous one with its prefix K/V perturbed; predicted from the measured GPU
times, which the table above confirms within ~3%). Median R, tol 1e-2:

| change between consecutive chunks | W = 10 | W = 5 |
| --- | --- | --- |
| none / 0.04% | R = 1, 3.55x | R = 2, 2.89x |
| 0.35% | R = 2, 2.49x | R = 3, 2.09x |
| 1.1% | R = 3, 1.49x | R = 4.5, 1.46x |
| 3.4% | R = 4, 1.12x | R = 5, 1.28x |
| 33% | no gain | no gain |

Warm start pays off only when consecutive chunks differ by less than ~1%. At tol 1e-1 it looks
better but accepts guesses up to 1.7% off sequential, so tol 1e-2 is the honest setting.

**How this fits Phase 2's trained-pi0 warm start** (`docs/phase2/summary.md`, Results 3–4, done
in parallel). On real LIBERO frames, consecutive chunks change by 0.3% at a 1-frame gap and 1% at 5
frames, where Phase 2 predicts R = 1 → 3.61x and R = 3 → 1.79x: the same R-vs-change relation as
our model (table above), and our GPU measurement (3.65x at R = 1) confirms the time per round they
assumed. The catch is accuracy: our 4-seed study never saw a bad stop, but on real frames a warm
guess can be accepted after one round with a 9–12% error, and stricter rules (confirming round,
real dims only) do not fix it. Phase 2's **safe** speedup (worst-case error ≤ 1%) is ~1.1–1.25x.

## Conclusions

1. **Plain Picard at d = 10 gives at most ~1.3x, and only at a loose tolerance.** The CUDA
   implementation is not the limit (graph mode ≈ ideal); R and c(W) are.
2. **Warm start is fast when it is right**: 3.65x measured on the GPU when consecutive chunks are
   within ~0.3%, fading past ~1% of change. Phase 2 shows on trained pi0 that the current stopping
   test cannot tell when a warm guess is right, so the safe speedup is ~1.1–1.25x until a better
   test exists.

## Open

- **A stopping test that is safe for warm starts** (Phase 2 Result 4): the real chunk-to-chunk
  change is now measured (Phase 2 Result 3); what blocks the warm-start speedup is accuracy.
- The CUDA sampler implements `picard_solve`'s default rule only (`confirm = 1`, all dims). Phase 2
  later added `confirm` and `err_dims`; porting them is a small change to `picard_update`
  (a per-state counter and a column mask) if a variant turns out to be worth timing.
- fp32 anomaly: graph Picard at W = 1 measured 8.10 ms vs 8.63 ms for the sequential graph (same
  10 calls); probably different cuBLAS fp32 kernels between captures. bf16 is unaffected.
- The fused update runs in one block, so its time grows with W (2.5 µs at W = 1, 11.5 µs at W = 10);
  negligible next to a network call (≥ 535 µs).
