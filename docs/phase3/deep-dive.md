# Phase 3 Deep Dive — Picard in CUDA

_Last updated 2026-11-25. Team summary: [summary.md](summary.md). All timings: regular
RTX 4000 Ada (not the SFF card), Euler `instruction` partition, nvcc 13.0, bf16 unless stated,
data/small (H = 50, A = 32, d = 10, ~30M parameters), medians of 11 interleaved repeats._

## 1. The round, and how it maps to PyTorch

`reference/picard.py` (`picard_solve`), one round with window start s and end e = min(s + W, d):

| PyTorch | CUDA (`cuda/model/picard.cuh`) |
| --- | --- |
| `xs[filled+1:e+1] = xs[filled]` if e > filled (copy init) | `broadcast_row` (skipped for `PicardInit::Given`) |
| `v = f(xs[s:e], arange(s, e))` | `forward(m, ws, x_s, time_emb + s*D, v, w)`: one stacked call |
| `new = xs[s] + dt * cumsum(v)` | `picard_update`, fused |
| `err = (new - xs[s+1:e+1]).abs().amax(...) / scale` | (same kernel) |
| `xs[s+1:e+1] = new` | (same kernel, in place) |
| `m = s+1+first(err > tol)` or `e+1`; `s = min(m, e)` | kernel writes `advance = min(first_bad + 1, w)`; CPU: `s += advance` |

`s + min(first_bad + 1, w)` equals `min(m, e)` in both cases (some state moved / none moved), so
the CUDA sampler takes exactly PyTorch's windows; the test checks this round by round.
`scale = std(x_0)` with the unbiased (n − 1) divisor, as `torch.std` (`vector_std`, once per chunk).

## 2. Kernels

### Scan (`kernels/scan.cuh`, `test_scan`)

Two versions of `out[k] = x_s + dt * (v_0 + ... + v_k)` over the step axis, for n = H·A columns:

- **serial**: one thread per column walks the W steps (coalesced: neighbouring threads, neighbouring
  columns).
- **Hillis–Steele**: block = 32 columns × W steps in shared memory, log2(W) rounds of
  "add the row `offset` above", with a barrier between the reads and the writes of each round.

| W, n | serial | Hillis–Steele |
| --- | --- | --- |
| 1–16, n = 1600 (our size) | 2.1–2.8 µs | 2.2–2.9 µs |
| 4, n = 2^20 | 24 µs (1.58 TB/s, L2) | 51 µs |
| 32, n = 2^20 | 1101 µs (248 GB/s) | 1438 µs (190 GB/s) |

(SFF card, job 130281; ratios are what matters here.) At our size both are pure launch cost;
at large n the serial scan is already bandwidth-bound and does W adds per column, while
Hillis–Steele does W·log2(W) adds and needs barriers. The parallel scan only pays off when the
step axis is long and the column axis short — not our case. The sampler uses neither on its own:
the scan is folded into the fused update.

### Convergence (`kernels/converge.cuh`, `test_converge`)

`step_max_change`: one block per state, `block_reduce_max` of |a − b| / scale. A NaN difference
counts as +inf, so it is never accepted (PyTorch's `err > tol` is False for NaN and would accept
it). `vector_std`: one 1024-thread block, two passes (mean, then squared deviations). Errors of
every exported PyTorch round reproduced exactly (max_abs 0).

### Fused update (`kernels/picard_update.cuh`, `test_picard_update`)

The separate path is scan + reduction + copy of the new states into the trajectory + host logic
for the frontier: ~4 launches and the errors on the CPU. The fused kernel does all of it in one
launch: one 1024-thread block; thread t owns columns t, t + 1024, ...; running sums in shared
memory (n floats, so n ≤ 8192: 32 KB plus 128 B for the reduction); for each step k it updates
the sums, writes the new state in place, and the block reduces the max change; thread 0 writes
`err[k]` and finally `advance`.

| W | fused | scan + change + copy | fused + read advance (sync) |
| --- | --- | --- | --- |
| 1 | 3.5 µs | 8.0 µs | 15.4 µs |
| 5 | 9.4 µs | 8.3 µs | 15.4 µs |
| 10 | 16.8 µs | 8.7 µs | 23.6 µs |

(SFF card, job 130281.) One block walks the W steps one after another, so its time grows with W;
the separate kernels spread over W blocks but need more launches and still need the CPU to find
the frontier. Either way it is ≤ 2% of a round (one network call ≥ 535 µs), so we kept the fused
kernel for its single launch and on-device advance. A multi-block version (one block per column
slice, atomics for the max) is the obvious next step if a bigger model ever makes it matter.

Tested: vs CPU double and vs the separate kernels for W ∈ {1, 2, 5, 10, 32}, n ∈ {1, 33, 1025,
1600, 8192} (x_s and the row after the window stay bit-identical); vs PyTorch on every exported
round (states ≤ 2.4e-7, errors ≤ 2.4e-7, advances all equal; the closest error to tol is 29% away,
so no advance sits on a rounding boundary); frontier cases (nothing moved → W, first moved → 1,
err == tol converges, NaN velocity or NaN old state → not converged).

## 3. The sampler (`cuda/model/picard.cuh`, `test_picard`)

- **Buffers** are allocated once in the constructor (velocities [max_W, H, A], err, scale, advance,
  a pinned host int); a run allocates nothing.
- **Init.** `Copy` rebuilds PyTorch's copy-init guess with `broadcast_row`, only for states no round
  has reached. It never reads or writes states beyond the furthest window end, so those rows are
  undefined until reached (PyTorch pre-fills them with the noise; the values never matter).
  `Given` uses whatever xs[1..d] holds: the warm start.
- **Eager mode** issues forward + update + an async 4-byte copy of `advance` into pinned memory,
  then synchronises.
- **Graph mode** (`PicardOptions::graphs`) replays one CUDA Graph per window start s holding exactly
  those three steps. The window width at s is always min(W, d − s), so s identifies the graph.
  Graphs are captured lazily, after an eager warm-up call of that width (cuBLAS chooses its kernels
  on the first call, which must not happen during capture), and kept while the key (model,
  workspace, xs pointer, W, tol, precision, q/k/v fusion, attention kernels) is unchanged. Needs a
  non-default stream.

Validation (Euler, jobs 130282/130289): same windows, advances and err_k (≤ 2.3e-6) as PyTorch in
every round for W = 1, 2, 5, 10; per-round states ≤ 5e-6; W = 1 bit-identical to `sample_euler`;
warm start from the exact trajectory → R = ceil(d/W); `max_rounds` stops early with
`converged = false`; bf16 action chunks within 1.1e-2 of PyTorch sequential at tol 1e-1 and 3.7e-3
at tol 1e-2; graph mode bit-identical to eager in all 18 cases.

## 4. How the timings were taken (`bench_picard`, `cuda/timing.cuh`)

- **GPU.** Slurm labels both the regular and the SFF RTX 4000 Ada `rtx4000ada`. On 2026-11-25
  euler01 repeatedly gave the SFF card; `-w euler03` / `-w euler04` gave the regular one.
  `check_gpu.sh` aborts timing runs on the wrong card. Correctness tests ran on either.
- **Medians of interleaved repeats.** Every variant is sampled once per repeat in turn (A B C A B C
  …), 11 repeats, median reported; spreads were 0–1% per chunk.
- **Baselines.** "seq graph" = `sample_euler` captured as one graph (baseline of record,
  5.23–5.29 ms, reproducing Phase 1's 5.29 ms); "seq eager" = the same, launched kernel by kernel.
- **Ideal** = Σ over a run's actual windows of the graph time of a w-state call (bench [1]): the
  time if rounds cost nothing but the network. It is the ceiling for any implementation of the
  same R and windows.
- **The formula d/(R·c(W)) underestimates large W**: it charges every round a full window, but the
  last windows shrink (W = 10, tol 1e-1: windows 10, 9, 7, 3 → formula 0.93x, ideal 1.16x (job 130290: 5.234 / 4.524 ms)).
- **Graph mode in the interleaved benchmark** uses one sampler per case. A shared sampler would
  recapture whenever W or tol changes, and the timings would include capture.

## 5. Results

### Network call cost (bench [1], graph, job 130290)

| w | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 µs | 536 | 605 | 725 | 782 | 881 | 996 | 1099 | 1259 | 1278 | 1449 |
| c(w) bf16 | 1.00 | 1.13 | 1.35 | 1.46 | 1.64 | 1.86 | 2.05 | 2.35 | 2.39 | 2.70 |
| c(w) fp32 | 1.00 | 1.34 | 1.64 | 2.11 | 2.37 | 2.93 | 3.10 | 3.64 | 4.01 | 4.39 |

Matches Phase 1's bf16 c(W) (1.13, 1.50, 1.70, 2.42, 2.77 at W = 2, 4, 5, 8, 10) within ~4%.

### Per chunk, copy init (jobs 130290 euler03 / 130291 euler04)

bf16, sequential graph 5.234 / 5.297 ms:

| tol | W | R | nfe | eager ms | graph ms | ideal ms | formula | graph speedup | action err |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-1 | 1 | 10 | 10 | 6.07 | 5.39 | 5.34 | 1.00x | 0.97x | 0 |
| 1e-1 | 2 | 7 | 13 | 4.70 | 4.22 | 4.12 | 1.28x | 1.24x | 1.0e-2 |
| 1e-1 | 3 | 6 | 16 | 4.69 | 4.26 | 4.14 | 1.23x | 1.23x | 8.8e-3 |
| 1e-1 | 4 | 6 | 19 | 4.79 | 4.38 | 4.25 | 1.14x | 1.19x | 8.5e-3 |
| 1e-1 | 5 | 5 | 20 | 4.42 | **4.08** | 3.95 | 1.22x | **1.28x** | 8.5e-3 |
| 1e-1 | 8 | 4 | 26 | 4.72 | 4.45 | 4.33 | 1.06x | 1.18x | 1.2e-2 |
| 1e-1 | 10 | 4 | 29 | 4.86 | 4.60 | 4.52 | 0.93x | 1.14x | 1.1e-2 |
| 1e-2 | 2 | 8 | 16 | 5.45 | **4.90** | 4.78 | 1.12x | **1.07x** | 3.0e-3 |
| 1e-2 | 3 | 8 | 21 | 6.18 | 5.62 | 5.46 | 0.93x | 0.93x | 2.9e-3 |
| 1e-2 | 4 | 7 | 23 | 5.67 | 5.19 | 5.03 | 0.98x | 1.01x | 3.1e-3 |
| 1e-2 | 5 | 6 | 27 | 5.57 | 5.16 | 4.99 | 1.01x | 1.02x | 3.2e-3 |
| 1e-2 | 8 | 6 | 38 | 6.90 | 6.51 | 6.34 | 0.71x | 0.80x | 3.4e-3 |
| 1e-2 | 10 | 6 | 41 | 7.05 | 6.65 | 6.53 | 0.62x | 0.79x | 3.1e-3 |

(euler03; euler04 within ~1.5%. Action error = vs the CUDA sequential bf16 chunk; the bf16 noise
floor from stacking alone is ~3e-3.) fp32 (sequential graph 8.63 ms): best graph Picard 1.14x
(tol 1e-1, W = 2); at tol 1e-2, ≤ 1.04x.

### Where an eager round's time goes (bench [3], bf16, job 130290)

| w | graph call | eager call | launch | init | update | sync | full round |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 535.6 | 594.9 | 59.3 | 1.8 | 2.5 | 11.8 | 607.8 |
| 2 | 605.2 | 661.2 | 55.9 | 1.9 | 3.5 | 10.9 | 681.9 |
| 5 | 880.8 | 947.0 | 66.2 | 1.9 | 6.5 | 8.0 | 975.2 |
| 10 | 1448.9 | 1482.6 | 33.7 | 1.9 | 11.6 | 11.0 | 1513.1 |

(µs.) Summing full rounds over each case's windows reproduces the measured eager times within 1%
in bf16 (within 8% in fp32), so the breakdown is complete. Graph mode removes "launch"; graph
Picard minus ideal is then ~25 µs per round (sync + update + graph launch), ~3% of the chunk.
Device-side control flow (conditional nodes) could remove the sync, ~1% — not worth building.

## 6. Warm start

### Study (`reference/study_warm_start.py`, CPU, `results/phase3/warm_start/`)

Observation A = `make_context(cfg, 1)`, solved with Picard (copy). Observation B = A with
prefix K/V + ε·std·N(0, 1), same noise. B is solved from the noise (copy) or from A's Picard
trajectory (warm). The x-axis that matters for a robot is the relative change between A's and B's
sequential action chunks. Speed is predicted from the measured per-call graph times + 26 µs per
round. Median over 4 weight seeds:

| ε | chunk change | tol | W | R copy | R warm | copy | warm | warm action err (max) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 1e-2 | 10 | 6 | 1 | 0.79x | 3.55x | 3.8e-4 |
| 0 | 0 | 1e-2 | 5 | 6 | 2 | 1.03x | 2.89x | 3.6e-4 |
| 1e-3 | 0.035% | 1e-2 | 10 | 6 | 1 | 0.79x | 3.55x | 3.9e-4 |
| 1e-2 | 0.35% | 1e-2 | 10 | 6 | 2 | 0.79x | 2.49x | 1.7e-3 |
| 1e-2 | 0.35% | 1e-2 | 5 | 6 | 3 | 1.03x | 2.09x | 1.5e-3 |
| 3e-2 | 1.1% | 1e-2 | 10 | 6 | 3 | 0.79x | 1.49x | 1.2e-3 |
| 3e-2 | 1.1% | 1e-2 | 5 | 6 | 4.5 | 1.04x | 1.46x | 1.1e-3 |
| 0.1 | 3.4% | 1e-2 | 5 | 6 | 5 | 1.04x | 1.28x | 1.2e-3 |
| 0.1 | 3.4% | 1e-1 | 10 | 4 | 2 | 1.12x | 2.49x | 1.7e-2 |
| 0.3 | 9.5% | 1e-2 | 5 | 6 | 6 | 1.03x | 1.07x | 9.2e-4 |
| 1 | 33% | 1e-2 | 5 | 6 | 6 | 1.00x | 1.00x | 7.3e-4 |

Full table: `results/phase3/warm_start/summary.csv`. At tol 1e-1 the warm guess is accepted early
even when it is a few percent off (action error up to 1.7e-2, ~5x the bf16 floor), so tol 1e-2 is
the honest setting.

### On the GPU (bench [2] warm rows, jobs 130292 euler03 / 130293 euler04)

Graph mode, tol 1e-2, guess = the sequential trajectory (ε = 0), the copy of the guess into the
trajectory buffer included in the time:

| W | R | nfe | ms (euler03 / euler04) | speedup | action err |
| --- | --- | --- | --- | --- | --- |
| 10 | 1 | 10 | 1.438 / 1.459 | 3.65x / 3.63x | 2.0e-3 |
| 5 | 2 | 10 | 1.815 / 1.841 | 2.89x / 2.88x | 2.5e-3 |
| 2 | 5 | 10 | 3.053 / 3.089 | 1.72x / 1.71x | 2.4e-3 |

The study predicted 3.55x, 2.89x and 1.66x, so its timing model holds within ~3%.

### How it relates to Phase 2's trained-pi0 warm start

Phase 2 measured the real case in parallel (`reference/warmstart.py`, `docs/phase2/summary.md`
Results 3–4): trained pi0, LIBERO, same noise, the previous call's trajectory as the guess. Consecutive
chunks change by 0.3% at a 1-frame gap (R = 1, W = 10: 3.61x predicted), 1% at 5 frames (R = 3:
1.79x) and 8–30% from 10 frames on (no gain); straight-line and time-shifted guesses were no better
than cold. That is the same R-vs-change relation as our ε study, and our GPU number (3.65x at R = 1)
confirms their timing model. Their Result 4 adds what our 4-seed study could not see: on some real
frames the warm guess is accepted after one round with a 9–12% action error, and neither a
confirming round nor checking only the 7 real dims fixes it; the speedup that keeps the worst-case
error ≤ 1% is ~1.1–1.25x. Our sampler implements the default rule (`confirm = 1`, all dims) that the
exported references use; main's `picard.py` reproduces those references bit for bit.

## 7. Pitfalls we hit

| Problem | Symptom | Fix |
| --- | --- | --- |
| `CUDA_CHECK` declares a local `err_` | a member named `err_` inside `CUDA_CHECK(...)` refers to the macro's local: "expression must have class type" | device buffers renamed `d_*` (commit 472d982) |
| Comparing rows no round has reached | per-round state check failed for W < d (PyTorch pre-fills them with the noise) | compare only x_0 .. x_filled (f17b742) |
| SFF card on euler01 | `check_gpu.sh` aborts | `sbatch -w euler03` / `-w euler04` |
| One graph sampler across interleaved cases | each W/tol change recaptures → capture inside the timing | one sampler per case |
| cuBLAS choosing kernels during capture | (avoided) | eager warm-up call of the same width before each capture |
| Private repo, no torch on Euler | cannot `git clone` or export there | `git archive HEAD` over ssh + rsync of `data/small` from a laptop export |
| fp32 graph Picard W = 1 faster than the sequential graph (8.10 vs 8.63 ms, same 10 calls) | unexplained | open; likely different cuBLAS fp32 algorithms per capture; bf16 unaffected |

## 8. Reproduce

```bash
# laptop or Euler with torch: reference data + Picard references
python reference/export.py --preset small
for W in 1 2 5 10; do python reference/export_picard.py --preset small --W $W --tol 1e-2; done
# Euler (copy the repo and data/small if the repo cannot be cloned there)
sbatch -w euler03 scripts/run_picard_bench.sh       # tests, then bench in bf16 and fp32
# warm-start study (CPU, ~2 min)
python reference/study_warm_start.py --out results/phase3/warm_start
```
