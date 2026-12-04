# Project plan (v1): parallel denoising steps (Picard + prefix sum) for a VLA action expert

Status: **Phase 1 done** (best sequential baseline 5.29 ms/chunk, bf16 + CUDA Graphs; c(W) measured for W = 1..5,
c(5) = 1.70). **Phase 2 done (the go/no-go)**: R = 5-8 at d = 10 on both random weights and trained pi0
(`lerobot/pi0_libero_base`, 16 LIBERO frames), i.e. a predicted speedup of at most ~1.2-1.3x (tol 1e-1) and ~1.0-1.1x at
usable tolerances: plain Picard is a no-go at d = 10. Warm start from the previous call's trajectory: median
1.8-3.6x when re-planning every <= 5 frames, but only ~1.1-1.25x once the worst-case action error must stay <= 1%
(the stopping test accepts warm guesses that barely move; stricter rules do not fix it). `docs/phase2/summary.md`.
**Phase 3 done** (branch `phase3`, pending team review): CUDA Picard sampler,
measured on the RTX 4000 Ada (bf16): graph-mode Picard 1.28x (tol 1e-1) / 1.07x (tol 1e-2) over the 5.23 ms sequential graph,
within ~3% of the network-only ideal; warm start measured at 3.65x (R = 1, W = 10), confirming Phase 2's predicted timing,
but the safe speedup stays ~1.1-1.25x until the stopping test is safe for warm starts (`docs/phase3/summary.md`).
**Phase 4, OpenMP CPU baseline done** (branch `phase4`): scan + reduction on the CPU, validated on Euler;
at n = 1600 one AVX-512 core (0.5-2.5 us) keeps up with one GPU launch (2.0-2.7 us) and more than 4 threads hurt;
at n = 2^20 (whole 48-core node, job 138363) the GPU is 1.65-2.2x faster except when the data fits in the CPU's L3 but not
the GPU's L2, OpenMP scales 4.7-16x on 48 cores, SMT does not help, SIMD gives 2-8x per core (`docs/phase4/summary.md`).
**Phase 4 c(W) sweep done** (job 139662): bf16 + cuBLAS + graphs c(W) = 1.13 / 1.68 / 2.83 / 4.29 at W = 2 / 5 / 10 / 16
(each extra stacked step ~0.2 of a call), so Picard breaks even at R = 5.9 rounds (W = 5) / 3.5 (W = 10); attention causes
40% of the growth, the four layer GEMMs 42%. Own bf16 tensor-core GEMM: correct, 1.13x cuBLAS at W = 1 in the model,
1.4-2x slower for W >= 3. Supports cuBLAS as GEMM of record and bf16 as main precision.
Next: Phase 5 (optional Phase 4 items not done: fused attention/norm, CPU sampler).

Goal (proposal): run several flow-matching denoising steps in one batched network call, fix them with a parallel prefix sum,
repeat until converged (Picard), in our own CUDA kernels; report call cost vs W, rounds R to converge, and end-to-end speedup `d / (R*c)`.
Target GPU: RTX 4000 Ada class, Euler `instruction` partition (45 min/job).

Scope assumptions (state these in the report):
- **Batch size 1** (one robot, one observation per chunk). With large batches the GPU is already busy and batching steps gains little.
- **Speedup applies to the action expert only.** The VLM prefix (images + language) runs once per chunk and is not affected by Picard.
  Report both the expert-only speedup and the whole-model speedup (Amdahl, using a measured or cited VLM prefix time), since the
  proposal's motivation quotes ~100 ms for a full pi0 call.

## Schedule and owners
Course deadline: **TBD (fill in)**. Phases 1 and 2 are done; Phase 3 is next.

| Phase | Owner(s) | Target date |
|---|---|---|
| 1 - Baseline | done (`phase1`) | done |
| 2 - Picard reference + convergence | done (`phase2`) | done |
| 3 - Batched CUDA + Picard kernels | done (`phase3`, pending review) | done |
| 4 - Precision, optimisation, cost breakdown | TBD | TBD |
| 5 - Large model, report, demo | TBD | TBD |

## Definitions (used by every phase)
- **Picard round**: one batched network call over the current window of W steps, then scan, update, and convergence check.
  With window start s, `x_k^{r+1} = x_s + sum_{j=s}^{k-1} dt_j * v(x_j^r, t_j)` for k in (s, s+W].
- **R** = total number of batched network calls until the whole trajectory has converged, **including the final round that only
  confirms convergence**. Sequential sampling has R = d with W = 1. Lower bound: R >= ceil(d/W), reached only when the
  initial guess is already converged (warm start); with copy init the acceptance rule needs more (Phase 2: R >= 4 at W = 5,
  R >= 2 at W = 10, d = 10).
- **Convergence test**: step k has converged when `max |x_k^{r+1} - x_k^r| / scale < tol`, with `scale` = the action range
  (or the std of x_0). The window slides to the first step that has not converged.
- **Accuracy metric**: final action error vs the sequential sampler (max-abs and RMS over the chunk), reported for every tolerance.

## Phase 1 - Fair, profiled sequential baseline (done)
- **Done.** bf16 baseline 5.29 ms per action chunk; fp32 at 1.95x the memory-bound ideal. Measured roofline: 302 GB/s DRAM, ~11-13.5 TFLOP/s fp32 (ridge ~45 FLOP/byte), >= 53 TFLOP/s bf16 tensor cores, >= 1.4 TB/s L2. Open: GEMM of record, benchmark harness (medians). Results: `docs/phase1/summary.md`, details: `docs/phase1/deep-dive.md`.
- PyTorch pi0-style action expert (ground truth) + sequential Euler sampler; export weights/inputs/reference outputs to raw `.bin`.
- CUDA model + sequential sampler: naive and shared-memory tiled GEMM, RMSNorm, RoPE, multi-query attention, GeGLU; validate per layer and end to end against PyTorch.
- Profile (`nsys`, `ncu`, per-kernel timing), measure the GPU roofline (bandwidth, fp32 FLOP/s, ridge point).
- CUDA Graphs and fusion of small kernels, applied to both samplers (ablation ladder: sequential -> +graphs/fusion -> Picard).
- Decide which GEMM is the experiment of record (own tiled vs cuBLAS vs improved own kernel).
  Whatever the decision, **the own tiled GEMM's c(W) curve is still reported**: it is a proposal deliverable.
- Exit: baseline within ~2x of the memory-bound ideal, or a profile-backed explanation of the gap.

## Phase 2 - Picard algorithm in PyTorch + convergence study (done)
- **Done.** R = 5-8 at d = 10 on random weights and trained pi0: plain Picard is a no-go (<= ~1.1-1.3x predicted).
  Warm start: median 1.8-3.6x at gaps <= 5 frames, ~1.1-1.25x under a 1% worst-case error limit. Results:
  `docs/phase2/summary.md`, details: `docs/phase2/deep-dive.md`. Not done: SmolVLA (secondary, dropped); the d = 16/20
  sweep ran on random weights only. Moved to later phases: R in bf16 (Phase 3 CUDA sampler), bf16-vs-fp32 error on
  the sensitive frames and closed-loop warm start (Phase 4).
- Picard reference: batched step evaluation, `cumsum` fix starting from the window's first state x_s (not x_0), sliding window of W steps,
  convergence test as defined above. New steps entering the window are initialised by copying the last converged state.
- Measure R vs tolerance (1e-2 .. 1e-6), vs W, vs d, and vs initial guess (copy x_s; previous chunk's trajectory).
- **Sweep d = 10, 16, 20 (and more if cheap).** pi0 and SmolVLA use d = 10, so a Picard window larger than d is meaningless:
  for d = 10 only W <= 10 is a Picard configuration; the W = 1..16 c(W) sweep beyond d is a cost-only measurement.
- Measure R on **trained weights**, primarily **pi0** (its Gemma-300M action expert has the same architecture as our CUDA model:
  MQA, RoPE, RMSNorm, GeGLU), on recorded observations from a named LeRobot dataset (**TBD: pick one the checkpoint was trained on**).
  SmolVLA as a secondary check only (its expert has a different layout). Compare with random-weight R.
- Cost model `speedup = d / (R * c(W))`.
- Deliverable: R-vs-tolerance / R-vs-W / R-vs-d tables and plots, action error per tolerance; go/no-go note;
  Picard reference trajectories for CUDA validation.

## Phase 3 - Batched multi-step CUDA + Picard kernels (done, pending team review)
- **Done.** Scan (serial and Hillis-Steele), convergence reductions, a fused scan + update + convergence + advance kernel,
  and `PicardSampler` (copy or warm-start init; eager, or one CUDA Graph per window start + one 4-byte host sync per round,
  i.e. option (b) below). Validated round by round against PyTorch; graph mode bit-identical to eager. Per-round costs measured
  separately (launch ~65 us, sync ~10 us, update 3-12 us); graph mode is within ~3% of the network-only ideal, so options (a)
  and (c) would gain ~1% and were not built. Results: `docs/phase3/summary.md`, details: `docs/phase3/deep-dive.md`.
- Batching: W independent sequences per call, shared prefix K/V, per-sequence attention, RoPE position and time embedding.
- Scan kernel (prefix sum over the step axis, starting from x_s), reduction kernel (convergence / window frontier), Picard sampler.
  The scan is small (<= 16 steps x H*A = 50*32 values) and will be launch-bound, so also build a **fused scan + update + reduction kernel**
  and compare it with the separate kernels. Optionally benchmark the standalone scan at larger sizes so it stands on its own as a course kernel.
- **Control flow on the GPU:** the window position depends on the reduction result every round. Pick and measure one of:
  (a) CUDA Graph conditional nodes (CUDA 12.4+, device-side loop), (b) one graph per round + one host sync per round,
  (c) a fixed number of rounds per graph. This is what makes CUDA Graphs apply to the Picard sampler, not only the sequential one.
- Validate: W-batched == W single calls; scan vs `torch.cumsum`; Picard vs PyTorch Picard and vs sequential.
  Running exactly d rounds must reproduce the sequential output **to fp tolerance** (not bitwise: the scan reorders the sums,
  bf16 rounding, and cuBLAS may pick different kernels for different M).

## Phase 4 - Precision, optimisation, cost breakdown
- Call cost c(W) sweep (W = 1..16) per kernel, with/without graphs, own GEMM vs cuBLAS.
  **Done** (`bench_cw`, Euler job 139662): `docs/phase4/summary.md` Part 1.
- fp16/bf16 weights with fp32 accumulate (cuBLAS `GemmEx`, then own tensor-core GEMM if time).
  **Done**: bf16 via cuBLAS (Phase 1); own bf16 tensor-core GEMM `cuda/kernels/gemm_tc.cuh` (job 139662).
- time scan, reduction, convergence check, host sync and extra rounds separately; net speedup including all overheads
  (done in Phase 3 for the small preset: `bench_picard` [3]).
- **OpenMP CPU baseline** (proposal lists OpenMP/vectorisation as a course topic): at least the sequential sampler or the scan + reduction
  on the CPU with OpenMP, compared with the GPU version. A full CPU port of the model stays optional.
  **Done** (scan + reduction, branch `phase4`, Euler jobs 135434/135435, whole-node rerun 138363): `docs/phase4/summary.md`.
- Optional: fused attention/norm kernels. Smarter initial guess: previous-chunk warm start measured on trained pi0 (Phase 2)
  and timed on the GPU (Phase 3); what is missing is a stopping test that is safe for warm starts.

## Phase 5 - Large-model evaluation, report, demo
- pi0-sized action expert (~300M parameters) that **matches pi0's Gemma-300M expert exactly and loads real pi0 weights**, with the prefix
  K/V cache computed by pi0's VLM on the Phase 2 dataset, so that R is measured inside our own CUDA Picard sampler (R and c(W) from the same model).
- Use a **realistic prefix length** (pi0: ~800 image + language tokens; the Phase 1 preset uses 128), since attention cost grows with it.
- Re-run correctness and sweeps at 2-3 model sizes.
- speedup vs tolerance vs action-error figure.
- Report expert-only and whole-model (Amdahl) speedup, batch size 1.
- Final plots, README, reproducible `sbatch` scripts, report and presentation. Honest statement if speedup is modest or absent.
