# Project plan: parallel denoising steps (Picard + prefix sum) for a VLA action expert

Goal (proposal): run several flow-matching denoising steps in one batched network call, fix them with a parallel prefix sum,
repeat until converged (Picard), in our own CUDA kernels; report call cost vs W, rounds R to converge, and end-to-end speedup `d / (R·c)`.
Target GPU: RTX 4000 SFF Ada, `instruction` partition (45 min/job). Effort estimates are rough; the course deadline is not in the proposal, so fit phases to it.

Reviewer feedback to satisfy (from `feedback.txt`): **[F1]** launch overhead: fuse small kernels / CUDA Graphs. **[F2]** compare against cuBLAS (GEMM and a full cuBLAS-based implementation).
**[F3]** report convergence tolerance vs speedup. **[F4]** measure the cost of scan, reduction and extra Picard rounds. **[F5]** evaluate a large, realistic action expert if time allows.

---
## Phase 1 - Fair, profiled sequential baseline  (status: ~75% done; profiling finished, one decision pending)
Why: every speedup claim is only as honest as this baseline.
- DONE: PyTorch reference + export (`python/`), CUDA model + sequential sampler with naive/tiled GEMM (`cuda/`), per-layer validation (err ~1e-5), timings (tiled ~2.9, naive ~3.1-3.2 ms/step; a cuBLAS run gave 1.4 ms/step before that code was moved out).
- DONE: measured roofline (`cuda/roofline.cu`): 266 GB/s, 15.6 TFLOP/s fp32, ridge 58.7 FLOP/B, L2 40 MB => fp32 GEMM compute-bound near M~117 rows (~2.3 steps). Memory-bound ideal ~0.34 ms/step.
- DONE: `nsys` + `ncu` + built-in per-kernel breakdown (`run_profile.sbatch`). Results: GEMMs 79% of kernel time (gate/up 30%, down 21%, qkv 17%, wo 6%), attention 18%, small kernels ~4%. Launch gaps ~0 (GPU saturated; ~3 us/launch, ~2.7 ms CPU per chunk vs ~29 ms GPU). Tiled GEMM reaches only ~6-8% of DRAM bandwidth (L1/SM-limited, grids too small); attention is L1-bound with uncoalesced K reads.
- TODO:
  1. **GEMM-only M sweep (next):** for each real layer shape (512x512, 512x64, 512x2048, 2048x512, ...) time M = 51, 102, ..., 816 and report achieved GB/s and GFLOP/s for tiled (and cuBLAS once re-added). Answers "can c(W) be flat?" before Phase 3 effort is spent.
  2. **[F1]** CUDA Graph for one denoising step / whole chunk and fusion of the small kernels (rmsnorm, rope, geglu, bias/act epilogue, axpy). Measured upper bound on the current kernels is ~5% (they are ~4% of time and launch gaps are ~0), so keep this cheap and report the measurement itself as the answer to F1; it matters more after the GEMM is faster. Apply to BOTH samplers: ablation ladder sequential -> +graphs/fusion -> Picard (same optimisations).
  3. Faster attention: coalesced/shared-memory K and V tiles, parallelise P*V over all threads, share K/V loads across the 8 heads (currently 18% of time, L1-bound).
  4. **DECISION (revised):** the earlier "own GEMM is frozen" plan is in doubt. If the sweep shows the tiled GEMM's time scales ~linearly with M (c(W) ~ W), the Picard experiment of record must use either (a) cuBLAS (re-added; ~30 lines: `cublasSgemm` with swapped row/col-major operands, `beta=1` for residual adds, bias/act kernel, `-lcublas`) with the own tiled GEMM kept as the course implementation, or (b) an improved own GEMM (register blocking, larger tiles, split-K) that gets near the bandwidth bound. Otherwise a null Picard result would reflect the kernel, not the algorithm. Default recommendation: do (a) now (cheap), (b) as an optimisation task.
- Exit: baseline within ~2x of the memory-bound ideal (~0.34 ms/step) for at least one GEMM implementation, or a profile-backed explanation of the gap (partly done: GEMM is L1/SM-limited); decision on the experiment-of-record GEMM made.
- Risk: spending too long here. Time-box to the sweep, the GEMM decision and a cheap attention fix.

## Phase 2 - Picard algorithm in PyTorch + convergence study  (can run in parallel with Phase 1, no GPU needed)
Why: decides whether the idea pays off before more CUDA is written. A first probe (random weights, full window, d=10) gave R ~ 5-6 for 1e-3..1e-4, i.e. ceiling ~2x at c=1.
- Implement Picard reference: batched step evaluation, `cumsum` fix, **sliding window** of W steps (window starts at the converged frontier; the first window step is exact after one round), convergence test (max |x^{k+1}-x^k| / scale < tol).
- Measure R vs tolerance (1e-2..1e-6), vs W, vs d (10, 16, 20), vs initial guess (copy x_0; previous chunk's trajectory as a smarter guess). **[F3]**
- **Trained weights:** load SmolVLA (or pi0) action expert in PyTorch (lerobot) and measure R on real observations/noise; compare with random-weight R. Check action-level metrics, not just max error.
- Define the cost model: `speedup = d / (R · c(W))`, with c(W) measured in Phase 3-4 and R from here. **[F4]**
- Deliverable: R-vs-tolerance and R-vs-W tables/plots; go/no-go note. Update `export.py` to emit Picard reference trajectories for CUDA validation.
- Risk: trained R is large -> then the honest result is "modest/no speedup", still a valid report; shift emphasis to cost analysis.

## Phase 3 - Batched multi-step CUDA + Picard kernels  (core of the proposal)
- **Batching:** extend model to W independent sequences per call: rows `[W*S, D]`, prefix K/V shared (not copied), attention restricted to own 51 suffix tokens + shared prefix, RoPE position `P + row%S`, per-sequence time embedding `t_j`, state row per sequence. Validate: W-batched output == W separate single-step calls.
- **Scan kernel:** prefix sum over the step axis of velocities (W x 1600 elements): Hillis-Steele/Blelloch across W, one thread per element column; produces `x_i = x_0 + dt·sum_{j<i} v_j`. Validate vs `torch.cumsum`.
- **Reduction kernel:** per-step and global max-abs change (warp shuffle + block reduce, atomicMax or two-pass); decides convergence and the window frontier. Avoid a host sync per round if possible (device-side flag, or graph + one sync per round and measure it).
- **Picard sampler:** loop rounds = {batched velocity -> scan -> update window -> reduce/check}; guaranteed to match sequential after <= d rounds (use as a hard correctness test: run exactly d rounds and compare to the sequential output to fp tolerance).
- Deliverable: `sampler_picard` with options W, tol, max rounds; correctness within tolerance vs sequential and vs PyTorch Picard reference.
- Risk: attention batching and the sliding-window bookkeeping are easy to get subtly wrong -> test at every layer as in Phase 1.

## Phase 4 - Precision, optimisation, cost breakdown  (answers F1, F2, F4)
- **Call cost c(W):** sweep W = 1..16 (rows 51..816), per kernel and total, for own-GEMM, cuBLAS, with/without CUDA Graphs. Measured fp32 ridge is 58.7 FLOP/B, so even an ideal GEMM turns compute-bound near M~117 rows (~2.3 steps) -> c(W) grows beyond W~2 in fp32; compare with the fp16 path below.
- **Precision:** add fp16/bf16 weights with fp32 accumulate (cuBLAS `GemmEx` first, then own WMMA tensor-core GEMM if time) to move the compute-bound knee to larger W; keep fp32 path for validation; check action error.
- **[F4] Overheads:** time scan, reduction, convergence check, host sync, and extra rounds separately; show them as a stacked breakdown per round. Report net speedup including all of them.
- **[F2] cuBLAS GEMM mode** (`--gemm cublas`, and `cublasGemmEx` for fp16/bf16) behind the same `Model::gemm` switch. Per the Phase 1 decision it may be re-added earlier (before Phase 3) as the experiment-of-record kernel; first-run result to reproduce: 1.39 ms/step vs 2.92 tiled (RTX 4000 SFF Ada, D=512, L=6).
- **[F2] Baselines table:** sequential (own, own+graphs, cuBLAS+graphs, PyTorch eager/compile) vs Picard (same variants).
- Optional (time permitting, from proposal): own attention/norm kernels fused further, OpenMP CPU port for comparison, smarter initial guess (reuse previous chunk).
- Exit: a table with c(W), R(tol), speedup for the best configuration, with all overheads included.

## Phase 5 - Large-model evaluation, report, demo  (answers F3, F5)
- **[F5] Realistic size:** scale to ~pi0 action expert (D=1024, 18 layers, MLP 4096, ~300M params; fp16 ~600 MB) or SmolVLA-expert size; confirm weights exceed L2 so the memory-bound regime is real. Re-run correctness + the Phase 4 sweeps (2-3 sizes: small / medium / large).
- **[F3] Tolerance trade-off figure:** speedup vs tolerance vs action error (and, if trained weights are used, task-relevant action metrics).
- Final plots: call cost vs W, rounds vs tolerance, per-round overhead breakdown, end-to-end speedup, roofline. Honest statement if speedup is modest or absent.
- Repo cleanup (`github.com/maithil22/parallel-denoising-vla`), README with build/run, reproducible `sbatch` scripts, final report + presentation.
- Exit: every deliverable in the proposal exists: CUDA matmul + scan kernels, two samplers, plots of call cost vs W, rounds to converge, overall speedup.

---
## Mapping to ECE 759 topics
CUDA kernels/shared memory/tiling (P1, P3) - parallel scan and reduction (P3, P4) - memory- vs compute-bound analysis (P1, P4) - timing/profiling (nsys/ncu, P1, P4) - OpenMP/vectorisation (P4 optional).

## Suggested split (4 teammates; adjust to the team)
A: PyTorch reference, Picard prototype, trained-weights study (P2, P5). B: GEMM/tensor-core kernels + cuBLAS comparison (P1, P4). C: attention/batching/model assembly (P1, P3). D: scan/reduction/sampler + benchmark harness and plots (P3, P4, P5).

## Critical path and risks
Batching (P3) blocks everything downstream; start it as soon as the profile (P1.1) is in. The convergence study (P2) is cheap and should finish early since it fixes the realistic ceiling. Biggest scientific risks: (1) R too large on trained weights; (2) c(W) grows too fast: fp32 ridge allows only ~2 steps per call even for an ideal GEMM, and the current tiled GEMM is L1/SM-bound (6-8% of DRAM bandwidth) so it would scale ~linearly with rows regardless; mitigations are the GEMM decision in Phase 1.4 and the fp16 tensor-core path in Phase 4. The plan still produces the required analysis either way.
