# Project plan (v0): parallel denoising steps (Picard + prefix sum) for a VLA action expert

Status: **planning only, nothing implemented yet.**

Goal (proposal): run several flow-matching denoising steps in one batched network call, fix them with a parallel prefix sum,
repeat until converged (Picard), in our own CUDA kernels; report call cost vs W, rounds R to converge, and end-to-end speedup `d / (R*c)`.
Target GPU: RTX 4000 Ada class, Euler `instruction` partition (45 min/job). The course deadline is not in the proposal; fit phases to it.

Reviewer feedback to satisfy: **[F1]** launch overhead: fuse small kernels / CUDA Graphs. **[F2]** compare against cuBLAS (GEMM and a full cuBLAS-based implementation).
**[F3]** report convergence tolerance vs speedup. **[F4]** measure the cost of scan, reduction and extra Picard rounds. **[F5]** evaluate a large, realistic action expert if time allows.

## Phase 1 - Fair, profiled sequential baseline
- PyTorch pi0-style action expert (ground truth) + sequential Euler sampler; export weights/inputs/reference outputs to raw `.bin`.
- CUDA model + sequential sampler: naive and shared-memory tiled GEMM, RMSNorm, RoPE, multi-query attention, GeGLU; validate per layer and end to end against PyTorch.
- Profile (`nsys`, `ncu`, per-kernel timing), measure the GPU roofline (bandwidth, fp32 FLOP/s, ridge point).
- **[F1]** CUDA Graphs and fusion of small kernels, applied to both samplers (ablation ladder: sequential -> +graphs/fusion -> Picard).
- Decide which GEMM is the experiment of record (own tiled vs cuBLAS vs improved own kernel).
- Exit: baseline within ~2x of the memory-bound ideal, or a profile-backed explanation of the gap.

## Phase 2 - Picard algorithm in PyTorch + convergence study (no GPU needed)
- Picard reference: batched step evaluation, `cumsum` fix, sliding window of W steps, convergence test.
- Measure R vs tolerance, W, d, and initial guess. **[F3]**
- Measure R on trained weights (SmolVLA / pi0 via lerobot), compare with random weights.
- Cost model `speedup = d / (R * c(W))`. **[F4]**
- Deliverable: R tables/plots and a go/no-go note; Picard reference trajectories for CUDA validation.

## Phase 3 - Batched multi-step CUDA + Picard kernels
- Batching: W independent sequences per call, shared prefix K/V, per-sequence attention, RoPE position and time embedding.
- Scan kernel (prefix sum over the step axis), reduction kernel (convergence / window frontier), Picard sampler (<= d rounds reproduces sequential exactly).
- Validate: W-batched == W single calls; scan vs `torch.cumsum`; Picard vs PyTorch Picard and vs sequential.

## Phase 4 - Precision, optimisation, cost breakdown
- Call cost c(W) sweep (W = 1..16) per kernel, with/without graphs, own GEMM vs cuBLAS. **[F2]**
- fp16/bf16 weights with fp32 accumulate (cuBLAS `GemmEx`, then own tensor-core GEMM if time).
- **[F4]** time scan, reduction, convergence check, host sync and extra rounds separately; net speedup including all overheads.
- Optional: fused attention/norm kernels, OpenMP CPU port, smarter initial guess.

## Phase 5 - Large-model evaluation, report, demo
- **[F5]** pi0-sized action expert (~300M parameters); re-run correctness and sweeps at 2-3 model sizes.
- **[F3]** speedup vs tolerance vs action-error figure.
- Final plots, README, reproducible `sbatch` scripts, report and presentation. Honest statement if speedup is modest or absent.
