# Phase 5 plan: real pi0-size evaluation

_Draft 2026-12-01. Owner: Khyathi. Branch: `phase5` (from `openmp`)._
_Status 2026-12-02: A-D4 run on Euler (16 tests pass at pi0 size; Picard 0.94x at best from noise, 1.46x warm start best case; see summary.md). nsys: attention (fp32 CUDA-core v3a) is 73-86% of a call at pi0 size. Tensor-core attention written (`cuda/kernels/attention_tc.cuh`, `PDVLA_ATTN=tc`, test `test_attention_tc`), NOT compiled or run yet: first run is `scripts/run_phase5_tc.sh`. Pending: that run, bench re-run with the real-dim error columns, write-up._
_Items marked **(verify)** are things I believe about LeRobot's pi0 but have not yet read in its code;
step A1 exists to confirm them._

## 1. Goal

Measure Picard (our CUDA sampler) on the **real pi0 action expert**, not on the 30M stand-in:
rounds R, time per action chunk, action error, and the cost curve c(W), all from the same model, and
report **expert-only and whole-model (Amdahl) speedup** at batch size 1. A modest or absent speedup is an
acceptable result if it is measured honestly (`PLAN.md`, Phase 5).

Why new work is needed: every CUDA number so far (Phases 1, 3, 4) comes from the **small preset with random
weights and a random prefix cache**. Phase 2's real-pi0 numbers come from LeRobot's PyTorch code, never from our
CUDA code. Phase 5 closes that gap.

## 2. What "pi0 size" is

pi0 (~3.3B) = PaliGemma VLM (~3B, runs once per chunk, reads images + language) + **action expert (~300M)**, which does
the d = 10 denoising steps. We only reimplement the expert. Sizes (`reference/model.py`, preset `pi0`):

| | small (so far) | pi0 (Phase 5) |
|---|---|---|
| parameters / fp32 weights | ~30M / 118 MB | ~310M / ~1.2 GB |
| width D / layers L | 512 / 8 | 1024 / 18 |
| MLP F / heads NH / head dim HD | 2048 / 8 / 64 | 4096 / 8 / 256 |
| prefix length P | 128 | ~816 (+1 state token, see A2) |
| chunk H x A | 50 x 32 | 50 x 32 (7 real action dims on LIBERO) |

## 3. Scope

### Must do
| # | Item | Why it cannot be skipped |
|---|---|---|
| M1 | Reference model matches real pi0 (state token, masks, positions), proven by a test | Otherwise we measure a different model |
| M2 | Export real weights + real per-frame prefix K/V, noise and reference trajectory | Our code only reads its own file format |
| M3 | CUDA model runs correctly at pi0 size (fp32 and bf16) | Never run at this size |
| M4 | Measure R, time per chunk and action error (7 real dims) on real frames, sequential vs Picard | The headline result |
| M5 | c(W) sweep at pi0 size, W = 1..16 | Needed to explain the speedup (d / (R * c(W))) |
| M6 | Whole-model (Amdahl) number: time the PaliGemma prefix on the same GPU | Required by the plan and proposal |
| M7 | Docs, reproducible `sbatch` scripts, plots, honest conclusion | Deliverable |

### Should do (if time)
- S1 Swap a new frame's context into a loaded model (`set_context`) so one process can loop over frames.
  Fallback: one process per frame (slower, same results).
- S2 `err_dims` / `confirm` in the CUDA update, to reproduce Phase 2's strict-convergence result on the GPU.
  Fallback: compute the error on the 7 real dims after the run.
- S3 Small multi-frame warm-start experiment (`PicardInit::Given` already exists).
- S4 A second, intermediate model size (the plan says 2-3 sizes; small + pi0 is the defensible minimum).

### Out of scope
- New or rewritten kernels (reuse GEMM, attention, norm, scan, update, graphs).
- PaliGemma in CUDA: run it once in PyTorch and save its output.
- Own tensor-core GEMM, fused attention/norm kernels, CPU port of the full model.
- Re-running Phases 1-3; changing the GPU Picard algorithm.
- A live demo, unless everything above is done.

## 4. Work plan

### A. Reference model matches real pi0 (PyTorch, CPU or GPU)

**A1. Read LeRobot's pi0 and list every difference from `reference/model.py` (M1).**
Look at `lerobot.policies.pi0.modeling_pi0` (`embed_suffix`, `denoise_step`, mask and position-id construction) and
the Gemma expert layer. Confirm each **(verify)**:
- suffix = 1 state token (`state_proj`) + 50 action tokens; action_time MLP = `silu(W_in [a, temb]) W_out`
- attention: prefix tokens never see the suffix; the state token sees the prefix and itself only; action tokens see
  the prefix, the state token and all action tokens (no causal mask among actions)
- prefix padding mask: padded image/language tokens are masked out
- RoPE positions of the suffix: offset by the number of **valid** prefix tokens (not padded length)
- RMSNorm `(1 + w)`, GeGLU with tanh GELU, one K/V head, scale 1/sqrt(HD), final norm, `action_out_proj`
- time convention: t = 1 at noise, 1 -> 0, dt = -1/d (already matches `reference/sampler.py`)

Write the differences into `docs/phase5/model-diff.md` (short table: item, LeRobot, our model, action).

**A2. Update `reference/model.py` to match (M1).** Keep it plain functions over a dict, so CUDA still maps one to one.
Design decisions that avoid CUDA changes:
- **State token:** its hidden state at every layer depends only on the prefix and the state, not on `x_t` or `t`.
  Compute its per-layer K/V **once per chunk** and append them to the prefix cache (P' = valid prefix + 1). The
  expert then only processes the 50 action tokens, as now.
- **Padding mask:** drop masked prefix tokens at export time and keep the original RoPE positions in the exported
  `rope_cos/rope_sin`. The attention kernels stay mask-free.
- Keep the old small/tiny presets working (existing tests must still pass).

**A3. Equivalence test (M1).** `reference/test_pi0_match.py`: for 2-3 LIBERO frames, our `forward` equals LeRobot's
`denoise_fn` at several t, in fp32, max rel error <= 1e-4 (project rule: 1e-4 whole model fp32), and our W = 1 sampler
equals LeRobot's `euler_integrate` output. Needs the pi0 venv on Euler (`scripts/setup_pi0_env.sh`; HF token and
PaliGemma license). **Gate: nothing in B starts until this passes.**

### B. Export real data (M2)

**B1. `reference/export_pi0.py`** writes into `data/pi0/` the same raw-fp32 `.bin` + `manifest.txt` + `config.txt`
format as `export.py`, so `Dataset`/`Model` load it unchanged:
- weights: names as `init_params` (`layers.{l}.wq`, ...), transposed from LeRobot's `[out, in]` to `[in, out]`
- per frame `f`: `prefix_k/prefix_v` `[L, P', HD]` (post-RoPE, valid tokens + state token), `noise`, `time_emb`,
  `rope_cos/rope_sin` (positions from A1), `ref.xs/ref.vs` from LeRobot's sampler
- `config.txt`: sizes with `prefix_len = P'`, `num_steps = 10`; extra keys for `real_action_dims = 7`
- reuse `trained_pi0.verify_weights` so we know the loaded weights equal the checkpoint
- sizes: prefix K/V per frame ~ 18 x 816 x 256 x 2 x 4 B ~ 30 MB, so 16 frames ~ 0.5 GB: fine

Layout choice: `data/pi0/shared/` (weights, time tables) and `data/pi0/frame_XX/` (context), or one directory per
frame with weights symlinked. Decide when writing the loader (see C1).

**B2. Export job script** `scripts/export_pi0.sh` (GPU node; PaliGemma runs here). Frames: reuse Phase 2's
(8 anchors x gaps) so results line up with `results/phase2/pi0_libero*`; start with 4 frames, scale to 16.

### C. CUDA at pi0 size (M3)

**C1. Make `Model` load the pi0 export.** Minimal path (must): point `Dataset` at one frame's directory; one process
per frame. Better path (S1): `Model::set_context(prefix_k, prefix_v, time_emb, rope_*, noise)` that copies into the
existing device buffers, so CUDA Graphs (which capture pointers) stay valid and weights load once.

**C2. Run every existing test at pi0 size** (`make && ./build/test_* data/pi0/...`): forward, attention, gemm,
bf16, fusion, graph, picard, picard_update. Expect to find and fix size-related issues:
- shared memory and workspace sizes with HD = 256 and S = P' + H ~ 867 (attention v3a/v3b were tuned on HD = 64)
- GEMM shapes M = 50 W, K = 1024/4096; GEMM-of-record choice (cuBLAS) at these shapes
- bf16 tolerances over 18 layers (rule: 5e-2); 1.2 GB fp32 + 0.6 GB bf16 weights fit in ~20 GB
- `picard_update` needs n = H*A = 1600 only (unchanged)
- check job fits Euler's 45 min limit

**C3. Correctness on real data:** CUDA forward vs `ref.vs` (fp32 1e-4, bf16 5e-2); CUDA `sample_euler` vs LeRobot's
trajectory; `PicardSampler` W = 1 equals `sample_euler` bit for bit; Picard rounds match `picard.py` on the real
velocity function (extend `export_picard.py` to the pi0 export if needed).

### D. Measurements (M4, M5, M6)

**D1. c(W) sweep (M5)**: W = 1..16, bf16 and fp32, graphs on, cuBLAS GEMM; per-kernel breakdown with the existing
profiling scripts. Compare with the small preset (Phase 1) and explain the change (weights now ~10x bigger, attention
over ~866 keys at HD = 256).

**D2. Picard on real frames (M4)**: generalise `cuda/tests/bench_picard.cu` to take a list of frame directories and
report, per frame and W in {1, 2, 3, 5, 10} and tol in {1e-1, 3e-2, 1e-2}:
R, nfe, time (median of repeats, graph mode), speedup vs the sequential graph (same kernels at W = 1), and **action
error on the 7 real dims** vs the sequential output. Output CSV to `results/phase5/`. Medians over frames, with the
spread; state the number of independent frames honestly (Phase 2 treated 16 frames as ~10 samples).

**D3. Predicted vs measured**: compare measured speedup with `d / (R * c(W))` from D1 and Phase 2's R, to show whether
Phase 2's R carries over to our CUDA model (bf16 noise floor ~0.7% velocity from stacking alone).

**D4. Whole-model number (M6)**: time PaliGemma's prefix computation on the same RTX 4000 Ada through LeRobot
(`model.embed_prefix` + prefix forward), at batch size 1. Report expert-only and whole-model speedup:
`T_whole = T_prefix + T_expert`.

**D5. (S3, optional)** warm start across frames using exported frame pairs and `PicardInit::Given`.
**D6. (S2, optional)** `err_dims`/`confirm` in `picard_update` + test vs `picard.py`; rerun D2 strict rows.

### E. Write-up (M7)
- `docs/phase5/summary.md` (team) and `deep-dive.md` (every number, command, node, pitfalls), per repo conventions
- sbatch scripts: `scripts/export_pi0.sh`, `scripts/run_pi0_cuda.sh` (tests, then benchmarks), results in `results/phase5/`
- figures: speedup vs tolerance vs action error; c(W) small vs pi0; R vs W on real frames; Amdahl bar
- update `PLAN.md` / `CLAUDE.md` status lines; list limitations (batch 1, LIBERO only, few frames, one GPU)

## 5. Acceptance checks (Phase 5 is done when)
1. A3 passes: our reference equals LeRobot's pi0 expert (fp32 <= 1e-4).
2. All CUDA tests pass at pi0 size on the regular RTX 4000 Ada (`scripts/check_gpu.sh`).
3. CUDA sequential output matches LeRobot's trajectory; Picard W = 1 equals sequential bit for bit.
4. D1, D2, D4 results exist with commands, node and job ids recorded.
5. The report states expert-only and whole-model speedup and says plainly whether Picard helps.

## 6. Suggested order and effort (S < 1 day, M 1-3 days, L > 3 days; adjust to the deadline)
| Order | Step | Effort | Depends on |
|---|---|---|---|
| 1 | A1 read LeRobot, model-diff note | S | pi0 venv + HF access (start the access request first) |
| 2 | A2 + A3 reference match and test | M | A1 |
| 3 | B1 + B2 export (4 frames) | M | A3 |
| 4 | C1 + C2 + C3 CUDA at pi0 size | M-L | B1 |
| 5 | D1 c(W) sweep (needs only random weights at pi0 size: can start right after C2) | S | C2 |
| 6 | D2 + D3 Picard on real frames | M | C3 |
| 7 | D4 Amdahl | S | pi0 venv |
| 8 | E write-up and plots | M | D |
| 9 | S1-S4 optional items | - | as time allows |

## 7. Risks and fallbacks
- **LeRobot access/version drift** (hook points, prefix K/V extraction). Mitigation: pin the lerobot version Phase 2
  used (0.7.1), reuse `trained_pi0.py`'s hook and weight check.
- **State token/mask mismatch** costs the most debugging time; A3 is the gate, and it is cheap to run per component
  (compare layer-0 activations first, then whole model).
- **CUDA kernels not tuned for HD = 256 / long prefix**: correctness first, then accept slower c(W); report it.
- **Euler limits** (45 min jobs, GPU availability, slower SFF card): use `check_gpu.sh`, split benchmarks into jobs.
- **Time**: if D2 cannot be completed, fall back to the prediction `d / (R * c(W))` with R from Phase 2 and c(W) from D1
  (random weights at pi0 size), clearly labelled as a prediction, plus D4. That still answers the question honestly.

## 8. Open questions (ask the team)
- Final deadline and who owns Phase 4's c(W) sweep (D1 overlaps with it: share one script).
- GEMM of record and main precision (proposal: cuBLAS, bf16 with fp32 accumulation): confirm before final numbers.
- Which frames/tasks to evaluate (reuse Phase 2's 8 anchors?), and whether the 7-real-dim error is the agreed metric.
- Is Phase 3 reviewed/merged? Phase 5 builds on `PicardSampler` as it is.
