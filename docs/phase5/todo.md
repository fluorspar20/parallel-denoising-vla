# Phase 5: what is left (as of 2026-12-03 night)

Done: parts A-E, tc attention, bench on the regular card for tc and v3a, warm start (best case), summary in `summary.md`.

## Must do before submitting (minimum viable)

1. **[DONE: 17/17 PASS, job 139010]** Run all CUDA tests with tc (it was only unit-tested). Any node, correctness only:
   `PDVLA_ATTN=tc sbatch scripts/run_phase5_cuda.sh`, then `grep -E "SUMMARY|FAIL|PASS" pdvla-p5-cuda-*.out | tail -25`.
   Put the result in `summary.md` Limits (replace the sentence about tc not being run on all 16).
2. **[DONE: frame_02 (dataset frame 1733), same with v3a]** Find the odd frame (large Picard error at loose tol). On Euler:
   `python3 - <<'E'` ... or: `head -1 results/phase5/tc/bench_frame_0*_bf16_*.csv`, then compare the `err_real_vs_ref` column
   (tol 0.1, W 3) across frames. Write which frame and its error into `summary.md` (Error section).
3. **Status lines**: `CLAUDE.md` done; `PLAN.md` still open.
4. **Commit on `phase5`** (nothing is committed yet): `git add cuda scripts reference docs/phase5 Makefile CLAUDE.md`;
   do not add `data/`, `main_v0/`, `.DS_Store`, `PENDING_AND_WEAKNESSES.txt` unless wanted.

## Worth doing if time allows

5. **Re-profile with tc** (what dominates now): `PRECS=bf16 PDVLA_ATTN=tc sbatch scripts/profile_nsys.sh data/pi0/frame_00 {1,5}`;
   resubmit until the log's first line says "RTX 4000 Ada Generation" (not SFF). Add a 3-line result to `summary.md`.
6. **Make tc the default for bf16** in `cuda/model/model.cuh` (default `attn_small = attn_large = AttnKernel::TC` when bf16),
   rerun item 1 without the env var, update `CLAUDE.md` "defaults" paragraph. Not needed for the report: `PDVLA_ATTN=tc` works.
7. **Realistic warm start (S3)**: seed frame i from frame i-1's trajectory (not its own). Turns the best case (up to 3x) into a
   defensible number. Needs a change to `bench_picard.cu` + export of consecutive frames. About half a day.
8. **16 frames** (`sbatch scripts/export_pi0.sh --num-obs 16`, then the bench) to see whether the odd frame is an outlier.
9. Tune cuBLAS at W = 8 (c(8)=2.99 > c(9)=2.93), frame 3's warm-start rows (not read yet), `err_dims`/`confirm` in CUDA (S2).
10. Plots: `python reference/summarize_phase5.py --results results/phase5/tc --png`.

## Reminders

- Timings count only if the log's first line says "RTX 4000 Ada Generation" (not SFF); resubmit with `-w euler01..04` until it does.
- Revoke the Hugging Face token that was pasted in chat earlier.
