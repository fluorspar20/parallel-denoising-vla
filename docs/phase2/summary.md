# Phase 2 Summary — Picard convergence (R)

_Last updated 2026-11-16. Status: random-weight study done; trained-pi0 study ready to run on Euler._

## What Phase 2 measures

Picard time per action chunk = R × c(W) × (one sequential step). Phase 1 measured c(W) on the GPU;
Phase 2 measures **R**, the number of batched network calls Picard needs until the trajectory
stops changing. R depends on the algorithm, the weights and the tolerance, not on the hardware,
so it is measured with the PyTorch reference (no timing). Definitions of R, the window and the
convergence test: `PLAN.md`, "Definitions"; implementation: `reference/picard.py`.

## Code

| File | What |
| --- | --- |
| `reference/picard.py` | Sliding-window Picard: `picard_solve(f, x0, d, W, tol, init)` for any velocity function `f`; `picard(...)` for our reference model |
| `reference/test_picard.py` | 20 tests: W = 1 is exactly sequential; tol = 0 reproduces sequential to fp32 tolerance in <= d rounds; batched call == separate calls; window always advances |
| `reference/study_convergence.py` | Sweep tol × W × d × init over seeds on our model; CSVs + plots; predicted speedup from Phase 1's bf16 c(W) |
| `reference/export_picard.py` | Round-by-round Picard trajectories as `.bin` for validating the Phase 3 CUDA Picard sampler |
| `reference/trained_pi0.py` | Same measurement on LeRobot's trained pi0 (`lerobot/pi0_libero_base`) on LIBERO frames |
| `scripts/setup_pi0_env.sh`, `scripts/run_pi0_study.sh` | Euler setup (login node) and Slurm job for the trained run |

## Result 1: random weights (small preset, d = 10, 3 seeds, `results/phase2/small/`)

Predicted speedup = d / Σ c(window) with Phase 1's bf16 c(W); an upper bound (no scan/reduction/sync cost).

| tol | action error vs sequential | W = 2 | W = 5 | W = 10 |
| --- | --- | --- | --- | --- |
| 1e-1 | ~1% | R = 7, 1.26x | R = 5, **1.31x** | R = 4, 1.12x |
| 1e-2 | ~0.05% | R = 8, 1.11x | R = 6, 1.05x | R = 6, 0.79x |
| 1e-3 | ~0.004% | R = 9, 1.00x | R = 7, 0.88x | R = 7, 0.68x |

- R is far above Phase 1's best-case assumption (R = 2): the per-round error shrinks only ~3–4x.
- Extrapolated initial guesses do not help; larger d (16, 20) helps relative to its own sequential
  run but not relative to pi0's d = 10.
- R is nearly identical across seeds.
- Why: the random network's velocity field is far from straight. cos(v_k, v_0) ≈ 0.1–0.2 after
  one step, and a 1% change in x changes v by ~2%. A trained flow-matching model is pushed
  toward straight paths (training target `noise − action` is constant along each path), so its
  R may be much lower. That is what the trained run measures.

## Result 2: trained pi0 (to run)

`trained_pi0.py` wraps `lerobot.policies.pi0.modeling_pi0.euler_integrate`: LeRobot's own
sequential loop still runs, and the hook keeps the trained velocity function for that
observation, which our Picard sampler then calls. Verified locally against lerobot 0.7.1: the
hook point exists, `predict_action_chunk` takes `noise=`, and our W = 1 run is bit-identical to
LeRobot's `euler_integrate`. The script re-checks this on every observation and stops if it fails.
The checkpoint's input/output features match `lerobot/libero` (2 cameras, state 8, action 7, d = 10).

How to run (on Euler; all jobs go through `sbatch`):
1. Accept the license of `google/paligemma-3b-pt-224` on huggingface.co (gated tokenizer),
   create a read token, and save it to `~/.cache/huggingface/token` (mode 600; exact commands
   at the top of `scripts/setup_pi0_env.sh`).
2. `sbatch scripts/setup_pi0_env.sh`: venv, LeRobot, ~7 GB of downloads, GPU check.
   It stops early with a clear message if the token is missing, the node has no internet,
   or Python is older than 3.12.
3. `sbatch scripts/run_pi0_study.sh` (runs offline) → `results/phase2/pi0_libero/`
   (16 frames by default; resubmit with `--noise-seeds 1` etc. to add samples). The summary
   table is printed at the end of `pdvla-pi0-<jobid>.out`.

## Open points

- R in bf16: the CUDA sampler runs in bf16, whose noise (~0.7% from stacking alone, Phase 1)
  sets the tightest usable tolerance (~1e-2). Measure R at that level once the trained run is in.
- Previous-chunk initial guess: supported by `picard_solve(init=<trajectory>)`, not yet swept
  (needs consecutive frames of one episode).
