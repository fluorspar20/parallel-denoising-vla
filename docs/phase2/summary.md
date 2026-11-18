# Phase 2 Summary — Picard convergence (R)

_Last updated 2026-11-17. Status: random-weight and trained-pi0 studies done; plain Picard at
d = 10 gives at most ~1.1–1.3x predicted (no-go). Next candidate: previous-chunk warm start._

## What Phase 2 measures

Picard time per action chunk = R × c(W) × (one sequential step). Phase 1 measured c(W) on the GPU;
Phase 2 measures **R**, the number of batched network calls Picard needs until the trajectory
stops changing. R depends on the algorithm, the weights and the tolerance, not on the hardware,
so it is measured with the PyTorch reference (no timing). Definitions of R, the window and the
convergence test: `PLAN.md`, "Definitions"; implementation: `reference/picard.py`.

Details, per-frame tables, pitfalls and how to reproduce: [deep-dive.md](deep-dive.md).

**Correction to Phase 1's ceiling.** Sliding-window Picard accepts a state only after two rounds
agree on it, so even a velocity field that ignores x needs R = 4 at W = 5 (not 2) and R = 2 at
W = 10. The best possible speedup at d = 10 is therefore ~1.6–1.9x (W = 4 or 10), not 2.94x
(deep dive §3).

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

## Result 2: trained pi0 (`lerobot/pi0_libero_base`, 16 LIBERO frames, d = 10, `results/phase2/pi0_libero/`)

Euler job 122813 (RTX 4000 SFF Ada, fp32, lerobot 0.7.1, ~6 min). Weight check: all 174
action-expert parameters equal the checkpoint; self-check (our W = 1 == LeRobot's sampler)
passed on every frame. Median over frames, copy init (extrapolate is within ±1 round):

| tol | action error (all dims / real 7 dims) | W = 2 | W = 5 | W = 10 |
| --- | --- | --- | --- | --- |
| 1e-1 | ~0.8% / up to a few % | R = 7, 1.26x | R = 5.5, 1.20x | R = 5.5, 0.94x |
| 3e-2 | ~0.1% | R = 8, 1.12x | R = 6, 1.09x | R = 6, 0.84x |
| 1e-2 | ~0.05% / up to 5% on one frame | R = 8, 1.11x | R = 7, 0.96x | R = 7, 0.75x |
| 1e-3 | ~0.004% | R = 9, 1.00x | R = 8, 0.82x | R = 8, 0.65x |

**Trained pi0 needs about as many rounds as the random model (R ≈ 5–8 at d = 10).** The
predicted speedup is at most ~1.2–1.3x at a loose tolerance and ~1.0–1.1x at usable ones, before
counting scan/reduction/sync costs, and with c(W) from the small preset: pi0-size heads stack worse
(Phase 1), so the real figure for pi0 would be lower still. **Go/no-go for plain Picard at d = 10: no-go.**

Straightness, measured along the sequential path:

| | random small model | trained pi0 (median, range) |
| --- | --- | --- |
| velocity sensitivity (\|Δv\|/\|v\| per \|Δx\|/\|x\|) | 1.98 | 0.66 (0.48–1.50) |
| lowest cos(v_k, v_0) along the path | ~0.1 | 0.62 (0.27–0.86) |

The trained paths are much straighter, but **straightness does not predict R**: the straightest
frames (cos ≥ 0.84) still need R = 7–8. What matters for Picard is how strongly v depends on x
over the whole interval (roughly the Lipschitz constant L times the integration time T = 1):
Picard's error after r full-window rounds behaves like (L·T)^r / r!, and with L·T ≈ 1 reaching a
1e-2 to 1e-3 tolerance takes ~5–7 rounds whether or not the path is straight. A straight path only
makes the *first* guess good if v also barely depends on x, which it does not (sensitivity ~0.5–1.5).

**Why this is not surprising: d = 10 is too few steps.** Picard's rounds grow more slowly than d,
so it pays off when d is large: image diffusion with hundreds to a thousand steps (ParaDiGMS's
setting) and Diffusion Policy with ~100 steps. Flow-matching VLAs use ~10 steps precisely to keep
inference cheap, which leaves little for Picard to gain. On the random model the best speedup
grows only from 1.11x (d = 10) to 1.26x (d = 20) at tol 1e-2, and the sliding window caps it near
2x even at d = 100 (deep dive §7). Running π0 with more steps just to give Picard room would
compare against a weaker baseline: Picard at d = 20 costs more than plain sequential at d = 10.

Note: the error is measured on all 32 action dims (25 are padding LeRobot drops); on the 7 real
dims the error at a given tol is often 2–5x larger, so tol 1e-2 is looser for the real actions than
it looks.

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
- **Previous-chunk warm start (most promising remaining lever, in the proposal's stretch goals):**
  start Picard from the previous chunk's denoising trajectory, with the same noise, at a nearby
  frame of the same episode. If consecutive observations change little, that guess is already
  close to the answer and R could drop to ~2–3. Supported by `picard_solve(init=<trajectory>)`;
  needs a sweep over consecutive frames.
- Convergence test on the 7 real action dims only (the padding dims are discarded by LeRobot but
  still feed back into the network, so this needs checking against the final-action error).
