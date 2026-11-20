# Phase 2 Summary — Picard convergence (R)

_Last updated 2026-11-18. Status: done. Plain (cold) Picard at d = 10 gives at most ~1.1–1.3x
predicted (no-go). Warm-starting from the previous call's trajectory gives a median 1.8–3.6x
when the policy is re-run every ≤ 5 frames (Result 3), but once the worst-case action error must
stay ≤ 1%, only ~1.1–1.25x is left (Result 4): Picard's stopping test cannot tell a warm guess that
barely moves from a converged one._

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
| `reference/picard.py` | Sliding-window Picard: `picard_solve(f, x0, d, W, tol, init, confirm, err_dims)` for any velocity function `f`; `picard(...)` for our reference model |
| `reference/test_picard.py` | 24 tests: W = 1 is exactly sequential; tol = 0 reproduces sequential to fp32 tolerance in <= d rounds; batched call == separate calls; window always advances |
| `reference/study_convergence.py` | Sweep tol × W × d × init over seeds on our model; CSVs + plots; predicted speedup from Phase 1's bf16 c(W) |
| `reference/export_picard.py` | Round-by-round Picard trajectories as `.bin` for validating the Phase 3 CUDA Picard sampler |
| `reference/trained_pi0.py` | Same measurement on LeRobot's trained pi0 (`lerobot/pi0_libero_base`) on LIBERO frames |
| `reference/warmstart.py`, `reference/test_warmstart.py` | Warm-start experiment: Picard at frame i + gap started from the call at frame i (4 initial guesses); 4 tests |
| `scripts/setup_pi0_env.sh`, `scripts/run_pi0_study.sh`, `scripts/run_pi0_warmstart.sh`, `scripts/run_pi0_strict.sh` | Euler Slurm jobs: one-time setup, the trained run, the warm-start run, the stricter-convergence run |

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
3. `sbatch scripts/run_pi0_study.sh` → `results/phase2/pi0_libero/`
   (16 frames by default; resubmit with `--noise-seeds 1` etc. to add samples). The summary
   table is printed at the end of `pdvla-pi0-<jobid>.out`.
4. `sbatch scripts/run_pi0_warmstart.sh` → `results/phase2/pi0_libero_warmstart/` (Result 3).
5. `sbatch scripts/run_pi0_strict.sh` → `results/phase2/pi0_libero_strict/` (Result 4).

## Result 3: warm start from the previous call (`results/phase2/pi0_libero_warmstart/`)

A robot re-runs the policy every `gap` frames (LIBERO: 10 frames/s). We start Picard at frame
i + gap from the call at frame i, reusing the same noise, and compare four first guesses: `cold`
(noise, as in Result 2), `prev_traj` (the previous call's full denoising trajectory), and two
straight lines from the noise to the previous action chunk (unshifted / shifted by the executed
actions). Trained pi0, 8 starting frames, 7–8 cases per gap, d = 10, best W per cell, medians:

| gap | how much the action chunk changed | cold, tol 1e-2 | prev_traj, tol 1e-2 | prev_traj, tol 3e-2 |
| --- | --- | --- | --- | --- |
| 1 frame (0.1 s) | 0.3% | R = 8, 1.11x | R = 1 (W = 10), **3.61x** | R = 1 (W = 10), **3.61x** |
| 5 frames (0.5 s) | 1% | R = 8, 1.11x | R = 3 (W = 10), **1.79x** | R = 1.5 (W = 10), **3.01x** |
| 10 frames (1 s) | 8% | R = 8, 1.11x | R = 8, 1.12x | R = 4 (W = 5), 1.59x |
| 25 frames | 9% | R = 8, 1.11x | R = 8, 1.12x | R = 5 (W = 5), 1.29x |
| 50 frames (5 s) | 30% | R = 8, 1.11x | R = 8, 1.11x | R = 8, 1.12x |

- **Only the previous trajectory helps.** The straight-line guesses are no better than cold, which
  fits Result 2: straightness is not what limits Picard; a guess must be close to the actual answer.
- **It helps only when the policy is re-run often.** Up to 5 frames apart the chunk barely changes
  (≤ 1%) and the median R drops to 1–3: a predicted 1.8–3.6x, above the ~1.9x cold-start ceiling.
  From 10 frames on the chunk changes by ~8–30% and the gain disappears. LeRobot's default for
  pi0 re-runs the policy every 50 frames (`n_action_steps = 50`), where warm start gives nothing.
- **The median hides the worst case.** Even at gap 1, some frames need R = 6–7 (frames where the
  chunk changes a lot, up to 14%), so the worst-case latency stays at the cold value. A controller's
  time budget is set by its worst case.
- **Accuracy needs a safer stopping rule.** Median action errors are small (~1e-3 at tol 1e-2), but
  on single frames the error on the 7 real dims reaches 3% (gap 5, tol 1e-2), and at tol 3e-2 up to
  10–50% on some frames, for cold and warm starts alike. "Two rounds agree" can stop before the
  answer is right. Before quoting a speedup, stop on the real dims with a tighter tolerance or add a
  confirming round, and re-measure.

## Result 4: a stricter convergence test (`results/phase2/pi0_libero_strict/`)

Same setup as Result 3 on a new noise seed (seed 1, 8 frames × gaps 1, 5, 10), comparing four
stopping rules: check all 32 dims or only the 7 real ones, and accept a step after 1 or 2 rounds in
a row within tol. The number that matters is the **safe speedup**: the best median speedup over
(W, tol) whose **worst-case** error on the real action dims stays ≤ 1%.

The new seed exposed the problem behind Result 3's outliers. At gap 1 the warm start often stops
after **one round with a 9–12% error** (2 of 8 frames, even at tol 1e-2): the previous trajectory is
a guess that one Picard round barely changes, so "two rounds agree" reports convergence although
the answer never moved towards the right one. The same frames happened to land at 0.3–0.7% on seed 0.

Pooled over both seeds (16 cases per gap; W ∈ {3, 5, 10}, tol ∈ {3e-2, 1e-2, 1e-3}):

| worst-case real-dim error allowed | cold, any gap | warm, gap 1 | warm, gap 5 | warm, gap 10 |
| --- | --- | --- | --- | --- |
| 1% | 0.94x | **1.25x** | 1.08x | none |
| 3% | 0.94x | 1.25x | 1.36x | 0.96x |
| 10% | 0.96x | 1.75x | 1.46x | 0.96x |
| no limit (median, W = 10, tol 1e-2) | 0.72x | 3.61x | 1.35x | 0.96x |

(Cold start reaches 1.11x with W = 2, which this run did not include; see Result 2.)

- **The stricter rules do not rescue it.** Checking only the real dims gives the same result as all
  dims (the largest changes are on the real dims anyway). A confirming round costs a round
  everywhere and still misses the frames where the guess barely moves.
- **Under a 1% worst-case requirement, warm start gives ~1.1–1.25x**, about what cold start gives
  with W = 2. The 3.6x median comes from frames where the guess is already right; the tolerance
  needed to keep the other frames accurate removes most of the gain.
- Picard's stopping test measures how much the answer changes, not how wrong it is. With a good
  but imperfect guess and a field that corrects it only slowly, the two come apart. Bounding the
  error would need an error estimate, not a change estimate.

## Open points

- **Is 1% the right target?** The bf16 sequential sampler itself differs from fp32 by ~0.3% on
  average (Phase 1, random model); on the sensitive frames where Picard fails it may differ by much
  more. Measuring bf16-vs-fp32 sequential error on these frames would show whether the worst-case
  Picard error is above the precision noise or within it.
- **Warm start in a closed loop**: here the previous trajectory is the exact sequential one; in
  deployment it would be the previous Picard result (within tol), and the noise is reused across
  calls (LeRobot draws fresh noise each call by default).
- R in bf16: the CUDA sampler runs in bf16, whose noise (~0.7% from stacking alone, Phase 1)
  sets the tightest usable tolerance (~1e-2).
