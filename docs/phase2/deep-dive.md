# Phase 2 Deep Dive — Picard convergence on random and trained action experts

_Last updated 2026-11-18. Short version: [summary.md](summary.md). Phase 1 background (flow matching,
the prefix-sum view, c(W)): [../phase1/deep-dive.md](../phase1/deep-dive.md) §1._

## 1. What Phase 2 answers

Phase 1 timed the network; Phase 2 counts how many times Picard has to call it.

```
Picard time per chunk = sum over rounds of c(window size) × (time of one sequential step)
speedup               = d / sum_rounds c(W_r)          (= d / (R · c(W)) when every window is full)
```

- **c(W)**: cost of one call with W stacked steps relative to one step. Measured on the GPU in
  Phase 1 (bf16 + CUDA Graphs + fused q/k/v + attention v3b, small preset, RTX 4000 Ada):
  c(1..5) = 1.00, 1.13, 1.38, 1.50, 1.70; c(8) = 2.42, c(10) = 2.77, c(16) = 4.17
  (`C_PHASE1_BF16` in `reference/study_convergence.py`; missing W are linearly interpolated).
- **R**: number of batched calls until the trajectory stops changing. It depends on the algorithm,
  the weights, the inputs and the tolerance, not on the hardware, so it is measured with the PyTorch
  reference. Nothing in Phase 2 is timed.

All "predicted speedups" in this document combine the two. They are **upper bounds**: they leave out
the per-round cost of the scan, the convergence reduction and the host sync (Phase 4 measures those),
and they use c(W) of the small preset, which batches better than a π0-size expert (Phase 1: π0-size
heads stack much worse).

## 2. The algorithm (`reference/picard.py`)

### One round

The sequential sampler computes `x_{k+1} = x_k + dt · f(x_k, t_k)`, `dt = −1/d`, `t_k = 1 + k·dt`
(t from 1 = noise to 0 = action). Unrolled from any exact state x_s:

```
x_k = x_s + dt · Σ_{j=s}^{k−1} f(x_j, t_j)
```

`picard_solve(f, x0, d, W, tol, init)` keeps a full trajectory guess `xs[0..d]` and a window start s
(x_0..x_s are final). One round, with e = min(s + W, d):

1. **Guess stale states.** States in (filled, e] that no round has produced yet get an initial guess
   (`init`, below). `filled` is the furthest index any round has written.
2. **Batched call.** v_j = f(x_j, t_j) for j in [s, e): one network call with e − s stacked states.
3. **Prefix sum.** `x_k^new = x_s + dt · cumsum(v)` for k in (s, e]. This is the scan Phase 3 writes in CUDA.
4. **Reduction.** `err_k = max |x_k^new − x_k^old| / scale`, scale = std of the starting noise x_0.
5. **Accept.** m = the first k in (s, e] with err_k > tol (e + 1 if none). x_m^new used only inputs
   x_s..x_{m−1}, which all stopped changing, so x_0..x_m are final: **s ← min(m, e)**.

### Guarantees (all tested, §4)

- x_{s+1}^new is computed from the final x_s, so it is exact and s advances by at least 1 per round:
  **R ≤ d** for any W and any tolerance.
- **W = 1 is the sequential sampler**, bit for bit: one state per call, cumsum of one element.
- With tol = 0, Picard reproduces the sequential trajectory **to fp32 tolerance**, not bitwise:
  the cumsum adds the velocities in a different order than step-by-step accumulation.

### Initial guesses (`init`)

| init | guess for a stale state x_k | idea |
| --- | --- | --- |
| `copy` | x_filled (the last produced state) | ParaDiGMS default; first round: every state = x_0 |
| `extrapolate` | x_filled + (k − filled) · dt · v_last | assume the velocity stays constant |
| tensor [d+1, H, A] | the given trajectory | e.g. the previous action chunk's denoising trajectory |

### Definitions used in every table

- **R** = rounds = batched network calls, including the last round that only confirms convergence.
- **nfe** = network evaluations = Σ window sizes (total work; ≥ d).
- **action error** = `max |picard − sequential| / max |sequential|` on the final chunk x_d (Phase 1's metric).
- **windows**: the (s, e) of each round, e.g. `0-10 1-10 3-10` (stored in every `runs.csv` row).

## 3. The acceptance rule sets a floor on R

The rule accepts a state only after two successive rounds agree on it. A state that enters the
window for the first time has nothing to agree with, so it always costs at least two evaluations,
**even if the velocity does not depend on x at all**. Measured with `f(x, t) = g(t)` (the easiest
possible field; d = 10, any tolerance):

| W | R floor | windows | predicted ceiling | Phase 1 assumption: R = max(2, ⌈d/W⌉) |
| --- | --- | --- | --- | --- |
| 1 | 10 | 0-1 1-2 … 9-10 | 1.00x | R = 10, 1.00x |
| 2 | 7 | 0-2 1-3 3-5 4-6 6-8 7-9 9-10 | 1.29x | R = 5, 1.77x |
| 3 | 6 | 0-3 1-4 4-7 5-8 8-10 9-10 | 1.31x | R = 4, 1.81x |
| 4 | 4 | 0-4 1-5 5-9 6-10 | **1.67x** | R = 3, 2.22x |
| 5 | 4 | 0-5 1-6 6-10 7-10 | 1.59x | R = 2, 2.94x |
| 8 | 3 | 0-8 1-9 9-10 | 1.71x | R = 2, 2.07x |
| 10 | 2 | 0-10 1-10 | **1.86x** | R = 2, 1.81x |

The window alternates between advancing by 1 (fresh states must be checked) and by W − 1. **The
Phase 1 ceiling of 2.94x at W = 5 is not reachable with sliding-window Picard; the true ceiling at
d = 10 is ~1.6–1.9x**, at W = 4 or W = d, and only for a velocity field that ignores x. Every real
field needs more rounds than this floor. (The floor can only be beaten with a better first guess,
e.g. a trajectory that is already correct: starting from the exact sequential trajectory, a full
window is accepted in 1 round; see `test_given_trajectory_init_at_solution_converges_in_one_pass`.)

## 4. Correctness tests (`reference/test_picard.py` 24 tests + `test_warmstart.py` 4 tests, all pass)

The stricter-stopping options (§9) add 4 tests to `test_picard.py`: `confirm = 2` never needs fewer
rounds than 1 and still reproduces sequential at tol 0; `err_dims` checks only the chosen dims;
invalid `confirm` is rejected.

Run: `cd reference && python -m pytest -q` (~3 s on a laptop). The warm-start tests (§8) check the
straight-line guesses' endpoints and shift, that a warm start at the same observation converges in
one round, and that tol = 0 still reproduces sequential for every guess.

| Test | Checks |
| --- | --- |
| `test_batched_velocities_match_loop` (tiny, small) | the vmap-batched call equals separate calls (< 1e-5): the Picard primitive |
| `test_window_one_is_sequential` (d = 4, 10) | W = 1 gives R = d, nfe = d and the sequential trajectory |
| `test_tol_zero_reproduces_sequential` (W = 2, 3, 5, 10 × copy, extrapolate) | tol = 0 ⇒ R ≤ d and trajectory within 1e-5 of sequential |
| `test_exactly_d_rounds_reproduces_sequential_small` | the plan's hard check on the Phase 1 preset, full window |
| `test_window_start_always_advances` | s strictly increases; windows never exceed W; nfe bookkeeping |
| `test_loose_tolerance_needs_fewer_rounds` | R(tol 0.1) ≤ R(tol 0) and the answer stays close |
| `test_given_trajectory_init_at_solution_converges_in_one_pass` | warm start at the solution ⇒ R = 1 |
| `test_max_rounds_stops_early`, `test_bad_arguments` | limits and argument checks |

The same algorithm was checked against LeRobot's own sampler (§6): with W = 1 our loop is
bit-identical to `lerobot.policies.common.flow_matching.euler_integrate` on a nonlinear toy field
(difference 0.0 for d = 10 and 16), and on trained π0 the per-frame self-check passed 16/16.

## 5. Study 1: random weights (our reference model)

### Setup

`python reference/study_convergence.py --preset small` (CPU, M1 laptop; a forward call is ~16 ms).
Small preset: 8 layers, width 512, 30.7M parameters, H = 50, A = 32, prefix 128. Grid:
d ∈ {10, 16, 20} × W ∈ {1, 2, 3, 4, 5, 8, 10, 16, 20} (W ≤ d) × tol ∈ {1e-1, 3e-2, 1e-2, 3e-3, 1e-3,
1e-4, 1e-5} × init ∈ {copy, extrapolate} × 3 (weight seed, input seed) pairs (0:1, 1:2, 2:3)
= 1008 runs. Output: `results/phase2/small/` (`runs.csv`, `summary.csv`, three plots).

### Results at d = 10 (median over seeds, copy init)

| tol | action error | W = 2 | W = 5 | W = 10 |
| --- | --- | --- | --- | --- |
| 1e-1 | ~1% | R = 7, 1.26x | R = 5, **1.31x** | R = 4, 1.12x |
| 1e-2 | ~0.05% | R = 8, 1.11x | R = 6, 1.05x | R = 6, 0.79x |
| 1e-3 | ~0.004% | R = 9, 1.00x | R = 7, 0.88x | R = 7, 0.68x |
| 1e-5 | ~4e-7 | R = 9 | R = 9 | R = 9 |

- **Seeds agree**: R_min = R_max in almost every cell; the result is a property of the model class,
  not of one draw.
- **Extrapolated guesses do not help** (within ±1 round of copy everywhere).
- **The full window is the worst choice** at usable tolerances: many expensive calls on states whose
  inputs are still wrong.
- **Larger d**: d = 16 and 20 reach ~1.6x at tol 1e-1 and ~1.2x at tol 1e-2, but relative to their
  own 16- or 20-step sequential run; π0 uses d = 10, and 20 Picard-sampled steps are slower than
  10 plain ones.
- At W = 10, tol 1e-3, the per-round error of the front step falls ~3–4x per round
  (3e-1, 8e-2, 3e-2, 7e-3, 2e-3, 4e-4 …): the window crawls forward one step at a time.

### Why: the random field is far from straight

Measured along the sequential trajectory (weight seed 0, input seed 1):

- cos(v_k, v_0) = 1.00, 0.18, 0.11, 0.14, 0.15, 0.14, 0.16, 0.09, 0.12, 0.11: after one step the
  velocity points in an unrelated direction.
- **Sensitivity** (|Δv|/|v| per |Δx|/|x|, 1% perturbation at step 0) = 1.98.

## 6. Study 2: trained π0 (`reference/trained_pi0.py`)

### How it hooks into LeRobot

LeRobot's π0 (`PI0Pytorch.sample_actions`) builds the prefix KV cache once, then calls
`euler_integrate(lambda x_t, t: self.denoise_step(...), noise, num_steps, ...)`, a module-level name
in `lerobot/policies/pi0/modeling_pi0.py`. We replace that name with a wrapper (`Hook`) that runs the
original (LeRobot's own sequential answer) and keeps `denoise_fn`, the trained velocity field bound
to this observation's prefix cache. Our Picard then calls it one state at a time:
`f(x, ks) = cat[denoise_fn(x[i:i+1], t = 1 + k·(−1/d))]` (same time formula as `euler_integrate`).
No preprocessing is re-implemented: frames go through LeRobot's own processor pipeline and
`policy.predict_action_chunk(batch, noise=noise)`.

### Model and data

| | |
| --- | --- |
| Checkpoint | `lerobot/pi0_libero_base` (pi0 fine-tuned for LIBERO; ~3.5B params, 7 GB file, fp32 in memory ≈ 14 GB) |
| Action expert | Gemma-300M, d = 10 steps, chunk 50 × 32 (7 real action dims, 25 padding) |
| Dataset | `lerobot/libero` (1693 episodes, 40 tasks); 16 episodes (0, 100, …, 1500) = 2600 frames; 16 frames evenly spaced over them |
| Inputs | 2 cameras (`observation.images.image`, `image2`, 256²), state (8), task string; matches the checkpoint's features exactly |
| Noise | one seed (0) per frame |
| Precision | fp32 throughout |
| Grid | W ∈ {2, 3, 5, 10} × tol ∈ {1e-1, 3e-2, 1e-2, 3e-3, 1e-3} × init ∈ {copy, extrapolate} = 40 runs per frame, 640 total |
| Software | lerobot 0.7.1, transformers 5.22.2, torch 2.15.0+cu132 |
| Run | Euler job 122813, RTX 4000 SFF Ada (any card is fine: nothing is timed); 83 s load + 334 s for 16 frames |

### Safeguards (each one stops the job if it fails)

1. **Weight check** (`verify_weights`). LeRobot's `from_pretrained` loads strictly by default; this
   checkpoint carries 6 leftover normalisation buffers (`normalize_inputs.*`, `normalize_targets.*`,
   `unnormalize_outputs.*`; normalisation now lives in the processor), so the strict load raised,
   LeRobot printed `Could not load state dict` and returned the model anyway (job 122812). We load
   with `strict=False` and compare every checkpoint tensor with the loaded parameter, mapping keys the
   way `from_pretrained` does. Job 122813: **174/174 action-expert parameters equal the checkpoint,
   0 differ**. The other 438 parameters (the log lists vision-tower ones first) are stored under
   different names in the file and are not compared, but LeRobot's non-strict load reported no
   missing keys, and the action expert, the part Picard calls, is fully verified. Unit-tested on a fake checkpoint
   (accepts matching weights; rejects random and missing expert weights).
2. **Self-check per frame**: our W = 1 run must match LeRobot's sequential output on the 7 real
   dims (< 1e-4 relative). Passed 16/16.

### Results (median over 16 frames, d = 10, copy init; extrapolate within ±1 round)

| tol | action error (all 32 dims) | W = 2 | W = 3 | W = 5 | W = 10 |
| --- | --- | --- | --- | --- | --- |
| 1e-1 | ~0.5–0.8% | R = 7, **1.26x** | R = 6, 1.26x | R = 5.5, 1.20x | R = 5.5, 0.94x |
| 3e-2 | ~0.1% | R = 8, 1.12x | R = 7, 1.08x | R = 6, 1.09x | R = 6, 0.84x |
| 1e-2 | ~0.04% | R = 8, 1.11x | R = 8, 0.96x | R = 7, 0.96x | R = 7, 0.75x |
| 3e-3 | ~0.01% | R = 9, 1.00x | R = 8, 0.96x | R = 7, 0.92x | R = 7, 0.71x |
| 1e-3 | ~0.004% | R = 9, 1.00x | R = 8, 0.96x | R = 8, 0.82x | R = 8, 0.65x |

At W = 2, tol 1e-1, trained π0 sits exactly on the acceptance-rule floor (R = 7, §3): nothing more
can be gained there without a better first guess.

### Per frame (copy init)

| obs | frame | sensitivity | min cos(v_k, v_0) | R (W = 10, 1e-2) | R (W = 5, 1e-2) | R (W = 10, 1e-1) | err all / real dims (W = 10, 1e-2) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.77 | 0.36 | 6 | 6 | 5 | 4.6e-4 / 5.2e-4 |
| 1 | 173 | 0.77 | 0.36 | 6 | 6 | 5 | 4.6e-4 / 4.5e-4 |
| 2 | 347 | 0.51 | 0.84 | 8 | 8 | 7 | 1.4e-2 / 5.2e-2 |
| 3 | 520 | 0.51 | 0.85 | 7 | 7 | 7 | 1.5e-3 / 5.4e-3 |
| 4 | 693 | 0.66 | 0.43 | 5 | 6 | 4 | 3.9e-4 / 5.8e-4 |
| 5 | 866 | 0.66 | 0.43 | 5 | 6 | 4 | 4.1e-4 / 6.1e-4 |
| 6 | 1040 | 0.54 | 0.83 | 7 | 7 | 5 | 2.0e-4 / 5.5e-4 |
| 7 | 1213 | 1.36 | 0.28 | 7 | 7 | 6 | 9.9e-4 / 2.1e-3 |
| 8 | 1386 | 1.25 | 0.27 | 7 | 7 | 6 | 1.6e-3 / 4.9e-3 |
| 9 | 1559 | 0.48 | 0.62 | 5 | 6 | 4 | 2.9e-4 / 3.2e-4 |
| 10 | 1733 | 0.51 | 0.85 | 7 | 7 | 6 | 9.3e-4 / 3.4e-3 |
| 11 | 1906 | 0.51 | 0.82 | 7 | 7 | 6 | 6.9e-4 / 2.6e-3 |
| 12 | 2079 | 0.51 | 0.83 | 7 | 7 | 5 | 1.0e-3 / 3.7e-3 |
| 13 | 2252 | 0.49 | 0.85 | 7 | 7 | 5 | 2.1e-4 / 7.7e-4 |
| 14 | 2426 | 0.98 | 0.50 | 8 | 8 | 6 | 1.5e-4 / 5.9e-4 |
| 15 | 2599 | 1.50 | 0.27 | 8 | 8 | 6 | 4.9e-4 / 2.8e-4 |

Pairs of frames (0/1, 4/5, …) give identical numbers to two decimals: evenly spaced frames sometimes
land on near-identical states (e.g. the first frame of two episodes of the same task). The 16 frames
are closer to ~10 independent samples.

### Straightness vs R

| | random small model | trained π0, median (range) |
| --- | --- | --- |
| sensitivity | 1.98 | 0.66 (0.48–1.50) |
| lowest cos(v_k, v_0) | ~0.1 | 0.62 (0.27–0.86) |
| R at W = 10, tol 1e-2 | 6 | 7 (5–8) |

The trained paths are much straighter: on frame 2, cos(v_k, v_0) = 1.00, 0.99, 0.97, 0.95, 0.92,
0.91, 0.90, 0.89, 0.88, 0.84 (vs 0.27 at the end on frame 15). **Yet R does not improve, and does
not correlate with straightness**: the straightest frames (cos ≥ 0.82) need R = 7–8, the most curved
(frame 15) R = 8, and the lowest R (5) is on frames of middling straightness.

## 7. Why plain Picard does not pay off at d = 10

1. **The acceptance floor (§3).** Even a field that ignores x needs R ≥ 4 at W = 5 and R ≥ 2 at W = d,
   which caps the speedup at ~1.6–1.9x before anything else.
2. **Picard's contraction depends on how strongly v depends on x, not on how straight the path is.**
   For an ODE with Lipschitz constant L (in x) over an interval of length T, the error after r
   full-window rounds is bounded by (L·T)^r / r! times the first guess's error. Here T = 1 and the
   copy guess is off by O(1) (x_0 is noise, x_d an action). The measured sensitivities (0.5–1.5
   for π0, 2 for random) put L·T on the order of 1, so the error falls like 1/r!: 1/120 ≈ 8e-3 after
   5 rounds, 1.4e-3 after 6, 2e-4 after 7. That matches the measured R = 5–8 for tolerances
   1e-1 to 1e-3. A straight path means v_k barely changes *along the true trajectory*, but the
   first guess is far from that trajectory, and v still changes with x there.
3. **Batching is cheap only up to W ≈ 3–5** (c(5) = 1.70, c(10) = 2.77), so the large windows that
   would cut R further cost almost as much as the steps they replace.
4. **d = 10 is too few steps for Picard to amortise anything.** Picard's rounds grow more slowly
   than d, so its advantage grows with the number of steps. That is why it pays off for samplers
   with many steps: image diffusion with hundreds to a thousand steps (the setting ParaDiGMS
   targets) and Diffusion Policy with ~100 steps in its default DDPM setup. Flow-matching VLAs
   such as π0 and SmolVLA use ~10 steps precisely to keep inference cheap, which leaves little
   for Picard to gain. Measured on the random small model (best W, speedup vs a sequential run
   of the same d):

   | d | tol 1e-2 | tol 1e-1 |
   | --- | --- | --- |
   | 10 | 1.11x (W = 2, R = 8) | 1.31x |
   | 16 | 1.23x (W = 4, R = 9) | 1.62x |
   | 20 | 1.26x (W = 4, R = 11) | 1.67x |

   Even at large d the sliding window caps the gain. It advances ~(W + 1)/2 steps per round on
   average, so the speedup tends to ~(W + 1) / (2·c(W)). Best case (a field that ignores x,
   Phase 1 bf16 c(W)):

   | d | W = 4 | W = 10 | W = 16 |
   | --- | --- | --- | --- |
   | 10 | 1.67x | 1.86x | — |
   | 50 | 1.67x | 1.94x | 2.02x |
   | 100 | 1.67x | 1.97x | 2.03x |

   Raising π0's d to give Picard room is also not a fair comparison: if 10 steps already give good
   actions, the real baseline is 10 sequential steps. Picard at d = 20 (W = 4, R = 11) costs
   ~11 × 1.5 = 16.5 step-equivalents, more than the 10 of the plain d = 10 sampler. A larger d
   would only be justified if it gave measurably better actions (task success), which has not
   been shown for π0. This is the same trap as a weak sequential baseline (`CLAUDE.md`, "Compare
   Picard against the best sequential baseline").

Accuracy note: the tolerance is relative to the noise scale on all 32 dims, of which 25 are padding
that LeRobot drops. On the 7 real dims the action error is often 2–5x larger (frame 2: 5.2e-2 at
tol 1e-2), so the usable tolerance for real actions is tighter than the all-dims numbers suggest.
In bf16 (the CUDA sampler's precision) stacking alone moves velocities by ~0.7% (Phase 1), which
also rules out tolerances much below 1e-2.

## 8. Study 3: warm start from the previous call (`reference/warmstart.py`)

### Idea and setup

§3 says the only way below the acceptance floor is a first guess that is already close to the
answer. A robot re-runs the policy every `gap` frames on observations that change little, so the
previous call's result is such a guess. For a starting frame i and gap g (j = i + g, same episode),
we run the sequential sampler at i, then Picard at j from four first guesses, all with the **same
noise x0** at both frames:

| init | first guess for the call at frame j |
| --- | --- |
| `cold` | every state = x0 (Study 2's baseline) |
| `prev_traj` | the previous call's full sequential trajectory xs_prev[0..d] |
| `prev_interp` | x_k = t_k·x0 + (1 − t_k)·a_prev: a straight line from the noise to the previous action chunk (the exact path if the flow were perfectly straight) |
| `prev_interp_shift` | the same line towards a_prev shifted by g actions (already executed), tail padded with the last action |

Data: trained π0 (`lerobot/pi0_libero_base`, same setup and safeguards as Study 2), 8 starting
frames evenly spaced over the 16 episodes, gaps 1, 5, 10, 25, 50 frames (0.1–5 s at 10 fps); a gap
that would cross into the next episode is skipped, leaving 8, 8, 7, 7, 7 cases. W ∈ {2, 3, 5, 10},
tol ∈ {1e-1, 3e-2, 1e-2, 1e-3}, d = 10, one noise seed. Also recorded: `guess_err` (how far the
guess's action is from the answer) and `chunk_change` = max |a_j − a_i| / max |a_j| (how much the
answer moved between the two frames). The pipeline was first run on our random-weight model with a
slowly drifting prefix as a stand-in episode, and its π0 code path on a fake policy (both locally).

### Results (best W per cell by median predicted speedup; medians)

| gap | chunk change | cold | prev_traj | prev_interp | prev_interp_shift |
| --- | --- | --- | --- | --- | --- |
| **tol 3e-2** | | | | | |
| 1 | 3.1e-3 | W=2 R=8 1.12x | **W=10 R=1 3.61x** | W=2 R=8 1.12x | W=2 R=8 1.12x |
| 5 | 1.0e-2 | W=2 R=8 1.12x | **W=10 R=1.5 3.01x** | W=2 R=8 1.12x | W=2 R=8 1.12x |
| 10 | 8.2e-2 | W=2 R=8 1.12x | W=5 R=4 1.59x | W=2 R=8 1.12x | W=2 R=8 1.12x |
| 25 | 8.5e-2 | W=2 R=8 1.12x | W=5 R=5 1.29x | W=2 R=8 1.12x | W=2 R=8 1.12x |
| 50 | 3.0e-1 | W=2 R=8 1.12x | W=2 R=8 1.12x | W=2 R=8 1.12x | W=2 R=8 1.12x |
| **tol 1e-2** | | | | | |
| 1 | 3.1e-3 | W=2 R=8 1.11x | **W=10 R=1 3.61x** | W=2 R=8 1.12x | W=2 R=8 1.12x |
| 5 | 1.0e-2 | W=2 R=8 1.11x | **W=10 R=3 1.79x** | W=2 R=8 1.12x | W=2 R=8 1.11x |
| 10 | 8.2e-2 | W=2 R=8 1.11x | W=2 R=8 1.12x | W=2 R=9 1.00x | W=2 R=9 1.00x |
| 25 | 8.5e-2 | W=2 R=8 1.11x | W=2 R=8 1.12x | W=2 R=9 1.00x | W=2 R=8 1.11x |
| 50 | 3.0e-1 | W=2 R=8 1.11x | W=2 R=8 1.11x | W=2 R=9 1.00x | W=2 R=9 1.00x |

At tol 1e-1 the picture is the same, with cold slightly better (1.26x); at tol 1e-3 warm start
helps only a little, at gaps 1 and 5 (1.25x and 1.12x vs 1.00x cold). Plots: `speedup_vs_gap_tol*.png`.

### Spread and accuracy (prev_traj vs cold; R min/median/max; action error median, max)

| tol, gap | init, W | R | predicted speedup (median) | error, all 32 dims | error, 7 real dims |
| --- | --- | --- | --- | --- | --- |
| 1e-2, 1 | cold, 5 | 6 / 7 / 8 | 0.95x | 5e-4, 2e-3 | 8e-4, 7e-3 |
| 1e-2, 1 | prev_traj, 10 | 1 / 1 / 7 | 3.61x | 8e-4, 3e-3 | 2e-3, 7e-3 |
| 1e-2, 5 | cold, 5 | 6 / 7 / 8 | 0.95x | 5e-4, 3e-3 | 8e-4, 1e-2 |
| 1e-2, 5 | prev_traj, 10 | 1 / 3 / 7 | 1.79x | 2e-3, 7e-3 | 3e-3, 3e-2 |
| 3e-2, 5 | prev_traj, 10 | 1 / 1.5 / 6 | 3.01x | 2e-3, 7e-3 | 3e-3, 3e-2 |
| 3e-2, 10 | cold, 5 | 6 / 6 / 8 | 1.09x | 1e-3, 8e-2 | 3e-3, 3e-1 |
| 3e-2, 10 | prev_traj, 5 | 4 / 4 / 7 | 1.59x | 2e-3, 1e-1 | 3e-3, 5e-1 |
| 1e-2, 10 | prev_traj, 5 | 5 / 6 / 7 | 1.11x | 2e-3, 5e-2 | 5e-3, 2e-1 |

Chunk change per gap (min / median / max over cases): gap 1: 1.8e-6 / 3.1e-3 / 1.4e-1;
gap 5: 2.0e-3 / 1.0e-2 / 1.2e-1; gap 10: 1.4e-2 / 8.2e-2 / 3.2e-1; gap 25: 1.9e-2 / 8.5e-2 / 3.5e-1;
gap 50: 4.0e-2 / 3.0e-1 / 3.7e-1.

### What it means

1. **Warm start works, but only with the actual previous trajectory.** `prev_traj` beats the
   acceptance floor of §3 (R = 1 is possible because the guess already agrees with the answer).
   The straight-line guesses do not help at all: consistent with §7, the limit is not how straight
   the path is but how close the guess is to the true states.
2. **The gain depends on how often the policy is re-run.** Re-running every 1–5 frames (0.1–0.5 s),
   the chunk changes by ≤ ~1% (median) and the median predicted speedup is 1.8–3.6x. From 10 frames
   (1 s) on, the chunk changes by ~8–30% and the gain is gone. LeRobot runs π0 with
   `n_action_steps = 50` by default (re-plan every 50 frames), where warm start gives nothing; it
   pays only in a deployment that re-plans every few frames, which also means many more policy calls.
3. **Medians hide the worst case.** Even at gap 1 the maximum R is 6–7: on frames where the chunk
   changes a lot (up to 14% at gap 1, e.g. around contact or gripper events) the warm guess is no
   better than noise. A controller's latency budget is set by its worst case, so warm start lowers
   the average latency but not the guaranteed one.
4. **The convergence test is not safe enough on outlier frames.** "Two successive rounds agree to
   tol" can stop early on frames where the field changes sharply: single cases reach 3% error on
   the real action dims at tol 1e-2 (gap 5) and 30–50% at tol 3e-2 (gap ≥ 10), cold and warm
   alike. The medians are fine, but a speedup number needs a stopping rule that bounds the worst
   error (real dims only, tighter tolerance, or one extra confirming round) and a re-measurement.

Caveats: the previous trajectory here is the exact sequential one; in deployment it would be the
previous Picard result (within tol). Reusing the same noise on every call is a change from LeRobot,
which draws fresh noise per call; it makes the policy deterministic given the observation. One
noise seed, 7–8 cases per gap; c(W) from the small preset (an upper bound, as everywhere here).
Point 4 is followed up in §9, which changes the conclusion of this section.

## 9. Study 4: a stricter convergence test

### What changed

`picard_solve` got two options (defaults keep the old behaviour; 4 tests):

- `confirm` = c: a state is accepted only after its change has stayed ≤ tol for c rounds in a row
  (c = 2 is "one extra confirming round").
- `err_dims`: measure the change only on chosen action dims (π0's 7 real ones); the other dims are
  still updated, only not checked.

`warmstart.py --rules` compares stopping rules written `dims:confirm`: `all:1` (the rule so far),
`all:2`, `real:1`, `real:2`. The summary adds a **safe** table: per (rule, init, gap), the best
median predicted speedup over (W, tol) whose **worst-case** real-dim action error is ≤ a target
(default 1%). W and tol are picked on the same data they are reported on, so the safe numbers are
slightly optimistic.

Run: `scripts/run_pi0_strict.sh` (trained π0, same 8 starting frames as §8 but **noise seed 1**,
i.e. new cases; gaps 1, 5, 10 → 8 cases each; init cold and prev_traj; W ∈ {3, 5, 10};
tol ∈ {3e-2, 1e-2, 3e-3, 1e-3}; 4 rules). Output: `results/phase2/pi0_libero_strict/`.

### Safe speedup on seed 1 (worst real-dim error ≤ 1%; cell: speedup, W, tol, R median/max, worst error)

| init | rule | gap 1 | gap 5 | gap 10 |
| --- | --- | --- | --- | --- |
| cold | all:1 | 0.89x (3, 1e-3) R 8.5/9 [2e-3] | 0.89x (3, 1e-3) R 8.5/9 [2e-3] | 0.93x (3, 1e-3) R 8/9 [2e-3] |
| cold | all:2 | 0.85x (3, 3e-3) R 9/10 [9e-5] | 0.85x (3, 3e-3) R 9/10 [3e-5] | 0.85x (3, 1e-2) R 9/9 [7e-4] |
| cold | real:1 | = all:1 | = all:1 | = all:1 |
| cold | real:2 | = all:2 | = all:2 | = all:2 |
| prev_traj | all:1 | 1.14x (5, 1e-3) R 6/8 [8e-3] | **1.21x** (5, 3e-3) R 5.5/8 [8e-3] | 1.02x (3, 3e-3) R 7.5/8 [9e-3] |
| prev_traj | all:2 | 0.96x (5, 3e-3) R 7/9 [1e-2] | 1.04x (5, 1e-2) R 6.5/8 [6e-3] | 0.97x (5, 1e-2) R 7/9 [7e-3] |
| prev_traj | real:1 | = all:1 | = all:1 | = all:1 |
| prev_traj | real:2 | 1.03x (3, 1e-2) R 7.5/9 [8e-3] | 1.04x (5, 1e-2) R 6.5/8 [7e-3] | 0.97x (5, 1e-2) R 7/9 [7e-3] |

(Cold with W = 2, not in this run, reaches 1.11x: Study 2. In `safe_speedup_vs_gap_*.png` the
`all:1` line is hidden under `real:1`, which is identical.)

### Why the warm start fails on some frames

Per case at gap 1, prev_traj, W = 10, rule all:1 (R, real-dim error, chunk change):

| tol | a0 | a1 | a2 | a3 | a4 | a5 | a6 | a7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-2, seed 1 | 1, 6e-7, 1e-6 | 1, 2e-2, 5e-3 | 3, 6e-4, 8e-3 | **1, 9e-2**, 4e-2 | 7, 5e-4, 2e-1 | **1, 1e-1**, 6e-2 | 1, 5e-3, 2e-3 | 7, 5e-4, 2e-1 |
| 1e-2, seed 0 | 1, 9e-7, 2e-6 | 1, 5e-3, 2e-3 | 3, 8e-4, 9e-3 | 1, 7e-3, 3e-3 | 6, 5e-4, 3e-2 | 1, 3e-3, 7e-4 | 1, 6e-3, 3e-3 | 7, 7e-4, 1e-1 |

On frames a3 and a5 (seed 1) Picard accepts the whole window after **one round** with a 9–10% error.
The change between the guess and one Picard update is x_new − x_old = (x_new − x*) − (x_old − x*):
if one round barely reduces the guess's error (the field corrects it slowly in that direction), the
change is small although the error is not, and "two rounds agree" reports convergence. A second
confirming round does not help, because the next round barely moves the answer either. On seed 0
the same frames happened to start closer (chunk change 7e-4–3e-3 vs 4e-2–6e-2), which is why §8's
gap-1 result looked so clean. Frames where the chunk changes a lot (a4, a7) are handled correctly:
the guess is visibly wrong, R = 7, and the answer is accurate.

### Pooled over both seeds (16 cases per gap; W ∈ {3, 5, 10}, tol ∈ {3e-2, 1e-2, 1e-3}; rule all:1)

| worst-case real-dim error allowed | cold, any gap | warm, gap 1 | warm, gap 5 | warm, gap 10 |
| --- | --- | --- | --- | --- |
| 1% | 0.93–0.94x | **1.25x** (W 3, tol 1e-3) | 1.08x (W 5, tol 1e-3) | none |
| 3% | 0.93–0.94x | 1.25x | 1.36x (W 3, tol 1e-2) | 0.96x |
| 10% | 0.96x | 1.75x (W 5, tol 1e-2) | 1.46x | 0.96x |
| no limit: median at W = 10, tol 1e-2 | 0.72x | 3.61x | 1.35x | 0.96x |

### What it means

1. **Neither stricter rule helps.** Real-dims-only gives exactly the old result (the largest changes
   are on the real dims anyway). A confirming round costs one round on every frame and still misses
   frames where the guess barely moves.
2. **With a 1% worst-case requirement, warm start is worth ~1.1–1.25x**, about what cold start gets
   with W = 2. The 3.6x median comes from frames where the guess is already right; the tolerance
   that keeps the other frames accurate removes most of the gain.
3. **Picard's stopping test measures change, not error.** With a good but imperfect guess and a
   field that corrects it slowly, the two come apart. A safe Picard would need an error estimate
   (e.g. from the contraction rate across rounds), which costs more rounds, the thing we are trying
   to save.
4. **Whether 1% is the right bar is open.** If the bf16 sequential sampler already differs from
   fp32 by several % on these sensitive frames, a Picard error of that size is within precision
   noise. Not measured yet (§11).

## 10. Pitfalls we hit

| Problem | Symptom | Fix |
| --- | --- | --- |
| LeRobot strict load + leftover checkpoint buffers | `Warning: Could not load state dict`, model returned anyway (job 122812) | `from_pretrained(..., strict=False)` + `verify_weights` tensor-by-tensor check |
| `LeRobotDataset` looks up the dataset's version tag on the Hub even when cached | `OfflineModeIsEnabled` under `HF_HUB_OFFLINE=1` | run the study online (compute nodes have internet; the setup job checks) |
| Euler venv without matplotlib | job crashed after saving the CSVs | plots are optional on Euler (`--summarise` locally draws them); setup now installs matplotlib |
| Euler login node may not run scripts | — | setup is a Slurm job too (`scripts/setup_pi0_env.sh`) |
| Gated tokenizer (`google/paligemma-3b-pt-224`) | 401/403 at the tokenizer step | accept the Gemma license on the Hub; token in `~/.cache/huggingface/token` (mode 600) |
| Frames chosen evenly over a subset can repeat states | identical rows in the per-frame table | sample more frames / noise seeds; treat 16 frames as ~10 samples |
| A job's output file left uncommitted on Euler, later committed from a laptop | `git pull` aborts: "untracked working tree files would be overwritten" | move the Euler copy aside, pull, compare; commit only the raw CSVs from Euler |

## 11. Open items

- **Is 1% the right bar?** Measure bf16-vs-fp32 *sequential* error on the frames where Picard fails
  (a3, a5 at seed 1). If precision alone moves them by several %, the safe target should be set
  relative to that noise, and the safe speedups in §9 rise accordingly.
- **An error estimate instead of a change test**, e.g. from the per-round contraction rate; it would
  need extra rounds, so it may not pay off.
- **Warm start in a closed loop**: chain calls so each starts from the previous *Picard* result,
  and compare reused vs fresh noise.
- **R in bf16** on the GPU, at tolerances ≥ 1e-2 (the bf16 noise floor).
- **More samples**: `--noise-seeds 2` on either Euler script appends to the same CSVs.

## 12. Reproduce

```bash
# local (CPU)
python -m venv .venv && .venv/bin/pip install -r reference/requirements.txt
cd reference && ../.venv/bin/python -m pytest -q                      # 28 tests
../.venv/bin/python study_convergence.py --preset small --out ../results/phase2/small
../.venv/bin/python study_convergence.py --preset small --replot      # redraw plots only
../.venv/bin/python trained_pi0.py --summarise --out ../results/phase2/pi0_libero
../.venv/bin/python warmstart.py --backend small --n-anchors 3        # warm-start smoke test
../.venv/bin/python warmstart.py --summarise --out ../results/phase2/pi0_libero_warmstart
../.venv/bin/python warmstart.py --summarise --out ../results/phase2/pi0_libero_strict

# Euler (all through sbatch, from the repo root; token in ~/.cache/huggingface/token first)
sbatch scripts/setup_pi0_env.sh          # venv, LeRobot, downloads, GPU check (once)
sbatch scripts/run_pi0_study.sh          # -> results/phase2/pi0_libero/{runs,straightness}.csv
sbatch scripts/run_pi0_warmstart.sh      # -> results/phase2/pi0_libero_warmstart/warmstart.csv
sbatch scripts/run_pi0_strict.sh         # -> results/phase2/pi0_libero_strict/warmstart.csv
```
