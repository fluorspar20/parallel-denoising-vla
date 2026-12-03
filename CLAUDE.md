# CLAUDE.md — parallel-denoising-vla

ECE/CS 759 team project. We test whether the d = 10 sequential denoising steps of a
π0-style VLA action expert can run as a few batched network calls (Picard iteration +
parallel prefix sum), in our own CUDA code, and measure `speedup = d / (R · c(W))`.

## Status (keep this section current)

- **Phase 1 (fair, profiled sequential baseline): done.** bf16 CUDA model, 5.29 ms per
  action chunk (2.12x faster than our first version); best-case Picard ceiling 2.6–2.9x at
  W = 5 if R = 2 (see Phase 2/3: R = 2 is not reachable from noise). Read
  `docs/phase1/summary.md` first, `docs/phase1/deep-dive.md` for every number, kernel
  decision and pitfall.
- **Phase 2 (Picard in PyTorch, measure R): main study done.** R = 5–8 at d = 10 on random
  weights and on trained pi0 (`lerobot/pi0_libero_base`, Euler job 122813): predicted speedup
  ≤ ~1.2–1.3x, ~1.0–1.1x at usable tolerances (no-go for plain Picard). Warm start from the
  previous call (`reference/warmstart.py`): median 1.8–3.6x when re-planning every ≤ 5 frames,
  but ~1.1–1.25x once the worst-case action error must stay ≤ 1% (stricter stopping rules,
  `scripts/run_pi0_strict.sh`, do not fix it). Read `docs/phase2/summary.md`.
- **Phase 3 (Picard in CUDA): done on branch `phase3`, pending team review.** `PicardSampler` matches PyTorch round by round; graph
  mode is within ~3% of the network-only ideal. Measured on the RTX 4000 Ada (bf16): plain
  Picard 1.28x (tol 1e-1) / 1.07x (tol 1e-2) over the 5.23 ms sequential graph; warm start
  3.65x measured at R = 1 (W = 10), confirming Phase 2's predicted timing, but its safe speedup
  stays ~1.1–1.25x (Phase 2 Result 4). The CUDA sampler implements the default stopping rule
  only (no `confirm` / `err_dims`). Read `docs/phase3/summary.md`. Plan: `PLAN.md`.
- **Phase 4, OpenMP CPU baseline (branch `phase4`): done.** Scan + reduction on the CPU (`cpu/`),
  same interface as the GPU kernels, all checks pass on Euler (`euler01`; whole-node job 138363 is
  the run of record). At our size (n = 1600) one AVX-512 core (0.5–2.5 µs) keeps up with one GPU
  launch (2.0–2.7 µs) and more than 4 threads hurt; at n = 2^20 the GPU is 1.65–2.2x faster than all
  48 cores (the CPU wins only from its 256 MB L3), OpenMP scales 4.7–16x, SMT does not help, SIMD
  gives 2–8x per core. The first run (job 135434, `-c 16`) was 8 cores × 2 SMT threads, not 16 cores.
  Read `docs/phase4/summary.md`.
- **Phase 4, c(W) sweep + own tensor-core GEMM: done** (job 139662, `scripts/run_cw.sh`). bf16 +
  cuBLAS + graphs: c(W) = 1.13 / 1.68 / 2.83 / 4.29 at W = 2 / 5 / 10 / 16; Picard breaks even at
  R = 5.9 (W = 5) / 3.5 (W = 10) rounds; attention is 40% of the growth. Our tensor-core GEMM
  (`gemm_tc`) is correct and 1.13x cuBLAS at W = 1 in the model, 1.4–2x slower for W ≥ 3. Graphs
  always lower absolute time but raise c(W). Read `docs/phase4/summary.md` Part 1.
- **Phase 5, pi0 size on real LIBERO data (branch `phase5`): measured, pending review.** Reference model matches
  LeRobot's pi0 (7.8e-6); all CUDA tests pass at width 1024 / depth 18. The old attention kernel was 73-86% of a call
  (first result: Picard 0.5-0.9x, no-go). New tensor-core attention (`cuda/kernels/attention_tc.cuh`, `PDVLA_ATTN=tc`,
  bf16 only): sequential 93 -> 30 ms per chunk, c(5) 3.1 -> 1.7; plain Picard from noise 1.24x at tol 1e-1 (W = 3), ~1.0x
  at tol 1e-2; warm start best case 2-3x; whole model ~1.03x (PyTorch prefix dominates). Worst-frame error at loose tol
  is large. Read `docs/phase5/summary.md`; open items `docs/phase5/todo.md`.
- Open team decisions: GEMM of record (proposal: cuBLAS; Phase 4 c(W) data supports it), main
  precision (proposal: bf16 weights/inputs with fp32 accumulation; 1.55–2.9x faster than fp32 and
  stacks better).

## Layout

| Path | What |
| --- | --- |
| `reference/model.py` | PyTorch ground truth: `Config`, `PRESETS` (tiny / small / pi0), `forward`, building blocks |
| `reference/sampler.py` | Sequential Euler sampler (`dt = -1/d`, t from 1 to 0) |
| `reference/export.py` | Writes weights, inputs and reference outputs as raw fp32 `.bin` + `manifest.txt` + `config.txt` into `data/<preset>/` (not in git) |
| `reference/picard.py` | Sliding-window Picard: `picard_solve(f, x0, d, W, tol, init)` for any velocity function; `picard(...)` for our model. Tests: `test_picard.py` (`python -m pytest -q` in `reference/`) |
| `reference/study_convergence.py` | Phase 2 sweep (tol × W × d × init) on our model → `results/phase2/<preset>/` CSVs + plots |
| `reference/export_picard.py` | Round-by-round Picard reference trajectories as `.bin` for the Phase 3 CUDA sampler |
| `reference/trained_pi0.py` | R on LeRobot's trained pi0 (hooks `modeling_pi0.euler_integrate`; `Pi0` class shared with warmstart); run via `scripts/run_pi0_study.sh` |
| `reference/warmstart.py` | Warm start: Picard at frame i + gap from the call at frame i (4 initial guesses); `--backend small` locally, `scripts/run_pi0_warmstart.sh` on Euler |
| `reference/study_warm_start.py` | Phase 3 warm-start study (perturbed observation, same noise) → `results/phase3/warm_start/` |
| `cuda/common.cuh` | `CUDA_CHECK`, `DeviceArray<T>`, `GpuTimer`, `time_us`; includes `host_data.h` |
| `cuda/host_data.h` | `Dataset`, `HostTensor`, `compare`: no CUDA includes, shared with the CPU code |
| `cuda/timing.cuh` | Median-of-repeats timing for reported numbers (`sample_us`, `summarize`) |
| `cuda/picard_ref.cuh` | Loads `export_picard.py`'s round-by-round PyTorch trajectories for tests |
| `cuda/kernels/*.cuh` | gemm (naive/tiled/cuBLAS; Phase 4: `gemm_tc` = own bf16 tensor-core GEMM), convert, reduce, rmsnorm, rope, attention (naive, flash, flash2, v3a, v3b), geglu, elementwise, axpy; Phase 3: scan, converge, picard_update (fused) |
| `cuda/model/model.cuh` | `Model`, `Workspace`, `forward(...)`, `sample_euler(...)`, `CudaGraph`; `m.gemm_impl` (cuBLAS default / own GEMMs), `forward(..., parts)` for per-kernel timing |
| `cuda/model/picard.cuh` | `PicardSampler::run(m, ws, xs, {W, tol, init, max_rounds, graphs}, stream)`: eager or graph mode, copy or warm-start init |
| `cuda/tests/test_*.cu` | One test per step: checks vs PyTorch / CPU double, then timing. `bench_*.cu` are profiler / benchmark drivers (`bench_picard`: Picard vs sequential; `bench_cw`: Phase 4 c(W) sweep) |
| `cpu/picard_cpu.h`, `cpu/test_picard_cpu.cpp` | OpenMP CPU baseline: scan + reduction (serial and OpenMP + SIMD), checks and timing; `make cpu`, `scripts/run_cpu.sh` |
| `scripts/` | `run_tests.sh` (sbatch), `run_picard_bench.sh` (Phase 3 tests + benchmark), `run_cpu.sh` (OpenMP baseline, no GPU), `run_cpu_gpu.sh` (OpenMP + GPU scan/reduction in one job, CPU placement), `run_cw.sh` (all tests + c(W) sweep), `check_gpu.sh`, `profile_nsys.sh`, `profile_ncu.sh` + `ncu_summary.py` |
| `docs/phaseN/` | Per-phase summary (for the team) and deep dive (for details) |

## The model API (for Phase 3)

```cpp
Model m(ds);                          // loads data/<preset>; m.prec = Precision::BF16 for the fast path
Workspace ws(m.c, max_W);             // activation buffers for up to max_W stacked steps
forward(m, ws, x_t, temb, v_out, W, nullptr, stream);
// x_t [W*H, A], temb = W consecutive rows of m.time_emb (one per stacked step), v_out [W*H, A]
sample_euler(m, ws, xs, vs, stream);  // sequential baseline, xs[0] = noise
CudaGraph g; g.capture(stream, [&]{ forward(...); }); g.launch(stream);  // fixed pointers and W
PicardSampler ps(m.c, max_W);         // Phase 3: xs[0] = noise (Given init: xs[1..d] = guess)
PicardOptions o{W, tol}; o.graphs = true;   // graph mode needs a non-default stream
PicardStats st = ps.run(m, ws, xs, o, stream);  // st.rounds = R; xs[d] = action chunk
```

Defaults are the best known configuration: fused q/k/v (`m.fuse_qkv`), attention v3b at
every W (`m.attn_small`, `m.attn_large`). A stacked call with W states already reproduces W
sequential velocities (tested), which is the Picard primitive.

## Running (CUDA runs only on Euler; there is no local GPU)

```bash
# once, on Euler (CPU-only torch is enough):
python reference/export.py --preset small            # -> data/small/
# GPU session:
srun -p instruction -w euler01 --gres=gpu:rtx4000ada:1 -t 20 --pty bash
bash scripts/check_gpu.sh || exit                   # aborts on the slower SFF card
# if it aborts, try another node (2026-11-25: euler03 / euler04 gave the regular card;
# 2026-12-03: euler01 and euler03 gave the SFF card). scripts/run_cw.sh picks the regular
# card itself when the job asks for two GPUs (--gres=gpu:rtx4000ada:2).
module load nvidia/cuda
make && ./build/test_forward data/small
```

`make` builds every `cuda/tests/*.cu`; `sbatch scripts/run_tests.sh` runs all tests as a job
(exit the srun session first). Rebuild before running after any header change, or you time
an old binary.

## Rules that keep results honest

- **Correct before fast.** Every kernel is checked against PyTorch's exported values and
  against a CPU double version on awkward shapes before it is timed. Tolerances: 1e-5 per
  kernel and 1e-4 whole model in fp32; 5e-2 in bf16 (bf16 error is ~1e-2 in velocity).
- **Time on the regular RTX 4000 Ada** (`check_gpu.sh`), with CUDA Graphs for model-level
  numbers. Run-to-run noise is 5–15%: compare within one run, report medians of repeats.
- **Compare Picard against the best sequential baseline**, using the same kernels at W = 1
  and for stacked calls. A faster stacked kernel measured against a slower baseline
  flatters Picard (we hit this twice; see deep dive §10).
- **Report absolute time per action chunk**, not only ratios: optimizations can lower the
  ratio while making Picard faster.
- **bf16 noise floor for Phase 2/3:** stacking alone changes bf16 velocities by ~0.7%, so
  "Picard matches sequential bf16" can only hold to ~1e-2 (velocity) / ~3e-3 (actions).
- Profiling pitfalls (nsys TMPDIR, capture range, graph tracing, stale CSVs, ncu clocks)
  are listed in deep dive §11; the scripts already handle them.

## Working conventions

- Write each new result into the phase docs (`docs/phaseN/summary.md` for the team,
  `deep-dive.md` for details), with the command and node that produced it.
- Commit messages say what changed and why, with the measurement when there is one.
- Never commit `data/`, `build/`, `prof/` or Slurm `*.out` files (gitignored).
