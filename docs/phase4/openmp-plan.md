# OpenMP CPU baseline: implementation plan

_Draft 2026-11-20, updated 2026-11-30. Owner: Lekha. Status: done; results in [summary.md](summary.md)
and [deep-dive.md](deep-dive.md). Branch: `openmp` (= `phase3` + `phase2`)._

## Scope (from `PLAN.md`, Phase 4)

> **OpenMP CPU baseline** (proposal lists OpenMP/vectorisation as a course topic): at least the
> sequential sampler or the scan + reduction on the CPU with OpenMP, compared with the GPU version.
> A full CPU port of the model stays optional.

This plan does the **scan + reduction** option, which is the required minimum, and nothing beyond it:

1. The Picard **scan** (prefix sum over the step axis) on the CPU with OpenMP.
2. The Picard **reduction** (convergence check) on the CPU with OpenMP.
3. Both **validated** like every other kernel in the project, and **compared with the GPU versions**
   (`cuda/kernels/scan.cuh`, `cuda/kernels/converge.cuh`), including the effect of **vectorisation**.

Out of scope: the sequential sampler / full model on the CPU (optional in `PLAN.md`), the fused
scan + update + reduction kernel (a Phase 3 GPU item), and any change to the GPU code.

## What the CPU code mirrors

Same arguments and layout as the GPU kernels, so one test checks both and timings compare like for like.

| GPU kernel | Computes |
| --- | --- |
| `scan_steps(x_s, v, dt, out, W, n)` (`scan.cuh`) | `out[k][i] = x_s[i] + dt·(v[0][i] + … + v[k][i])`, k = 0..W-1 (`out[k]` = new `x_{s+k+1}`) |
| `vector_std(x, n, out)` (`converge.cuh`) | error scale = `std(x_0)`, unbiased (n-1), like torch's `x0.std()` |
| `step_max_change(a, b, W, n, scale, err)` (`converge.cuh`) | `err[k] = max_i |a[k][i] - b[k][i]| / scale`; a NaN difference counts as +inf |

`v`, `a`, `b`, `out` are `[W, n]` row-major (row k = step s+k); n = H·A = 1600 for our model, W ≤ 16.
These are steps 3 and 4 of a Picard round in `reference/picard.py` (`PLAN.md`, "Definitions").

## Design

### Files

```
cpu/picard_cpu.h         serial reference + OpenMP versions of the three functions above
cpu/test_picard_cpu.cpp  correctness checks, then timing (same structure as cuda/tests/test_*.cu)
scripts/run_cpu.sh       sbatch job: build both variants + vectorisation report, run the test
docs/phase4/             results (command, node, numbers), per the repo's doc conventions
```

Makefile: add a `cpu` target, e.g.
`g++ -O3 -std=c++17 -fopenmp -march=native -Icuda cpu/test_picard_cpu.cpp -o build/test_picard_cpu`.
No `-ffast-math`: it lets the compiler assume there are no NaNs, which breaks the NaN = +inf rule.

**Loading the reference data.** `Dataset`, `HostTensor`, `compare` (`cuda/common.cuh`) and
`PicardRef` (`cuda/picard_ref.cuh`) are plain C++, but `common.cuh` includes `cuda_runtime.h`, so
`g++` cannot include it. Preferred fix: move the CUDA-free parts into `cuda/host_data.h` and include
that from `common.cuh` and `picard_ref.cuh` (no behaviour change; own commit; **agree with the team
first**, it is a shared file). Fallback: compile the CPU test with `nvcc -Xcompiler -fopenmp` on Euler.

### Scan: `scan_steps_cpu`

- The n columns are independent and the step axis is short, so parallelise over **columns**: each
  thread gets a contiguous block of columns (`schedule(static)`).
- Inside a block: for k in 0..W-1, for i in the block, `acc[i] += v[k][i]; out[k][i] = x_s[i] + dt·acc[i]`.
  The i loop is unit-stride, so it vectorises (`#pragma omp simd`). `acc` is a per-thread buffer.
  Keep this summation order: it is the one the GPU kernel and `torch.cumsum` use.

### Reduction: `vector_std_cpu`, `step_max_change_cpu`

- `vector_std_cpu`: two passes (mean, then squared deviations), `reduction(+:)`, accumulated in double.
- `step_max_change_cpu`: for each step k, `reduction(max:)` over i of
  `d = fabsf(a - b); d = isnan(d) ? INFINITY : d;` then divide by scale. Plain `std::max`/`fmaxf`
  would silently drop a NaN and let a broken state look converged (same rule as the GPU kernel).

### Vectorisation (the proposal's course topic)

For each function, build and time three variants: scalar (`-fno-tree-vectorize`, 1 thread),
vectorised (1 thread), vectorised + OpenMP. Save the compiler's report (`-fopt-info-vec-optimized`)
to show which loops vectorised. This separates the SIMD gain from the multi-thread gain.

## Validation (correct before fast)

| Check | Reference | Tolerance |
| --- | --- | --- |
| Scan rebuilds the exported trajectory from its velocities (whole window and windows starting mid-way) | PyTorch (`ref.xs`, `ref.vs`) | 1e-5, as `test_scan` |
| Scan, awkward shapes (n = 1, 31, 1601; W = 1, 3, 16) | serial CPU in double | 1e-6 |
| `vector_std` on the exported `noise` | CPU double, unbiased | 1e-6, as `test_converge` |
| `step_max_change` replays every exported Picard run round by round (same replay rule as `test_converge.cu`) | `ref.picard.W<W>.errs` | 1e-5 |
| A NaN in one element gives err = +inf | by construction | exact |
| OpenMP result == serial result at every thread count | serial CPU | max: bitwise; sums: 1e-6 |

Data (CPU-only torch is enough; the project `.venv` has it):
`python reference/export.py --preset small`, then
`python reference/export_picard.py --preset small --W <2|5|10> --tol 1e-2`.

## Comparison with the GPU version

- Warm up first (the first parallel region starts the thread pool), time with `omp_get_wtime()`,
  report the **median** of repeats, pin threads (`OMP_PROC_BIND=close OMP_PLACES=cores`), and record
  the node, CPU model (`lscpu`) and core count.
- Same sizes as the GPU tests, so the numbers sit side by side:
  - **our model**: n = 1600, W = 1, 2, 4, 5, 8, 10, 16 (as `test_scan`; `test_converge` for the reduction);
  - **large**: n = 2^20, W = 4, 16, 32 (`test_scan`'s large case).
- For each size: µs per call for scalar / vectorised / OpenMP at 1..T threads, plus achieved GB/s
  (scan moves at least `(2W + 1)·n·4` bytes; the reduction reads `2W·n·4`), next to the GPU kernel time.
- Expected: at n = 1600 a call is a few µs, so one thread beats OpenMP (fork/join costs more than
  the work) and the CPU is close to one GPU launch (~2 µs); at n = 2^20 OpenMP scales until memory
  bandwidth saturates. Both are results for the report, alongside Phase 4's GPU cost breakdown
  (scan, reduction, host sync timed separately).

## Running on Euler

`scripts/run_cpu.sh`: `#SBATCH -p instruction`, `-c 16` (override with `sbatch -c N`), no GPU. Sets
`OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`; the test itself sweeps 1, 2, 4, …, that many threads.
Output to `pdvla-cpu-<jobid>.out` (gitignored).
Locally on the Mac (correctness only, never for reported timings): `brew install libomp`, then
`clang++ -Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include -L$(brew --prefix libomp)/lib -lomp`.

## Steps

1. Tell the team you are taking the OpenMP baseline; agree on the `host_data.h` split.
2. Export `data/small` and the Picard references (above).
3. `host_data.h` refactor, own commit; rebuild and rerun one CUDA test on Euler to confirm no change.
4. Serial versions of the scan and reduction + the validation table (no OpenMP yet).
5. OpenMP + simd versions; check they equal serial at every thread count.
6. Timing harness, then scalar / vectorised / OpenMP runs on Euler at both sizes.
7. Write the results into `docs/phase4/`; update the `PLAN.md` / `CLAUDE.md` status lines.

## Open questions

- How many cores does an Euler `instruction` CPU allocation give, on one socket or two?
- GPU side of the comparison: kernel time alone, or kernel + launch + host sync (what the sampler
  pays per round)? Phase 4 times both, so report both if the GPU numbers are available.
