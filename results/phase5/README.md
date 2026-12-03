# results/phase5

Phase 5 benchmark data (pi0 size, real LIBERO frames, bf16 unless noted). All timings on the regular
**RTX 4000 Ada** (`euler04`, confirmed by `scripts/check_gpu.sh`). Written up in `docs/phase5/summary.md`.

| Folder | Kernel | Job | Contents |
|---|---|---|---|
| `tc/` | tensor-core attention (`PDVLA_ATTN=tc`) | 138973 (14 min) | `bench_frame_00..03_bf16_*.csv`, `bench_frame_00_fp32_*.csv` (fp32 falls back to v3b), `summary_tables.md` |
| `v3a/` | previous default (`PDVLA_ATTN=v3a`) | 138977 (34 min) | same files |

Command: `PDVLA_ATTN=<kernel> sbatch -w euler04 scripts/run_phase5_bench.sh`, tables with
`python reference/summarize_phase5.py --results results/phase5/<kernel> --bench-log pdvla-p5-bench-<job>.out`.
CSV columns: tol, W, R, nfe, graph time, speedup vs sequential graph, error vs sequential, error on the 7 real action
dims vs LeRobot (`err_real_vs_ref`) and vs our sequential (`err_real_vs_seq`), `seq_floor_real_vs_ref`, frame.
The frame column holds the data path; frames 0-3 are dataset frames 0, 866, 1733, 2599.

Other jobs: 137513 export (real weights + 4 frames, PASS 5.9e-6), 137339 reference vs LeRobot (PASS 7.8e-6, 4 frames, SFF card),
137997 all tests old kernels (16/16), 139010 all tests with tc (17/17, euler01), 138837 tc unit + model test (SFF card, times
not comparable), 137999 PaliGemma prefix timing, 138425/138426 nsys profiles of the old kernel (W=1, W=5).
Slurm logs are not tracked (gitignored).
