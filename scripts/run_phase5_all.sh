#!/bin/bash
# Phase 5 overnight driver: submits the whole chain with Slurm dependencies. Run on the login node, repo root:
#   bash scripts/run_phase5_all.sh [--num-obs 4]
#   export (GPU) --> CUDA tests on real pi0 (frame_00) --+
#                \-> bench: c(W), R, time per chunk ------+  (both only start if the export succeeded)
#   timing of PaliGemma's prefix (independent)
# Logs: pdvla-pi0export-*.out, pdvla-p5-tests-*.out, pdvla-p5-bench-*.out, pdvla-p5-prefix-*.out
set -e
cd "$(dirname "$0")/.."
J1=$(sbatch --parsable scripts/export_pi0.sh "$@")
J2=$(sbatch --parsable --dependency=afterok:$J1 scripts/run_phase5_cuda.sh)
J3=$(sbatch --parsable --dependency=afterok:$J1 scripts/run_phase5_bench.sh)
J4=$(sbatch --parsable scripts/run_phase5_timing.sh)
echo "export $J1 -> tests $J2, bench $J3; prefix timing $J4"
echo "watch: squeue -u $USER"
