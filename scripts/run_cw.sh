#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-cw
#SBATCH -t 0-00:45:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 1
#SBATCH -o pdvla-cw-%j.out
#
# Phase 4: c(W) sweep. First every CUDA test (forward() gained a GEMM switch and a
# parts mask, and there is a new tensor-core GEMM: correct before fast), then
# bench_cw: whole call and per kind of kernel, W = 1..16, fp32/bf16 x cuBLAS/own GEMM,
# with and without CUDA Graphs (cuda/tests/bench_cw.cu).
#   sbatch scripts/run_cw.sh [data_dir] [repeats]     (from the repo root; defaults data/small 7)
# Needs data/small and the Picard references (see scripts/run_picard_bench.sh).
# Output: pdvla-cw-<jobid>.out and results/phase4/cw/cw_<jobid>_{calls,parts}.csv

set -eo pipefail

module load nvidia/cuda
bash scripts/check_gpu.sh            # timing only counts on the regular RTX 4000 Ada
nvcc --version | tail -1

DATA=${1:-data/small}
REPEATS=${2:-7}
OUT=results/phase4/cw
JOB=${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
echo "node: $(hostname)  job: $JOB  $(date -Is)"

make -j

# Timings of a model that is wrong are worthless: stop at the first failing test.
for t in build/test_*; do
    echo "===== $t $DATA ====="
    "$t" "$DATA"
done

echo "===== bench_cw $DATA $REPEATS ====="
build/bench_cw "$DATA" "$REPEATS" "$OUT/cw_${JOB}"
echo "node: $(hostname)  job: $JOB  done $(date -Is)"
