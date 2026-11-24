#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-picard-bench
#SBATCH -t 0-00:15:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 1
#SBATCH -o pdvla-picard-bench-%j.out
#
# Phase 3: check the Picard pieces, then time eager Picard vs the sequential
# baseline (cuda/tests/bench_picard.cu) in bf16 and fp32.
#   sbatch scripts/run_picard_bench.sh [data_dir] [repeats]
#   (from the repo root; defaults data/small 11)
# Needs the reference data first:
#   python reference/export.py --preset small
#   python reference/export_picard.py --preset small --W 5 --tol 1e-2   # and --W 2, --W 10
# Output: pdvla-picard-bench-<jobid>.out and
#         results/phase3/<preset>/bench_picard_<prec>_<jobid>.csv

set -eo pipefail

module load nvidia/cuda
bash scripts/check_gpu.sh            # timing only counts on the regular RTX 4000 Ada
nvcc --version | tail -1

DATA=${1:-data/small}
REPEATS=${2:-11}
OUT=results/phase3/$(basename "$DATA")
JOB=${SLURM_JOB_ID:-local}
mkdir -p "$OUT"

make -j build/test_scan build/test_converge build/test_picard_update build/test_picard \
        build/bench_picard

# Timings of a sampler that is wrong are worthless: stop if a check fails.
for t in test_scan test_converge test_picard_update test_picard; do
    echo "===== $t $DATA ====="
    "build/$t" "$DATA"
done

for prec in bf16 fp32; do
    echo "===== bench_picard $DATA $prec ====="
    build/bench_picard "$DATA" "$prec" "$REPEATS" "$OUT/bench_picard_${prec}_${JOB}.csv"
done
echo "node: $(hostname)  job: $JOB"
