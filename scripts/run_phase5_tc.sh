#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-p5-tc
#SBATCH -t 0-00:30:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH -o pdvla-p5-tc-%j.out
#
# Phase 5: the tensor-core attention kernel (cuda/kernels/attention_tc.cuh).
#   1. build, 2. unit test vs CPU double + timing vs v3a, 3. whole model at pi0 size with every attention
#   variant (correctness vs PyTorch, then timing), 4. one call at W = 1 and 5 with the old and the new kernel.
#   sbatch scripts/run_phase5_tc.sh [data_dir]        (default data/pi0/frame_00; ~10 min)
# Absolute timings for the report come from run_phase5_bench.sh on the regular card (sbatch -w euler03 or euler04).
# If a step fails the rest still runs, so one job shows everything.

module load nvidia/cuda
# Any GPU is accepted: this job compares kernels WITHIN one run (ratios hold), absolute times are not comparable.
EXPECT_GPU= bash scripts/check_gpu.sh
DATA=${1:-data/pi0/frame_00}

echo "===== build ====="
make -j build/test_attention_tc build/test_attn_model build/bench_forward build/test_forward build/bench_picard 2>&1 | tail -40

echo "===== test_attention_tc ====="
build/test_attention_tc

echo "===== test_attn_model $DATA ====="
build/test_attn_model "$DATA"

for W in 1 5; do
    for A in v3a tc; do
        echo "===== bench_forward graph bf16 W=$W attention=$A ====="
        PDVLA_ATTN=$A build/bench_forward "$DATA" graph 20 $W bf16
    done
done
echo "node: $(hostname)  job: $SLURM_JOB_ID"
