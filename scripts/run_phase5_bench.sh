#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-p5-bench
#SBATCH -t 0-00:45:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH -o pdvla-p5-bench-%j.out
#
# Phase 5, part D: Picard vs the sequential baseline at pi0 size on real frames (cuda/tests/bench_picard.cu):
# c(W) for W = 1..10, R and time per chunk for each tol and W, warm-start best case.
#   needs data/pi0 from scripts/export_pi0.sh; normally started by scripts/run_phase5_all.sh
# Timing counts only on the regular RTX 4000 Ada (check_gpu.sh aborts otherwise; euler01 had it on 2026-11-25).
# Output: pdvla-p5-bench-<job>.out and results/phase5/bench_<frame>_<prec>_<job>.csv

module load nvidia/cuda
bash scripts/check_gpu.sh || exit 2
make -j build/bench_picard 2>&1 | tail -3
# PDVLA_ATTN=tc|v3a|... selects the attention kernel (default: the model default, v3b -> v3a at HD 256).
# Results go to results/phase5/<kernel>/ so before/after runs do not mix: python reference/summarize_phase5.py --results results/phase5/<kernel>
OUT=results/phase5/${PDVLA_ATTN:-default}
mkdir -p "$OUT"
REPEATS=${REPEATS:-7}
JOB=${SLURM_JOB_ID:-local}
for f in data/pi0/frame_*; do
    n=$(basename "$f")
    echo "===== bench_picard $n bf16 ====="
    timeout 900 build/bench_picard "$f" bf16 "$REPEATS" "$OUT/bench_${n}_bf16_${JOB}.csv" || echo "FAILED $n bf16"
done
echo "===== bench_picard frame_00 fp32 ====="
timeout 900 build/bench_picard data/pi0/frame_00 fp32 "$REPEATS" "$OUT/bench_frame_00_fp32_${JOB}.csv" || echo "FAILED fp32"
echo "node: $(hostname)  job: $JOB"
