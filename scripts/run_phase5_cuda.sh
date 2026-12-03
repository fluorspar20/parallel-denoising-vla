#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-p5-tests
#SBATCH -t 0-00:45:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o pdvla-p5-tests-%j.out
#
# Phase 5, part C: every CUDA test on the REAL pi0 export (data/pi0/frame_00), correctness only.
#   needs data/pi0 from scripts/export_pi0.sh; normally started by scripts/run_phase5_all.sh
# Does NOT stop at the first failing test: every test runs (each with a 10-minute limit) and the end of the
# log lists PASS/FAIL per test, so one overnight run shows everything that breaks at pi0 size.
# Any GPU model is fine (no timing is reported from here).

VENV=${PI0_VENV:-$HOME/pdvla-pi0-venv}
FRAME=${FRAME:-data/pi0/frame_00}
module load nvidia/cuda
EXPECT_GPU= bash scripts/check_gpu.sh
nvcc --version | tail -1

# PyTorch Picard references on the real model (CPU, ~1-2 min each), for test_picard / test_converge
for W in 2 5 10; do
    ( cd reference && "$VENV/bin/python" export_picard.py --real --data ../$FRAME --W $W --tol 1e-2 ) \
        || echo "export_picard W=$W FAILED"
done

# a compile error must be visible, not hidden by tail: keep the whole make log
make -j 2>&1 | tail -40
declare -A RES
for t in build/test_*; do
    n=$(basename "$t")
    echo "===== $n $FRAME ====="
    if timeout 600 "$t" "$FRAME"; then RES[$n]=PASS; else RES[$n]="FAIL (exit $?)"; fi
done
echo
echo "================ SUMMARY (data: $FRAME) ================"
for n in $(printf '%s\n' "${!RES[@]}" | sort); do printf '%-24s %s\n' "$n" "${RES[$n]}"; done
echo "node: $(hostname)  job: $SLURM_JOB_ID"
