#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-tests
#SBATCH -t 0-00:10:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 1
#SBATCH -o pdvla-tests-%j.out
#
# Build and run the CUDA tests on one GPU.
#   sbatch scripts/run_tests.sh [data_dir]      (from the repo root; default data/small)
# Needs the reference data first:  python reference/export.py --preset small
# Output goes to pdvla-tests-<jobid>.out in the repo root.

set -eo pipefail

# If this fails, run `module avail cuda` on the login node and use a name it lists.
module load nvidia/cuda

# Stop early if we got the other GPU model (see scripts/check_gpu.sh).
# Override with:  EXPECT_GPU= sbatch scripts/run_tests.sh   (accept any GPU)
bash scripts/check_gpu.sh
nvcc --version | tail -1

make -j

DATA=${1:-data/small}
for t in build/test_*; do
    echo "===== $t $DATA ====="
    "$t" "$DATA"
done
