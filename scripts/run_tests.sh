#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-tests
#SBATCH -t 0-00:10:00
#SBATCH --gres=gpu:1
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

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvcc --version | tail -1

make -j

DATA=${1:-data/small}
for t in build/test_*; do
    echo "===== $t $DATA ====="
    "$t" "$DATA"
done
