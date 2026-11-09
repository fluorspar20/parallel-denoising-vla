#!/bin/bash
#SBATCH -J baseline
#SBATCH -p instruction
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH -t 00:20:00
#SBATCH -o baseline_%j.out

# Submit from the project root on Euler:  sbatch run_baseline.sbatch
module load nvidia/nvhpc/24.5   # provides nvcc (CUDA 12.4)
module load gcc/12.2.0           # CUDA 12.4 rejects gcc > 13, the system default is newer
gcc --version | head -1
cd $SLURM_SUBMIT_DIR
nvidia-smi -L
make -C cuda ARCH=sm_89
for g in naive tiled; do
  ./cuda/baseline data --gemm $g --iters 100
done
