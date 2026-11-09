#!/bin/bash
#SBATCH -J profile
#SBATCH -p instruction
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH -t 00:30:00
#SBATCH -o profile_%j.out

# Submit from the project root on Euler:  sbatch run_profile.sbatch
# Produces: measured roofline, per-kernel breakdown (built into ./baseline), nsys summary, ncu speed-of-light.
module load nvidia/nvhpc/24.5
module load gcc/12.2.0
cd $SLURM_SUBMIT_DIR
nvidia-smi -L
make -C cuda ARCH=sm_89 all || exit 1

echo; echo "=================== 1. measured roofline"
./cuda/roofline

echo; echo "=================== 2. timing + per-kernel breakdown (tiled, then naive)"
./cuda/baseline data --gemm tiled --iters 100
./cuda/baseline data --gemm naive --iters 30 --no-check

# Nsight tools ship inside the nvhpc tree; find them if they are not already on PATH.
find_tool() { command -v $1 || find /opt/apps/nvhpc/24.5 -maxdepth 6 -type f -name $1 2>/dev/null | head -1; }
NSYS=$(find_tool nsys); NCU=$(find_tool ncu)
echo "nsys: ${NSYS:-not found}   ncu: ${NCU:-not found}"

if [ -n "$NSYS" ]; then
  echo; echo "=================== 3. nsys (timed loop only; kernel summary + launch/API summary)"
  $NSYS profile -o prof_tiled -f true --capture-range=cudaProfilerApi --capture-range-end=stop \
        --stats=true ./cuda/baseline data --gemm tiled --iters 20 --no-check --no-breakdown 2>&1 \
    | grep -E -A30 "cuda_gpu_kern_sum|cuda_api_sum" | head -90
fi

if [ -n "$NCU" ]; then
  echo; echo "=================== 4. ncu speed-of-light for the tiled GEMM and attention kernels"
  $NCU --section SpeedOfLight -k regex:"gemm_tiled|attention_kernel" --launch-skip 40 --launch-count 12 \
       ./cuda/baseline data --gemm tiled --iters 1 --no-check --no-breakdown 2>&1 | tail -120 \
    || echo "ncu failed (performance counters may be restricted on shared nodes)"
fi
