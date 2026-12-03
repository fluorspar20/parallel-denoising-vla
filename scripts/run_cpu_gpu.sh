#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-cpugpu
#SBATCH -t 0-00:45:00
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -o pdvla-cpugpu-%j.out
#
# Phase 4 OpenMP rerun (docs/phase4/summary.md, "Open"): the CPU baseline and the GPU scan /
# reduction timings from ONE job, one after the other, so they do not disturb each other
# (jobs 135434/135435 ran at the same time on euler01), plus how the allocated CPUs map to
# physical cores, and whether SMT (2 threads per core) helps.
#   sbatch --exclusive scripts/run_cpu_gpu.sh   preferred: whole node, nothing else running on it
#   sbatch scripts/run_cpu_gpu.sh               16 CPUs as in job 135434 (shows what -c 16 gives)
# Runs, in order:
#   A. SIMD and scalar builds, one thread per physical core (OMP_PLACES=cores)
#   B. if the job has both SMT threads of a core: SIMD build on every hardware thread
#      (OMP_PLACES=threads), to compare with A at the top thread count
#   C. GPU test_scan and test_converge (skipped, with a message, on the slower SFF card)
# Needs data/small and the Picard references (see scripts/run_cpu.sh).
# Output goes to pdvla-cpugpu-<jobid>.out in the repo root.

set -eo pipefail

DATA=${1:-data/small}
echo "node: $(hostname)  job: ${SLURM_JOB_ID:-none}  $(date -Is)"
lscpu | grep -E "Model name|Socket|Core\(s\) per socket|Thread\(s\) per core|NUMA node\(s\)|L3" || true
source scripts/cpu_placement.sh
cpu_placement
echo "other jobs on this node: $(squeue -h -w "$(hostname -s)" -o '%i' 2>/dev/null | grep -vc "^${SLURM_JOB_ID:-x}$" || true)"

module load nvidia/cuda
GPU_OK=1
bash scripts/check_gpu.sh || GPU_OK=0
g++ --version | head -1
nvcc --version | tail -1

make cpu cpu-vecreport
if [[ $GPU_OK == 1 ]]; then make build/test_scan build/test_converge; fi

# OMP_DISPLAY_ENV prints the resolved OMP_PLACES (which CPUs each place holds) at startup.
export OMP_PROC_BIND=close OMP_DISPLAY_ENV=TRUE

echo "===== A. one thread per physical core: OMP_PLACES=cores, up to $PHYS_CORES threads ====="
echo "----- build/cpu/test_picard_cpu (SIMD on) $DATA -----"
OMP_PLACES=cores OMP_NUM_THREADS=$PHYS_CORES ./build/cpu/test_picard_cpu "$DATA"
echo "----- build/cpu/test_picard_cpu_novec (scalar) $DATA -----"
OMP_PLACES=cores OMP_NUM_THREADS=$PHYS_CORES ./build/cpu/test_picard_cpu_novec "$DATA"

if (( LOGICAL_CPUS > PHYS_CORES )); then
    echo "===== B. SMT: OMP_PLACES=threads, up to $LOGICAL_CPUS threads ====="
    echo "----- build/cpu/test_picard_cpu (SIMD on) $DATA -----"
    OMP_PLACES=threads OMP_NUM_THREADS=$LOGICAL_CPUS ./build/cpu/test_picard_cpu "$DATA"
else
    echo "===== B. skipped: the job has no SMT sibling threads ====="
fi

if [[ $GPU_OK == 1 ]]; then
    echo "===== C. GPU (CPU runs finished first) ====="
    for t in test_scan test_converge; do
        echo "----- build/$t $DATA -----"
        "./build/$t" "$DATA"
    done
else
    echo "===== C. skipped: not the regular RTX 4000 Ada (see check_gpu.sh) ====="
fi
