#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-cpu
#SBATCH -t 0-00:20:00
#SBATCH -N 1
#SBATCH -c 16
#SBATCH -o pdvla-cpu-%j.out
#
# OpenMP CPU baseline (docs/phase4/openmp-plan.md): build, check and time the
# Picard scan + reduction on the CPU. No GPU needed.
#   sbatch scripts/run_cpu.sh [data_dir]       (from the repo root; default data/small)
#   sbatch -c 32 scripts/run_cpu.sh            (more cores; the test sweeps 1, 2, 4, ... up to -c)
# Needs the reference data first (CPU-only torch is enough):
#   python reference/export.py --preset small
#   python reference/export_picard.py --preset small --W 5 --tol 1e-2   (also --W 2, --W 10)
# Output goes to pdvla-cpu-<jobid>.out in the repo root.

set -eo pipefail

# If g++ is too old for OpenMP 4.5 array-section reductions (needs GCC >= 6),
# load a newer one here, e.g.  module load gcc   (`module avail gcc` lists them).

DATA=${1:-data/small}
NT=${SLURM_CPUS_PER_TASK:-$(nproc)}

echo "node: $(hostname)"
lscpu | grep -E "Model name|Socket|Core\(s\) per socket|Thread\(s\) per core|NUMA node\(s\)|L3" || true
source scripts/cpu_placement.sh
cpu_placement   # -c counts logical CPUs: shows how many physical cores they are
g++ --version | head -1

make cpu cpu-vecreport
echo "===== vectorisation report (kernel loops) ====="
cat build/cpu/vec_report_kernels.txt

# One thread per core, packed close together; the test sweeps 1, 2, 4, ... NT itself.
export OMP_NUM_THREADS=$NT OMP_PROC_BIND=close OMP_PLACES=cores

echo "===== build/cpu/test_picard_cpu (SIMD on) $DATA ====="
./build/cpu/test_picard_cpu "$DATA"
echo "===== build/cpu/test_picard_cpu_novec (scalar) $DATA ====="
./build/cpu/test_picard_cpu_novec "$DATA"
