#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-ncu
#SBATCH -t 0-00:20:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 1
#SBATCH -o pdvla-ncu-%j.out
#
# Study the attention kernels with Nsight Compute (ncu): hardware counters for
# ONE launch of each kernel per shape (see cuda/tests/bench_attention.cu).
#   bash scripts/profile_ncu.sh        (inside an srun session)
#   sbatch scripts/profile_ncu.sh      (as a batch job)
#
# nsys (profile_nsys.sh) says WHICH kernels take the time; ncu says WHY one kernel
# is slow: how busy the SM / memory / shared memory are, occupancy, bank
# conflicts, and what warps are waiting for (stall reasons).
#
# Output: a short summary per launch (scripts/ncu_summary.py). The full report
# prof/attention_ncu.ncu-rep opens in the Nsight Compute GUI on a laptop.

set -eo pipefail
module load nvidia/cuda
bash scripts/check_gpu.sh

if ! command -v ncu >/dev/null; then
    echo "ncu not found after 'module load nvidia/cuda'. Try 'module avail nsight'." >&2
    exit 1
fi
ncu --version | tail -1

# Same scratch-directory problem as nsys on shared nodes.
export TMPDIR="/tmp/${USER}"
mkdir -p "$TMPDIR"

make -j build/bench_attention
mkdir -p prof
rep=prof/attention_ncu

# --set full: all sections (takes ~40 replays per kernel; 8 launches -> ~1 min).
# -k regex:attention_ : only our attention kernels, not the fill kernels.
if ! ncu --set full --force-overwrite -k regex:attention_ -o "$rep" ./build/bench_attention; then
    echo >&2
    echo "ncu failed. If it says ERR_NVGPUCTRPERM, this node does not let users read" >&2
    echo "GPU performance counters; ask the Euler admins, or try another node." >&2
    exit 1
fi

ncu --import "$rep.ncu-rep" --page raw --csv --print-units base > "${rep}_raw.csv"
python3 -I scripts/ncu_summary.py "${rep}_raw.csv"
