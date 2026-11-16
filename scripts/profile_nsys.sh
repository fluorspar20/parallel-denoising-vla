#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-nsys
#SBATCH -t 0-00:15:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 1
#SBATCH -o pdvla-nsys-%j.out
#
# Profile the forward pass with Nsight Systems (nsys), eager and graph mode.
#   bash scripts/profile_nsys.sh [data_dir] [W]      (inside an srun session)
#   sbatch scripts/profile_nsys.sh [data_dir] [W]    (as a batch job)
#
# Prints, per mode:
#   cuda_gpu_kern_sum  time per kernel name (where the GPU time goes)
#   cuda_api_sum       CPU time per CUDA API call (cudaLaunchKernel = launch cost)
# Reports are kept in prof/*.nsys-rep; open them in the Nsight Systems GUI on
# your laptop (scp them over) to see the timeline and the gaps between kernels.

set -eo pipefail
module load nvidia/cuda
bash scripts/check_gpu.sh

if ! command -v nsys >/dev/null; then
    echo "nsys not found after 'module load nvidia/cuda'. Try 'module avail nsight'." >&2
    exit 1
fi
nsys --version

# nsys keeps scratch files in $TMPDIR/nvidia. On shared nodes /tmp/nvidia often
# already exists and belongs to another user ("Permission denied"), so use a
# directory of our own.
export TMPDIR="/tmp/${USER}"
mkdir -p "$TMPDIR"

DATA=${1:-data/small}
W=${2:-1}
ITERS=20
make -j build/bench_forward
mkdir -p prof

for mode in eager graph; do
    out=prof/forward_${mode}_W${W}
    echo
    echo "================ ${mode}, W=${W} ================"
    nsys profile --force-overwrite=true --trace=cuda --capture-range=cudaProfilerApi --capture-range-end=stop \
        -o "$out" ./build/bench_forward "$DATA" "$mode" "$ITERS" "$W"
    rep=$(ls "$out".nsys-rep "$out".qdrep 2>/dev/null | head -1)
    # --capture-range-end=stop: stop recording at cudaProfilerStop but let the program
    # finish (the default, stop-shutdown, kills it there, before it prints its timing).
    # Report names changed in newer nsys versions; try the new ones, then the old ones.
    nsys stats --force-export=true --report cuda_gpu_kern_sum --report cuda_api_sum "$rep" \
        || nsys stats --force-export=true --report gpukernsum --report cudaapisum "$rep"
done

echo
echo "Divide kernel totals by ${ITERS} for per-call numbers."
