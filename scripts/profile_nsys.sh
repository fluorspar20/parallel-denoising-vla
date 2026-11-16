#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-nsys
#SBATCH -t 0-00:15:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 1
#SBATCH -o pdvla-nsys-%j.out
#
# Profile the forward pass with Nsight Systems (nsys) and print short tables.
#   bash scripts/profile_nsys.sh [data_dir] [W]      (inside an srun session)
#   sbatch scripts/profile_nsys.sh [data_dir] [W]    (as a batch job)
# Environment overrides (defaults in brackets):
#   PRECS="fp32 bf16"   precisions to profile
#   MODES="graph"       eager and/or graph
#
# For each run it prints:
#   - wall time per call (from bench_forward)
#   - GPU time per kernel, PER CALL (us), top 12 kernels
#   - CPU time per CUDA API call, top 6
# Full reports stay in prof/*.nsys-rep (open in the Nsight Systems GUI on a laptop)
# and the raw tables in prof/*.csv.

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
PRECS=${PRECS:-"fp32 bf16"}
MODES=${MODES:-"graph"}
ITERS=20
make -j build/bench_forward
mkdir -p prof

# Print a kernel-summary CSV as per-call numbers. Columns 1-8 are numbers, the
# kernel name (which may contain commas) is everything after.
kern_table() {
    awk -F, -v it="$ITERS" 'NR == 1 {
            printf "  %6s %10s %8s %9s  %s\n", "time%", "us/call", "n/call", "avg us", "kernel"; next }
        NR <= 13 {
            name = $9; for (i = 10; i <= NF; i++) name = name "," $i
            gsub(/"/, "", name)
            printf "  %6s %10.1f %8.1f %9.2f  %s\n", $1, $2 / it / 1000, $3 / it, $4 / 1000, substr(name, 1, 70)
            total += $2 }
        NR > 13 { total += $2 }
        END { printf "  %6s %10.1f  <- all kernels, us per call\n", "", total / it / 1000 }' "$1"
}

api_table() {
    awk -F, 'NR == 1 { printf "  %6s %8s %9s  %s\n", "time%", "calls", "avg us", "API call"; next }
        NR <= 7 { printf "  %6s %8s %9.2f  %s\n", $1, $3, $4 / 1000, $9 }' "$1"
}

for prec in $PRECS; do
    for mode in $MODES; do
        name=forward_${mode}_${prec}_W${W}
        echo
        echo "================ ${mode}, ${prec}, W=${W} ================"
        # --capture-range=cudaProfilerApi: record only between cudaProfilerStart/Stop.
        # --capture-range-end=stop: then let the program finish (the default kills it).
        # --cuda-graph-trace=node: record each kernel inside a graph (the default records
        #   a whole graph launch as one item, which leaves the kernel table empty).
        nsys profile --force-overwrite=true --trace=cuda --capture-range=cudaProfilerApi \
            --capture-range-end=stop --cuda-graph-trace=node -o "prof/$name" \
            ./build/bench_forward "$DATA" "$mode" "$ITERS" "$W" "$prec" | grep "per call"
        # (Not `ls a b | head`: ls fails when one name is missing, and with
        #  pipefail + set -e that silently ended the script here.)
        rep="prof/$name.nsys-rep"
        [[ -f "$rep" ]] || rep="prof/$name.qdrep"     # older nsys versions
        # nsys stats silently keeps existing CSVs unless told to overwrite, so
        # delete the old ones first and force it, or we would print stale tables.
        rm -f "prof/${name}"_*.csv
        nsys stats --force-export=true --force-overwrite=true --format csv \
            --report cuda_gpu_kern_sum --report cuda_api_sum --output "prof/$name" "$rep" > /dev/null
        echo "-- GPU time per kernel (per call) --"
        kern_table "prof/${name}_cuda_gpu_kern_sum.csv"
        echo "-- CPU time per CUDA API call (all ${ITERS} calls) --"
        api_table "prof/${name}_cuda_api_sum.csv"
    done
done
