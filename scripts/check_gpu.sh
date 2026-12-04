#!/bin/bash
# Fail fast if this job landed on the wrong GPU model.
#
# Euler's instruction nodes mix "RTX 4000 Ada" (~130 W, ~300 GB/s measured) and
# "RTX 4000 SFF Ada" (~70 W, ~240 GB/s) cards, and Slurm labels both
# `rtx4000ada`, so --gres cannot pick one. Timings from the two are not
# comparable, so every benchmark run checks the model first.
#
#   bash scripts/check_gpu.sh                  # expect the default model below
#   EXPECT_GPU="NVIDIA RTX 4000 SFF Ada Generation" bash scripts/check_gpu.sh
#   EXPECT_GPU= bash scripts/check_gpu.sh      # accept any GPU (correctness-only runs)
#
# Exit code 0 = OK, 2 = wrong model.

EXPECT_GPU=${EXPECT_GPU-"NVIDIA RTX 4000 Ada Generation"}
# Check the GPU CUDA will use: the first of CUDA_VISIBLE_DEVICES when it is set.
DEV=${CUDA_VISIBLE_DEVICES%%,*}
GOT=$(nvidia-smi ${DEV:+-i "$DEV"} --query-gpu=name --format=csv,noheader | head -1)

echo "GPU: ${GOT}  (node $(hostname -s))"
if [[ -n "$EXPECT_GPU" && "$GOT" != "$EXPECT_GPU" ]]; then
    echo "Wrong GPU: expected '${EXPECT_GPU}'. Exit and request a GPU again," >&2
    echo "or set EXPECT_GPU= to accept any model (results not comparable)." >&2
    exit 2
fi
