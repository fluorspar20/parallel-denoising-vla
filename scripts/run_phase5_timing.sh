#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-p5-prefix
#SBATCH -t 0-00:30:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o pdvla-p5-prefix-%j.out
#
# Phase 5, D4 (Amdahl): time of PaliGemma's prefix vs the denoising loop in LeRobot's pi0 (reference/time_prefix.py).
set -eo pipefail
VENV=${PI0_VENV:-$HOME/pdvla-pi0-venv}
cd reference
"$VENV/bin/python" time_prefix.py "$@"
