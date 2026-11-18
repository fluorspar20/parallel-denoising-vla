#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-pi0
#SBATCH -t 0-00:45:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o pdvla-pi0-%j.out
#
# Phase 2 on trained weights: Picard rounds R for LeRobot's pi0 (pi0_libero_base) on LIBERO frames.
#   sbatch scripts/setup_pi0_env.sh        (once; read the instructions at its top first)
#   sbatch scripts/run_pi0_study.sh [extra args for reference/trained_pi0.py]
# Results are appended to results/phase2/pi0_libero/ (runs.csv, straightness.csv), then summarised
# (summary.csv, plots). Re-submitting with other --noise-seeds adds more samples to the same CSVs.
#
# Timing is not measured here (only R), so any GPU model is fine: no check_gpu.sh.
# fp32 pi0 needs ~14 GB of GPU memory and loading needs ~16 GB of CPU memory (hence --mem=32G).
# The setup job downloaded everything, but LeRobotDataset still asks the Hub for the dataset's
# version tag, so this job needs internet (Euler's compute nodes have it; the setup job checks).
# Set HF_HOME / PI0_VENV the same way as for the setup job if you changed them there.

set -eo pipefail

VENV=${PI0_VENV:-$HOME/pdvla-pi0-venv}

if [[ ! -x "$VENV/bin/python" ]]; then
    echo "No venv at $VENV: run  sbatch scripts/setup_pi0_env.sh  first." >&2
    exit 1
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$VENV/bin/python" reference/trained_pi0.py --time-limit 35 "$@"
