#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-pi0-warm
#SBATCH -t 0-00:45:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o pdvla-pi0-warm-%j.out
#
# Phase 2 warm-start experiment on trained pi0: start Picard from the previous action chunk.
#   sbatch scripts/setup_pi0_env.sh          (once; already done if run_pi0_study.sh worked)
#   sbatch scripts/run_pi0_warmstart.sh [extra args for reference/warmstart.py]
# Default: 8 anchor frames x gaps 1, 5, 10, 25, 50 frames, d = 10, W 2/3/5/10, 4 tolerances.
# Results are appended to results/phase2/pi0_libero_warmstart/warmstart.csv, then summarised.
# Re-submit with e.g. --noise-seeds 1 to add samples. Nothing is timed: any GPU model is fine.

set -eo pipefail

VENV=${PI0_VENV:-$HOME/pdvla-pi0-venv}
if [[ ! -x "$VENV/bin/python" ]]; then
    echo "No venv at $VENV: run  sbatch scripts/setup_pi0_env.sh  first." >&2
    exit 1
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd reference
"$VENV/bin/python" warmstart.py --backend pi0 --time-limit 35 \
    --out ../results/phase2/pi0_libero_warmstart "$@"
