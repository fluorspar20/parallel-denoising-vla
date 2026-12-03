#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-pi0export
#SBATCH -t 0-00:30:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o pdvla-pi0export-%j.out
#
# Phase 5, part B: export the real pi0 action expert + per-frame contexts to data/pi0/ (see reference/export_pi0.py).
#   sbatch scripts/export_pi0.sh [--num-obs 4]
# Needs the pi0 venv (scripts/setup_pi0_env.sh). Run it from the repo root; data/ is not in git.
# Size: ~1.2 GB weights (shared) + ~30 MB per frame. Timing is not measured here, any GPU is fine.

set -eo pipefail
VENV=${PI0_VENV:-$HOME/pdvla-pi0-venv}
if [[ ! -x "$VENV/bin/python" ]]; then
    echo "No venv at $VENV: run  sbatch scripts/setup_pi0_env.sh  first." >&2
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd reference
"$VENV/bin/python" export_pi0.py --out ../data/pi0 "$@"
ls ../data/pi0
du -sh ../data/pi0
