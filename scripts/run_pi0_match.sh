#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-pi0match
#SBATCH -t 0-00:30:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o pdvla-pi0match-%j.out
#
# Phase 5, A3: our reference expert (reference/model.py + pi0_adapter.py) vs LeRobot's real pi0 expert,
# on the real checkpoint and real LIBERO frames. Exit status 1 if the match is worse than the tolerance.
#   sbatch scripts/setup_pi0_env.sh        (once; see the instructions at its top)
#   sbatch scripts/run_pi0_match.sh [--num-obs N]
# Same environment as run_pi0_study.sh (pi0 venv, HF token, internet for the dataset's version tag).
# Also runs the offline tests first (state-token shortcut vs explicit masks, and the random-weight LeRobot
# comparison if the venv has lerobot[pi]; the latter needs ~8 GB of RAM and takes ~3 min).

set -eo pipefail

VENV=${PI0_VENV:-$HOME/pdvla-pi0-venv}
if [[ ! -x "$VENV/bin/python" ]]; then
    echo "No venv at $VENV: run  sbatch scripts/setup_pi0_env.sh  first." >&2
    exit 1
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd reference
"$VENV/bin/python" -m pip install -q pytest
"$VENV/bin/python" -m pytest -q test_pi0_match.py
"$VENV/bin/python" check_pi0_real.py "$@"
