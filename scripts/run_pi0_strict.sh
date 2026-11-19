#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-pi0-strict
#SBATCH -t 0-00:45:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o pdvla-pi0-strict-%j.out
#
# Phase 2 stricter convergence test on trained pi0, cold and warm starts.
#   sbatch scripts/run_pi0_strict.sh [extra args for reference/warmstart.py]
# Compares 4 stopping rules (dims:confirm): all:1 (current: 32 dims, accept when two rounds agree),
# all:2 (one extra confirming round), real:1 / real:2 (check only pi0's 7 real action dims).
# Reports the best median speedup whose WORST-case real-dim action error is <= 1% (--target).
# Uses noise seed 1, i.e. new cases, not the ones the warm-start run (seed 0) was measured on.
# Results are appended to results/phase2/pi0_libero_strict/warmstart.csv, then summarised.

set -eo pipefail

VENV=${PI0_VENV:-$HOME/pdvla-pi0-venv}
if [[ ! -x "$VENV/bin/python" ]]; then
    echo "No venv at $VENV: run  sbatch scripts/setup_pi0_env.sh  first." >&2
    exit 1
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd reference
"$VENV/bin/python" warmstart.py --backend pi0 --time-limit 35 \
    --gaps 1 5 10 --W 3 5 10 --tol 3e-2 1e-2 3e-3 1e-3 \
    --inits cold prev_traj --rules all:1 all:2 real:1 real:2 \
    --noise-seeds 1 --target 1e-2 \
    --out ../results/phase2/pi0_libero_strict "$@"
