#!/bin/bash -l
#SBATCH -p instruction
#SBATCH -J pdvla-pi0-setup
#SBATCH -t 0-00:45:00
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -o pdvla-pi0-setup-%j.out
#
# One-time setup for the trained-pi0 Phase 2 run, as a Slurm job:
#   sbatch scripts/setup_pi0_env.sh            (from the repo root)
# Creates the venv, installs LeRobot, downloads the model (~7 GB), pi0's tokenizer and
# 16 LIBERO episodes into the Hugging Face cache, and checks that torch sees the GPU.
# Then submit the study:  sbatch scripts/run_pi0_study.sh
#
# Before submitting (once):
#   1. On huggingface.co, log in and accept the license on
#      https://huggingface.co/google/paligemma-3b-pt-224 (pi0's tokenizer; the repo is gated).
#   2. Create a read token (Settings -> Access Tokens) and save it where huggingface_hub
#      looks for it, readable only by you:
#        mkdir -p ~/.cache/huggingface
#        (umask 077; printf '%s' 'hf_xxxxxxxx' > ~/.cache/huggingface/token)
#
# Options (environment variables, e.g.  PYTHON=/path/to/python3.12 sbatch scripts/setup_pi0_env.sh):
#   PYTHON    Python >= 3.12 to build the venv with (default python3)
#   PI0_VENV  venv location (default ~/pdvla-pi0-venv)
#   HF_HOME   Hugging Face cache (default ~/.cache/huggingface; needs ~15 GB). If you change it,
#             put the token file in $HF_HOME/token and set the same HF_HOME for run_pi0_study.sh.

set -eo pipefail

VENV=${PI0_VENV:-$HOME/pdvla-pi0-venv}
PY=${PYTHON:-python3}
TOKEN_FILE=${HF_HOME:-$HOME/.cache/huggingface}/token

if [[ ! -s "$TOKEN_FILE" ]]; then
    echo "No Hugging Face token at $TOKEN_FILE (see step 2 at the top of this script)." >&2
    exit 1
fi

# Downloads happen here, on the compute node: fail fast if it has no internet.
if ! curl -sSf -o /dev/null --max-time 20 https://huggingface.co; then
    echo "This compute node cannot reach huggingface.co. Ask the course staff where downloads" >&2
    echo "are allowed (e.g. a data-transfer node), then copy the venv and HF cache to Euler." >&2
    exit 1
fi

# LeRobot needs Python >= 3.12. If this fails, find one (`module avail python`, conda, uv) and
# resubmit with PYTHON=/path/to/python3.12
if ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
    echo "Python >= 3.12 required, $PY is $("$PY" --version 2>&1)" >&2
    exit 1
fi

if [[ ! -x "$VENV/bin/python" ]]; then
    "$PY" -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip
# pi extra = transformers 5.22.x etc.; dataset extra = LeRobotDataset. Linux torch wheels include CUDA.
"$VENV/bin/pip" install -q "lerobot[pi,dataset] @ git+https://github.com/huggingface/lerobot.git" matplotlib
"$VENV/bin/python" -c "import lerobot, torch, transformers; print('lerobot', lerobot.__version__, \
'torch', torch.__version__, 'transformers', transformers.__version__); \
assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('GPU:', torch.cuda.get_device_name(0))"

"$VENV/bin/hf" auth whoami
"$VENV/bin/python" reference/trained_pi0.py --prefetch
echo "Setup done. Submit the study with:  sbatch scripts/run_pi0_study.sh"
