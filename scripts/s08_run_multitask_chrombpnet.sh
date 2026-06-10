#!/bin/bash
set -euo pipefail

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt

SCRIPT="scripts/run_multitask_train.py"
[[ -f "$SCRIPT" ]] || { echo "ERROR: $SCRIPT not found"; exit 1; }

# GPU 0 is typically occupied on this machine; use GPU 1 by default.
# Override by passing CUDA_VISIBLE_DEVICES=<id> before calling this script.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

python "$SCRIPT"
