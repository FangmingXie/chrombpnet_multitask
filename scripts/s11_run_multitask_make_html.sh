#!/bin/bash
set -euo pipefail

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt

SCRIPT="scripts/run_multitask_make_html.py"
[[ -f "$SCRIPT" ]] || { echo "ERROR: $SCRIPT not found"; exit 1; }

python "$SCRIPT" --samples P6a P21a
