#!/bin/bash
set -euo pipefail

SAMPLES=("P8" "P21")

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | sort -t',' -k2 -rn \
        | head -1 \
        | cut -d',' -f1 \
        | tr -d ' ')
fi
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

for STEP in run_multitask_train run_multitask_eval run_multitask_interpret run_multitask_make_html; do
    SCRIPT="scripts/${STEP}.py"
    [[ -f "$SCRIPT" ]] || { echo "ERROR: $SCRIPT not found"; exit 1; }
    echo "=== ${STEP} ==="
    python "$SCRIPT" --samples "${SAMPLES[@]}"
done
