#!/bin/bash

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet

FRAGDIR="data/v1l23/fragments"

# P14: merge 2 replicates
OUT_P14="${FRAGDIR}/atac_fragments_l23_P14_merged.tsv.gz"
if [ -f "$OUT_P14" ]; then
    echo "EXISTS: $OUT_P14"
else
    zcat "${FRAGDIR}/atac_fragments_l23_P14a.tsv.gz" \
         "${FRAGDIR}/atac_fragments_l23_P14b.tsv.gz" \
      | sort -k1,1 -k2,2n | bgzip > "$OUT_P14"
    tabix -p bed "$OUT_P14"
    echo "DONE: $OUT_P14"
fi

# P17: merge 2 replicates
OUT_P17="${FRAGDIR}/atac_fragments_l23_P17_merged.tsv.gz"
if [ -f "$OUT_P17" ]; then
    echo "EXISTS: $OUT_P17"
else
    zcat "${FRAGDIR}/atac_fragments_l23_P17a.tsv.gz" \
         "${FRAGDIR}/atac_fragments_l23_P17b.tsv.gz" \
      | sort -k1,1 -k2,2n | bgzip > "$OUT_P17"
    tabix -p bed "$OUT_P17"
    echo "DONE: $OUT_P17"
fi
