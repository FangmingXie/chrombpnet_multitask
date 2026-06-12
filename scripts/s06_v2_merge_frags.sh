#!/bin/bash

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet

FRAGDIR="data/v1l23/fragments"

# P8: merge 3 replicates
OUT_P8="${FRAGDIR}/atac_fragments_l23_P8_merged.tsv.gz"
if [ -f "$OUT_P8" ]; then
    echo "EXISTS: $OUT_P8"
else
    zcat "${FRAGDIR}/atac_fragments_l23_P8a.tsv.gz" \
         "${FRAGDIR}/atac_fragments_l23_P8b.tsv.gz" \
         "${FRAGDIR}/atac_fragments_l23_P8c.tsv.gz" \
      | sort -k1,1 -k2,2n | bgzip > "$OUT_P8"
    tabix -p bed "$OUT_P8"
    echo "DONE: $OUT_P8"
fi

# P21: merge 2 replicates
OUT_P21="${FRAGDIR}/atac_fragments_l23_P21_merged.tsv.gz"
if [ -f "$OUT_P21" ]; then
    echo "EXISTS: $OUT_P21"
else
    zcat "${FRAGDIR}/atac_fragments_l23_P21a.tsv.gz" \
         "${FRAGDIR}/atac_fragments_l23_P21b.tsv.gz" \
      | sort -k1,1 -k2,2n | bgzip > "$OUT_P21"
    tabix -p bed "$OUT_P21"
    echo "DONE: $OUT_P21"
fi
