#!/bin/bash

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet

FRAGDIR="data/v1l23/fragments"
OUT="${FRAGDIR}/atac_fragments_l23_P10_merged.tsv.gz"

[ -f "$OUT" ] && { echo "EXISTS: $OUT"; exit 0; }

zcat "${FRAGDIR}/atac_fragments_l23_P10a.tsv.gz" \
     "${FRAGDIR}/atac_fragments_l23_P10b.tsv.gz" \
  | sort -k1,1 -k2,2n | bgzip > "$OUT"
tabix -p bed "$OUT"
