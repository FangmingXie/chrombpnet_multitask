#!/bin/bash

SAMPLE="P6a"
PDIR="data/v1l23"

FRAGS="${PDIR}/fragments/atac_fragments_l23_${SAMPLE}.tsv.gz"
GENOME="${PDIR}/ref/mm10.fa"
CHROM_SIZES="${PDIR}/ref/mm10.chrom.sizes"
PEAKS="${PDIR}/peaks/peaks_no_blacklist_10col.bed"
NONPEAKS="${PDIR}/peaks/output_negatives.bed"
SPLITS="${PDIR}/splits/fold_0.json"
BIAS="${PDIR}/bias_models/bias_model_l23/models/l23_bias.h5"
OUTDIR="${PDIR}/chrombpnet_models/${SAMPLE}"

for f in "$FRAGS" "$GENOME" "$CHROM_SIZES" "$PEAKS" "$NONPEAKS" "$SPLITS" "$BIAS"; do
    [ -f "$f" ] || { echo "ERROR: missing $f"; exit 1; }
done

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet
chrombpnet pipeline \
    -ifrag $FRAGS \
    -d "ATAC" \
    -g $GENOME -c $CHROM_SIZES \
    -p $PEAKS -n $NONPEAKS \
    -fl $SPLITS \
    -b $BIAS \
    -o $OUTDIR
