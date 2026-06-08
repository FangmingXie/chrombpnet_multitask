#!/bin/bash


SAMPLE="P21a"
FRAGS="data/common_data/v1multiome/frag_l23/atac_fragments_l23_${SAMPLE}.tsv.gz"
GENOME="data/v1l23/data/downloads/mm10.fa"
CHROM_SIZES="data/v1l23/data/downloads/mm10.chrom.sizes"
PEAKS="data/v1l23/data/peaks_no_blacklist_10col.bed"
NONPEAKS="data/v1l23/data/output_negatives.bed"
SPLITS="data/v1l23/data/splits/fold_0.json"
BIAS="data/v1l23/bias_model_l23/models/l23_bias.h5"
OUTDIR="data/v1l23/chrombpnet_models/${SAMPLE}"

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
