#!/bin/bash

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet

FRAGDIR="data/v1l23/fragments"
FRAG_A="${FRAGDIR}/atac_fragments_l23_P10a.tsv.gz"
FRAG_B="${FRAGDIR}/atac_fragments_l23_P10b.tsv.gz"
OUT="${FRAGDIR}/atac_fragments_l23_P10_merged_test100.tsv.gz"
LINES_PER_FILE=100000
TOTAL_LINES_A=40707482
TOTAL_LINES_B=59862460

[ -f "$OUT" ] && { echo "EXISTS: $OUT"; exit 0; }

START=$(date +%s%N)

zcat "$FRAG_A" | head -n $LINES_PER_FILE > /tmp/_merge_test_a.tsv
zcat "$FRAG_B" | head -n $LINES_PER_FILE > /tmp/_merge_test_b.tsv
sort -k1,1 -k2,2n /tmp/_merge_test_a.tsv /tmp/_merge_test_b.tsv | bgzip > "$OUT"
tabix -p bed "$OUT"

END=$(date +%s%N)
ELAPSED_NS=$(( END - START ))
TOTAL_LINES=$(( TOTAL_LINES_A + TOTAL_LINES_B ))
TEST_LINES=$(( LINES_PER_FILE * 2 ))
ELAPSED=$(echo "scale=3; $ELAPSED_NS / 1000000000" | bc)
EST_SECONDS=$(echo "scale=1; $ELAPSED_NS * $TOTAL_LINES / $TEST_LINES / 1000000000" | bc)
EST_MINUTES=$(echo "scale=1; $EST_SECONDS / 60" | bc)

echo "Test ran in ${ELAPSED}s on ${TEST_LINES} lines"

echo "Full dataset: ${TOTAL_LINES} lines"
echo "Estimated full runtime: ${EST_SECONDS}s (~${EST_MINUTES} min)"

rm /tmp/_merge_test_a.tsv /tmp/_merge_test_b.tsv
