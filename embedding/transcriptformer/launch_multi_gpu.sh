#!/bin/bash
# Multi-GPU launcher for generate_embeddings_fast.py
# Safe version: runs train first on both GPUs, then test.
# Uses GPU 2 and GPU 3 in parallel.

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="/home/user/miniconda3/envs/scf/bin/python"
SCRIPT="$SCRIPT_DIR/generate_embeddings_fast.py"
TMPDIR="/tmp/emb_fast_$$"
mkdir -p "$TMPDIR"

for SPLIT in train test; do
    INPUT_DIR="/data0/redacted_result/iid/$SPLIT"
    OUTPUT_DIR="/data0/redacted_result/emb_iid/transcriptformer/$SPLIT"

    # List subdirs that need processing
    INCOMPLETE_FILE="$TMPDIR/${SPLIT}_incomplete.txt"
    > "$INCOMPLETE_FILE"

    for SUBDIR in $(ls "$INPUT_DIR" | sort); do
        OUTPUT_SUBDIR="$OUTPUT_DIR/$SUBDIR"
        NEEDS_WORK=0
        [ ! -f "$OUTPUT_SUBDIR/control_emb.h5ad" ] && NEEDS_WORK=1
        [ ! -f "$OUTPUT_SUBDIR/ground_truth_emb.h5ad" ] && NEEDS_WORK=1
        [ "$NEEDS_WORK" -eq 1 ] && echo "$SUBDIR" >> "$INCOMPLETE_FILE"
    done

    N_INCOMPLETE=$(wc -l < "$INCOMPLETE_FILE")
    echo ""
    echo "=== $SPLIT: $N_INCOMPLETE incomplete directories ==="

    if [ "$N_INCOMPLETE" -eq 0 ]; then
        echo "$SPLIT already complete, skipping"
        continue
    fi

    # Split into two halves
    HALF=$(( (N_INCOMPLETE + 1) / 2 ))
    GPU2_FILE="$TMPDIR/${SPLIT}_gpu2.txt"
    GPU3_FILE="$TMPDIR/${SPLIT}_gpu3.txt"
    head -n $HALF "$INCOMPLETE_FILE" > "$GPU2_FILE"
    tail -n +$((HALF + 1)) "$INCOMPLETE_FILE" > "$GPU3_FILE"

    N_GPU2=$(wc -l < "$GPU2_FILE")
    N_GPU3=$(wc -l < "$GPU3_FILE")
    echo "GPU 2: $N_GPU2 dirs  |  GPU 3: $N_GPU3 dirs"

    # Launch both GPUs in parallel
    echo "Launching workers..."
    CUDA_VISIBLE_DEVICES=2 nohup "$PYTHON" "$SCRIPT" --split "$SPLIT" --dirs-file "$GPU2_FILE" \
        > "/tmp/emb_${SPLIT}_gpu2.log" 2>&1 &
    PID2=$!
    CUDA_VISIBLE_DEVICES=3 nohup "$PYTHON" "$SCRIPT" --split "$SPLIT" --dirs-file "$GPU3_FILE" \
        > "/tmp/emb_${SPLIT}_gpu3.log" 2>&1 &
    PID3=$!

    echo "GPU2 PID=$PID2  |  GPU3 PID=$PID3"
    echo "Logs: /tmp/emb_${SPLIT}_gpu2.log  /tmp/emb_${SPLIT}_gpu3.log"

    # Wait for BOTH to finish before starting test
    echo "Waiting for $SPLIT workers to complete..."
    wait $PID2 $PID3

    # Quick check
    N_OK=$(grep -c "cells x" "/tmp/emb_${SPLIT}_gpu2.log" "/tmp/emb_${SPLIT}_gpu3.log" 2>/dev/null || echo 0)
    N_ERR=$(grep -c "ERROR" "/tmp/emb_${SPLIT}_gpu2.log" "/tmp/emb_${SPLIT}_gpu3.log" 2>/dev/null || echo 0)
    echo "$SPLIT complete: $N_OK files processed, $N_ERR errors"
done

echo ""
echo "=== ALL DONE ==="
echo "Check: ls /data0/redacted_result/emb_iid/transcriptformer/train/ | wc -l"
echo "Check: ls /data0/redacted_result/emb_iid/transcriptformer/test/ | wc -l"
