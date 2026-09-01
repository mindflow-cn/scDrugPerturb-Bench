#!/bin/bash
# 3-GPU launcher: GPU 0, 2, 3 in parallel
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="/home/user/miniconda3/envs/scf/bin/python"
SCRIPT="$SCRIPT_DIR/generate_embeddings_fast.py"
TMPDIR="/tmp/emb_3gpu_$$"
mkdir -p "$TMPDIR"

GPUS=(0 2 3)  # Skip GPU 1 (in use by scFoundation)

for SPLIT in train test; do
    INPUT_DIR="/data0/redacted_result/iid/$SPLIT"
    OUTPUT_DIR="/data0/redacted_result/emb_iid/transcriptformer/$SPLIT"
    mkdir -p "$OUTPUT_DIR"

    PENDING="$TMPDIR/${SPLIT}_pending.txt"
    > "$PENDING"
    for SUBDIR in $(ls "$INPUT_DIR" | sort); do
        OUT="$OUTPUT_DIR/$SUBDIR"
        [ -f "$OUT/control_emb.h5ad" ] && [ -f "$OUT/ground_truth_emb.h5ad" ] && continue
        echo "$SUBDIR" >> "$PENDING"
    done

    N=$(wc -l < "$PENDING")
    echo "=== $SPLIT: $N pending dirs ==="

    if [ "$N" -eq 0 ]; then
        echo "$SPLIT already complete, skipping"
        continue
    fi

    # Split into 3 groups
    N1=$(( (N + 2) / 3 ))
    N2=$(( (N - N1 + 1) / 2 ))
    # N3 = rest

    head -n $N1 "$PENDING" > "$TMPDIR/${SPLIT}_gpu0.txt"
    tail -n +$((N1 + 1)) "$PENDING" | head -n $N2 > "$TMPDIR/${SPLIT}_gpu2.txt"
    tail -n +$((N1 + N2 + 1)) "$PENDING" > "$TMPDIR/${SPLIT}_gpu3.txt"

    for G in 0 2 3; do
        echo "  GPU $G: $(wc -l < "$TMPDIR/${SPLIT}_gpu$G.txt") dirs"
    done

    # Launch 3 workers in parallel
    PIDS=()
    for G in 0 2 3; do
        CUDA_VISIBLE_DEVICES=$G nohup "$PYTHON" "$SCRIPT" \
            --split "$SPLIT" --dirs-file "$TMPDIR/${SPLIT}_gpu$G.txt" \
            > "/tmp/emb_${SPLIT}_gpu${G}.log" 2>&1 &
        PIDS+=($!)
        echo "  GPU $G PID=${PIDS[-1]}"
    done

    echo "Waiting for $SPLIT workers..."
    wait ${PIDS[@]}

    N_OK=$(grep -ch "cells x" "/tmp/emb_${SPLIT}_gpu0.log" "/tmp/emb_${SPLIT}_gpu2.log" "/tmp/emb_${SPLIT}_gpu3.log" 2>/dev/null | paste -sd+ | bc)
    N_ERR=$(grep -ch "ERROR" "/tmp/emb_${SPLIT}_gpu0.log" "/tmp/emb_${SPLIT}_gpu2.log" "/tmp/emb_${SPLIT}_gpu3.log" 2>/dev/null | paste -sd+ | bc)
    echo "$SPLIT done: $N_OK files, $N_ERR errors"
done

echo "=== ALL DONE ==="
ls /data0/redacted_result/emb_iid/transcriptformer/train/ | wc -l
ls /data0/redacted_result/emb_iid/transcriptformer/test/ | wc -l
