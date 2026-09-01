#!/bin/bash
# Background training monitor - logs to ~/training_progress.log
LOG="$HOME/training_progress.log"
SCF_CSV="/data1/redacted/state_output/state_emb_scfoun_iid_v2/version_0/metrics.csv"
SGPT_CSV="/data1/redacted/state_output/state_emb_scgpt_iid_v2/version_0/metrics.csv"
SCF_PID=3075803
SGPT_PID=3075804

echo "=== Training monitor started $(date) ===" >> "$LOG"
echo "scF PID=$SCF_PID scGPT PID=$SGPT_PID" >> "$LOG"

last_scf=0; last_sgpt=0
while true; do
    scf_step="?"; sgpt_step="?"; scf_loss="?"; sgpt_loss="?"
    scf_a="DEAD"; sgpt_a="DEAD"
    kill -0 $SCF_PID 2>/dev/null && scf_a="OK"
    kill -0 $SGPT_PID 2>/dev/null && sgpt_a="OK"

    if [ -f "$SCF_CSV" ]; then
        last_line=$(tail -1 "$SCF_CSV")
        scf_step=$(echo "$last_line" | awk -F',' '{print $9}')
        scf_loss=$(echo "$last_line" | awk -F',' '{print $NF}')
    fi
    if [ -f "$SGPT_CSV" ]; then
        last_line=$(tail -1 "$SGPT_CSV")
        sgpt_step=$(echo "$last_line" | awk -F',' '{print $9}')
        sgpt_loss=$(echo "$last_line" | awk -F',' '{print $NF}')
    fi

    d_scf="?"; d_sgpt="?"
    [ "$scf_step" != "?" ] && [ "$last_scf" != "0" ] && d_scf=$((scf_step - last_scf))
    [ "$sgpt_step" != "?" ] && [ "$last_sgpt" != "0" ] && d_sgpt=$((sgpt_step - last_sgpt))

    last_scf=$scf_step; last_sgpt=$sgpt_step

    gpu=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | head -2 | paste -sd '|')

    echo "$(date +%H:%M:%S) | scF[$scf_a] step=$scf_step loss=$scf_loss +$d_scf | scGPT[$sgpt_a] step=$sgpt_step loss=$sgpt_loss +$d_sgpt | GPU:[$gpu]" >> "$LOG"

    # Check if both dead
    if [ "$scf_a" = "DEAD" ] && [ "$sgpt_a" = "DEAD" ]; then
        echo "$(date) BOTH DEAD - monitor exiting" >> "$LOG"
        exit 1
    fi

    # Check if both reached target
    if [ "$scf_step" != "?" ] && [ "$scf_step" -ge 200000 ] && [ "$sgpt_step" != "?" ] && [ "$sgpt_step" -ge 200000 ]; then
        echo "$(date) BOTH REACHED 200000 STEPS!" >> "$LOG"
        exit 0
    fi

    sleep 300
done
