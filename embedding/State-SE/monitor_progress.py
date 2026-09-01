#!/usr/bin/env python3
"""Monitor training progress with header-aware CSV parsing."""
import csv, os, sys, time, subprocess

def get_last_metrics(csv_path):
    """Get (step, loss) from last row, parsing header to find columns."""
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return None, None
    try:
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            if not rows:
                return None, None
            last = rows[-1]
            step = int(float(last.get('step', 0)))
            loss = float(last.get('train_loss', 0))
            return step, loss
    except Exception:
        return None, None

def get_gpu():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu",
             "--format=csv,noheader"], timeout=5
        ).decode().strip().split('\n')
        return ','.join(o.strip() for o in out[:2])
    except Exception:
        return '?'

def check_alive(pid):
    try:
        os.kill(pid, 0)
        return "OK"
    except OSError:
        return "DEAD"

if __name__ == '__main__':
    scf_csv = "/data1/redacted/state_output/state_emb_scfoun_iid_v2/version_0/metrics.csv"
    sgpt_csv = "/data1/redacted/state_output/state_emb_scgpt_iid_v2/version_0/metrics.csv"

    start = time.time()
    last_t = start
    last_scf_step = 0
    last_sgpt_step = 0

    while True:
        now = time.time()
        scf_step, scf_loss = get_last_metrics(scf_csv)
        sgpt_step, sgpt_loss = get_last_metrics(sgpt_csv)

        interval = now - last_t
        last_t = now

        d_scf = "?" if last_scf_step == 0 else scf_step - last_scf_step if scf_step else "?"
        d_sgpt = "?" if last_sgpt_step == 0 else sgpt_step - last_sgpt_step if sgpt_step else "?"

        rate_scf = "?" if d_scf == "?" or interval == 0 else int(d_scf * 60 / interval)
        rate_sgpt = "?" if d_sgpt == "?" or interval == 0 else int(d_sgpt * 60 / interval)

        last_scf_step = scf_step or 0
        last_sgpt_step = sgpt_step or 0

        elapsed = int(now - start)
        ts = time.strftime("%H:%M:%S")

        scf_str = f"S={scf_step} L={scf_loss:.4f}" if scf_step else "S=? L=?"
        sgpt_str = f"S={sgpt_step} L={sgpt_loss:.4f}" if sgpt_step else "S=? L=?"

        scf_a = check_alive(3069558)
        sgpt_a = check_alive(3069559)
        gpu = get_gpu()

        print(f"{ts} T+{elapsed}s | scF[{scf_a}] {scf_str} +{d_scf} ({rate_scf}/min) | scGPT[{sgpt_a}] {sgpt_str} +{d_sgpt} ({rate_sgpt}/min) | GPU:[{gpu}]")
        sys.stdout.flush()
        time.sleep(120)
