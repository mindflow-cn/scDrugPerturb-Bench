#!/usr/bin/env python3
"""
Merge train and test embedding data for each foundation model.
Concatenates control_emb.h5ad and ground_truth_emb.h5ad across train/test splits,
and saves to /data0/redacted_result/emb_data/<model>/<benchmark>/

Handles corrupted files by skipping them and logging warnings.
"""

import os
import json
import shutil
import sys
import warnings

import anndata
import scanpy as sc

# Suppress anndata warnings about non-unique obs names — we handle this explicitly
warnings.filterwarnings("ignore", message="Observation names are not unique")
warnings.filterwarnings("ignore", message="Transforming to str index")

SRC_DIR = "/data0/redacted_result/emb_iid"
DST_DIR = "/data0/redacted_result/emb_data"

# Track skipped/corrupted files
SKIPPED = []


def merge_benchmark(model_name, benchmark_id):
    """Merge train and test embedding for a given model + benchmark."""
    train_dir = os.path.join(SRC_DIR, model_name, "train", benchmark_id)
    test_dir = os.path.join(SRC_DIR, model_name, "test", benchmark_id)
    out_dir = os.path.join(DST_DIR, model_name, benchmark_id)

    for d in [train_dir, test_dir]:
        if not os.path.isdir(d):
            SKIPPED.append((f"{model_name}/{benchmark_id}", f"missing dir: {d}"))
            return False

    files_to_merge = ["control_emb.h5ad", "ground_truth_emb.h5ad"]

    for fname in files_to_merge:
        train_path = os.path.join(train_dir, fname)
        test_path = os.path.join(test_dir, fname)

        train_ok = os.path.isfile(train_path)
        test_ok = os.path.isfile(test_path)

        if not train_ok and not test_ok:
            SKIPPED.append((f"{model_name}/{benchmark_id}", f"both train and test missing {fname}"))
            return False

        # Read available data
        adatas = []
        sources = []
        n_cells = []

        if train_ok:
            try:
                adata = sc.read_h5ad(train_path)
                adata.obs_names_make_unique()
                adatas.append(adata)
                sources.append("train")
                n_cells.append(adata.n_obs)
            except Exception as e:
                SKIPPED.append((f"{model_name}/{benchmark_id}", f"corrupted train {fname}: {e}"))
                print(f"    [SKIP] corrupted train {fname}: {e}")
        else:
            SKIPPED.append((f"{model_name}/{benchmark_id}", f"missing train {fname}"))

        if test_ok:
            try:
                adata = sc.read_h5ad(test_path)
                adata.obs_names_make_unique()
                adatas.append(adata)
                sources.append("test")
                n_cells.append(adata.n_obs)
            except Exception as e:
                SKIPPED.append((f"{model_name}/{benchmark_id}", f"corrupted test {fname}: {e}"))
                print(f"    [SKIP] corrupted test {fname}: {e}")
        else:
            SKIPPED.append((f"{model_name}/{benchmark_id}", f"missing test {fname}"))

        if not adatas:
            print(f"    [SKIP] no valid data for {fname}, skipping benchmark")
            return False

        # Merge if we have at least one valid source
        if len(adatas) == 1:
            merged = adatas[0]
        else:
            merged = anndata.concat(adatas, axis=0, join="outer")

        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, fname)
        merged.write_h5ad(out_path)

        parts = " + ".join(f"{s}={n}" for s, n in zip(sources, n_cells))
        print(f"    {fname}: {parts} -> merged={merged.n_obs}")

    # Copy test_case.json (from train if available, else from test)
    for src_split in ["train", "test"]:
        src_json = os.path.join(SRC_DIR, model_name, src_split, benchmark_id, "test_case.json")
        if os.path.isfile(src_json):
            dst_json = os.path.join(out_dir, "test_case.json")
            shutil.copy2(src_json, dst_json)
            break

    return True


def main():
    models = sorted(os.listdir(SRC_DIR))
    print(f"Found {len(models)} models: {models}")
    print(f"Output directory: {DST_DIR}\n")

    total_benchmarks = 0
    for model_name in models:
        model_path = os.path.join(SRC_DIR, model_name)
        if not os.path.isdir(model_path):
            continue

        train_path = os.path.join(model_path, "train")
        if not os.path.isdir(train_path):
            print(f"WARNING: {model_name} has no train dir, skipping")
            continue

        benchmarks = sorted(os.listdir(train_path))
        print(f"\n{'='*60}")
        print(f"Processing: {model_name} ({len(benchmarks)} benchmarks)")
        print(f"{'='*60}")

        for bm in benchmarks:
            success = merge_benchmark(model_name, bm)
            if success:
                total_benchmarks += 1

    print(f"\n{'='*60}")
    print(f"Done! Merged {total_benchmarks} benchmarks across {len(models)} models.")
    print(f"Output: {DST_DIR}")

    if SKIPPED:
        print(f"\n{'='*60}")
        print(f"Skipped/errors ({len(SKIPPED)}):")
        for item, reason in SKIPPED:
            print(f"  - {item}: {reason}")

    # Save skipped log
    log_path = os.path.join(DST_DIR, "merge_skipped.json")
    with open(log_path, "w") as f:
        json.dump([{"item": item, "reason": reason} for item, reason in SKIPPED], f, indent=2)
    print(f"\nSkipped log saved to: {log_path}")


if __name__ == "__main__":
    main()
