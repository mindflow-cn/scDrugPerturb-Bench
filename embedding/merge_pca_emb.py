#!/usr/bin/env python3
"""
Merge train and test PCA embedding data.
Concatenates control.h5ad and ground_truth.h5ad across train/test splits,
and saves to /data0/redacted_result/emb_data/PCA/<benchmark_id>/
"""

import os
import json
import shutil
import sys
import warnings

import anndata
import scanpy as sc

warnings.filterwarnings("ignore", message="Observation names are not unique")
warnings.filterwarnings("ignore", message="Transforming to str index")

SRC_DIR = "/data0/redacted_result/emb_iid/PCA"
DST_DIR = "/data0/redacted_result/emb_data/PCA"

SKIPPED = []


def merge_benchmark(benchmark_id):
    """Merge train and test PCA embeddings for a given benchmark."""
    train_dir = os.path.join(SRC_DIR, "train", benchmark_id)
    test_dir = os.path.join(SRC_DIR, "test", benchmark_id)
    out_dir = os.path.join(DST_DIR, benchmark_id)

    for d in [train_dir, test_dir]:
        if not os.path.isdir(d):
            SKIPPED.append((benchmark_id, f"missing dir: {d}"))
            return False

    files_to_merge = ["control.h5ad", "ground_truth.h5ad"]

    for fname in files_to_merge:
        train_path = os.path.join(train_dir, fname)
        test_path = os.path.join(test_dir, fname)

        train_ok = os.path.isfile(train_path)
        test_ok = os.path.isfile(test_path)

        if not train_ok and not test_ok:
            SKIPPED.append((benchmark_id, f"both train and test missing {fname}"))
            return False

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
                SKIPPED.append((benchmark_id, f"corrupted train {fname}: {e}"))
                print(f"    [SKIP] corrupted train {fname}: {e}")

        if test_ok:
            try:
                adata = sc.read_h5ad(test_path)
                adata.obs_names_make_unique()
                adatas.append(adata)
                sources.append("test")
                n_cells.append(adata.n_obs)
            except Exception as e:
                SKIPPED.append((benchmark_id, f"corrupted test {fname}: {e}"))
                print(f"    [SKIP] corrupted test {fname}: {e}")

        if not adatas:
            print(f"    [SKIP] no valid data for {fname}, skipping benchmark")
            return False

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
        src_json = os.path.join(SRC_DIR, src_split, benchmark_id, "test_case.json")
        if os.path.isfile(src_json):
            dst_json = os.path.join(out_dir, "test_case.json")
            shutil.copy2(src_json, dst_json)
            break

    return True


def main():
    print(f"Source: {SRC_DIR}")
    print(f"Output: {DST_DIR}\n")

    train_path = os.path.join(SRC_DIR, "train")
    if not os.path.isdir(train_path):
        print(f"ERROR: train directory not found at {train_path}")
        sys.exit(1)

    benchmarks = sorted(os.listdir(train_path))
    print(f"Found {len(benchmarks)} benchmarks\n")

    total = 0
    for bm in benchmarks:
        success = merge_benchmark(bm)
        if success:
            total += 1

    print(f"\n{'='*60}")
    print(f"Done! Merged {total}/{len(benchmarks)} benchmarks.")
    print(f"Output: {DST_DIR}")

    if SKIPPED:
        print(f"\nSkipped/errors ({len(SKIPPED)}):")
        for item, reason in SKIPPED:
            print(f"  - {item}: {reason}")

    log_path = os.path.join(DST_DIR, "merge_skipped.json")
    os.makedirs(DST_DIR, exist_ok=True)
    with open(log_path, "w") as f:
        json.dump([{"item": item, "reason": reason} for item, reason in SKIPPED], f, indent=2)
    print(f"\nSkipped log saved to: {log_path}")


if __name__ == "__main__":
    main()
