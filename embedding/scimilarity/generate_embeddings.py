#!/usr/bin/env python3
"""
Generate SCimilarity embeddings for drug perturbation data.

Uses the pretrained SCimilarity model to convert control.h5ad and ground_truth.h5ad
files into embedding data (control_emb.h5ad and ground_truth_emb.h5ad).

Usage:
    python scripts/generate_embeddings.py --model_path /data0/models/scimilarity/model_v1.1
"""

import argparse
import json
import os
import shutil
import sys
import time
import traceback

import anndata
import numpy as np
from scimilarity import CellEmbedding, utils


def _check_lognorm_status(adata: anndata.AnnData) -> str:
    """Determine if the AnnData X matrix is raw counts or already log-normalized.

    Returns 'has_counts_layer', 'is_lognormed', or 'is_raw_counts'.
    """
    if "counts" in adata.layers:
        return "has_counts_layer"

    # Sample non-zero values from X to check their nature
    if hasattr(adata.X, "data"):
        x_data = adata.X.data
    else:
        x_data = adata.X.ravel()

    if len(x_data) == 0:
        return "is_raw_counts"  # default assumption

    # Sample a few rows to check value distribution
    # (handles csr, csc, numpy, zarr-backed, etc.)
    n_rows_sample = min(200, adata.shape[0])
    row_indices = np.sort(
        np.random.default_rng(42).choice(adata.shape[0], size=n_rows_sample, replace=False)
    )
    if hasattr(adata.X, "toarray"):
        sample = adata.X[row_indices].toarray().ravel()
    else:
        sample = np.asarray(adata.X[row_indices]).ravel()

    # Separate zero and non-zero
    nonzero = sample[sample > 1e-8]
    if len(nonzero) == 0:
        return "is_raw_counts"  # all zeros, unlikely but default

    # Check if non-zero values are integer-like (raw counts) or
    # fractional (already log-normalized)
    rounded = np.round(nonzero)
    is_integer = np.isclose(nonzero, rounded, atol=1e-5)
    int_ratio = np.mean(is_integer)

    max_val = nonzero.max()

    if max_val < 20 and int_ratio < 0.3:
        # Values are small non-integers → already log1p(TP10K) transformed
        return "is_lognormed"
    else:
        # Values are larger integers → raw counts
        return "is_raw_counts"


def generate_embedding(
    adata: anndata.AnnData, ce: CellEmbedding
) -> tuple:
    """Align gene space, log-normalize counts (if needed), and generate embeddings.

    Handles three input scenarios:
    1. adata.layers['counts'] exists — normalize from it directly.
    2. X is already log-normalized (small non-integer values) — skip normalization.
    3. X contains raw counts without a counts layer — copy X to layers['counts'].
    """
    # Align gene space to model's gene order
    adata = utils.align_dataset(adata, ce.gene_order)

    # Determine how to handle log-normalization
    status = _check_lognorm_status(adata)
    if status == "has_counts_layer":
        adata = utils.lognorm_counts(adata)
    elif status == "is_raw_counts":
        # X contains raw counts directly; copy to layers for lognorm
        adata.layers["counts"] = adata.X.copy()
        adata = utils.lognorm_counts(adata)
    else:
        # Already log-normalized — use X as-is
        pass

    # Generate embeddings
    embeddings = ce.get_embeddings(adata.X)
    return embeddings, adata


def process_directory(
    input_dir: str,
    output_dir: str,
    ce: CellEmbedding,
    dir_name: str,
) -> bool:
    """Process a single data directory: generate embeddings for control and ground_truth."""
    try:
        control_path = os.path.join(input_dir, dir_name, "control.h5ad")
        ground_truth_path = os.path.join(input_dir, dir_name, "ground_truth.h5ad")
        test_case_path = os.path.join(input_dir, dir_name, "test_case.json")

        if not os.path.exists(control_path):
            print(f"  [WARN] control.h5ad not found in {dir_name}, skipping")
            return False
        if not os.path.exists(ground_truth_path):
            print(f"  [WARN] ground_truth.h5ad not found in {dir_name}, skipping")
            return False

        out_subdir = os.path.join(output_dir, dir_name)
        os.makedirs(out_subdir, exist_ok=True)

        # Process control
        print(f"    Loading control.h5ad...")
        ctrl = anndata.read_h5ad(control_path)
        print(f"    Generating control embeddings ({ctrl.shape[0]} cells)...")
        ctrl_emb, ctrl_aligned = generate_embedding(ctrl, ce)
        ctrl_aligned.obsm["X_scimilarity"] = ctrl_emb
        ctrl_out = os.path.join(out_subdir, "control_emb.h5ad")
        ctrl_aligned.write_h5ad(ctrl_out)
        print(f"    Saved control_emb.h5ad ({ctrl_emb.shape})")

        # Process ground_truth
        print(f"    Loading ground_truth.h5ad...")
        gt = anndata.read_h5ad(ground_truth_path)
        print(f"    Generating ground_truth embeddings ({gt.shape[0]} cells)...")
        gt_emb, gt_aligned = generate_embedding(gt, ce)
        gt_aligned.obsm["X_scimilarity"] = gt_emb
        gt_out = os.path.join(out_subdir, "ground_truth_emb.h5ad")
        gt_aligned.write_h5ad(gt_out)
        print(f"    Saved ground_truth_emb.h5ad ({gt_emb.shape})")

        # Copy test_case.json
        if os.path.exists(test_case_path):
            shutil.copy2(test_case_path, os.path.join(out_subdir, "test_case.json"))

        return True

    except Exception as e:
        print(f"  [ERROR] Processing {dir_name}: {e}")
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="Generate SCimilarity embeddings")
    parser.add_argument(
        "--model_path", type=str, required=True,
        help="Path to extracted model directory (e.g., /data0/models/scimilarity/model_v1.1)"
    )
    parser.add_argument(
        "--train_data", type=str,
        default="/data0/redacted_result/iid/train",
        help="Path to training data directory"
    )
    parser.add_argument(
        "--test_data", type=str,
        default="/data0/redacted_result/iid/test",
        help="Path to test data directory"
    )
    parser.add_argument(
        "--train_output", type=str,
        default="/data0/redacted_result/emb_iid/scimilarity/train",
        help="Output path for training embeddings"
    )
    parser.add_argument(
        "--test_output", type=str,
        default="/data0/redacted_result/emb_iid/scimilarity/test",
        help="Output path for test embeddings"
    )
    parser.add_argument(
        "--use_gpu", action="store_true", default=False,
        help="Use GPU for inference"
    )
    args = parser.parse_args()

    print(f"Loading model from {args.model_path}...")
    ce = CellEmbedding(model_path=args.model_path, use_gpu=args.use_gpu)
    print(f"Model loaded. n_genes={ce.n_genes}, latent_dim={ce.latent_dim}")

    for split_name, input_base, output_base in [
        ("train", args.train_data, args.train_output),
        ("test", args.test_data, args.test_output),
    ]:
        if not os.path.exists(input_base):
            print(f"[WARN] {input_base} does not exist, skipping {split_name}")
            continue

        dirs = sorted(os.listdir(input_base))
        print(f"\n{'='*60}")
        print(f"Processing {split_name} set: {len(dirs)} directories")
        print(f"  Input:  {input_base}")
        print(f"  Output: {output_base}")
        print(f"{'='*60}")

        os.makedirs(output_base, exist_ok=True)

        success = 0
        failed = 0
        for i, d in enumerate(dirs):
            d_path = os.path.join(input_base, d)
            if not os.path.isdir(d_path):
                continue
            print(f"\n[{i+1}/{len(dirs)}] {d}")
            start_t = time.time()
            if process_directory(input_base, output_base, ce, d):
                success += 1
            else:
                failed += 1
            elapsed = time.time() - start_t
            print(f"    Time: {elapsed:.1f}s")

        print(f"\n{split_name} complete: {success} succeeded, {failed} failed")

    print("\nAll done!")


if __name__ == "__main__":
    main()
