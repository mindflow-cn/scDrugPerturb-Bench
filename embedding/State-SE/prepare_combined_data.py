#!/usr/bin/env python3
"""Prepare combined h5ad files for ST model training.

Combines scFoundation embeddings (in X) and gene expression data (in X) into unified
h5ad files where:
- X = gene expression (19304 genes) from original data
- obsm["X_scFoundation"] = scFoundation embeddings (3072-dim)
- obs["drug"] = perturbation identifier ("C" for control, dose/time for treated)
- obs["cell_type"] = cell type
- obs["sample_id"] = batch identifier
"""

import os
import json
import anndata as ad
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy import sparse

# Paths
ORIG_TRAIN_DIR = "/data0/redacted_result/iid/train"
ORIG_TEST_DIR = "/data0/redacted_result/iid/test"
EMB_TRAIN_DIR = "/data0/redacted_result/emb_iid/scFoundation/train"
EMB_TEST_DIR = "/data0/redacted_result/emb_iid/scFoundation/test"

OUTPUT_TRAIN_DIR = "/data1/redacted/combined_iid/scFoundation/train"
OUTPUT_TEST_DIR = "/data1/redacted/combined_iid/scFoundation/test"


def prepare_combined_data(orig_dir, emb_dir, output_dir, split_name):
    """Prepare combined h5ad files for a given data split."""
    os.makedirs(output_dir, exist_ok=True)

    benchmark_ids = sorted(os.listdir(orig_dir))
    print(f"Processing {len(benchmark_ids)} benchmarks for {split_name}...")

    for bid in tqdm(benchmark_ids, desc=f"Preparing {split_name}"):
        output_path = os.path.join(output_dir, f"{bid}.h5ad")

        # Skip if output already exists
        if os.path.exists(output_path):
            continue

        orig_path = os.path.join(orig_dir, bid)
        emb_path = os.path.join(emb_dir, bid)

        # Check required files
        orig_ctrl_path = os.path.join(orig_path, "control.h5ad")
        orig_gt_path = os.path.join(orig_path, "ground_truth.h5ad")
        emb_ctrl_path = os.path.join(emb_path, "control.h5ad")
        emb_gt_path = os.path.join(emb_path, "ground_truth.h5ad")
        test_case_path = os.path.join(orig_path, "test_case.json")

        if not all(os.path.exists(p) for p in [orig_ctrl_path, orig_gt_path,
                                                  emb_ctrl_path, emb_gt_path,
                                                  test_case_path]):
            print(f"  Skipping {bid}: missing files")
            continue

        # Load data
        orig_ctrl = ad.read_h5ad(orig_ctrl_path)
        orig_gt = ad.read_h5ad(orig_gt_path)
        emb_ctrl = ad.read_h5ad(emb_ctrl_path)
        emb_gt = ad.read_h5ad(emb_gt_path)

        with open(test_case_path) as f:
            test_case = json.load(f)

        # Get control label from test_case
        control_label = test_case["test_cases"][0].get("control", "C")

        # Ensure cell orders match
        assert orig_ctrl.n_obs == emb_ctrl.n_obs
        assert orig_gt.n_obs == emb_gt.n_obs

        # Reorder GT genes to match control gene order
        if list(orig_ctrl.var_names) != list(orig_gt.var_names):
            orig_gt = orig_gt[:, orig_ctrl.var_names]

        # Build new obs DataFrame for combined data
        # Control cells
        n_ctrl = orig_ctrl.n_obs
        ctrl_obs = pd.DataFrame(index=orig_ctrl.obs_names)
        ctrl_obs["drug"] = control_label  # "C" for control
        ctrl_obs["cell_type"] = orig_ctrl.obs["cell_type"].astype(str).values
        ctrl_obs["sample_id"] = orig_ctrl.obs.get("sample_id", pd.Series([f"{bid}_ctrl"] * n_ctrl, index=orig_ctrl.obs_names)).astype(str).values
        ctrl_obs["condition"] = "control"

        # Treated cells
        n_gt = orig_gt.n_obs
        gt_obs = pd.DataFrame(index=orig_gt.obs_names)
        gt_obs["drug"] = orig_gt.obs["orig.ident"].astype(str).values
        gt_obs["cell_type"] = orig_gt.obs["cell_type"].astype(str).values
        gt_obs["sample_id"] = orig_gt.obs.get("sample_id", orig_gt.obs.get("batch", pd.Series([f"{bid}_treated"] * n_gt, index=orig_gt.obs_names))).astype(str).values
        gt_obs["condition"] = "treated"

        # Combine obs
        combined_obs = pd.concat([ctrl_obs, gt_obs])

        # Combine X (gene expression)
        # Ensure X is sparse CSR for efficiency
        if sparse.issparse(orig_ctrl.X):
            ctrl_X = orig_ctrl.X.tocsr()
        else:
            ctrl_X = sparse.csr_matrix(orig_ctrl.X)
        if sparse.issparse(orig_gt.X):
            gt_X = orig_gt.X.tocsr()
        else:
            gt_X = sparse.csr_matrix(orig_gt.X)

        combined_X = sparse.vstack([ctrl_X, gt_X])

        # Combine embeddings for obsm
        emb_ctrl_X = emb_ctrl.X.toarray() if hasattr(emb_ctrl.X, 'toarray') else np.asarray(emb_ctrl.X)
        emb_gt_X = emb_gt.X.toarray() if hasattr(emb_gt.X, 'toarray') else np.asarray(emb_gt.X)
        combined_emb = np.concatenate([emb_ctrl_X, emb_gt_X], axis=0).astype(np.float32)

        # Create combined AnnData
        combined = ad.AnnData(
            X=combined_X,
            obs=combined_obs,
            var=orig_ctrl.var,
        )
        # Make obs names unique (some benchmarks have duplicate cell barcodes
        # between control and treated groups)
        if not combined.obs_names.is_unique:
            combined.obs_names_make_unique()
        combined.obsm["X_scFoundation"] = combined_emb

        # Save
        combined.write_h5ad(output_path)

    print(f"Done: {len(benchmark_ids)} files in {output_dir}")


if __name__ == "__main__":
    print("=" * 60)
    print("Preparing combined h5ad files for ST model training")
    print("=" * 60)

    prepare_combined_data(ORIG_TRAIN_DIR, EMB_TRAIN_DIR, OUTPUT_TRAIN_DIR, "train")
    prepare_combined_data(ORIG_TEST_DIR, EMB_TEST_DIR, OUTPUT_TEST_DIR, "test")

    print("\nAll done!")
