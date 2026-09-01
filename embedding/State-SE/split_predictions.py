#!/usr/bin/env python3
"""
Post-process state tx predict output into per-benchmark prediction.h5ad files.

state tx predict produces a single adata_pred.h5ad with all test cells and 20220 union genes.
This script splits it by benchmark, subsets to each benchmark's original genes,
and saves per-benchmark prediction.h5ad with proper obs columns (orig.ident, cell_type).
"""

import os, sys, numpy as np, anndata as ad, pandas as pd
from scipy import sparse

# Paths
PRED_ADATA = sys.argv[1] if len(sys.argv) > 1 else None
GT_TEST_DIR = "/data0/redacted_result/iid/test"  # original ground truth per benchmark
OUTPUT_BASE = "/data1/redacted/predict_emb_iid/scFoundation/state/predict/v1"

# Which obs column in combined data corresponds to the perturbation identity
PERT_IDENTITY_COL = "drug"  # maps to orig.ident in ground_truth


def get_benchmark_genes(benchmark_id):
    """Get the original gene list for a benchmark from its ground_truth.h5ad."""
    gt_path = os.path.join(GT_TEST_DIR, benchmark_id, "ground_truth.h5ad")
    if not os.path.exists(gt_path):
        return None
    gt = ad.read_h5ad(gt_path)
    return list(gt.var_names)


def main():
    if PRED_ADATA is None:
        # Try default location
        pred_path = "/data1/redacted/state_output/state_emb_scfoun_iid_v1/eval_last.ckpt/adata_pred.h5ad"
        if not os.path.exists(pred_path):
            print(f"Usage: {sys.argv[0]} <prediction.h5ad>")
            print(f"Default path not found: {pred_path}")
            sys.exit(1)
    else:
        pred_path = PRED_ADATA

    print(f"Loading predictions from {pred_path}...")
    pred_all = ad.read_h5ad(pred_path)
    print(f"  Shape: {pred_all.shape}")
    print(f"  obs columns: {list(pred_all.obs.columns)}")

    # Determine how to identify benchmarks
    # In state tx predict output, dataset info may be in 'dataset_name' or sample_id
    if "dataset_name" in pred_all.obs.columns:
        benchmark_col = "dataset_name"
    else:
        # Fall back to sample_id parsing
        benchmark_col = "sample_id"

    # Get unique benchmarks
    benchmarks = pred_all.obs[benchmark_col].unique()
    print(f"Found {len(benchmarks)} unique benchmarks/datasets")
    for b in sorted(benchmarks)[:5]:
        print(f"  {b}")

    # Process each benchmark
    for benchmark in sorted(benchmarks):
        # Extract benchmark ID from dataset name like "32094658_01_test" -> "32094658_01"
        bid = str(benchmark).replace("_test", "").replace("_train", "")
        print(f"\nProcessing benchmark: {bid}")

        # Get original genes for this benchmark
        orig_genes = get_benchmark_genes(bid)
        if orig_genes is None:
            print(f"  WARNING: No ground truth found for {bid}, skipping")
            continue

        # Get cells for this benchmark
        mask = pred_all.obs[benchmark_col] == benchmark
        if mask.sum() == 0:
            # Try fuzzy match
            mask = pred_all.obs[benchmark_col].astype(str).str.startswith(bid)
        n_cells = mask.sum()
        print(f"  Cells: {n_cells}, Original genes: {len(orig_genes)}")

        if n_cells == 0:
            print(f"  WARNING: No cells found, skipping")
            continue

        # Subset cells
        adata_bm = pred_all[mask].copy()

        # Subset genes: intersect predicted genes with benchmark's original genes
        pred_genes = list(adata_bm.var_names)
        pred_gene_set = set(pred_genes)
        orig_gene_set = set(orig_genes)
        common_genes = [g for g in orig_genes if g in pred_gene_set]
        print(f"  Common genes: {len(common_genes)}/{len(orig_genes)}")

        if len(common_genes) < len(orig_genes) * 0.5:
            print(f"  WARNING: Too few common genes, result may be poor")

        # Subset to common genes in the order of original benchmark
        gene_indices = [pred_genes.index(g) for g in common_genes if g in pred_gene_set]

        # Extract X for these genes
        if sparse.issparse(adata_bm.X):
            x_subset = adata_bm.X[:, gene_indices].toarray()
        else:
            x_subset = adata_bm.X[:, gene_indices]

        # Create var with original gene names
        var = pd.DataFrame(index=common_genes)
        var['gene_names'] = common_genes

        # Create obs with required columns: orig.ident and cell_type
        obs = pd.DataFrame(index=adata_bm.obs.index)
        obs["cell_type"] = adata_bm.obs["cell_type"].values

        # Map drug/pert column to orig.ident
        if PERT_IDENTITY_COL in adata_bm.obs.columns:
            obs["orig.ident"] = adata_bm.obs[PERT_IDENTITY_COL].values
        elif "pert_name" in adata_bm.obs.columns:
            obs["orig.ident"] = adata_bm.obs["pert_name"].values
        else:
            obs["orig.ident"] = "unknown"

        # Create prediction AnnData
        pred_out = ad.AnnData(X=x_subset, obs=obs, var=var)

        # Save
        out_dir = os.path.join(OUTPUT_BASE, bid)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "prediction.h5ad")
        pred_out.write_h5ad(out_path)
        print(f"  Saved: {out_path} ({pred_out.shape})")

    print(f"\nDone! Predictions saved to {OUTPUT_BASE}")


if __name__ == "__main__":
    main()
