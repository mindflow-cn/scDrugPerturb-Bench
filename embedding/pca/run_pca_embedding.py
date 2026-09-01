#!/usr/bin/env python3
"""
Pretrained PCA Embedding Generation

For each case (subdirectory) in the train/test datasets:
1. Load control.h5ad and ground_truth.h5ad
2. Find HVGs using scanpy on the control data
3. Align gene order between control and ground_truth, subset to HVGs
4. Fit PCA (top 50 PCs) on the HVG-subsetted control data
5. Project both control and ground_truth onto these PCs
6. Save embeddings as h5ad files with preserved .obs metadata
"""

import os
import sys
import json
import shutil
import logging
import warnings
from pathlib import Path

import numpy as np
import anndata as ad
import scanpy as sc
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

# -------- Config --------
INPUT_BASE = "/data0/redacted_result/iid"
OUTPUT_BASE = "/data0/redacted_result/emb_iid/PCA"
N_PCS = 50
HVG_FLAVOR = "seurat_v3"  # scanpy HVG selection method
HVG_MIN_MEAN = 0.0125
HVG_MAX_MEAN = 3
HVG_MIN_DISP = 0.5

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def setup_output_dirs(case_id: str, split: str) -> Path:
    """Create output directory for a case."""
    out_dir = Path(OUTPUT_BASE) / split / case_id
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def align_genes(adata: ad.AnnData, target_gene_order: np.ndarray) -> ad.AnnData:
    """
    Reorder genes in adata to match target_gene_order.
    Both must contain the same set of genes.
    """
    if list(adata.var_names) == list(target_gene_order):
        return adata
    # Reindex to match target order
    adata_aligned = adata[:, target_gene_order].copy()
    return adata_aligned


def find_hvgs(adata: ad.AnnData, n_top_genes: int = None) -> np.ndarray:
    """
    Find highly variable genes using scanpy.
    Returns boolean mask of HVGs.
    """
    # Normalize and log-transform for HVG detection
    adata_norm = adata.copy()
    sc.pp.normalize_total(adata_norm, target_sum=1e4)
    sc.pp.log1p(adata_norm)

    # Find HVGs
    sc.pp.highly_variable_genes(
        adata_norm,
        flavor=HVG_FLAVOR,
        n_top_genes=n_top_genes,
        min_mean=HVG_MIN_MEAN,
        max_mean=HVG_MAX_MEAN,
        min_disp=HVG_MIN_DISP,
    )

    hvg_mask = adata_norm.var["highly_variable"]
    n_hvgs = hvg_mask.sum()
    logger.info(f"  Found {n_hvgs} HVGs out of {adata.shape[1]} genes")

    if n_hvgs < N_PCS:
        logger.warning(
            f"  Only {n_hvgs} HVGs found (< {N_PCS} PCs requested). "
            f"Adjusting n_pcs to {n_hvgs}."
        )

    return hvg_mask.values


def fit_pca_on_control(
    ctrl_hvg: ad.AnnData, n_pcs: int
) -> tuple[PCA, np.ndarray, np.ndarray]:
    """
    Fit PCA on HVG-subsetted control data.
    Returns: (fitted PCA model, control embedding, explained_variance_ratio)
    """
    # Use raw counts, log-normalize first
    X = ctrl_hvg.X
    if hasattr(X, "toarray"):
        X = X.toarray()

    # Log-normalize
    X_norm = np.log1p(X)

    # Fit PCA
    actual_n_pcs = min(n_pcs, min(X_norm.shape) - 1)
    if actual_n_pcs < n_pcs:
        logger.warning(f"  Reducing n_pcs from {n_pcs} to {actual_n_pcs}")

    pca = PCA(n_components=actual_n_pcs, random_state=42)
    ctrl_emb = pca.fit_transform(X_norm)

    logger.info(
        f"  PCA fitted: {actual_n_pcs} PCs, "
        f"explained variance ratio sum: {pca.explained_variance_ratio_.sum():.4f}"
    )

    return pca, ctrl_emb, pca.explained_variance_ratio_


def project_ground_truth(
    gt_hvg: ad.AnnData, pca: PCA
) -> np.ndarray:
    """Project HVG-subsetted ground truth data onto fitted PCA."""
    X = gt_hvg.X
    if hasattr(X, "toarray"):
        X = X.toarray()

    X_norm = np.log1p(X)
    gt_emb = pca.transform(X_norm)
    return gt_emb


def create_embedding_anndata(
    embedding: np.ndarray,
    original_adata: ad.AnnData,
    explained_variance_ratio: np.ndarray = None,
) -> ad.AnnData:
    """
    Create an AnnData object for the embedding.
    - .X = embedding matrix (n_cells × n_pcs)
    - .obs = preserved cell metadata from original
    - .var = PC dimension info
    """
    n_pcs = embedding.shape[1]
    pc_names = [f"PC{i+1}" for i in range(n_pcs)]

    var_dict = {"pc_name": pc_names}
    if explained_variance_ratio is not None:
        var_dict["explained_variance_ratio"] = explained_variance_ratio[:n_pcs]

    emb_adata = ad.AnnData(
        X=embedding,
        obs=original_adata.obs.copy(),
        var=var_dict,
    )
    emb_adata.var_names = pc_names
    emb_adata.uns["embedding_type"] = "PCA"
    emb_adata.uns["n_pcs"] = n_pcs

    return emb_adata


def process_case(case_dir: Path, split: str) -> bool:
    """
    Process a single case directory:
    1. Load data
    2. Find HVGs on control
    3. Align and subset genes
    4. Fit PCA on control
    5. Project both datasets
    6. Save embeddings
    """
    case_id = case_dir.name
    logger.info(f"Processing [{split}] {case_id}")

    ctrl_path = case_dir / "control.h5ad"
    gt_path = case_dir / "ground_truth.h5ad"
    json_path = case_dir / "test_case.json"

    if not ctrl_path.exists():
        logger.error(f"  Missing control.h5ad in {case_dir}")
        return False
    if not gt_path.exists():
        logger.error(f"  Missing ground_truth.h5ad in {case_dir}")
        return False
    if not json_path.exists():
        logger.error(f"  Missing test_case.json in {case_dir}")
        return False

    try:
        # -------- Load data --------
        ctrl = ad.read_h5ad(ctrl_path)
        gt = ad.read_h5ad(gt_path)

        logger.info(f"  Control: {ctrl.shape[0]} cells × {ctrl.shape[1]} genes")
        logger.info(f"  Ground Truth: {gt.shape[0]} cells × {gt.shape[1]} genes")

        # -------- Find HVGs on control --------
        hvg_mask = find_hvgs(ctrl)
        hvg_genes = ctrl.var_names[hvg_mask].values
        n_hvgs = len(hvg_genes)

        if n_hvgs == 0:
            logger.error("  No HVGs found, skipping.")
            return False

        # -------- Align genes & subset to HVGs --------
        # Align ground_truth gene order to control
        gt_aligned = align_genes(gt, ctrl.var_names.values)

        # Subset both to HVGs
        ctrl_hvg = ctrl[:, hvg_mask].copy()
        gt_hvg = gt_aligned[:, hvg_mask].copy()

        logger.info(f"  Subsetted to {n_hvgs} HVGs")

        # -------- Fit PCA on control --------
        actual_n_pcs = min(N_PCS, min(ctrl_hvg.shape) - 1, n_hvgs)
        if actual_n_pcs < 1:
            logger.error("  Not enough data for PCA")
            return False

        pca, ctrl_emb, evr = fit_pca_on_control(ctrl_hvg, actual_n_pcs)

        # -------- Project ground truth --------
        gt_emb = project_ground_truth(gt_hvg, pca)

        logger.info(
            f"  Embeddings: control {ctrl_emb.shape}, ground_truth {gt_emb.shape}"
        )

        # -------- Save embeddings --------
        out_dir = setup_output_dirs(case_id, split)

        ctrl_emb_adata = create_embedding_anndata(ctrl_emb, ctrl, evr)
        gt_emb_adata = create_embedding_anndata(gt_emb, gt, evr)

        ctrl_emb_adata.write_h5ad(out_dir / "control.h5ad")
        gt_emb_adata.write_h5ad(out_dir / "ground_truth.h5ad")

        # Copy test_case.json
        shutil.copy2(json_path, out_dir / "test_case.json")

        logger.info(f"  Saved to {out_dir}")
        return True

    except Exception as e:
        logger.error(f"  Error processing {case_id}: {e}", exc_info=True)
        return False


def main():
    splits = ["train", "test"]

    for split in splits:
        input_split_dir = Path(INPUT_BASE) / split
        if not input_split_dir.exists():
            logger.error(f"Input directory not found: {input_split_dir}")
            continue

        case_dirs = sorted(
            [d for d in input_split_dir.iterdir() if d.is_dir()]
        )
        logger.info(
            f"\n{'='*60}\n"
            f"Processing {len(case_dirs)} cases from [{split}] split\n"
            f"{'='*60}"
        )

        n_success = 0
        n_fail = 0

        for case_dir in case_dirs:
            success = process_case(case_dir, split)
            if success:
                n_success += 1
            else:
                n_fail += 1

        logger.info(
            f"\n[{split}] Complete: {n_success} succeeded, {n_fail} failed\n"
        )

    logger.info("All done!")


if __name__ == "__main__":
    main()
