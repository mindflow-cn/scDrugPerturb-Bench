#!/usr/bin/env python3
"""
Extract cell embeddings from h5ad single-cell data using Geneformer-V2-316M.

Processes all subdirectories under train/ and test/ to convert control.h5ad
and ground_truth.h5ad into cell embeddings stored as .h5ad files.

Usage:
    python gene_extract_embeddings.py
"""

import os

# MUST set CUDA_VISIBLE_DEVICES before any torch import
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

import sys
import json
import shutil
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import anndata
import scanpy as sc

# Add Geneformer to path
sys.path.insert(0, str(Path(__file__).parent))

from geneformer import TranscriptomeTokenizer, EmbExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ============================================================
# Configuration
# ============================================================
MODEL_DIR = "/data0/models/Geneformer/Geneformer-V2-316M"
TRAIN_DIR = Path("/data0/redacted_result/iid/train")
TEST_DIR = Path("/data0/redacted_result/iid/test")
OUTPUT_BASE = Path("/data0/redacted_result/emb_iid/Geneformer")

# scGPT embedding output uses a subset of obs columns
OBS_COLUMNS_TO_KEEP = ["cell_type", "orig.ident", "nCount_RNA", "nFeature_RNA", "percent.mt"]


# ============================================================
# Step 1: Preprocess h5ad for Geneformer tokenizer
# ============================================================
def preprocess_h5ad(adata_path: Path, control_adata: anndata.AnnData = None) -> anndata.AnnData:
    """
    Preprocess an h5ad file so it can be consumed by TranscriptomeTokenizer.

    Required by tokenizer:
      - .var['ensembl_id']: gene symbols or Ensembl IDs (mapped via ensembl_mapping_dict)
      - .obs['n_counts']: total read counts per cell
      - .obs['cell_barcode']: cell identifier for tracking through the pipeline

    For ground_truth.h5ad (empty .var), the var is copied from control_adata.
    """
    adata = sc.read_h5ad(adata_path)

    # Fix duplicate observation names (required by tokenizer's sum_ensembl_ids)
    if not adata.obs_names.is_unique:
        logger.info("  Making obs_names unique (duplicates found)")
        adata.obs_names_make_unique()

    # --- Copy var from control if empty (ground_truth case) ---
    if adata.var.shape[1] == 0 and control_adata is not None:
        logger.info("  .var is empty, copying from control")
        common_genes = list(adata.var.index)
        adata.var = control_adata.var.loc[common_genes]

    # --- Add ensembl_id column ---
    if "ensembl_id" not in adata.var.columns:
        if "gene_ids" in adata.var.columns:
            adata.var["ensembl_id"] = adata.var["gene_ids"].astype(str)
        else:
            adata.var["ensembl_id"] = [str(g) for g in adata.var.index]

    # --- Add n_counts column ---
    if "n_counts" not in adata.obs.columns:
        if "n_umi" in adata.obs.columns:
            adata.obs["n_counts"] = adata.obs["n_umi"].astype(int)
        elif "nCount_RNA" in adata.obs.columns:
            adata.obs["n_counts"] = adata.obs["nCount_RNA"].astype(int)
        else:
            if "counts" in adata.layers:
                total_counts = np.array(adata.layers["counts"].sum(axis=1)).flatten()
            else:
                total_counts = np.array(adata.X.sum(axis=1)).flatten()
            adata.obs["n_counts"] = total_counts.astype(int)

    # --- Add cell_barcode column to track cells through sorting ---
    adata.obs["cell_barcode"] = list(adata.obs.index)

    return adata


# ============================================================
# Step 2: Convert embedding CSV to h5ad
# ============================================================
def csv_to_h5ad(csv_path: Path, original_adata: anndata.AnnData, output_path: Path):
    """
    Read embedding CSV from EmbExtractor output and convert to h5ad format.

    The CSV has embedding dimensions as columns, plus a 'cell_barcode' column
    (added via emb_label) to map back to original cell identities.
    """
    df = pd.read_csv(csv_path, index_col=0)

    # Separate embedding columns from label columns
    if "cell_barcode" in df.columns:
        barcodes = df["cell_barcode"].values
        emb_cols = [c for c in df.columns if c != "cell_barcode"]
    else:
        barcodes = None
        emb_cols = list(df.columns)

    emb_matrix = df[emb_cols].values.astype(np.float32)
    n_cells, n_dims = emb_matrix.shape

    # Build obs from original adata, aligned by cell barcode
    obs_df = original_adata.obs.copy()

    if barcodes is not None:
        # Map barcodes back to original obs
        matched_barcodes = [b for b in barcodes if b in obs_df.index]
        if len(matched_barcodes) == len(barcodes):
            obs_matched = obs_df.loc[barcodes]
        else:
            logger.warning(
                f"  Only {len(matched_barcodes)}/{len(barcodes)} cell barcodes matched with original obs"
            )
            obs_matched = obs_df.loc[matched_barcodes] if matched_barcodes else obs_df.iloc[:n_cells]
            # Also subset embeddings
            if matched_barcodes:
                mask = [b in obs_df.index for b in barcodes]
                emb_matrix = emb_matrix[mask]
                barcodes = barcodes[mask]
    else:
        # No barcodes available, use sequential alignment
        obs_matched = obs_df.iloc[:n_cells]
        barcodes = obs_matched.index

    # Keep only specified obs columns
    cols_to_keep = [c for c in OBS_COLUMNS_TO_KEEP if c in obs_matched.columns]
    if cols_to_keep:
        obs_matched = obs_matched[cols_to_keep]

    # Create AnnData
    emb_adata = anndata.AnnData(X=emb_matrix, obs=obs_matched)
    emb_adata.obs.index = barcodes

    emb_adata.write_h5ad(output_path)
    logger.info(f"  Saved embeddings: {emb_adata.shape[0]} cells x {emb_adata.shape[1]} dims")


# ============================================================
# Step 3: Process a single h5ad file
# ============================================================
def process_h5ad(
    h5ad_path: Path,
    control_adata: anndata.AnnData,
    tk: TranscriptomeTokenizer,
    embex: EmbExtractor,
    output_path: Path,
    tmpdir: Path,
):
    """
    Tokenize an h5ad file, extract embeddings, and save as h5ad.
    """
    logger.info(f"Processing {h5ad_path.name}")

    # 1. Preprocess
    adata = preprocess_h5ad(h5ad_path, control_adata=control_adata)

    # 2. Save preprocessed h5ad to temp file
    temp_h5ad = tmpdir / "temp_preprocessed.h5ad"
    adata.write_h5ad(temp_h5ad)

    # 3. Tokenize
    logger.info("  Tokenizing...")
    tokenized_cells, cell_metadata, tokenized_counts = tk.tokenize_anndata(
        temp_h5ad, file_format="h5ad"
    )

    if len(tokenized_cells) == 0:
        logger.error(f"  No cells tokenized for {h5ad_path.name}! Skipping.")
        return None

    logger.info(f"  Tokenized {len(tokenized_cells)} cells")

    # 4. Create HuggingFace dataset and save to disk
    dataset = tk.create_dataset(tokenized_cells, cell_metadata, tokenized_counts)
    dataset_path = tmpdir / "temp.dataset"
    dataset.save_to_disk(str(dataset_path))

    # 5. Extract embeddings
    logger.info("  Extracting embeddings...")
    try:
        embs_df = embex.extract_embs(
            model_directory=MODEL_DIR,
            input_data_file=str(dataset_path),
            output_directory=str(tmpdir),
            output_prefix="temp_embs",
            output_torch_embs=False,
        )
    except Exception as e:
        logger.error(f"  Embedding extraction failed: {e}")
        import traceback
        traceback.print_exc()
        return None

    # 6. Convert CSV to h5ad
    csv_path = tmpdir / "temp_embs.csv"
    if csv_path.exists():
        csv_to_h5ad(csv_path, adata, output_path)
    else:
        logger.error(f"  Embedding CSV not found at {csv_path}")
        return None

    # 7. Cleanup intermediate files
    for f in tmpdir.glob("*"):
        if f.is_file():
            f.unlink()
        elif f.is_dir():
            shutil.rmtree(f, ignore_errors=True)

    return embs_df


# ============================================================
# Main
# ============================================================
def main():
    # Validate paths
    if not Path(MODEL_DIR).exists():
        logger.error(f"Model directory not found: {MODEL_DIR}")
        sys.exit(1)

    # Initialize tokenizer with cell_barcode tracking
    logger.info("Initializing TranscriptomeTokenizer (V2)...")
    tk = TranscriptomeTokenizer(
        custom_attr_name_dict={"cell_barcode": "cell_barcode"},
        nproc=1,       # nproc=1 avoids multiprocessing issues
        chunk_size=512,
        model_input_size=4096,
        special_token=True,
        collapse_gene_ids=True,
        use_h5ad_index=False,
        keep_counts=False,
        model_version="V2",
    )

    logger.info("Initializing EmbExtractor (Pretrained, cls mode)...")
    embex = EmbExtractor(
        model_type="Pretrained",
        num_classes=0,
        emb_mode="cls",
        cell_emb_style="mean_pool",
        filter_data=None,
        max_ncells=None,     # Process ALL cells
        emb_layer=-1,        # Second-to-last layer
        emb_label=["cell_barcode"],  # Track cell identity through sorting
        labels_to_plot=None,
        forward_batch_size=32,   # GPU 2 has 80GB free, ~60GB used at batch=32
        nproc=1,
        summary_stat=None,
        model_version="V2",
    )

    # Process train and test
    for split_name, data_dir in [("train", TRAIN_DIR), ("test", TEST_DIR)]:
        if not data_dir.exists():
            logger.warning(f"Data directory not found: {data_dir}, skipping.")
            continue

        subdirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing {split_name}: {len(subdirs)} subdirectories")
        logger.info(f"{'='*60}")

        for i, subdir in enumerate(subdirs):
            logger.info(f"\n[{i+1}/{len(subdirs)}] {subdir.name}")

            output_subdir = OUTPUT_BASE / split_name / subdir.name
            output_subdir.mkdir(parents=True, exist_ok=True)

            control_path = subdir / "control.h5ad"
            ground_truth_path = subdir / "ground_truth.h5ad"
            test_case_path = subdir / "test_case.json"

            if not control_path.exists():
                logger.warning(f"  control.h5ad not found, skipping {subdir.name}")
                continue

            try:
                control_adata = sc.read_h5ad(control_path)
            except Exception as e:
                logger.error(f"  Failed to read control.h5ad: {e}")
                continue

            with tempfile.TemporaryDirectory() as tmpdir:
                tmpdir_path = Path(tmpdir)

                # Skip control if already done
                ctrl_out = output_subdir / "control_embeddings.h5ad"
                gt_out = output_subdir / "ground_truth_embeddings.h5ad"

                # Process control
                if not ctrl_out.exists():
                    process_h5ad(
                        control_path,
                        control_adata=None,
                        tk=tk,
                        embex=embex,
                        output_path=ctrl_out,
                        tmpdir=tmpdir_path,
                    )
                else:
                    logger.info("  control_embeddings.h5ad already exists, skipping")

                # Process ground_truth
                if ground_truth_path.exists() and not gt_out.exists():
                    process_h5ad(
                        ground_truth_path,
                        control_adata=control_adata,
                        tk=tk,
                        embex=embex,
                        output_path=gt_out,
                        tmpdir=tmpdir_path,
                    )
                elif ground_truth_path.exists() and gt_out.exists():
                    logger.info("  ground_truth_embeddings.h5ad already exists, skipping")
                elif not ground_truth_path.exists():
                    logger.warning(f"  ground_truth.h5ad not found, skipping")

                # Copy test_case.json (always overwrite to ensure freshness)
                if test_case_path.exists():
                    shutil.copy2(test_case_path, output_subdir / "test_case.json")

    logger.info("\nDone! All embeddings extracted.")


if __name__ == "__main__":
    main()
