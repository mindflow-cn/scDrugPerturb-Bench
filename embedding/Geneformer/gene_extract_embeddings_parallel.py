#!/usr/bin/env python3
"""
Multi-GPU parallel embedding extraction using Geneformer-V2-316M.

Distributes work across multiple GPUs. Each GPU processes a subset of directories.
Run: python gene_extract_embeddings_parallel.py
"""

import os
import sys
import json
import shutil
import logging
import tempfile
from pathlib import Path
from functools import partial
import multiprocessing
from multiprocessing import Process

# Use spawn to avoid CUDA fork issues
multiprocessing.set_start_method("spawn", force=True)

import numpy as np
import pandas as pd
import anndata
import scanpy as sc

sys.path.insert(0, str(Path(__file__).parent))

MODEL_DIR = "/data0/models/Geneformer/Geneformer-V2-316M"
TRAIN_DIR = Path("/data0/redacted_result/iid/train")
TEST_DIR = Path("/data0/redacted_result/iid/test")
OUTPUT_BASE = Path("/data0/redacted_result/emb_iid/Geneformer")
GPU_IDS = [1, 2, 3]           # Available GPUs
BATCH_SIZE = 32                # Forward batch size per GPU
OBS_COLUMNS = ["cell_type", "orig.ident", "nCount_RNA", "nFeature_RNA", "percent.mt"]


def preprocess_h5ad(adata_path, control_adata=None):
    adata = sc.read_h5ad(adata_path)
    if not adata.obs_names.is_unique:
        adata.obs_names_make_unique()
    if adata.var.shape[1] == 0 and control_adata is not None:
        common_genes = list(adata.var.index)
        adata.var = control_adata.var.loc[common_genes]
    if "ensembl_id" not in adata.var.columns:
        if "gene_ids" in adata.var.columns:
            adata.var["ensembl_id"] = adata.var["gene_ids"].astype(str)
        else:
            adata.var["ensembl_id"] = [str(g) for g in adata.var.index]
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
    adata.obs["cell_barcode"] = list(adata.obs.index)
    return adata


def csv_to_h5ad(csv_path, original_adata, output_path):
    df = pd.read_csv(csv_path, index_col=0)
    if "cell_barcode" in df.columns:
        barcodes = df["cell_barcode"].values
        emb_cols = [c for c in df.columns if c != "cell_barcode"]
    else:
        barcodes = None
        emb_cols = list(df.columns)
    emb_matrix = df[emb_cols].values.astype(np.float32)
    obs_df = original_adata.obs.copy()
    if barcodes is not None:
        matched = [b for b in barcodes if b in obs_df.index]
        if len(matched) == len(barcodes):
            obs_matched = obs_df.loc[barcodes]
        else:
            mask = [b in obs_df.index for b in barcodes]
            emb_matrix = emb_matrix[mask]
            barcodes = barcodes[mask]
            obs_matched = obs_df.loc[barcodes] if matched else obs_df.iloc[:len(barcodes)]
    else:
        obs_matched = obs_df.iloc[:emb_matrix.shape[0]]
        barcodes = obs_matched.index
    cols = [c for c in OBS_COLUMNS if c in obs_matched.columns]
    if cols:
        obs_matched = obs_matched[cols]
    emb_adata = anndata.AnnData(X=emb_matrix, obs=obs_matched)
    emb_adata.obs.index = barcodes
    emb_adata.write_h5ad(output_path)


def process_h5ad(h5ad_path, control_adata, tk, embex, output_path, tmpdir):
    logger = logging.getLogger("geneformer")
    fname = h5ad_path.name
    logger.info(f"  [{os.environ.get('CUDA_VISIBLE_DEVICES','?')}] Processing {fname}")
    adata = preprocess_h5ad(h5ad_path, control_adata=control_adata)
    temp_h5ad = tmpdir / f"temp_{fname}"
    adata.write_h5ad(temp_h5ad)
    logger.info(f"  [{os.environ.get('CUDA_VISIBLE_DEVICES','?')}] Tokenizing {fname}...")
    tc, cm, tc2 = tk.tokenize_anndata(temp_h5ad, file_format="h5ad")
    if len(tc) == 0:
        logger.error(f"  No cells tokenized for {fname}!")
        return
    logger.info(f"  [{os.environ.get('CUDA_VISIBLE_DEVICES','?')}] Tokenized {len(tc)} cells")
    ds = tk.create_dataset(tc, cm, tc2)
    ds_path = tmpdir / "temp.dataset"
    ds.save_to_disk(str(ds_path))
    logger.info(f"  [{os.environ.get('CUDA_VISIBLE_DEVICES','?')}] Extracting {fname}...")
    embs_df = embex.extract_embs(
        model_directory=MODEL_DIR,
        input_data_file=str(ds_path),
        output_directory=str(tmpdir),
        output_prefix="temp_embs",
        output_torch_embs=False,
    )
    csv_path = tmpdir / "temp_embs.csv"
    if csv_path.exists():
        csv_to_h5ad(csv_path, adata, output_path)
        logger.info(f"  [{os.environ.get('CUDA_VISIBLE_DEVICES','?')}] Saved {fname}: {adata.shape[0]} cells x 1152 dims")
    # cleanup
    for f in tmpdir.glob("*"):
        if f.is_file():
            f.unlink()
        elif f.is_dir():
            shutil.rmtree(f, ignore_errors=True)


def process_subdir(subdir, output_subdir, tk, embex):
    """Process a single subdirectory (control + ground_truth)."""
    logger = logging.getLogger("geneformer")
    control_path = subdir / "control.h5ad"
    gt_path = subdir / "ground_truth.h5ad"
    test_case_path = subdir / "test_case.json"

    if not control_path.exists():
        logger.warning(f"  control.h5ad not found in {subdir.name}, skipping")
        return

    output_subdir.mkdir(parents=True, exist_ok=True)
    ctrl_out = output_subdir / "control_embeddings.h5ad"
    gt_out = output_subdir / "ground_truth_embeddings.h5ad"

    try:
        control_adata = sc.read_h5ad(control_path)
    except Exception as e:
        logger.error(f"  Failed to read control.h5ad: {e}")
        return

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)

        if not ctrl_out.exists():
            process_h5ad(control_path, None, tk, embex, ctrl_out, tmpdir)
        else:
            logger.info(f"  [{os.environ.get('CUDA_VISIBLE_DEVICES','?')}] control exists, skip")

        if gt_path.exists() and not gt_out.exists():
            process_h5ad(gt_path, control_adata, tk, embex, gt_out, tmpdir)
        elif gt_path.exists() and gt_out.exists():
            logger.info(f"  [{os.environ.get('CUDA_VISIBLE_DEVICES','?')}] ground_truth exists, skip")
        elif not gt_path.exists():
            logger.warning(f"  ground_truth.h5ad not found, skip")

    # copy test_case.json
    if test_case_path.exists():
        shutil.copy2(test_case_path, output_subdir / "test_case.json")


def worker(gpu_id, directories, split_name):
    """Worker process for a single GPU."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # Must import after setting CUDA_VISIBLE_DEVICES
    from geneformer import TranscriptomeTokenizer, EmbExtractor

    logger = logging.getLogger("geneformer")

    tk = TranscriptomeTokenizer(
        custom_attr_name_dict={"cell_barcode": "cell_barcode"},
        nproc=1, chunk_size=512, model_input_size=4096,
        special_token=True, collapse_gene_ids=True, model_version="V2",
    )
    embex = EmbExtractor(
        model_type="Pretrained", num_classes=0, emb_mode="cls",
        cell_emb_style="mean_pool", filter_data=None, max_ncells=None,
        emb_layer=-1, emb_label=["cell_barcode"],
        forward_batch_size=BATCH_SIZE, nproc=1,
        summary_stat=None, model_version="V2",
    )

    total = len(directories)
    for i, (subdir, output_subdir) in enumerate(directories):
        logger.info(f"[GPU {gpu_id}] [{split_name} {i+1}/{total}] {subdir.name}")
        process_subdir(subdir, output_subdir, tk, embex)
    logger.info(f"[GPU {gpu_id}] Done with {split_name} ({total} dirs)")


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("geneformer")

    if not Path(MODEL_DIR).exists():
        logger.error(f"Model directory not found: {MODEL_DIR}")
        sys.exit(1)

    for split_name, data_dir in [("train", TRAIN_DIR), ("test", TEST_DIR)]:
        if not data_dir.exists():
            continue

        all_subdirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
        n_gpus = len(GPU_IDS)
        chunk_size = max(1, len(all_subdirs) // n_gpus)

        # Assign directories to GPUs
        gpu_assignments = []
        for gpu_idx, gpu_id in enumerate(GPU_IDS):
            start = gpu_idx * chunk_size
            end = start + chunk_size if gpu_idx < n_gpus - 1 else len(all_subdirs)
            dirs = [(d, OUTPUT_BASE / split_name / d.name) for d in all_subdirs[start:end]]
            gpu_assignments.append((gpu_id, dirs, split_name))
            logger.info(f"GPU {gpu_id}: {len(dirs)} directories ({split_name})")

        logger.info(f"Spawning {n_gpus} workers...")
        processes = []
        for gpu_id, dirs, sn in gpu_assignments:
            p = Process(target=worker, args=(gpu_id, dirs, sn))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

    logger.info("All done!")


if __name__ == "__main__":
    main()
