#!/usr/bin/env python3
"""
Single-GPU worker for embedding extraction — HIGH BATCH SIZE version.
For GPUs with abundant memory (e.g., 80GB A100 with >50GB free).
Usage: python gene_worker_fast.py <GPU_ID> <DIRS_FILE> <SPLIT_NAME>

DIRS_FILE contains one subdirectory name per line.
"""
import os
import sys
import shutil
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import anndata
import scanpy as sc

sys.path.insert(0, str(Path(__file__).parent))

MODEL_DIR = "/data0/models/Geneformer/Geneformer-V2-316M"
DATA_BASE = Path("/data0/redacted_result/iid")
OUTPUT_BASE = Path("/data0/redacted_result/emb_iid/Geneformer")
BATCH_SIZE = 64                # ⬆ 2× larger batch → ~2× faster extraction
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


def main():
    gpu_id = sys.argv[1]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    dirs_file = Path(sys.argv[2])
    split_name = sys.argv[3]

    # Import after CUDA_VISIBLE_DEVICES
    from geneformer import TranscriptomeTokenizer, EmbExtractor

    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s [GPU{gpu_id}⚡] [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger("geneformer")

    data_dir = DATA_BASE / split_name
    output_dir = OUTPUT_BASE / split_name

    dirnames = [line.strip() for line in dirs_file.read_text().splitlines() if line.strip()]
    dirs = [(data_dir / d, output_dir / d) for d in dirnames]

    logger.info(f"Starting FAST worker BATCH={BATCH_SIZE} for {split_name}: {len(dirs)} directories")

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

    for i, (subdir, output_subdir) in enumerate(dirs):
        logger.info(f"[{i+1}/{len(dirs)}] {subdir.name}")

        control_path = subdir / "control.h5ad"
        gt_path = subdir / "ground_truth.h5ad"
        test_case_path = subdir / "test_case.json"

        if not control_path.exists():
            logger.warning(f"  control.h5ad not found, skipping")
            continue

        output_subdir.mkdir(parents=True, exist_ok=True)
        ctrl_out = output_subdir / "control_embeddings.h5ad"
        gt_out = output_subdir / "ground_truth_embeddings.h5ad"

        try:
            control_adata = sc.read_h5ad(control_path)
        except Exception as e:
            logger.error(f"  Failed to read control.h5ad: {e}")
            continue

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # Process control
            if not ctrl_out.exists():
                fname = control_path.name
                logger.info(f"  Processing {fname}")
                adata = preprocess_h5ad(control_path)
                temp_h5ad = td_path / "temp.h5ad"
                adata.write_h5ad(temp_h5ad)
                logger.info(f"  Tokenizing {fname}...")
                tc, cm, tc2 = tk.tokenize_anndata(temp_h5ad, file_format="h5ad")
                if len(tc) == 0:
                    logger.error(f"  No cells tokenized!")
                else:
                    logger.info(f"  Tokenized {len(tc)} cells")
                    ds = tk.create_dataset(tc, cm, tc2)
                    ds_path = td_path / "temp.dataset"
                    ds.save_to_disk(str(ds_path))
                    logger.info(f"  Extracting {fname} (BATCH={BATCH_SIZE})...")
                    embex.extract_embs(
                        model_directory=MODEL_DIR,
                        input_data_file=str(ds_path),
                        output_directory=str(td),
                        output_prefix="emb",
                        output_torch_embs=False,
                    )
                    csv_path = td_path / "emb.csv"
                    if csv_path.exists():
                        csv_to_h5ad(csv_path, adata, ctrl_out)
                        logger.info(f"  Saved: {adata.shape[0]} cells x 1152 dims")
            else:
                logger.info(f"  control exists, skip")

            # Process ground_truth
            if gt_path.exists() and not gt_out.exists():
                fname = gt_path.name
                logger.info(f"  Processing {fname}")
                adata = preprocess_h5ad(gt_path, control_adata=control_adata)
                temp_h5ad = td_path / "temp.h5ad"
                adata.write_h5ad(temp_h5ad)
                logger.info(f"  Tokenizing {fname}...")
                tc, cm, tc2 = tk.tokenize_anndata(temp_h5ad, file_format="h5ad")
                if len(tc) == 0:
                    logger.error(f"  No cells tokenized!")
                else:
                    logger.info(f"  Tokenized {len(tc)} cells")
                    ds = tk.create_dataset(tc, cm, tc2)
                    ds_path = td_path / "temp.dataset"
                    ds.save_to_disk(str(ds_path))
                    logger.info(f"  Extracting {fname} (BATCH={BATCH_SIZE})...")
                    embex.extract_embs(
                        model_directory=MODEL_DIR,
                        input_data_file=str(ds_path),
                        output_directory=str(td),
                        output_prefix="emb",
                        output_torch_embs=False,
                    )
                    csv_path = td_path / "emb.csv"
                    if csv_path.exists():
                        csv_to_h5ad(csv_path, adata, gt_out)
                        logger.info(f"  Saved: {adata.shape[0]} cells x 1152 dims")
            elif gt_path.exists() and gt_out.exists():
                logger.info(f"  ground_truth exists, skip")
            elif not gt_path.exists():
                logger.warning(f"  ground_truth.h5ad not found, skip")

            # Cleanup
            for f in td_path.glob("*"):
                if f.is_file():
                    f.unlink()
                elif f.is_dir():
                    shutil.rmtree(f, ignore_errors=True)

        # Copy test_case.json
        if test_case_path.exists():
            shutil.copy2(test_case_path, output_subdir / "test_case.json")

    logger.info(f"Done! Processed {len(dirs)} directories.")


if __name__ == "__main__":
    main()
