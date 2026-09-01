"""
Generate cell embeddings for drug perturbation data using TF-Sapiens model.

Uses official Transcriptformer inference pipeline (pytorch_lightning-based).

Usage:
    CUDA_VISIBLE_DEVICES=2 /home/user/miniconda3/envs/scf/bin/python generate_embeddings.py
"""

import json
import logging
import os
import pickle
import sys

import anndata
import mygene
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from transcriptformer.data.dataloader import get_counts_layer, to_dense

# Set float32 matmul precision
torch.set_float32_matmul_precision("high")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# === CONFIGURATION ===
MODEL_DIR = "/data0/models/TF-Sapiens"
DATA_DIRS = {
    "train": "/data0/redacted_result/iid/train",
    "test": "/data0/redacted_result/iid/test",
}
OUTPUT_DIRS = {
    "train": "/data0/redacted_result/emb_iid/transcriptformer/train",
    "test": "/data0/redacted_result/emb_iid/transcriptformer/test",
}
GENE_MAPPING_CACHE = os.path.join(MODEL_DIR, "gene_symbol_to_ensembl.pkl")
BATCH_SIZE = 8

os.makedirs(os.path.dirname(GENE_MAPPING_CACHE), exist_ok=True)


# === STEP 1: Build gene symbol -> Ensembl ID mapping ===
def collect_all_gene_symbols(data_dirs: dict) -> set:
    all_symbols = set()
    for split, data_dir in data_dirs.items():
        for subdir in sorted(os.listdir(data_dir)):
            subdir_path = os.path.join(data_dir, subdir)
            if not os.path.isdir(subdir_path):
                continue
            for fname in ["control.h5ad", "ground_truth.h5ad"]:
                fpath = os.path.join(subdir_path, fname)
                if os.path.exists(fpath):
                    try:
                        ad = anndata.read_h5ad(fpath, backed="r")
                        all_symbols.update(ad.var.index.tolist())
                    except Exception as e:
                        logging.warning(f"Failed to read {fpath}: {e}")
        logging.info(f"After {split}: {len(all_symbols)} unique gene symbols")
    return all_symbols


def build_gene_mapping(gene_symbols: set) -> dict:
    if os.path.exists(GENE_MAPPING_CACHE):
        logging.info(f"Loading cached gene mapping from {GENE_MAPPING_CACHE}")
        with open(GENE_MAPPING_CACHE, "rb") as f:
            return pickle.load(f)

    logging.info(f"Querying mygene for {len(gene_symbols)} gene symbols...")
    mg = mygene.MyGeneInfo()
    symbols_list = list(gene_symbols)

    mapping = {}
    chunk_size = 1000
    for i in range(0, len(symbols_list), chunk_size):
        chunk = symbols_list[i : i + chunk_size]
        try:
            results = mg.querymany(chunk, scopes="symbol", fields="ensembl.gene", species="human")
        except Exception as e:
            logging.warning(f"mygene query failed for chunk {i}: {e}, retrying...")
            import time
            time.sleep(3)
            results = mg.querymany(chunk, scopes="symbol", fields="ensembl.gene", species="human")

        for r in results:
            if "notfound" in r:
                continue
            ensembl = r.get("ensembl")
            if isinstance(ensembl, dict):
                gene_id = ensembl.get("gene")
                if gene_id:
                    mapping[r["query"]] = gene_id
            elif isinstance(ensembl, list):
                gene_id = ensembl[0].get("gene")
                if gene_id:
                    mapping[r["query"]] = gene_id
        logging.info(f"  Chunk {i // chunk_size + 1}: {len(mapping)} genes mapped")

    logging.info(f"Final mapping: {len(mapping)} / {len(symbols_list)} genes")
    logging.info(f"Unmapped: {len(symbols_list) - len(mapping)}")

    with open(GENE_MAPPING_CACHE, "wb") as f:
        pickle.dump(mapping, f)
    logging.info(f"Saved gene mapping to {GENE_MAPPING_CACHE}")
    return mapping


# === STEP 2: Preprocess h5ad (remap genes, filter to vocab) ===
def preprocess_adata(
    adata: anndata.AnnData,
    gene_mapping: dict,
    model_gene_vocab: dict,
    gene_col_name: str = "ensembl_id",
) -> anndata.AnnData | None:
    """Preprocess AnnData: map gene symbols->Ensembl IDs, filter to model vocab."""
    X = to_dense(get_counts_layer(adata, use_raw=None))
    original_genes = np.array(adata.var.index.tolist())
    n_original = X.shape[1]

    ensembl_ids = []
    keep_indices = []
    for i, gene in enumerate(original_genes):
        ensembl_id = gene_mapping.get(gene)
        if ensembl_id is not None and ensembl_id in model_gene_vocab:
            ensembl_ids.append(ensembl_id)
            keep_indices.append(i)

    if len(keep_indices) == 0:
        logging.warning(f"No genes mapped to model vocab! Original: {n_original}")
        return None

    logging.info(f"Kept {len(keep_indices)} / {n_original} genes after mapping and vocab filtering")

    X_filtered = X[:, keep_indices]
    obs = adata.obs.copy()
    # Add 'assay' column if missing (needed for aux tokenization)
    if "assay" not in obs.columns:
        obs["assay"] = "unknown"
    var_df = pd.DataFrame({gene_col_name: ensembl_ids}, index=ensembl_ids)
    var_df.index.name = "ensembl_id"

    new_adata = anndata.AnnData(X=X_filtered.astype(np.float32), obs=obs, var=var_df)
    return new_adata


# === STEP 3: Extract ground_truth cells based on test_case ===
def extract_ground_truth_cells(gt_adata: anndata.AnnData, test_case_path: str) -> anndata.AnnData:
    with open(test_case_path) as f:
        test_case = json.load(f)

    all_groups = set()
    for tc in test_case.get("test_cases", []):
        if tc.get("perturb_var") == "dose":
            all_groups.update(tc.get("dose_groups", []))
        elif tc.get("perturb_var") == "time":
            all_groups.update(tc.get("time_groups", []))

    if not all_groups:
        return gt_adata

    if "orig.ident" not in gt_adata.obs.columns:
        return gt_adata

    orig_ident = gt_adata.obs["orig.ident"].astype(str)
    mask = orig_ident.isin([str(g) for g in all_groups])
    filtered = gt_adata[mask].copy()

    logging.info(f"Extracted {filtered.n_obs} / {gt_adata.n_obs} cells matching groups: {all_groups}")

    if filtered.n_obs == 0:
        return gt_adata

    return filtered


# === STEP 4: Run inference on preprocessed AnnData ===
def run_inference_on_adata(
    adata: anndata.AnnData,
    output_path: str,
    cfg,
    index: int = 0,
    total: int = 1,
    label: str = "",
) -> bool:
    """Run inference on a single AnnData and save embeddings."""
    from transcriptformer.model.inference import run_inference

    # Update output path info in config
    cfg.model.inference_config.output_path = os.path.dirname(output_path)
    cfg.model.inference_config.output_filename = os.path.basename(output_path)
    cfg.model.inference_config.batch_size = BATCH_SIZE

    try:
        result_adata = run_inference(cfg, data_files=[adata])
        result_adata.write_h5ad(output_path)
        n_cells = result_adata.n_obs
        emb_dim = result_adata.obsm["embeddings"].shape[1]
        logging.info(f"[{index + 1}/{total}] {label}: {n_cells} cells x {emb_dim}d -> {output_path}")
        return True
    except Exception as e:
        logging.error(f"[{index + 1}/{total}] {label}: inference failed: {e}")
        return False


# === MAIN ===
def main():
    # Load model config and fix nullable fields
    config_path = os.path.join(MODEL_DIR, "config.json")
    with open(config_path) as f:
        config_dict = json.load(f)

    # Fix nullable/optional fields that cause issues
    dc = config_dict["model"]["data_config"]
    for key, default in [
        ("filter_outliers", 0.0), ("sort_genes", False), ("randomize_genes", False),
        ("min_expressed_genes", 0), ("clip_counts", 30),
    ]:
        if dc.get(key) is None:
            dc[key] = default
    config_dict["model"]["model_config"]["compile_block_mask"] = False

    # Build config with inference overrides
    inference_overrides = {
        "model": {
            "checkpoint_path": MODEL_DIR,
            "model_type": "transcriptformer",
            "inference_config": {
                "_target_": "transcriptformer.data.dataclasses.InferenceConfig",
                "batch_size": BATCH_SIZE,
                "output_keys": ["embeddings"],
                "obs_keys": ["all"],
                "output_path": "./inference_results",
                "output_filename": "embeddings.h5ad",
                "load_checkpoint": os.path.join(MODEL_DIR, "model_weights.pt"),
                "pretrained_embedding": None,
                "precision": 16,
                "emb_type": "cell",
                "num_gpus": 1,
                "device": "cuda",
                "use_oom_dataloader": False,
            },
            "data_config": {
                "aux_vocab_path": os.path.join(MODEL_DIR, "vocabs"),
                "esm2_mappings_path": os.path.join(MODEL_DIR, "vocabs"),
                "aux_cols": "assay",
                "gene_col_name": "ensembl_id",
                "remove_duplicate_genes": False,
                "use_raw": None,
            },
        }
    }

    import omegaconf
    cfg = omegaconf.OmegaConf.merge(
        omegaconf.OmegaConf.create(config_dict),
        omegaconf.OmegaConf.create(inference_overrides),
    )

    # Step 1: Build gene mapping
    logging.info("=" * 60)
    logging.info("STEP 1: Building gene symbol -> Ensembl ID mapping")
    logging.info("=" * 60)
    all_symbols = collect_all_gene_symbols(DATA_DIRS)
    gene_mapping = build_gene_mapping(all_symbols)

    # Step 2: Load model vocab (to check overlap)
    from transcriptformer.tokenizer.vocab import load_vocabs_and_embeddings

    logging.info("=" * 60)
    logging.info("STEP 2: Loading model vocab")
    logging.info("=" * 60)
    (gene_vocab, aux_vocab), emb_matrix = load_vocabs_and_embeddings(cfg)
    logging.info(f"Model gene vocab size: {len(gene_vocab)}")

    mapped_ensembl = set(gene_mapping.values())
    vocab_ensembl = set(k for k in gene_vocab.keys() if k.startswith("ENSG"))
    overlap = mapped_ensembl & vocab_ensembl
    logging.info(f"Mapped genes in model vocab: {len(overlap)} / {len(mapped_ensembl)}")

    # Step 3: Preprocess all files and run inference
    for split in ["train", "test"]:
        data_dir = DATA_DIRS[split]
        output_dir = OUTPUT_DIRS[split]
        os.makedirs(output_dir, exist_ok=True)

        subdirs = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
        logging.info(f"\n{'=' * 60}")
        logging.info(f"STEP 3: Processing {split} set ({len(subdirs)} directories)")
        logging.info("=" * 60)

        for idx, subdir in enumerate(subdirs):
            subdir_input = os.path.join(data_dir, subdir)
            subdir_output = os.path.join(output_dir, subdir)
            os.makedirs(subdir_output, exist_ok=True)

            # Copy test_case.json
            test_case_src = os.path.join(subdir_input, "test_case.json")
            test_case_dst = os.path.join(subdir_output, "test_case.json")
            if os.path.exists(test_case_src):
                with open(test_case_src) as f:
                    test_case_data = json.load(f)
                with open(test_case_dst, "w") as f:
                    json.dump(test_case_data, f, indent=2)

            # --- Process control ---
            control_path = os.path.join(subdir_input, "control.h5ad")
            control_output_path = os.path.join(subdir_output, "control_emb.h5ad")

            if os.path.exists(control_path) and not os.path.exists(control_output_path):
                logging.info(f"[{idx + 1}/{len(subdirs)}] {split}/{subdir} - control")
                try:
                    adata_control = anndata.read_h5ad(control_path)
                    adata_control_prep = preprocess_adata(adata_control, gene_mapping, gene_vocab)
                    if adata_control_prep is not None:
                        run_inference_on_adata(
                            adata_control_prep, control_output_path, cfg,
                            index=idx, total=len(subdirs),
                            label=f"{split}/{subdir}/control",
                        )
                except Exception as e:
                    logging.error(f"  Control preprocessing failed for {subdir}: {e}", exc_info=True)

            # --- Process ground_truth ---
            gt_path = os.path.join(subdir_input, "ground_truth.h5ad")
            gt_output_path = os.path.join(subdir_output, "ground_truth_emb.h5ad")

            if os.path.exists(gt_path) and not os.path.exists(gt_output_path):
                logging.info(f"[{idx + 1}/{len(subdirs)}] {split}/{subdir} - ground_truth")
                try:
                    adata_gt = anndata.read_h5ad(gt_path)
                    if os.path.exists(test_case_src):
                        adata_gt = extract_ground_truth_cells(adata_gt, test_case_src)
                    adata_gt_prep = preprocess_adata(adata_gt, gene_mapping, gene_vocab)
                    if adata_gt_prep is not None:
                        run_inference_on_adata(
                            adata_gt_prep, gt_output_path, cfg,
                            index=idx, total=len(subdirs),
                            label=f"{split}/{subdir}/ground_truth",
                        )
                except Exception as e:
                    logging.error(f"  Ground truth preprocessing failed for {subdir}: {e}", exc_info=True)

    logging.info("\n" + "=" * 60)
    logging.info("ALL DONE!")
    logging.info("=" * 60)

    # Summary
    for split in ["train", "test"]:
        output_dir = OUTPUT_DIRS[split]
        total = 0
        for subdir in os.listdir(output_dir):
            subdir_path = os.path.join(output_dir, subdir)
            if os.path.isdir(subdir_path):
                has_control = os.path.exists(os.path.join(subdir_path, "control_emb.h5ad"))
                has_gt = os.path.exists(os.path.join(subdir_path, "ground_truth_emb.h5ad"))
                if has_control and has_gt:
                    total += 1
        logging.info(f"{split}: {total} directories with complete embeddings")


if __name__ == "__main__":
    main()
