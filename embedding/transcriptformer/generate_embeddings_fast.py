"""
Optimized embedding generation: loads model ONCE, reuses trainer for all files.

Usage:
    CUDA_VISIBLE_DEVICES=2 /home/user/miniconda3/envs/scf/bin/python generate_embeddings_fast.py

To use multiple GPUs (e.g. GPU 2 and 3):
    CUDA_VISIBLE_DEVICES=2,3 /home/user/miniconda3/envs/scf/bin/python generate_embeddings_fast.py
"""

import json
import logging
import os
import pickle
import sys
import warnings

import anndata
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from transcriptformer.data.dataloader import AnnDataset, get_counts_layer, to_dense
from transcriptformer.model.model import Transcriptformer
from transcriptformer.tokenizer.vocab import load_vocabs_and_embeddings
from transcriptformer.utils.utils import stack_dict

torch.set_float32_matmul_precision("high")
torch._dynamo.config.optimize_ddp = False
torch._dynamo.config.cache_size_limit = 1000

warnings.filterwarnings("ignore", message="The 'predict_dataloader' does not have many workers")
warnings.filterwarnings("ignore", message="Your `IterableDataset` has `__len__` defined", category=UserWarning)
warnings.filterwarnings("ignore", message="Transforming to str index.", category=UserWarning)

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
BATCH_SIZE = 8  # Conservative: safe for multi-model on shared GPU


# === STEP 1: Preprocess h5ad (same as before) ===
def preprocess_adata(adata, gene_mapping, model_gene_vocab, gene_col_name="ensembl_id"):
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
        logging.warning(f"No genes mapped! Original: {n_original}")
        return None

    logging.info(f"Kept {len(keep_indices)} / {n_original} genes after mapping and vocab filtering")

    X_filtered = X[:, keep_indices]
    obs = adata.obs.copy()
    if "assay" not in obs.columns:
        obs["assay"] = "unknown"
    var_df = pd.DataFrame({gene_col_name: ensembl_ids}, index=ensembl_ids)
    var_df.index.name = "ensembl_id"
    return anndata.AnnData(X=X_filtered.astype(np.float32), obs=obs, var=var_df)


# === STEP 2: Extract ground_truth cells ===
def extract_ground_truth_cells(gt_adata, test_case_path):
    with open(test_case_path) as f:
        test_case = json.load(f)

    all_groups = set()
    for tc in test_case.get("test_cases", []):
        if tc.get("perturb_var") == "dose":
            all_groups.update(tc.get("dose_groups", []))
        elif tc.get("perturb_var") == "time":
            all_groups.update(tc.get("time_groups", []))

    if not all_groups or "orig.ident" not in gt_adata.obs.columns:
        return gt_adata

    orig_ident = gt_adata.obs["orig.ident"].astype(str)
    mask = orig_ident.isin([str(g) for g in all_groups])
    filtered = gt_adata[mask].copy()
    logging.info(f"Extracted {filtered.n_obs} / {gt_adata.n_obs} cells matching groups: {all_groups}")
    return filtered if filtered.n_obs > 0 else gt_adata


# === STEP 3: InferenceEngine - loads model ONCE, reuses for all files ===
class InferenceEngine:
    def __init__(self, cfg, batch_size=32):
        self.cfg = cfg
        self.batch_size = batch_size

        # Load vocabs and embeddings
        logging.info("Loading vocabs and embeddings...")
        (self.gene_vocab, self.aux_vocab), self.emb_matrix = load_vocabs_and_embeddings(cfg)
        logging.info(f"Gene vocab size: {len(self.gene_vocab)}, Aux vocab size: {len(self.aux_vocab)}")

        # Instantiate model ONCE
        logging.info("Instantiating Transcriptformer model...")
        self.model = Transcriptformer(
            data_config=cfg.model.data_config,
            model_config=cfg.model.model_config,
            loss_config=cfg.model.loss_config,
            inference_config=cfg.model.inference_config,
            gene_vocab_dict=self.gene_vocab,
            aux_vocab_dict=self.aux_vocab,
            emb_matrix=self.emb_matrix,
        )
        self.model.eval()

        # Load checkpoint
        logging.info("Loading model checkpoint...")
        device_pref = getattr(cfg.model.inference_config, "device", "auto")
        if device_pref == "cuda":
            map_loc = "cuda" if torch.cuda.is_available() else "cpu"
        elif device_pref == "mps":
            map_loc = "mps" if torch.backends.mps.is_available() else "cpu"
        elif device_pref == "cpu":
            map_loc = "cpu"
        else:
            map_loc = "cuda" if torch.cuda.is_available() else "cpu"

        state_dict = torch.load(cfg.model.inference_config.load_checkpoint, weights_only=True, map_location=map_loc)
        self.model.load_state_dict(state_dict)
        logging.info("Model weights loaded successfully")

        # Create trainer ONCE
        num_gpus = getattr(cfg.model.inference_config, "num_gpus", 1)
        logging.info(f"Using {num_gpus} device(s) with accelerator: gpu")
        self.trainer = pl.Trainer(
            accelerator="gpu",
            devices=num_gpus,
            num_nodes=1,
            precision=cfg.model.inference_config.precision,
            limit_predict_batches=None,
            logger=CSVLogger("logs", name="inference"),
            strategy="ddp" if num_gpus > 1 else "auto",
            enable_progress_bar=False,
        )
        logging.info("Trainer created successfully")

    def process_adata(self, adata):
        """Run inference on a single preprocessed AnnData, return result AnnData."""
        data_kwargs = {
            "gene_vocab": self.gene_vocab,
            "aux_vocab": self.aux_vocab,
            "max_len": self.cfg.model.model_config.seq_len,
            "pad_zeros": self.cfg.model.data_config.pad_zeros,
            "pad_token": self.cfg.model.data_config.gene_pad_token,
            "sort_genes": self.cfg.model.data_config.sort_genes,
            "filter_to_vocab": self.cfg.model.data_config.filter_to_vocabs,
            "filter_outliers": self.cfg.model.data_config.filter_outliers,
            "gene_col_name": self.cfg.model.data_config.gene_col_name,
            "normalize_to_scale": self.cfg.model.data_config.normalize_to_scale,
            "randomize_order": self.cfg.model.data_config.randomize_genes,
            "min_expressed_genes": self.cfg.model.data_config.min_expressed_genes,
            "clip_counts": self.cfg.model.data_config.clip_counts,
            "obs_keys": self.cfg.model.inference_config.obs_keys,
            "remove_duplicate_genes": self.cfg.model.data_config.remove_duplicate_genes,
            "use_raw": self.cfg.model.data_config.use_raw,
        }

        dataset = AnnDataset([adata], **data_kwargs)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=0,
            drop_last=False,
            pin_memory=True,
            collate_fn=dataset.collate_fn,
        )

        output = self.trainer.predict(self.model, dataloaders=dataloader)
        concat_output = stack_dict(output)

        obs_df = pd.DataFrame(concat_output["obs"])
        uns = {"llh": pd.DataFrame({"llh": concat_output["llh"]})} if "llh" in concat_output else None
        obsm = {}

        for k in self.cfg.model.inference_config.output_keys:
            if k in concat_output:
                obsm[k] = concat_output[k].numpy() if hasattr(concat_output[k], "numpy") else concat_output[k]

        return anndata.AnnData(obs=obs_df, obsm=obsm, uns=uns)


# === MAIN ===
def main():
    import argparse

    parser = argparse.ArgumentParser(description="Generate cell embeddings using TF-Sapiens")
    parser.add_argument("--split", choices=["train", "test"], required=True, help="Data split to process")
    parser.add_argument("--dirs-file", required=True, help="File containing list of subdirectory names to process")
    args = parser.parse_args()

    logging.info(f"Worker started: split={args.split}, GPU={os.environ.get('CUDA_VISIBLE_DEVICES', 'default')}")

    # Load model config and fix nullable fields
    config_path = os.path.join(MODEL_DIR, "config.json")
    with open(config_path) as f:
        config_dict = json.load(f)

    dc = config_dict["model"]["data_config"]
    for key, default in [
        ("filter_outliers", 0.0), ("sort_genes", False), ("randomize_genes", False),
        ("min_expressed_genes", 0), ("clip_counts", 30),
    ]:
        if dc.get(key) is None:
            dc[key] = default
    config_dict["model"]["model_config"]["compile_block_mask"] = False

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

    cfg = OmegaConf.merge(OmegaConf.create(config_dict), OmegaConf.create(inference_overrides))

    # Load gene mapping
    with open(GENE_MAPPING_CACHE, "rb") as f:
        gene_mapping = pickle.load(f)
    logging.info(f"Loaded gene mapping: {len(gene_mapping)} entries")

    # Initialize inference engine (model loaded ONCE)
    logging.info("=" * 60)
    logging.info("Initializing InferenceEngine (loads model once)...")
    logging.info("=" * 60)
    engine = InferenceEngine(cfg, batch_size=BATCH_SIZE)

    # Read the list of subdirectories to process
    with open(args.dirs_file) as f:
        subdirs = [line.strip() for line in f if line.strip()]
    logging.info(f"Processing {len(subdirs)} directories from {args.dirs_file}")

    data_dir = DATA_DIRS[args.split]
    output_dir = OUTPUT_DIRS[args.split]
    os.makedirs(output_dir, exist_ok=True)

    completed_files = 0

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

        import time

        # --- Process control ---
        control_path = os.path.join(subdir_input, "control.h5ad")
        control_out = os.path.join(subdir_output, "control_emb.h5ad")
        if os.path.exists(control_path) and not os.path.exists(control_out):
            t0 = time.time()
            logging.info(f"[{idx+1}/{len(subdirs)}] {args.split}/{subdir} - control")
            try:
                ad = anndata.read_h5ad(control_path)
                prep = preprocess_adata(ad, gene_mapping, engine.gene_vocab)
                if prep is not None:
                    t1 = time.time()
                    result = engine.process_adata(prep)
                    t2 = time.time()
                    result.write_h5ad(control_out)
                    logging.info(
                        f"  -> {result.n_obs} cells x {result.obsm['embeddings'].shape[1]}d "
                        f"(infer: {t2-t1:.1f}s, total: {t2-t0:.1f}s)"
                    )
                    completed_files += 1
            except Exception as e:
                logging.error(f"  Control failed: {e}", exc_info=True)

        # --- Process ground_truth ---
        gt_path = os.path.join(subdir_input, "ground_truth.h5ad")
        gt_out = os.path.join(subdir_output, "ground_truth_emb.h5ad")
        if os.path.exists(gt_path) and not os.path.exists(gt_out):
            t0 = time.time()
            logging.info(f"[{idx+1}/{len(subdirs)}] {args.split}/{subdir} - ground_truth")
            try:
                ad = anndata.read_h5ad(gt_path)
                if os.path.exists(test_case_src):
                    ad = extract_ground_truth_cells(ad, test_case_src)
                prep = preprocess_adata(ad, gene_mapping, engine.gene_vocab)
                if prep is not None:
                    t1 = time.time()
                    result = engine.process_adata(prep)
                    t2 = time.time()
                    result.write_h5ad(gt_out)
                    logging.info(
                        f"  -> {result.n_obs} cells x {result.obsm['embeddings'].shape[1]}d "
                        f"(infer: {t2-t1:.1f}s, total: {t2-t0:.1f}s)"
                    )
                    completed_files += 1
            except Exception as e:
                logging.error(f"  Ground truth failed: {e}", exc_info=True)

    logging.info("\n" + "=" * 60)
    logging.info(f"{args.split.upper()} DONE! Completed {completed_files} files")
    logging.info("=" * 60)


if __name__ == "__main__":
    main()
