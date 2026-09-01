#!/usr/bin/env python3
"""
scGPT Embedding Generation Script (optimized - single model load)
==================================================================
Generates scGPT cell embeddings for drug perturbation benchmark datasets.

Usage:
    python run_embedding.py --model_dir /path/to/whole_human --data_dir ~/redacted/data
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import scanpy as sc
import torch
import warnings
from tqdm import tqdm

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent / "scGPT"))

from scgpt import logger
from scgpt.model import TransformerModel
from scgpt.tokenizer import GeneVocab
from scgpt.utils import load_pretrained
from scgpt.tasks.cell_emb import get_batch_cell_embeddings


def load_model(model_dir: str, device: torch.device, use_fast_transformer: bool = True):
    """Load scGPT model and vocabulary once."""
    model_dir = Path(model_dir)

    with open(model_dir / "args.json") as f:
        model_configs = json.load(f)

    vocab = GeneVocab.from_file(model_dir / "vocab.json")
    for s in ["<pad>", "<cls>", "<eoc>"]:
        if s not in vocab:
            vocab.append_token(s)
    vocab.set_default_index(vocab["<pad>"])

    model = TransformerModel(
        ntoken=len(vocab),
        d_model=model_configs["embsize"],
        nhead=model_configs["nheads"],
        d_hid=model_configs["d_hid"],
        nlayers=model_configs["nlayers"],
        nlayers_cls=model_configs["n_layers_cls"],
        n_cls=1,
        vocab=vocab,
        dropout=model_configs["dropout"],
        pad_token=model_configs["pad_token"],
        pad_value=model_configs["pad_value"],
        do_mvc=True,
        do_dab=False,
        use_batch_labels=False,
        domain_spec_batchnorm=False,
        explicit_zero_prob=False,
        use_fast_transformer=use_fast_transformer,
        fast_transformer_backend="flash",
        pre_norm=False,
    )

    ckpt = torch.load(model_dir / "best_model.pt", map_location=device)
    load_pretrained(model, ckpt, verbose=False)
    model.to(device)
    model.eval()

    logger.info(f"Model loaded: embsize={model_configs['embsize']}, "
                f"nlayers={model_configs['nlayers']}, "
                f"nheads={model_configs['nheads']}, "
                f"vocab_size={len(vocab)}")

    return model, vocab, model_configs


def process_dataset(
    data_dir: Path,
    model,
    vocab,
    model_configs: dict,
    output_dir: Path,
    batch_size: int = 64,
    max_length: int = 1200,
):
    """Process control + ground_truth files for one dataset."""
    dataset_name = data_dir.name
    logger.info(f"\n{'='*60}")
    logger.info(f"Processing: {dataset_name}")
    logger.info(f"{'='*60}")

    stats = {"dataset": dataset_name, "files": {}}

    for ftype in ["control", "ground_truth"]:
        h5ad_path = data_dir / f"{ftype}.h5ad"
        if not h5ad_path.exists():
            logger.warning(f"  {ftype}.h5ad not found, skipping.")
            continue

        logger.info(f"  Loading {ftype}.h5ad...")
        adata = sc.read_h5ad(h5ad_path)
        n_cells, n_genes = adata.shape
        logger.info(f"    {n_cells} cells x {n_genes} genes")

        # Map genes to vocabulary
        gene_names = adata.var.index.astype(str).tolist()
        gene_ids = np.array([vocab[g] if g in vocab else -1 for g in gene_names])
        keep = gene_ids >= 0
        n_matched = keep.sum()
        logger.info(f"    Genes matched: {n_matched}/{n_genes} "
                    f"({100*n_matched/n_genes:.1f}%)")

        if n_matched == 0:
            logger.error(f"    No genes matched! Skipping.")
            stats["files"][ftype] = {"status": "error", "error": "No genes matched"}
            continue

        # Filter to matched genes
        adata = adata[:, keep]
        gene_ids = gene_ids[keep]
        adata.var["id_in_vocab"] = gene_ids

        # Filter cells with zero non-zero expression (causes binning error)
        from scipy.sparse import issparse
        nnz = (adata.X > 0).sum(axis=1)
        nnz = np.array(nnz).flatten() if issparse(adata.X) else nnz.flatten()
        cell_keep = nnz > 0
        n_filtered = int((~cell_keep).sum())
        if n_filtered > 0:
            logger.info(f"    Removing {n_filtered} cells with zero non-zero genes")
            adata = adata[cell_keep, :]
            n_cells = adata.shape[0]

        logger.info(f"    Generating embeddings for {n_cells} cells...")
        embeddings = get_batch_cell_embeddings(
            adata,
            model=model,
            vocab=vocab,
            max_length=max_length,
            batch_size=batch_size,
            model_configs=model_configs,
            gene_ids=gene_ids,
        )

        emb_dim = embeddings.shape[1]
        logger.info(f"    Embeddings: shape={embeddings.shape}, dim={emb_dim}")

        # Save .npy
        out_dir = output_dir / dataset_name
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / f"{ftype}_embeddings.npy", embeddings)

        # Save .h5ad with embeddings
        obs_cols = [c for c in ["cell_type", "dose", "time", "orig.ident",
                                 "nCount_RNA", "nFeature_RNA", "percent.mt",
                                 "cluster_id_res0.2", "cluster_id_res0.4",
                                 "total_counts", "n_genes_by_counts"]
                    if c in adata.obs.columns]
        emb_adata = sc.AnnData(
            X=embeddings,
            obs=adata.obs[obs_cols].copy() if obs_cols else None,
            dtype="float32",
        )
        emb_adata.obs_names = adata.obs_names
        emb_adata.write(out_dir / f"{ftype}_embeddings.h5ad")

        stats["files"][ftype] = {
            "status": "success",
            "n_cells": n_cells,
            "n_genes": n_genes,
            "n_matched": int(n_matched),
            "emb_dim": emb_dim,
        }

    return stats


def main():
    parser = argparse.ArgumentParser(description="Generate scGPT cell embeddings")
    parser.add_argument("--model_dir", required=True,
                        help="Path to scGPT checkpoint (best_model.pt, vocab.json, args.json)")
    parser.add_argument("--data_dir", default=os.path.expanduser("~/redacted/data"),
                        help="Path to benchmark data directory")
    parser.add_argument("--output_dir", default=os.path.expanduser("~/redacted/data_embeddings"),
                        help="Output directory for embeddings")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_length", type=int, default=1200)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--no_fast_transformer", action="store_true")
    parser.add_argument("--dataset", default=None,
                        help="Process a specific dataset only")
    args = parser.parse_args()

    # Setup
    model_dir = Path(args.model_dir)
    for f in ["best_model.pt", "vocab.json", "args.json"]:
        if not (model_dir / f).exists():
            raise FileNotFoundError(f"{f} missing from {model_dir}")

    device = "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    n_gpus = torch.cuda.device_count() if device == "cuda" else 0
    logger.info(f"Device: {device} ({n_gpus} GPUs) | Batch: {args.batch_size} | "
                f"Max length: {args.max_length}")

    # Load model once
    logger.info("Loading scGPT model...")
    model, vocab, model_configs = load_model(
        str(model_dir),
        torch.device(device),
        use_fast_transformer=not args.no_fast_transformer,
    )

    # Find datasets
    data_dir = Path(args.data_dir)
    if args.dataset:
        datasets = [data_dir / args.dataset]
    else:
        datasets = sorted([d for d in data_dir.iterdir()
                           if d.is_dir() and d.name.startswith("MB")])
    if not datasets:
        raise ValueError(f"No datasets in {data_dir}")

    logger.info(f"Processing {len(datasets)} dataset(s):")
    for d in datasets:
        logger.info(f"  - {d.name}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process all datasets
    all_stats = []
    for ds_dir in tqdm(datasets, desc="Datasets"):
        stats = process_dataset(
            data_dir=ds_dir,
            model=model,
            vocab=vocab,
            model_configs=model_configs,
            output_dir=output_dir,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )
        all_stats.append(stats)

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info("SUMMARY")
    logger.info(f"{'='*60}")
    total_ok = total_err = total_cells = 0
    for s in all_stats:
        ok = sum(1 for f in s["files"].values() if f["status"] == "success")
        err = sum(1 for f in s["files"].values() if f["status"] == "error")
        cells = sum(f.get("n_cells", 0) for f in s["files"].values() if f["status"] == "success")
        total_ok += ok; total_err += err; total_cells += cells
        logger.info(f"  {s['dataset']}: {'OK' if err==0 else f'{ok}ok/{err}err'} ({cells} cells)")

    logger.info(f"\n  Total: {total_ok} files OK, {total_err} errors, {total_cells} cells embedded")
    logger.info(f"  Output: {output_dir.resolve()}")

    # Save stats
    with open(output_dir / "embedding_stats.json", "w") as f:
        json.dump(all_stats, f, indent=2, default=str)


if __name__ == "__main__":
    main()
