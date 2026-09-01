#!/usr/bin/env python3
"""
Generate embeddings from pretrained Nicheformer model for drug perturbation data.

Reads control.h5ad and ground_truth.h5ad from each subdirectory in
/data0/redacted_result/iid/train/ and /data0/redacted_result/iid/test/,
tokenizes the expression data, runs through the pretrained Nicheformer model,
and saves embeddings as control_emb.h5ad and ground_truth_emb.h5ad.
"""

import os
import sys
import gc
import shutil
import argparse
import numpy as np
import torch
from tqdm import tqdm
from scipy.sparse import issparse
import scanpy as sc

# Add the nicheformer source to path
_NICHEFORMER_SRC = "/home/user/redacted/scFM/nicheformer/src"
sys.path.insert(0, _NICHEFORMER_SRC)

# Ensure package metadata exists (needed for importlib.metadata.version in __init__.py)
_egg_info_dir = os.path.join(_NICHEFORMER_SRC, "nicheformer.egg-info")
os.makedirs(_egg_info_dir, exist_ok=True)
_pkg_info = os.path.join(_egg_info_dir, "PKG-INFO")
if not os.path.exists(_pkg_info):
    with open(_pkg_info, "w") as f:
        f.write("Metadata-Version: 2.1\nName: nicheformer\nVersion: 0.1.0\n")

from nicheformer.models._nicheformer import Nicheformer
from nicheformer.data.dataset import sf_normalize, _sub_tokenize_data


def load_nicheformer_model(checkpoint_path):
    """
    Load the pretrained Nicheformer model from checkpoint.

    Uses manual loading to handle PyTorch 2.6+ weights_only default.
    """
    print(f"Loading checkpoint from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hp = ckpt["hyper_parameters"]

    model = Nicheformer(
        dim_model=hp["dim_model"],
        nheads=hp["nheads"],
        dim_feedforward=hp["dim_feedforward"],
        nlayers=hp["nlayers"],
        dropout=hp["dropout"],
        batch_first=hp["batch_first"],
        masking_p=hp["masking_p"],
        n_tokens=hp["n_tokens"],
        context_length=hp["context_length"],
        lr=hp["lr"],
        warmup=hp["warmup"],
        batch_size=hp["batch_size"],
        max_epochs=hp["max_epochs"],
        cls_classes=hp.get("cls_classes", 164),
        supervised_task=hp.get("supervised_task", False),
        specie=hp["specie"],
        assay=hp["assay"],
        modality=hp["modality"],
        contrastive=hp.get("contrastive", False),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    del ckpt
    return model


def compute_median_counts_per_gene(adata):
    """Compute median counts per gene (technology_mean) from an AnnData object."""
    if issparse(adata.X):
        x = adata.X.toarray().astype(np.float64)
    else:
        x = adata.X.astype(np.float64)
    x = np.nan_to_num(x)
    x_norm = sf_normalize(x)
    median_counts = np.median(x_norm, axis=0)
    return median_counts


def tokenize_adata(adata, median_counts_per_gene, max_seq_len, aux_tokens=30):
    """
    Tokenize an AnnData object's expression matrix.

    Args:
        adata: AnnData object with expression matrix
        median_counts_per_gene: Array of median counts per gene for normalization
        max_seq_len: Max number of gene tokens per cell (model context_length - 3 aux tokens)
        aux_tokens: Number of auxiliary tokens reserved

    Returns:
        tokens: numpy array of shape (n_cells, max_seq_len) with int32 gene token IDs
    """
    if issparse(adata.X):
        x = adata.X.toarray().astype(np.float64)
    else:
        x = adata.X.copy().astype(np.float64)
    x = np.nan_to_num(x)
    x = sf_normalize(x)

    # Avoid division by zero
    median = median_counts_per_gene.copy()
    median += median == 0
    x = x / median.reshape((1, -1))

    # Tokenize: sort genes by normalized expression, take top max_seq_len
    tokens = _sub_tokenize_data(x, max_seq_len, aux_tokens).astype(np.int32)
    return tokens


def generate_embeddings_for_tokens(model, tokens, batch_size, device):
    """
    Generate embeddings from tokenized data using the Nicheformer model.

    Args:
        model: Pretrained Nicheformer model
        tokens: numpy array of shape (n_cells, seq_len) with gene token IDs
        batch_size: Batch size for inference
        device: Device string (e.g., 'cuda', 'cuda:0', 'cpu')

    Returns:
        embeddings: numpy array of shape (n_cells, dim_model)
    """
    model.eval()

    n_cells = tokens.shape[0]
    dim_model = model.hparams.dim_model
    all_embeddings = np.zeros((n_cells, dim_model), dtype=np.float32)

    with torch.no_grad():
        for start in tqdm(range(0, n_cells, batch_size),
                          desc="  Generating embeddings", leave=False):
            end = min(start + batch_size, n_cells)
            bs = end - start
            batch_tokens = torch.from_numpy(tokens[start:end]).to(device)

            # Create batch dict with required metadata tokens
            # The model has specie=True, assay=True, modality=True,
            # so we must provide these fields.
            batch = {
                "X": batch_tokens,
                "specie": torch.full((bs,), 4, dtype=torch.int32, device=device),
                "assay": torch.full((bs,), 4, dtype=torch.int32, device=device),
                "modality": torch.full((bs,), 4, dtype=torch.int32, device=device),
            }

            embeddings = model.get_embeddings(batch, layer=-1, with_context=False)
            all_embeddings[start:end] = embeddings.detach().cpu().numpy()

    return all_embeddings


def process_single_file(input_path, output_path, model, gene_seq_len, batch_size, device):
    """
    Process a single h5ad file: load, tokenize, generate embeddings, save.

    Args:
        input_path: Path to input h5ad file
        output_path: Path to save embedding h5ad file
        model: Pretrained Nicheformer model
        gene_seq_len: Number of gene token positions (context_length - 3)
        batch_size: Batch size for inference
        device: Device string
    """
    print(f"  Loading: {input_path}", flush=True)
    adata = sc.read_h5ad(input_path)
    print(f"    Shape: {adata.shape}", flush=True)

    # Compute median counts per gene for tokenization
    median_counts = compute_median_counts_per_gene(adata)

    # Tokenize
    tokens = tokenize_adata(adata, median_counts, max_seq_len=gene_seq_len)
    print(f"    Tokens shape: {tokens.shape}", flush=True)

    # Generate embeddings
    embeddings = generate_embeddings_for_tokens(model, tokens, batch_size, device)
    print(f"    Embeddings shape: {embeddings.shape}", flush=True)

    # Create output AnnData with embeddings
    emb_adata = sc.AnnData(
        X=embeddings,
        obs=adata.obs.copy() if adata.obs is not None else None,
    )
    emb_adata.uns["embedding_model"] = "nicheformer"
    emb_adata.uns["embedding_dim"] = embeddings.shape[1]

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    emb_adata.write(output_path)
    print(f"    Saved: {output_path}", flush=True)

    # Clean up
    del adata, tokens, embeddings, emb_adata
    gc.collect()
    torch.cuda.empty_cache()


def process_dataset(data_dir, output_dir, model, gene_seq_len, batch_size, device,
                    start_idx=0, end_idx=None):
    """
    Process all subdirectories in a dataset directory.

    Args:
        data_dir: Path to dataset directory (train/ or test/)
        output_dir: Path to output directory
        model: Pretrained Nicheformer model
        gene_seq_len: Number of gene token positions
        batch_size: Batch size for inference
        device: Device string
        start_idx: Start index (for sharding)
        end_idx: End index exclusive (for sharding)
    """
    subdirs = sorted(
        [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    )
    if end_idx is None:
        end_idx = len(subdirs)
    subdirs = subdirs[start_idx:end_idx]
    print(f"Found {len(subdirs)} subdirectories (shard [{start_idx}:{end_idx}]) in {data_dir}")

    for i, subdir_name in enumerate(tqdm(subdirs, desc=f"Progress [{start_idx}-{end_idx}]")):
        subdir_path = os.path.join(data_dir, subdir_name)
        out_subdir = os.path.join(output_dir, subdir_name)
        os.makedirs(out_subdir, exist_ok=True)

        print(f"\n[{i+1}/{len(subdirs)}] Directory: {subdir_name}", flush=True)

        # Process control.h5ad
        control_path = os.path.join(subdir_path, "control.h5ad")
        if os.path.exists(control_path):
            control_out = os.path.join(out_subdir, "control_emb.h5ad")
            if not os.path.exists(control_out):
                print(f"  Processing control...", flush=True)
                process_single_file(control_path, control_out, model,
                                    gene_seq_len, batch_size, device)
            else:
                print(f"  control_emb.h5ad already exists, skipping", flush=True)

        # Process ground_truth.h5ad
        gt_path = os.path.join(subdir_path, "ground_truth.h5ad")
        if os.path.exists(gt_path):
            gt_out = os.path.join(out_subdir, "ground_truth_emb.h5ad")
            if not os.path.exists(gt_out):
                print(f"  Processing ground_truth...", flush=True)
                process_single_file(gt_path, gt_out, model,
                                    gene_seq_len, batch_size, device)
            else:
                print(f"  ground_truth_emb.h5ad already exists, skipping", flush=True)

        # Copy test_case.json
        test_case_path = os.path.join(subdir_path, "test_case.json")
        if os.path.exists(test_case_path):
            shutil.copy2(test_case_path, os.path.join(out_subdir, "test_case.json"))


def main():
    parser = argparse.ArgumentParser(description="Generate Nicheformer embeddings")
    parser.add_argument("--checkpoint", type=str,
                        default="/data0/models/Nicheformer/nicheformer.ckpt",
                        help="Path to pretrained model checkpoint")
    parser.add_argument("--train-dir", type=str,
                        default="/data0/redacted_result/iid/train/",
                        help="Path to training data directory")
    parser.add_argument("--test-dir", type=str,
                        default="/data0/redacted_result/iid/test/",
                        help="Path to test data directory")
    parser.add_argument("--output-dir", type=str,
                        default="/data0/redacted_result/emb_iid/nicheformer/",
                        help="Path to output directory")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to run inference on (e.g., cuda:0, cpu)")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size for inference")
    parser.add_argument("--train-only", action="store_true",
                        help="Only process training data")
    parser.add_argument("--test-only", action="store_true",
                        help="Only process test data")
    parser.add_argument("--start-idx", type=int, default=0,
                        help="Start index for sharding (0-based, inclusive)")
    parser.add_argument("--end-idx", type=int, default=None,
                        help="End index for sharding (exclusive, None=all)")
    args = parser.parse_args()

    # Determine which datasets to process
    process_train = not args.test_only
    process_test = not args.train_only

    # Load model
    print("=" * 60)
    print("Loading Nicheformer model...")
    model = load_nicheformer_model(args.checkpoint)

    context_length = model.hparams.context_length
    gene_seq_len = context_length - 3  # 1497 positions for gene tokens
    print(f"Model loaded: dim_model={model.hparams.dim_model}, "
          f"n_tokens={model.hparams.n_tokens}, "
          f"context_length={context_length}")
    print(f"Gene token sequence length: {gene_seq_len}")

    # Move model to device
    model = model.to(args.device)
    model.eval()
    print(f"Model moved to: {args.device}")

    # Process training data
    if process_train:
        print("\n" + "=" * 60)
        print("Processing TRAINING data")
        print("=" * 60)
        train_out = os.path.join(args.output_dir, "train")
        process_dataset(args.train_dir, train_out, model, gene_seq_len,
                        args.batch_size, args.device,
                        start_idx=args.start_idx, end_idx=args.end_idx)

    # Process test data
    if process_test:
        print("\n" + "=" * 60)
        print("Processing TEST data")
        print("=" * 60)
        test_out = os.path.join(args.output_dir, "test")
        process_dataset(args.test_dir, test_out, model, gene_seq_len,
                        args.batch_size, args.device,
                        start_idx=args.start_idx, end_idx=args.end_idx)

    print("\n" + "=" * 60)
    print("Done! All embeddings generated.")
    print("=" * 60)


if __name__ == "__main__":
    main()
