#!/usr/bin/env python3
"""
Generate cell embeddings using scFoundation pretrained model.
Supports dual-GPU parallel processing (train on GPU0, test on GPU1).

Usage:
  conda activate scf
  cd /home/user/redacted/scFM/scFoundation/model

  # Run both splits in parallel on 2 GPUs:
  python ../run_emb_gen.py --split train --gpu 0 &
  python ../run_emb_gen.py --split test --gpu 1 &
  wait

  # Or run a single split:
  python ../run_emb_gen.py --split train --gpu 0
"""

import sys
import os
import json
import time
import shutil
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import scanpy as sc
from scipy.sparse import issparse

# Add model dir to path
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(MODEL_DIR, 'model'))
os.chdir(os.path.join(MODEL_DIR, 'model'))

from load import load_model_frommmf, gatherData

# ============================================================
# Configuration
# ============================================================
CKPT_PATH = '/data0/models/scFoundation/models.ckpt'
GENE_LIST_PATH = './OS_scRNA_gene_index.19264.tsv'
DATA_BASE = '/data0/redacted_result/iid'
OUT_BASE = '/data0/redacted_result/emb_iid/scFoundation'

# ============================================================
# Adaptive batching
# ============================================================
def get_batch_size(max_nonzero):
    """Determine safe batch size based on max non-zero genes to avoid OOM."""
    if max_nonzero <= 2000:
        return 8
    elif max_nonzero <= 4000:
        return 4
    elif max_nonzero <= 6000:
        return 2
    else:
        return 1


def preprocess_and_embed(df, pretrainmodel, pretrainconfig, device):
    """
    Preprocess expression DataFrame and generate cell embeddings.
    Uses adaptive micro-batching based on gene density.

    Returns: np.ndarray of shape (n_cells, emb_dim)
    """
    n_cells = df.shape[0]
    emb_dim = pretrainconfig['encoder']['hidden_dim'] * 4  # pool_type='all'
    all_embs = np.empty((n_cells, emb_dim), dtype=np.float32)
    pad_token_id = pretrainconfig['pad_token_id']

    # Pre-convert to numpy for fast access
    values = df.values.astype(np.float64)

    # Compute non-zero counts and sort cells for efficient batching
    nonzero_counts = np.array([(values[i] > 0).sum() for i in range(n_cells)])
    sorted_indices = np.argsort(nonzero_counts)  # sparse first

    # Pre-compute normalized data for each cell
    # (this is the CPU-intensive step, done once)
    normalized = np.empty_like(values)
    for i in range(n_cells):
        total = values[i].sum()
        if total == 0:
            normalized[i] = 0
        else:
            normalized[i] = np.log1p(values[i] / total * 1e4)

    # Process in adaptive batches
    i = 0
    while i < n_cells:
        # Determine batch: group cells with similar non-zero counts
        batch_start = i
        max_nz = nonzero_counts[sorted_indices[i]]
        bs = get_batch_size(max_nz)

        # Collect up to bs cells within the safe range
        batch_indices = []
        for j in range(i, min(i + bs, n_cells)):
            idx = sorted_indices[j]
            nz = nonzero_counts[idx]
            # If adding this cell would increase max too much, stop
            if len(batch_indices) > 0 and nz > max_nz * 1.5:
                break
            batch_indices.append(idx)
            max_nz = max(max_nz, nz)

        i = len(batch_indices) + batch_start
        actual_bs = len(batch_indices)

        # Build input tensor
        pretrain_gene_x_list = []
        for idx in batch_indices:
            row = normalized[idx]
            total = values[idx].sum()
            if total == 0:
                total = 1.0
            pretrain_gene_x_list.append(row.tolist() + [4.0, np.log10(total)])

        pretrain_gene_x = torch.tensor(pretrain_gene_x_list, device=device)
        data_gene_ids = torch.arange(19266, device=device).repeat(actual_bs, 1)

        value_labels = pretrain_gene_x > 0
        x, x_padding = gatherData(pretrain_gene_x, value_labels, pad_token_id)

        with torch.no_grad():
            position_gene_ids, _ = gatherData(
                data_gene_ids, value_labels, pad_token_id
            )
            # Fix: map padding positions to seq_len (matching getEncoerDecoderData)
            position_gene_ids[x_padding] = pretrainconfig['seq_len']

            x_tok = pretrainmodel.token_emb(
                torch.unsqueeze(x, 2).float(), output_weight=0
            )
            x_tok += pretrainmodel.pos_emb(position_gene_ids)
            geneemb = pretrainmodel.encoder(x_tok, x_padding)

            # pool_type='all': concat last token, second-to-last, max, mean
            g1 = geneemb[:, -1, :]
            g2 = geneemb[:, -2, :]
            g3, _ = torch.max(geneemb[:, :-2, :], dim=1)
            g4 = torch.mean(geneemb[:, :-2, :], dim=1)
            emb = torch.concat([g1, g2, g3, g4], axis=1)

        # Place embeddings back in original order
        emb_np = emb.detach().cpu().numpy().astype(np.float32)
        for j, idx in enumerate(batch_indices):
            all_embs[idx] = emb_np[j]

    return all_embs


def process_h5ad(h5ad_path, pretrainmodel, pretrainconfig, gene_list, device):
    """Load h5ad, generate embeddings, return AnnData with embeddings as X."""
    adata = sc.read_h5ad(h5ad_path)

    # Extract expression matrix
    idx = adata.obs_names.tolist()
    col = adata.var_names.tolist()
    if issparse(adata.X):
        X = adata.X.toarray()
    else:
        X = adata.X
    df = pd.DataFrame(X, index=idx, columns=col)

    # Align to 19264 genes (always align: pad missing + reorder)
    to_fill = list(set(gene_list) - set(df.columns))
    if to_fill:
        padding_df = pd.DataFrame(
            np.zeros((df.shape[0], len(to_fill))),
            columns=to_fill, index=df.index
        )
        df = pd.concat([df, padding_df], axis=1)
    df = df[gene_list]

    # Generate embeddings
    print(f"  [{h5ad_path.split('/')[-2]}] {os.path.basename(h5ad_path)}: "
          f"{df.shape[0]} cells, {df.shape[1]} genes", flush=True)
    t0 = time.time()
    embs = preprocess_and_embed(df, pretrainmodel, pretrainconfig, device)
    elapsed = time.time() - t0
    print(f"    → {df.shape[0]} cells × {embs.shape[1]} dims, "
          f"{elapsed:.1f}s ({elapsed/df.shape[0]:.3f}s/cell)", flush=True)

    # Create output AnnData with embeddings as X
    out_adata = sc.AnnData(
        X=embs,
        obs=adata.obs.copy(),
    )
    out_adata.uns['embedding_dim'] = embs.shape[1]
    out_adata.uns['model'] = 'scFoundation'
    out_adata.uns['checkpoint'] = CKPT_PATH

    return out_adata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', type=str, required=True, choices=['train', 'test'])
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}')
    print(f"Device: {device}")
    print(f"Split: {args.split}")

    # Load model
    print(f"Loading model from {CKPT_PATH}...")
    pretrainmodel, pretrainconfig = load_model_frommmf(CKPT_PATH, 'cell')
    pretrainmodel.eval()
    pretrainmodel.to(device)
    n_params = sum(p.numel() for p in pretrainmodel.parameters())
    print(f"Model: {n_params:,} params, pad_token_id={pretrainconfig.get('pad_token_id')}")

    # Load gene list
    gene_list_df = pd.read_csv(GENE_LIST_PATH, header=0, delimiter='\t')
    gene_list = list(gene_list_df['gene_name'])
    print(f"Gene list: {len(gene_list)} genes")

    # Process split
    data_dir = os.path.join(DATA_BASE, args.split)
    out_dir = os.path.join(OUT_BASE, args.split)
    os.makedirs(out_dir, exist_ok=True)

    subdirs = sorted(os.listdir(data_dir))
    print(f"\nProcessing {args.split}: {len(subdirs)} subdirectories")
    print(f"  Input:  {data_dir}")
    print(f"  Output: {out_dir}")
    print(f"{'='*60}")

    total_start = time.time()
    total_cells = 0

    for subdir in tqdm(subdirs, desc=f"[{args.split}]"):
        src_dir = os.path.join(data_dir, subdir)
        dst_dir = os.path.join(out_dir, subdir)
        os.makedirs(dst_dir, exist_ok=True)

        # --- control.h5ad ---
        ctrl_src = os.path.join(src_dir, 'control.h5ad')
        ctrl_dst = os.path.join(dst_dir, 'control.h5ad')
        if os.path.exists(ctrl_src):
            try:
                out_adata = process_h5ad(
                    ctrl_src, pretrainmodel, pretrainconfig, gene_list, device
                )
                out_adata.write_h5ad(ctrl_dst)
                total_cells += out_adata.shape[0]
            except Exception as e:
                print(f"    ERROR control: {e}", flush=True)
                import traceback
                traceback.print_exc()

        # --- ground_truth.h5ad ---
        gt_src = os.path.join(src_dir, 'ground_truth.h5ad')
        gt_dst = os.path.join(dst_dir, 'ground_truth.h5ad')
        if os.path.exists(gt_src):
            try:
                out_adata = process_h5ad(
                    gt_src, pretrainmodel, pretrainconfig, gene_list, device
                )
                out_adata.write_h5ad(gt_dst)
                total_cells += out_adata.shape[0]
            except Exception as e:
                print(f"    ERROR ground_truth: {e}", flush=True)
                import traceback
                traceback.print_exc()

        # --- test_case.json (copy) ---
        tc_src = os.path.join(src_dir, 'test_case.json')
        tc_dst = os.path.join(dst_dir, 'test_case.json')
        if os.path.exists(tc_src):
            shutil.copy2(tc_src, tc_dst)

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"[{args.split}] Done! {total_cells:,} cells in {total_elapsed/3600:.1f}h")
    print(f"  Output: {out_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
