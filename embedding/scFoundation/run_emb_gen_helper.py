#!/usr/bin/env python3
"""
Helper script: process a subset of directories on a specific GPU.
Reads directory list from JSON file.

Usage:
  python run_emb_gen_helper.py --split train --gpu 0 --dirs-file /tmp/gpu0_dirs.json
"""
import sys, os, json, time, shutil, argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import scanpy as sc
from scipy.sparse import issparse

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(MODEL_DIR, 'model'))
os.chdir(os.path.join(MODEL_DIR, 'model'))

from load import load_model_frommmf, gatherData

CKPT_PATH = '/data0/models/scFoundation/models.ckpt'
GENE_LIST_PATH = './OS_scRNA_gene_index.19264.tsv'
DATA_BASE = '/data0/redacted_result/iid'
OUT_BASE = '/data0/redacted_result/emb_iid/scFoundation'


def get_batch_size(max_nonzero):
    if max_nonzero <= 2000:  return 8
    elif max_nonzero <= 4000: return 4
    elif max_nonzero <= 6000: return 2
    return 1


def preprocess_and_embed(df, pretrainmodel, pretrainconfig, device):
    n_cells = df.shape[0]
    emb_dim = pretrainconfig['encoder']['hidden_dim'] * 4
    all_embs = np.empty((n_cells, emb_dim), dtype=np.float32)
    pad_token_id = pretrainconfig['pad_token_id']
    seq_len = pretrainconfig['seq_len']

    values = df.values.astype(np.float64)
    nonzero_counts = np.array([(values[i] > 0).sum() for i in range(n_cells)])
    sorted_indices = np.argsort(nonzero_counts)

    normalized = np.empty_like(values)
    for i in range(n_cells):
        total = values[i].sum()
        if total == 0:
            normalized[i] = 0
        else:
            normalized[i] = np.log1p(values[i] / total * 1e4)

    i = 0
    while i < n_cells:
        batch_start = i
        max_nz = nonzero_counts[sorted_indices[i]]
        bs = get_batch_size(max_nz)

        batch_indices = []
        for j in range(i, min(i + bs, n_cells)):
            idx = sorted_indices[j]
            nz = nonzero_counts[idx]
            if len(batch_indices) > 0 and nz > max_nz * 1.5:
                break
            batch_indices.append(idx)
            max_nz = max(max_nz, nz)

        i = len(batch_indices) + batch_start
        actual_bs = len(batch_indices)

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
            # Map padding positions to seq_len (matching getEncoerDecoderData)
            position_gene_ids[x_padding] = seq_len

            x_tok = pretrainmodel.token_emb(
                torch.unsqueeze(x, 2).float(), output_weight=0
            )
            x_tok += pretrainmodel.pos_emb(position_gene_ids)
            geneemb = pretrainmodel.encoder(x_tok, x_padding)

            g1 = geneemb[:, -1, :]
            g2 = geneemb[:, -2, :]
            g3, _ = torch.max(geneemb[:, :-2, :], dim=1)
            g4 = torch.mean(geneemb[:, :-2, :], dim=1)
            emb = torch.concat([g1, g2, g3, g4], axis=1)

        emb_np = emb.detach().cpu().numpy().astype(np.float32)
        for j, idx in enumerate(batch_indices):
            all_embs[idx] = emb_np[j]

    return all_embs


def process_h5ad(h5ad_path, pretrainmodel, pretrainconfig, gene_list, device):
    adata = sc.read_h5ad(h5ad_path)
    col = adata.var_names.tolist()
    X = adata.X.toarray() if issparse(adata.X) else adata.X
    df = pd.DataFrame(X, index=adata.obs_names.tolist(), columns=col)

    # Always align: pad missing genes and reorder to gene_list
    to_fill = list(set(gene_list) - set(df.columns))
    if to_fill:
        padding_df = pd.DataFrame(
            np.zeros((df.shape[0], len(to_fill))),
            columns=to_fill, index=df.index
        )
        df = pd.concat([df, padding_df], axis=1)
    df = df[gene_list]

    print(f"  [{h5ad_path.split('/')[-2]}] {os.path.basename(h5ad_path)}: "
          f"{df.shape[0]} cells, {df.shape[1]} genes", flush=True)
    t0 = time.time()
    embs = preprocess_and_embed(df, pretrainmodel, pretrainconfig, device)
    elapsed = time.time() - t0
    print(f"    -> {df.shape[0]} cells x {embs.shape[1]} dims, "
          f"{elapsed:.1f}s ({elapsed/df.shape[0]:.3f}s/cell)", flush=True)

    out_adata = sc.AnnData(X=embs, obs=adata.obs.copy())
    out_adata.uns['embedding_dim'] = embs.shape[1]
    out_adata.uns['model'] = 'scFoundation'
    return out_adata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', type=str, required=True, choices=['train', 'test'])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--dirs-file', type=str, required=True)
    args = parser.parse_args()

    with open(args.dirs_file) as f:
        target_dirs = json.load(f)

    device = torch.device(f'cuda:{args.gpu}')
    print(f"Device: {device}", flush=True)
    print(f"Split: {args.split}", flush=True)
    print(f"Target dirs: {len(target_dirs)}", flush=True)

    print(f"Loading model from {CKPT_PATH}...", flush=True)
    pretrainmodel, pretrainconfig = load_model_frommmf(CKPT_PATH, 'cell')
    pretrainmodel.eval()
    pretrainmodel.to(device)
    n_params = sum(p.numel() for p in pretrainmodel.parameters())
    print(f"Model: {n_params:,} params", flush=True)

    gene_list_df = pd.read_csv(GENE_LIST_PATH, header=0, delimiter='\t')
    gene_list = list(gene_list_df['gene_name'])
    print(f"Gene list: {len(gene_list)} genes\n", flush=True)

    data_dir = os.path.join(DATA_BASE, args.split)
    out_dir = os.path.join(OUT_BASE, args.split)
    os.makedirs(out_dir, exist_ok=True)

    total_start = time.time()
    total_cells = 0
    errors = []

    for subdir in tqdm(target_dirs, desc=f"[{args.split}_GPU{args.gpu}]"):
        src_dir = os.path.join(data_dir, subdir)
        dst_dir = os.path.join(out_dir, subdir)
        os.makedirs(dst_dir, exist_ok=True)

        for fname in ['control.h5ad', 'ground_truth.h5ad']:
            src = os.path.join(src_dir, fname)
            dst = os.path.join(dst_dir, fname)
            if not os.path.exists(src):
                continue
            # Skip if output already exists
            if os.path.exists(dst):
                print(f"  skip {fname}, already exists", flush=True)
                continue
            try:
                out_adata = process_h5ad(
                    src, pretrainmodel, pretrainconfig, gene_list, device
                )
                out_adata.write_h5ad(dst)
                total_cells += out_adata.shape[0]
                # Clear CUDA cache between files
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"    ERROR {fname}: {e}", flush=True)
                errors.append(f"{subdir}/{fname}: {e}")
                # Try to recover CUDA context
                torch.cuda.empty_cache()
                import traceback
                traceback.print_exc()

        # Copy test_case.json
        tc_src = os.path.join(src_dir, 'test_case.json')
        tc_dst = os.path.join(dst_dir, 'test_case.json')
        if os.path.exists(tc_src):
            shutil.copy2(tc_src, tc_dst)

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"[{args.split}_GPU{args.gpu}] Done! {total_cells:,} cells in {total_elapsed/3600:.1f}h")
    if errors:
        print(f"Errors ({len(errors)}):")
        for e in errors:
            print(f"  {e}")
    print(f"  Output: {out_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
