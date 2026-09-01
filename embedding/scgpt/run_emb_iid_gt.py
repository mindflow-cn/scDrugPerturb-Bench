#!/usr/bin/env python3
"""
Generate scGPT embeddings for ground_truth.h5ad files in IID split data.
Per emb_gen.md spec (updated):
  - Input:  /data0/redacted_result/iid/{train,test}/{benchmark_id}/ground_truth.h5ad
  - Output: /data0/redacted_result/emb_iid/scgpt/{train,test}/{benchmark_id}/ground_truth_embeddings.h5ad
Also copies test_case.json to output directory.
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import scanpy as sc
import torch
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, "/home/user/redacted/scFM/scGPT")

from scgpt.model import TransformerModel
from scgpt.tokenizer import GeneVocab
from scgpt.utils import load_pretrained
from scgpt.tasks.cell_emb import get_batch_cell_embeddings

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_DIR = "/home/user/redacted/scFM/models/whole_human"
SRC_BASE  = "/data0/redacted_result/iid"
DST_BASE  = "/data0/redacted_result/emb_iid/scgpt"
SPLITS    = ["train", "test"]
BATCH_SIZE = 128
MAX_LENGTH = 1200
DEVICE     = "cuda"

# ---------------------------------------------------------------------------
# Load model (once)
# ---------------------------------------------------------------------------
print("[1/4] Loading model...", flush=True)
model_dir = Path(MODEL_DIR)
with open(model_dir / "args.json") as f:
    model_configs = json.load(f)

vocab = GeneVocab.from_file(model_dir / "vocab.json")
for s in ["<pad>", "<cls>", "<eoc>"]:
    if s not in vocab:
        vocab.append_token(s)
vocab.set_default_index(vocab["<pad>"])

dev = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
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
    do_mvc=True, do_dab=False, use_batch_labels=False,
    domain_spec_batchnorm=False, explicit_zero_prob=False,
    use_fast_transformer=True, fast_transformer_backend="flash",
    pre_norm=False,
)
ckpt = torch.load(model_dir / "best_model.pt", map_location=dev)
load_pretrained(model, ckpt, verbose=False)
model.to(dev)
model.eval()
print(f"    Model ready: embsize={model_configs['embsize']}, vocab={len(vocab)}", flush=True)

# ---------------------------------------------------------------------------
# Process
# ---------------------------------------------------------------------------
total_ok = total_err = total_cells = 0
t0 = time.time()

for split in SPLITS:
    src_root = Path(SRC_BASE) / split
    dst_root = Path(DST_BASE) / split

    bench_ids = sorted([d.name for d in src_root.iterdir() if d.is_dir()])
    n_bench = len(bench_ids)
    print(f"\n[{'2' if split=='train' else '3'}/4] Processing {split}: {n_bench} benchmarks", flush=True)

    for i, bid in enumerate(bench_ids):
        h5ad_path = src_root / bid / "ground_truth.h5ad"
        if not h5ad_path.exists():
            print(f"  [{i+1}/{n_bench}] {bid}: SKIP (file missing)", flush=True)
            total_err += 1
            continue

        # Skip if already processed
        out_dir = dst_root / bid
        if (out_dir / "ground_truth_embeddings.h5ad").exists():
            print(f"  [{i+1}/{n_bench}] {bid}: SKIP (already done)", flush=True)
            total_ok += 1
            # Still copy test_case.json if missing
            tc_src = src_root / bid / "test_case.json"
            tc_dst = out_dir / "test_case.json"
            if tc_src.exists() and not tc_dst.exists():
                shutil.copy2(tc_src, tc_dst)
            continue

        try:
            adata = sc.read_h5ad(h5ad_path)
            n_cells, n_genes = adata.shape

            # Map genes → vocab
            gene_names = adata.var.index.astype(str).tolist()
            gene_ids = np.array([vocab[g] if g in vocab else -1 for g in gene_names])
            keep = gene_ids >= 0
            n_match = int(keep.sum())

            if n_match == 0:
                raise RuntimeError("Zero genes matched in vocabulary")

            # Filter genes & remove zero-expression cells
            adata = adata[:, keep]
            gene_ids = gene_ids[keep]
            adata.var["id_in_vocab"] = gene_ids

            from scipy.sparse import issparse
            nnz = (adata.X > 0).sum(axis=1)
            nnz = np.array(nnz).flatten() if issparse(adata.X) else nnz.flatten()
            cell_keep = nnz > 0
            if not cell_keep.all():
                adata = adata[cell_keep, :]
                n_cells = adata.shape[0]

            # Generate embeddings
            emb = get_batch_cell_embeddings(
                adata, model=model, vocab=vocab,
                max_length=MAX_LENGTH, batch_size=BATCH_SIZE,
                model_configs=model_configs, gene_ids=gene_ids,
            )

            # Save as h5ad (embeddings + obs metadata)
            obs_cols = [c for c in ["cell_type", "orig.ident", "nCount_RNA",
                                     "nFeature_RNA", "percent.mt"]
                        if c in adata.obs.columns]
            emb_adata = sc.AnnData(
                X=emb, obs=adata.obs[obs_cols].copy() if obs_cols else None,
                dtype="float32",
            )
            emb_adata.obs_names = adata.obs_names

            out_dir.mkdir(parents=True, exist_ok=True)
            emb_adata.write(out_dir / "ground_truth_embeddings.h5ad")

            # Also copy test_case.json to output
            tc_src = src_root / bid / "test_case.json"
            if tc_src.exists():
                shutil.copy2(tc_src, out_dir / "test_case.json")

            total_ok += 1
            total_cells += emb.shape[0]
            pct = 100 * n_match / n_genes
            print(f"  [{i+1}/{n_bench}] {bid}: OK "
                  f"({emb.shape[0]} cells, {emb.shape[1]} dim, genes {n_match}/{n_genes}={pct:.1f}%)",
                  flush=True)

        except Exception as e:
            print(f"  [{i+1}/{n_bench}] {bid}: ERROR {e}", flush=True)
            total_err += 1

elapsed = time.time() - t0
print(f"\n[4/4] Done. OK={total_ok} ERR={total_err} cells={total_cells} "
      f"time={elapsed/60:.1f}min", flush=True)
