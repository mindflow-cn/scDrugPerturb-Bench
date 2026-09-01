#!/usr/bin/env python3
"""
Fast gene realignment: pad all combined h5ad files to the UNION gene set.
Uses h5py for reading + anndata for writing. Much faster than loading full anndata.
"""

import os, sys, numpy as np, h5py, anndata as ad, pandas as pd
from scipy import sparse
from tqdm import tqdm
from collections import defaultdict

TRAIN_DIR = "/data1/redacted/combined_iid/scFoundation/train"
TEST_DIR = "/data1/redacted/combined_iid/scFoundation/test"
OUT_TRAIN = "/data1/redacted/combined_iid_union/scFoundation/train"
OUT_TEST = "/data1/redacted/combined_iid_union/scFoundation/test"


def collect_gene_sets():
    """Collect gene sets from all files and build union mapping."""
    all_genes = set()
    file_genes = {}

    for d in [TRAIN_DIR, TEST_DIR]:
        for f in sorted(os.listdir(d)):
            if not f.endswith('.h5ad'):
                continue
            fpath = os.path.join(d, f)
            with h5py.File(fpath, 'r') as h5:
                try:
                    genes = list(h5['var/_index'][:].astype(str))
                except:
                    try:
                        genes = list(h5['var/feature'][:].astype(str))
                    except:
                        genes = [str(i) for i in range(h5['X'].attrs['shape'][1])]
            file_genes[fpath] = genes
            all_genes.update(genes)

    gene_list = sorted(all_genes)
    gene_to_idx = {g: i for i, g in enumerate(gene_list)}
    return gene_list, gene_to_idx, file_genes


def process_file(fpath, outpath, gene_to_idx, n_total):
    """Pad X matrix to union gene set. Fast: reads X directly from h5py."""
    adata = ad.read_h5ad(fpath)

    # Get original genes
    try:
        orig_genes = list(adata.var_names.astype(str))
    except:
        orig_genes = list(adata.var.index.astype(str))

    orig_to_union = np.array([gene_to_idx.get(g, -1) for g in orig_genes], dtype=np.int64)
    valid = orig_to_union >= 0
    n_orig = len(orig_genes)

    # Build new X: copy existing data, pad with zeros
    x_orig = adata.X
    if sparse.issparse(x_orig):
        x_orig = x_orig.tocoo()
    else:
        x_orig = sparse.coo_matrix(x_orig)

    # Map columns from original gene indices to union gene indices
    new_col = orig_to_union[x_orig.col]
    # Only keep valid mappings (should be all, but be safe)
    keep = new_col >= 0
    new_x = sparse.csr_matrix(
        (x_orig.data[keep], (x_orig.row[keep], new_col[keep])),
        shape=(adata.n_obs, n_total)
    )

    # Build new var
    union_genes = sorted(gene_to_idx.keys(), key=lambda g: gene_to_idx[g])
    new_var = pd.DataFrame(index=union_genes)
    new_var['gene_names'] = union_genes

    # Create new AnnData
    new_adata = ad.AnnData(
        X=new_x, obs=adata.obs.copy(), var=new_var,
        uns=dict(adata.uns) if adata.uns else {},
    )
    for k in adata.obsm_keys():
        new_adata.obsm[k] = adata.obsm[k]

    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    new_adata.write_h5ad(outpath)


def main():
    print("Collecting gene sets...")
    gene_list, gene_to_idx, file_genes = collect_gene_sets()
    n_total = len(gene_list)
    print(f"Union genes: {n_total}")

    for src_dir, out_dir in [(TRAIN_DIR, OUT_TRAIN), (TEST_DIR, OUT_TEST)]:
        files = sorted([f for f in os.listdir(src_dir) if f.endswith('.h5ad')])
        print(f"\nProcessing {len(files)} files in {os.path.basename(src_dir)}...")
        for f in tqdm(files):
            process_file(
                os.path.join(src_dir, f),
                os.path.join(out_dir, f),
                gene_to_idx, n_total
            )

    print(f"\nDone. Output: {OUT_TRAIN}, {OUT_TEST}")


if __name__ == "__main__":
    main()
