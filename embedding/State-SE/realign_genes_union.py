#!/usr/bin/env python3
"""
Regenerate combined h5ad files with consistent gene dimensions using the UNION of all genes.

For each combined h5ad file, pad X to include all genes across all datasets,
with zeros for genes not present in that dataset's original gene set.
This ensures all files have the same n_genes, enabling output_space=all training.
"""

import os
import sys
import numpy as np
import h5py
from scipy import sparse
from tqdm import tqdm

TRAIN_DIR = "/data1/redacted/combined_iid/scFoundation/train"
TEST_DIR = "/data1/redacted/combined_iid/scFoundation/test"
OUTPUT_TRAIN_DIR = "/data1/redacted/combined_iid_union/scFoundation/train"
OUTPUT_TEST_DIR = "/data1/redacted/combined_iid_union/scFoundation/test"


def get_all_genes(dirs):
    """Collect union of all genes across all h5ad files."""
    all_genes = set()
    gene_sets = {}  # file -> set of genes

    for d in dirs:
        files = sorted([f for f in os.listdir(d) if f.endswith('.h5ad')])
        for f in tqdm(files, desc=f"Scanning {os.path.basename(d)}"):
            fpath = os.path.join(d, f)
            with h5py.File(fpath, 'r') as h5:
                try:
                    genes = list(h5['var/_index'][:].astype(str))
                except KeyError:
                    try:
                        genes = list(h5['var/feature'][:].astype(str))
                    except KeyError:
                        genes = [str(i) for i in range(h5['X'].attrs['shape'][1])]
                gene_sets[fpath] = set(genes)
                all_genes.update(genes)

    # Create canonical ordered list
    gene_list = sorted(all_genes)
    gene_to_idx = {g: i for i, g in enumerate(gene_list)}

    return gene_list, gene_to_idx, gene_sets


def remap_x_matrix(h5, gene_to_idx, n_union_genes, orig_genes):
    """
    Create a new sparse X matrix with dimensions [n_cells, n_union_genes].
    Maps existing genes to their positions in the union gene set.
    """
    n_cells = h5['X'].attrs['shape'][0]
    n_orig_genes = len(orig_genes)

    # Build mapping from original gene index to union gene index
    orig_to_union = np.array([gene_to_idx.get(g, -1) for g in orig_genes], dtype=np.int64)
    valid_mask = orig_to_union >= 0

    # Read original X matrix
    x_attrs = dict(h5['X'].attrs)
    encoding_type = x_attrs.get('encoding-type', 'array')

    if encoding_type == 'csr_matrix':
        # Read CSR components
        data = h5['X/data'][:]
        indices = h5['X/indices'][:]
        indptr = h5['X/indptr'][:]
        orig_shape = tuple(x_attrs['shape'])

        # Map indices from original gene space to union gene space
        new_indices = orig_to_union[indices]
        # Filter out indices that map to unknown genes (shouldn't happen)
        valid = new_indices >= 0

        if valid.all():
            new_data = data
            new_indices_mapped = new_indices
        else:
            new_data = data[valid]
            new_indices_mapped = new_indices[valid]
            # Need to fix indptr
            new_indptr = np.zeros_like(indptr)
            curr = 0
            for i in range(len(indptr) - 1):
                start, end = indptr[i], indptr[i + 1]
                row_valid = valid[start:end]
                new_indptr[i + 1] = new_indptr[i] + row_valid.sum()
            indptr = new_indptr

        new_x = sparse.csr_matrix((new_data, new_indices_mapped, indptr),
                                   shape=(n_cells, n_union_genes))
    elif encoding_type == 'csc_matrix':
        data = h5['X/data'][:]
        indices = h5['X/indices'][:]
        indptr = h5['X/indptr'][:]

        new_indices = orig_to_union[indices]
        valid = new_indices >= 0

        if valid.all():
            new_data = data
            new_indices_mapped = new_indices
        else:
            new_data = data[valid]
            new_indices_mapped = new_indices[valid]
            new_indptr = np.zeros_like(indptr)
            curr = 0
            for i in range(len(indptr) - 1):
                start, end = indptr[i], indptr[i + 1]
                col_valid = valid[start:end]
                new_indptr[i + 1] = new_indptr[i] + col_valid.sum()
            indptr = new_indptr

        new_x = sparse.csc_matrix((new_data, new_indices_mapped, indptr),
                                   shape=(n_cells, n_union_genes))
        new_x = new_x.tocsr()
    else:
        # Dense array
        x = h5['X'][:]
        if sparse.issparse(x):
            x = x.toarray()
        new_x = np.zeros((n_cells, n_union_genes), dtype=x.dtype)
        for orig_idx, union_idx in enumerate(orig_to_union):
            if union_idx >= 0:
                new_x[:, union_idx] = x[:, orig_idx]
        new_x = sparse.csr_matrix(new_x)

    return new_x


def process_file(fpath, output_path, gene_to_idx, n_union_genes, gene_sets):
    """Process a single h5ad file, creating a gene-aligned version."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with h5py.File(fpath, 'r') as h5_in:
        # Get original genes
        try:
            orig_genes = list(h5_in['var/_index'][:].astype(str))
        except KeyError:
            try:
                orig_genes = list(h5_in['var/feature'][:].astype(str))
            except KeyError:
                orig_genes = [str(i) for i in range(h5_in['X'].attrs['shape'][1])]

        # Create new X matrix
        new_x = remap_x_matrix(h5_in, gene_to_idx, n_union_genes, orig_genes)

        # Write new h5ad file
        # We need to use anndata to properly write the file
        import anndata as ad

        # Read original anndata
        adata = ad.read_h5ad(fpath)

        # Create new X
        new_x_csr = new_x.tocsr()

        # Create new adata with union genes
        from scipy import sparse as sp

        # Build new obs (keep same)
        new_obs = adata.obs.copy()

        # Build new var with union genes
        import pandas as pd
        union_gene_list = sorted(gene_to_idx.keys(), key=lambda g: gene_to_idx[g])
        new_var = pd.DataFrame({'gene_names': union_gene_list})
        new_var.index = union_gene_list

        # Create new AnnData
        new_adata = ad.AnnData(
            X=new_x_csr,
            obs=new_obs,
            var=new_var,
        )

        # Copy obsm (embeddings remain unchanged)
        for key in adata.obsm_keys():
            new_adata.obsm[key] = adata.obsm[key]

        # Copy uns
        for key in adata.uns_keys():
            new_adata.uns[key] = adata.uns[key]

        # Write
        new_adata.write_h5ad(output_path)

        return True


def main():
    dirs = [TRAIN_DIR, TEST_DIR]

    print("Step 1: Finding gene union across all files...")
    gene_list, gene_to_idx, gene_sets = get_all_genes(dirs)
    n_union_genes = len(gene_list)
    print(f"Union gene count: {n_union_genes}")

    print("\nStep 2: Processing train files...")
    train_files = sorted([f for f in os.listdir(TRAIN_DIR) if f.endswith('.h5ad')])
    for f in tqdm(train_files, desc="Train"):
        fpath = os.path.join(TRAIN_DIR, f)
        output_path = os.path.join(OUTPUT_TRAIN_DIR, f)
        try:
            process_file(fpath, output_path, gene_to_idx, n_union_genes, gene_sets)
        except Exception as e:
            print(f"Error processing {f}: {e}")

    print("\nStep 3: Processing test files...")
    test_files = sorted([f for f in os.listdir(TEST_DIR) if f.endswith('.h5ad')])
    for f in tqdm(test_files, desc="Test"):
        fpath = os.path.join(TEST_DIR, f)
        output_path = os.path.join(OUTPUT_TEST_DIR, f)
        try:
            process_file(fpath, output_path, gene_to_idx, n_union_genes, gene_sets)
        except Exception as e:
            print(f"Error processing {f}: {e}")

    print(f"\nDone! Output: {OUTPUT_TRAIN_DIR} and {OUTPUT_TEST_DIR}")
    print(f"All files have {n_union_genes} genes in X.")


if __name__ == "__main__":
    main()
