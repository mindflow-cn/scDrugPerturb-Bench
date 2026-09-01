#!/usr/bin/env python3
"""
Merge all per-benchmark h5ad files into single train/test files.
This eliminates the 132-file DataLoader bottleneck that causes deadlocks.

Output:
  {output_dir}/merged_train.h5ad  — all train benchmarks concatenated
  {output_dir}/merged_test.h5ad   — all test benchmarks concatenated
  {output_dir}/train_iid.toml     — updated TOML config
"""
import os, sys, numpy as np, anndata as ad, pandas as pd
from scipy import sparse
from tqdm import tqdm
import gc

def merge_files(input_dir, output_path, split_name):
    """Merge all .h5ad files in input_dir into one output file."""
    files = sorted([f for f in os.listdir(input_dir) if f.endswith('.h5ad')])
    if not files:
        print(f"No files in {input_dir}")
        return None

    print(f"\n=== Merging {len(files)} {split_name} files ===")

    X_parts = []
    obs_parts = []
    emb_parts = []
    var_ref = None

    for f in tqdm(files, desc=split_name):
        fpath = os.path.join(input_dir, f)
        adata = ad.read_h5ad(fpath)

        # Verify gene consistency
        if var_ref is None:
            var_ref = list(adata.var_names)
        else:
            assert list(adata.var_names) == var_ref, f"Gene mismatch in {f}"

        # Collect X
        x = adata.X
        if sparse.issparse(x):
            x = x.tocsr()
        else:
            x = sparse.csr_matrix(x)
        X_parts.append(x)

        # Collect obs
        obs_parts.append(adata.obs.copy())

        # Collect embeddings from obsm
        emb_keys = list(adata.obsm.keys())
        if emb_keys:
            emb_parts.append({k: adata.obsm[k].copy() for k in emb_keys})

        del adata
        gc.collect()

    # Concatenate
    print("Concatenating X...")
    X_merged = sparse.vstack(X_parts, format='csr')
    del X_parts
    gc.collect()

    print("Concatenating obs...")
    obs_merged = pd.concat(obs_parts, axis=0, ignore_index=True)
    del obs_parts
    gc.collect()

    print("Building AnnData...")
    var_df = pd.DataFrame(index=var_ref)
    var_df['gene_names'] = var_ref

    adata_merged = ad.AnnData(X=X_merged, obs=obs_merged, var=var_df)

    # Merge embeddings
    if emb_parts:
        for key in emb_parts[0].keys():
            print(f"Concatenating obsm['{key}']...")
            all_embs = [e[key] for e in emb_parts]
            merged_emb = np.concatenate(all_embs, axis=0)
            adata_merged.obsm[key] = merged_emb.astype(np.float32)
            del all_embs
            gc.collect()

    # Preserve uns metadata
    adata_merged.uns['log1p'] = True

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    adata_merged.write_h5ad(output_path)
    print(f"Wrote {output_path}: {adata_merged.n_obs} obs x {adata_merged.n_vars} vars")

    return adata_merged


def generate_toml(train_path, test_path, output_toml):
    """Generate minimal TOML config for merged files."""
    lines = []
    lines.append("[datasets]")
    train_bid = os.path.basename(train_path).replace('.h5ad', '')
    test_bid = os.path.basename(test_path).replace('.h5ad', '')
    lines.append(f'"{train_bid}" = "{train_path}"')
    lines.append(f'"{test_bid}" = "{test_path}"')
    lines.append("")
    lines.append("[training]")
    lines.append(f'"{train_bid}" = "train"')
    lines.append("")
    lines.append("[zeroshot]")
    # For zeroshot, use the first cell_type
    adata_test = ad.read_h5ad(test_path)
    ct = list(adata_test.obs['cell_type'].unique())[0]
    lines.append(f'"{test_bid}.{ct}" = "test"')
    lines.append("")
    lines.append("[fewshot]")

    os.makedirs(os.path.dirname(output_toml), exist_ok=True)
    with open(output_toml, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"TOML: {output_toml}")


def main():
    tasks = [
        {
            "name": "scFoundation",
            "train_dir": "/data1/redacted/combined_iid_union/scFoundation/train",
            "test_dir": "/data1/redacted/combined_iid_union/scFoundation/test",
            "output_dir": "/data1/redacted/merged_iid/scFoundation",
        },
        {
            "name": "scGPT",
            "train_dir": "/data1/redacted/combined_iid_union/scgpt/train",
            "test_dir": "/data1/redacted/combined_iid_union/scgpt/test",
            "output_dir": "/data1/redacted/merged_iid/scgpt",
        },
    ]

    for task in tasks:
        print(f"\n{'='*60}")
        print(f"Processing {task['name']}")
        print(f"{'='*60}")

        out_dir = task["output_dir"]

        # Merge train
        train_out = os.path.join(out_dir, "merged_train.h5ad")
        merge_files(task["train_dir"], train_out, f"{task['name']}_train")

        # Merge test
        test_out = os.path.join(out_dir, "merged_test.h5ad")
        merge_files(task["test_dir"], test_out, f"{task['name']}_test")

        # Generate TOML
        toml_out = os.path.join(out_dir, "train_iid.toml")
        generate_toml(train_out, test_out, toml_out)

        # Clean up to free memory
        gc.collect()

    print("\n" + "="*60)
    print("All merges complete!")
    print("="*60)


if __name__ == "__main__":
    main()
