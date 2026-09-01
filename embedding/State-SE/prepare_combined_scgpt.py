#!/usr/bin/env python3
"""
Prepare combined h5ad files for scGPT embedding-based ST model training.
Combines gene expression (from /data0/.../iid/) with scGPT embeddings (512-dim)
into unified h5ad files with gene alignment to the union gene set.
"""
import os, sys, numpy as np, h5py, anndata as ad, pandas as pd
from scipy import sparse
from tqdm import tqdm
from collections import defaultdict

# === CONFIG ===
IID_TRAIN = "/data0/redacted_result/iid/train"
IID_TEST = "/data0/redacted_result/iid/test"
EMB_TRAIN = "/data0/redacted_result/emb_iid/scgpt/train"
EMB_TEST = "/data0/redacted_result/emb_iid/scgpt/test"
OUT_TRAIN = "/data1/redacted/combined_iid_union/scgpt/train"
OUT_TEST = "/data1/redacted/combined_iid_union/scgpt/test"
EMBED_KEY = "X_scgpt"  # obsm key for scGPT embeddings


def get_benchmark_ids(base_dir):
    return sorted([d for d in os.listdir(base_dir)
                   if os.path.isdir(os.path.join(base_dir, d))])


def reconcile_cell_types(ctrl, gt):
    """Fix cell_type mismatch between control and ground_truth."""
    ctrl_cts = set(ctrl.obs['cell_type'].unique())
    gt_cts = set(gt.obs['cell_type'].unique())
    if ctrl_cts != gt_cts:
        # Use GT's cell_type for all
        gt_ct = list(gt_cts)[0]
        ctrl.obs['cell_type'] = gt_ct
        print(f"    Fixed cell_type: ctrl {ctrl_cts} -> {gt_ct}")
    return ctrl, gt


def build_combined(ctrl_orig, gt_orig, ctrl_emb, gt_emb, bid):
    """Build combined AnnData from original gene expr and scGPT embeddings."""
    ctrl_orig, gt_orig = reconcile_cell_types(ctrl_orig, gt_orig)

    # Reorder GT genes to match control gene order
    common_genes = [g for g in ctrl_orig.var_names if g in gt_orig.var_names]
    if len(common_genes) < len(ctrl_orig.var_names) * 0.9:
        print(f"  WARNING: {bid} only {len(common_genes)}/{len(ctrl_orig.var_names)} common genes")
    ctrl_orig = ctrl_orig[:, common_genes]
    gt_orig = gt_orig[:, common_genes]

    n_ctrl, n_genes = ctrl_orig.shape
    n_gt = gt_orig.n_obs

    # --- Build obs ---
    ctrl_drug = ctrl_orig.obs['orig.ident'].astype(str).values
    gt_drug = gt_orig.obs['orig.ident'].astype(str).values

    ctrl_ct = ctrl_orig.obs['cell_type'].astype(str).values
    gt_ct = gt_orig.obs['cell_type'].astype(str).values

    ctrl_sid = np.array([f"{bid}/control"] * n_ctrl)
    gt_sid = np.array([f"{bid}/ground_truth"] * n_gt)

    ctrl_cond = np.full(n_ctrl, "C")
    gt_cond = np.array(["T"] * n_gt)

    obs = pd.DataFrame({
        "drug": np.concatenate([ctrl_drug, gt_drug]),
        "cell_type": np.concatenate([ctrl_ct, gt_ct]),
        "sample_id": np.concatenate([ctrl_sid, gt_sid]),
        "condition": np.concatenate([ctrl_cond, gt_cond]),
    })

    # --- Build X (gene expression) ---
    x_ctrl = ctrl_orig.X
    x_gt = gt_orig.X
    if sparse.issparse(x_ctrl):
        x_ctrl = x_ctrl.tocsr()
    else:
        x_ctrl = sparse.csr_matrix(x_ctrl)
    if sparse.issparse(x_gt):
        x_gt = x_gt.tocsr()
    else:
        x_gt = sparse.csr_matrix(x_gt)
    x_combined = sparse.vstack([x_ctrl, x_gt], format='csr')

    # --- Build var ---
    var = pd.DataFrame(index=common_genes)
    var['gene_names'] = common_genes

    # --- Build embeddings ---
    # scGPT embeddings are in X of emb files, align cell order
    emb_ctrl = ctrl_emb.X
    emb_gt = gt_emb.X
    if sparse.issparse(emb_ctrl):
        emb_ctrl = emb_ctrl.toarray()
    if sparse.issparse(emb_gt):
        emb_gt = emb_gt.toarray()
    emb_combined = np.concatenate([emb_ctrl, emb_gt], axis=0)

    adata = ad.AnnData(X=x_combined, obs=obs, var=var)
    adata.obsm[EMBED_KEY] = emb_combined.astype(np.float32)
    adata.uns['log1p'] = True

    return adata


def collect_gene_union(train_dir, test_dir):
    """Collect union gene set from all combined files."""
    all_genes = set()
    for d in [train_dir, test_dir]:
        for f in tqdm(sorted(os.listdir(d)), desc=f"Scan genes {os.path.basename(d)}"):
            if not f.endswith('.h5ad'):
                continue
            with h5py.File(os.path.join(d, f), 'r') as h5:
                try:
                    genes = list(h5['var/_index'][:].astype(str))
                except:
                    try:
                        genes = list(h5['var/feature'][:].astype(str))
                    except:
                        genes = []
                all_genes.update(genes)
    gene_list = sorted(all_genes)
    return gene_list, {g: i for i, g in enumerate(gene_list)}


def pad_to_union(fpath, outpath, gene_to_idx, n_total):
    """Pad sparse X matrix to union gene set."""
    adata = ad.read_h5ad(fpath)
    orig_genes = list(adata.var_names.astype(str))
    orig_to_union = np.array([gene_to_idx.get(g, -1) for g in orig_genes], dtype=np.int64)

    x_orig = adata.X
    if sparse.issparse(x_orig):
        x_orig = x_orig.tocoo()
    else:
        x_orig = sparse.coo_matrix(x_orig)

    new_col = orig_to_union[x_orig.col]
    keep = new_col >= 0
    new_x = sparse.csr_matrix(
        (x_orig.data[keep], (x_orig.row[keep], new_col[keep])),
        shape=(adata.n_obs, n_total)
    )

    union_genes = sorted(gene_to_idx.keys(), key=lambda g: gene_to_idx[g])
    new_var = pd.DataFrame(index=union_genes)
    new_var['gene_names'] = union_genes

    new_adata = ad.AnnData(
        X=new_x, obs=adata.obs.copy(), var=new_var,
        uns=dict(adata.uns) if adata.uns else {},
    )
    for k in adata.obsm.keys():
        new_adata.obsm[k] = adata.obsm[k]

    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    new_adata.write_h5ad(outpath)


def main():
    benchmarks = get_benchmark_ids(IID_TRAIN)
    print(f"Found {len(benchmarks)} benchmarks")

    # Temp dir for pre-alignment combined files
    tmp_train = "/data1/redacted/combined_iid/scgpt/train"
    tmp_test = "/data1/redacted/combined_iid/scgpt/test"

    # Step 1: Build combined files
    for split, iid_dir, emb_dir, tmp_dir in [
        ("train", IID_TRAIN, EMB_TRAIN, tmp_train),
        ("test", IID_TEST, EMB_TEST, tmp_test),
    ]:
        os.makedirs(tmp_dir, exist_ok=True)
        benchmarks_split = get_benchmark_ids(iid_dir)
        print(f"\n=== Building {split} files ({len(benchmarks_split)} benchmarks) ===")
        for bid in tqdm(benchmarks_split, desc=split):
            outpath = os.path.join(tmp_dir, f"{bid}.h5ad")
            if os.path.exists(outpath):
                continue

            try:
                ctrl_orig = ad.read_h5ad(os.path.join(iid_dir, bid, "control.h5ad"))
                gt_orig = ad.read_h5ad(os.path.join(iid_dir, bid, "ground_truth.h5ad"))
                ctrl_emb = ad.read_h5ad(os.path.join(emb_dir, bid, "control_embeddings.h5ad"))
                gt_emb = ad.read_h5ad(os.path.join(emb_dir, bid, "ground_truth_embeddings.h5ad"))
                combined = build_combined(ctrl_orig, gt_orig, ctrl_emb, gt_emb, bid)
                combined.write_h5ad(outpath)
            except Exception as e:
                print(f"  ERROR {bid}: {e}")

    # Step 2: Collect gene union
    print("\n=== Collecting gene union ===")
    gene_list, gene_to_idx = collect_gene_union(tmp_train, tmp_test)
    n_total = len(gene_list)
    print(f"Union genes: {n_total}")

    # Step 3: Pad to union
    for tmp_dir, out_dir in [(tmp_train, OUT_TRAIN), (tmp_test, OUT_TEST)]:
        os.makedirs(out_dir, exist_ok=True)
        files = sorted([f for f in os.listdir(tmp_dir) if f.endswith('.h5ad')])
        print(f"\n=== Padding {len(files)} {os.path.basename(tmp_dir)} files to {n_total} genes ===")
        for f in tqdm(files):
            pad_to_union(
                os.path.join(tmp_dir, f),
                os.path.join(out_dir, f),
                gene_to_idx, n_total
            )

    print(f"\nDone! {OUT_TRAIN} and {OUT_TEST}")


if __name__ == "__main__":
    main()
