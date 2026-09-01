#!/usr/bin/env python3
"""Overflow worker — writes to /home/user/ when /data0 is full."""
import os, sys, shutil, logging, tempfile
from pathlib import Path
import numpy as np, pandas as pd, anndata, scanpy as sc

sys.path.insert(0, str(Path(__file__).parent))

MODEL_DIR = "/data0/models/Geneformer/Geneformer-V2-316M"
DATA_BASE = Path("/data0/redacted_result/iid")
OUTPUT_BASE = Path("/home/user/emb_iid_overflow/Geneformer")  # ← root FS
BATCH_SIZE = 64

def preprocess_h5ad(adata_path, control_adata=None):
    adata = sc.read_h5ad(adata_path)
    if not adata.obs_names.is_unique:
        adata.obs_names_make_unique()
    if adata.var.shape[1] == 0 and control_adata is not None:
        common_genes = list(adata.var.index)
        adata.var = control_adata.var.loc[common_genes]
    if "ensembl_id" not in adata.var.columns:
        if "gene_ids" in adata.var.columns:
            adata.var["ensembl_id"] = adata.var["gene_ids"].astype(str)
        else:
            adata.var["ensembl_id"] = [str(g) for g in adata.var.index]
    if "n_counts" not in adata.obs.columns:
        if "n_umi" in adata.obs.columns:
            adata.obs["n_counts"] = adata.obs["n_umi"].astype(int)
        elif "nCount_RNA" in adata.obs.columns:
            adata.obs["n_counts"] = adata.obs["nCount_RNA"].astype(int)
        else:
            if "counts" in adata.layers:
                total_counts = np.array(adata.layers["counts"].sum(axis=1)).flatten()
            else:
                total_counts = np.array(adata.X.sum(axis=1)).flatten()
            adata.obs["n_counts"] = total_counts.astype(int)
    adata.obs["cell_barcode"] = list(adata.obs.index)
    return adata

def csv_to_h5ad(csv_path, orig, output_path):
    df = pd.read_csv(csv_path, index_col=0)
    bc = df["cell_barcode"].values if "cell_barcode" in df.columns else None
    emb_cols = [c for c in df.columns if c != "cell_barcode"]
    emb = df[emb_cols].values.astype(np.float32)
    obs = orig.obs.copy()
    if bc is not None:
        matched = [b for b in bc if b in obs.index]
        if len(matched) == len(bc):
            obs_matched = obs.loc[bc]
        else:
            mask = [b in obs.index for b in bc]
            emb, bc = emb[mask], bc[mask]
            obs_matched = obs.loc[bc] if matched else obs.iloc[:len(bc)]
    else:
        obs_matched = obs.iloc[:emb.shape[0]]; bc = obs_matched.index
    obs_cols = ["cell_type","orig.ident","nCount_RNA","nFeature_RNA","percent.mt"]
    cols = [c for c in obs_cols if c in obs_matched.columns]
    if cols: obs_matched = obs_matched[cols]
    r = anndata.AnnData(X=emb, obs=obs_matched); r.obs.index = bc
    r.write_h5ad(output_path)

def main():
    gpu_id = sys.argv[1]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    dirs_file = Path(sys.argv[2])
    split = sys.argv[3]
    from geneformer import TranscriptomeTokenizer, EmbExtractor

    logging.basicConfig(level=logging.INFO,
        format=f"%(asctime)s [GPU{gpu_id}⚡] [%(levelname)s] %(message)s")
    logger = logging.getLogger("geneformer")

    data_dir = DATA_BASE / split
    output_dir = OUTPUT_BASE / split
    dirnames = [l.strip() for l in dirs_file.read_text().splitlines() if l.strip()]
    dirs = [(data_dir / d, output_dir / d) for d in dirnames]
    logger.info(f"OVERFLOW worker BATCH={BATCH_SIZE} {split}: {len(dirs)} dirs → {OUTPUT_BASE}")

    tk = TranscriptomeTokenizer(
        custom_attr_name_dict={"cell_barcode":"cell_barcode"},
        nproc=1, chunk_size=512, model_input_size=4096,
        special_token=True, collapse_gene_ids=True, model_version="V2")
    embex = EmbExtractor(
        model_type="Pretrained", num_classes=0, emb_mode="cls",
        cell_emb_style="mean_pool", filter_data=None, max_ncells=None,
        emb_layer=-1, emb_label=["cell_barcode"],
        forward_batch_size=BATCH_SIZE, nproc=1,
        summary_stat=None, model_version="V2")

    for i, (subdir, out) in enumerate(dirs):
        logger.info(f"[{i+1}/{len(dirs)}] {subdir.name}")
        ctrl = subdir / "control.h5ad"; gt = subdir / "ground_truth.h5ad"
        tc_path = subdir / "test_case.json"
        if not ctrl.exists(): logger.warning("no control"); continue
        out.mkdir(parents=True, exist_ok=True)
        co, go = out / "control_embeddings.h5ad", out / "ground_truth_embeddings.h5ad"
        try:
            control_adata = sc.read_h5ad(ctrl)
        except Exception as e:
            logger.error(f"read fail: {e}"); continue
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            if not co.exists():
                ad = preprocess_h5ad(ctrl); ad.write_h5ad(td_path / "t.h5ad")
                tc_data, cm, tc2 = tk.tokenize_anndata(td_path / "t.h5ad", file_format="h5ad")
                if len(tc_data):
                    ds = tk.create_dataset(tc_data, cm, tc2)
                    ds.save_to_disk(str(td_path / "ds"))
                    embex.extract_embs(model_directory=MODEL_DIR, input_data_file=str(td_path / "ds"),
                        output_directory=str(td), output_prefix="e", output_torch_embs=False)
                    csv_p = td_path / "e.csv"
                    if csv_p.exists():
                        csv_to_h5ad(csv_p, ad, co)
                        logger.info(f"  Saved: {ad.shape[0]} cells x 1152 dims")
            else:
                logger.info("  control skip")
            if gt.exists() and not go.exists():
                ad = preprocess_h5ad(gt, control_adata=control_adata)
                ad.write_h5ad(td_path / "t.h5ad")
                tc_data, cm, tc2 = tk.tokenize_anndata(td_path / "t.h5ad", file_format="h5ad")
                if len(tc_data):
                    ds = tk.create_dataset(tc_data, cm, tc2)
                    ds.save_to_disk(str(td_path / "ds"))
                    embex.extract_embs(model_directory=MODEL_DIR, input_data_file=str(td_path / "ds"),
                        output_directory=str(td), output_prefix="e", output_torch_embs=False)
                    csv_p = td_path / "e.csv"
                    if csv_p.exists():
                        csv_to_h5ad(csv_p, ad, go)
                        logger.info(f"  Saved: {ad.shape[0]} cells x 1152 dims")
            for f in td_path.glob("*"):
                if f.is_file(): f.unlink()
                elif f.is_dir(): shutil.rmtree(f, ignore_errors=True)
        if tc_path.exists(): shutil.copy2(tc_path, out / "test_case.json")
    logger.info(f"Done! {len(dirs)} dirs.")

if __name__ == "__main__":
    main()
