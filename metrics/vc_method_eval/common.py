from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, issparse
from scipy.stats import pearsonr, spearmanr


@dataclass
class BaseArgs:
    adata_pred: str
    adata_real: str
    outdir: str
    pert_col: str
    control_pert: str
    backed: bool
    chunk_size: int
    embed_key: str | None
    max_cells_per_pert: int
    random_seed: int


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--adata-pred", type=str, required=True)
    parser.add_argument("--adata-real", type=str, required=True)
    parser.add_argument("--outdir", type=str, required=True)
    parser.add_argument("--pert-col", type=str, default="pert_name")
    parser.add_argument("--control-pert", type=str, required=True)
    parser.add_argument("--backed", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--embed-key", type=str, default=None)
    parser.add_argument("--max-cells-per-pert", type=int, default=1024)
    parser.add_argument("--random-seed", type=int, default=42)


def parse_base_args(args: argparse.Namespace) -> BaseArgs:
    return BaseArgs(
        adata_pred=args.adata_pred,
        adata_real=args.adata_real,
        outdir=args.outdir,
        pert_col=args.pert_col,
        control_pert=args.control_pert,
        backed=args.backed,
        chunk_size=args.chunk_size,
        embed_key=args.embed_key,
        max_cells_per_pert=args.max_cells_per_pert,
        random_seed=args.random_seed,
    )


def ensure_outdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def to_dense(x: Any) -> np.ndarray:
    if issparse(x):
        return x.toarray()
    return np.asarray(x)


def read_h5ad(path: str, backed: bool):
    if backed:
        return ad.read_h5ad(path, backed="r")
    return ad.read_h5ad(path)


def make_obs_labels(adata: ad.AnnData, pert_col: str) -> np.ndarray:
    return adata.obs[pert_col].astype(str).to_numpy()


def validate_pair(
    adata_real: ad.AnnData,
    adata_pred: ad.AnnData,
    pert_col: str,
    control_pert: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if adata_real.shape[1] != adata_pred.shape[1]:
        raise ValueError("real/pred gene dimensions mismatch")
    real_genes = np.asarray(adata_real.var_names.astype(str))
    pred_genes = np.asarray(adata_pred.var_names.astype(str))
    if not np.array_equal(real_genes, pred_genes):
        raise ValueError("real/pred var_names mismatch")
    labels_real = make_obs_labels(adata_real, pert_col)
    labels_pred = make_obs_labels(adata_pred, pert_col)
    perts_real = np.unique(labels_real)
    perts_pred = np.unique(labels_pred)
    if not np.array_equal(perts_real, perts_pred):
        raise ValueError("real/pred perturbations mismatch")
    if control_pert not in perts_real:
        raise ValueError("control perturbation not found")
    return real_genes, labels_real, labels_pred


def group_means(
    adata: ad.AnnData,
    pert_col: str,
    perts: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    labels = make_obs_labels(adata, pert_col)
    p2i = {p: i for i, p in enumerate(perts)}
    n_vars = adata.shape[1]
    sums = np.zeros((len(perts), n_vars), dtype=np.float64)
    counts = np.zeros(len(perts), dtype=np.int64)
    for start in range(0, adata.shape[0], chunk_size):
        end = min(start + chunk_size, adata.shape[0])
        lb = labels[start:end]
        idx = np.array([p2i[v] for v in lb], dtype=np.int64)
        uidx, inverse = np.unique(idx, return_inverse=True)
        counts[uidx] += np.bincount(inverse, minlength=uidx.size)

        x = adata.X[start:end]
        if issparse(x):
            indicator = csr_matrix(
                (
                    np.ones(idx.size, dtype=np.float64),
                    (inverse, np.arange(idx.size, dtype=np.int64)),
                ),
                shape=(uidx.size, idx.size),
            )
            sums[uidx] += (indicator @ x).toarray()
        else:
            x = np.asarray(x)
            for local_idx, group_idx in enumerate(uidx):
                sums[group_idx] += x[inverse == local_idx].sum(axis=0)
    means = sums / np.maximum(counts[:, None], 1)
    return means, counts


def safe_corr(x: np.ndarray, y: np.ndarray, method: str) -> float:
    if np.allclose(np.std(x), 0.0) or np.allclose(np.std(y), 0.0):
        return float("nan")
    if method == "pearson":
        return float(pearsonr(x, y).statistic)
    return float(spearmanr(x, y).correlation)


def compute_top_k_de_metrics(
    delta_real: np.ndarray,
    delta_pred: np.ndarray,
    top_k: int = 50,
) -> tuple[float, float]:
    """Compute symmetric Top-K DE F1 and Top-K DEGs direction accuracy on expression deltas.

    Top-K DEGs are selected deterministically by descending ``|delta|`` among
    genes with non-zero change (``|delta| > 0``):
      - ``de_f1_top50``: set F1 between the predicted Top-K changed genes and
        the observed Top-K changed genes.
      - ``top50_degs_dir_acc``: fraction of observed Top-K changed genes whose
        predicted delta has the same sign as the observed delta.
    """
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    dr = np.asarray(delta_real, dtype=np.float64)
    dp = np.asarray(delta_pred, dtype=np.float64)
    if dr.shape != dp.shape or dr.ndim != 1:
        raise ValueError("delta_real and delta_pred must be 1D arrays of equal length")

    n_genes = dr.size
    if n_genes == 0:
        return float("nan"), float("nan")

    k = min(int(top_k), n_genes)

    abs_real = np.abs(dr)
    nz_real = np.flatnonzero(abs_real > 0.0)
    if nz_real.size > 0:
        order_r = nz_real[np.argsort(-abs_real[nz_real], kind="mergesort")[:k]]
    else:
        order_r = np.empty(0, dtype=np.int64)

    abs_pred = np.abs(dp)
    nz_pred = np.flatnonzero(abs_pred > 0.0)
    if nz_pred.size > 0:
        order_p = nz_pred[np.argsort(-abs_pred[nz_pred], kind="mergesort")[:k]]
    else:
        order_p = np.empty(0, dtype=np.int64)

    if order_r.size == 0 and order_p.size == 0:
        de_f1_top = 1.0
    elif order_r.size == 0 or order_p.size == 0:
        de_f1_top = 0.0
    else:
        inter = int(np.intersect1d(order_r, order_p, assume_unique=True).size)
        de_f1_top = float(2.0 * inter / (order_r.size + order_p.size))

    if order_r.size == 0:
        dir_acc_top = float("nan")
    else:
        dir_acc_top = float(np.mean(np.sign(dp[order_r]) == np.sign(dr[order_r])))

    return de_f1_top, dir_acc_top


def load_group_means_cache(
    outdir: str,
    perts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    p_real = os.path.join(outdir, "_cache_means_real.npy")
    p_pred = os.path.join(outdir, "_cache_means_pred.npy")
    p_perts = os.path.join(outdir, "_cache_perts.txt")
    if not (os.path.exists(p_real) and os.path.exists(p_pred) and os.path.exists(p_perts)):
        return None
    cache_perts = np.array(pd.read_csv(p_perts, header=None)[0].astype(str))
    if not np.array_equal(cache_perts, perts):
        return None
    means_real = np.load(p_real)
    means_pred = np.load(p_pred)
    return means_real, means_pred, cache_perts


def save_group_means_cache(
    outdir: str,
    means_real: np.ndarray,
    means_pred: np.ndarray,
    perts: np.ndarray,
) -> None:
    np.save(os.path.join(outdir, "_cache_means_real.npy"), means_real)
    np.save(os.path.join(outdir, "_cache_means_pred.npy"), means_pred)
    pd.Series(perts).to_csv(
        os.path.join(outdir, "_cache_perts.txt"),
        index=False,
        header=False,
    )


def get_means_with_cache(
    adata_real: ad.AnnData,
    adata_pred: ad.AnnData,
    pert_col: str,
    perts: np.ndarray,
    chunk_size: int,
    outdir: str,
) -> tuple[np.ndarray, np.ndarray]:
    cached = load_group_means_cache(outdir=outdir, perts=perts)
    if cached is not None:
        means_real, means_pred, _ = cached
        return means_real, means_pred
    means_real, _ = group_means(
        adata=adata_real,
        pert_col=pert_col,
        perts=perts,
        chunk_size=chunk_size,
    )
    means_pred, _ = group_means(
        adata=adata_pred,
        pert_col=pert_col,
        perts=perts,
        chunk_size=chunk_size,
    )
    save_group_means_cache(outdir=outdir, means_real=means_real, means_pred=means_pred, perts=perts)
    return means_real, means_pred


def parse_gmt(path: str | None) -> dict[str, list[str]]:
    if path is None:
        return {}
    pathways: dict[str, list[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            arr = line.rstrip("\n").split("\t")
            if len(arr) >= 3:
                pathways[arr[0]] = arr[2:]
    return pathways


def write_metric_csv(
    outdir: str,
    filename: str,
    rows: list[dict[str, Any]],
) -> str:
    ensure_outdir(outdir)
    path = os.path.join(outdir, filename)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def merge_metric_files(outdir: str, metric_files: list[str]) -> tuple[str, str, str]:
    frames: list[pd.DataFrame] = []
    for f in metric_files:
        path = os.path.join(outdir, f)
        if os.path.exists(path):
            frames.append(pd.read_csv(path))
    if not frames:
        raise ValueError("no metric files found")
    base = frames[0]
    for frame in frames[1:]:
        base = base.merge(frame, on="perturbation", how="outer")
    result = base.sort_values("perturbation").reset_index(drop=True)
    agg = result.drop(columns=["perturbation"]).describe().T
    agg.insert(0, "metric", agg.index)
    agg = agg.reset_index(drop=True)
    per_path = os.path.join(outdir, "vc_metrics_per_perturbation.csv")
    agg_path = os.path.join(outdir, "vc_metrics_aggregate.csv")
    json_path = os.path.join(outdir, "vc_metrics_aggregate.json")
    result.to_csv(per_path, index=False)
    agg.to_csv(agg_path, index=False)
    payload = {
        row["metric"]: {
            "count": row["count"],
            "mean": row["mean"],
            "std": row["std"],
            "min": row["min"],
            "max": row["max"],
        }
        for _, row in agg.iterrows()
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return per_path, agg_path, json_path
