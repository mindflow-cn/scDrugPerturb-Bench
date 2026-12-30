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
from scipy.stats import pearsonr, spearmanr, ttest_ind_from_stats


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


def _chan_combine(
    n_a: np.ndarray,
    mean_a: np.ndarray,
    m2_a: np.ndarray,
    n_b: np.ndarray,
    mean_b: np.ndarray,
    m2_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine running (count, mean, M2) with a new chunk via Chan's parallel formula."""
    n_new = n_a + n_b
    safe_n = np.maximum(n_new, 1)
    delta = mean_b - mean_a
    mean_new = np.where(n_b > 0, mean_a + delta * (n_b / safe_n), mean_a)
    m2_new = np.where(
        n_b > 0,
        m2_a + m2_b + (delta * delta) * (n_a * n_b / safe_n),
        m2_a,
    )
    return n_new, mean_new, m2_new


def group_means_and_stds(
    adata: ad.AnnData,
    pert_col: str,
    perts: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-perturbation means, sample stds (ddof=1), and cell counts in one chunked pass.

    Returns ``(means, stds, counts)`` where ``means`` and ``stds`` have shape
    ``(len(perts), n_vars)`` and ``counts`` has shape ``(len(perts),)`` (or
    ``(len(perts), n_vars)`` if NaN entries are present and omitted per gene).
    """
    labels = make_obs_labels(adata, pert_col)
    p2i = {p: i for i, p in enumerate(perts)}
    n_perts = len(perts)
    n_vars = adata.shape[1]
    means = np.zeros((n_perts, n_vars), dtype=np.float64)
    m2 = np.zeros((n_perts, n_vars), dtype=np.float64)
    counts_1d = np.zeros(n_perts, dtype=np.int64)
    counts_2d: np.ndarray | None = None

    for start in range(0, adata.shape[0], chunk_size):
        end = min(start + chunk_size, adata.shape[0])
        lb = labels[start:end]
        idx = np.array([p2i[v] for v in lb], dtype=np.int64)
        uidx, inverse = np.unique(idx, return_inverse=True)
        chunk_counts = np.bincount(inverse, minlength=uidx.size).astype(np.int64)

        x = adata.X[start:end]
        if issparse(x):
            has_nan = bool(np.isnan(x.data).any()) if x.nnz > 0 else False
            if not has_nan and counts_2d is None:
                indicator = csr_matrix(
                    (
                        np.ones(idx.size, dtype=np.float64),
                        (inverse, np.arange(idx.size, dtype=np.int64)),
                    ),
                    shape=(uidx.size, idx.size),
                )
                x64 = x.astype(np.float64, copy=False)
                chunk_sum = (indicator @ x64).toarray()
                chunk_sq = (indicator @ x64.power(2)).toarray()
                n_b = chunk_counts[:, None]
                mean_b = chunk_sum / n_b
                m2_b = np.maximum(chunk_sq - n_b * (mean_b * mean_b), 0.0)
                n_a = counts_1d[uidx][:, None]
                _, means[uidx], m2[uidx] = _chan_combine(
                    n_a, means[uidx], m2[uidx], n_b, mean_b, m2_b
                )
                counts_1d[uidx] += chunk_counts
                continue
            x = x.toarray()

        x64 = np.asarray(x, dtype=np.float64)
        has_nan = bool(np.isnan(x64).any())
        if has_nan and counts_2d is None:
            counts_2d = np.broadcast_to(counts_1d[:, None], (n_perts, n_vars)).copy()

        for local_idx, group_idx in enumerate(uidx):
            sub = x64[inverse == local_idx]
            if counts_2d is None:
                n_b = np.array(sub.shape[0], dtype=np.int64)
                mean_b = sub.mean(axis=0)
                diff = sub - mean_b
                m2_b = np.sum(diff * diff, axis=0)
                n_a = np.array(counts_1d[group_idx], dtype=np.int64)
                _, means[group_idx], m2[group_idx] = _chan_combine(
                    n_a, means[group_idx], m2[group_idx], n_b, mean_b, m2_b
                )
                counts_1d[group_idx] += sub.shape[0]
            else:
                finite = np.isfinite(sub)
                n_b = finite.sum(axis=0, dtype=np.int64)
                safe_nb = np.maximum(n_b, 1)
                sub_zero = np.where(finite, sub, 0.0)
                mean_b = sub_zero.sum(axis=0) / safe_nb
                diff = np.where(finite, sub - mean_b[None, :], 0.0)
                m2_b = np.sum(diff * diff, axis=0)
                n_new, means[group_idx], m2[group_idx] = _chan_combine(
                    counts_2d[group_idx],
                    means[group_idx],
                    m2[group_idx],
                    n_b,
                    mean_b,
                    m2_b,
                )
                counts_2d[group_idx] = n_new

    counts = counts_2d if counts_2d is not None else counts_1d
    denom = counts if counts.ndim == 2 else counts[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        var = np.where(denom > 1, m2 / np.maximum(denom - 1, 1), np.nan)
        stds = np.sqrt(var)
    return means, stds, counts


def compute_welch_ttest_sig_mask(
    mean_ctrl: np.ndarray,
    std_ctrl: np.ndarray,
    n_ctrl: int | np.ndarray,
    mean_pert: np.ndarray,
    std_pert: np.ndarray,
    n_pert: int | np.ndarray,
    pvalue_threshold: float = 0.05,
) -> np.ndarray:
    """Compute a boolean mask of genes passing Welch's two-sample t-test (p < threshold).

    Matches ``scipy.stats.ttest_ind(ctrl, pert, equal_var=False, nan_policy='omit')``
    using precomputed per-group sufficient statistics.
    """
    if not (0.0 < pvalue_threshold <= 1.0):
        raise ValueError("pvalue_threshold must be in (0, 1]")
    mc = np.asarray(mean_ctrl, dtype=np.float64)
    sc = np.asarray(std_ctrl, dtype=np.float64)
    mp = np.asarray(mean_pert, dtype=np.float64)
    sp = np.asarray(std_pert, dtype=np.float64)
    if mc.ndim != 1 or not (mc.shape == sc.shape == mp.shape == sp.shape):
        raise ValueError("mean/std inputs must be 1D arrays of equal length")

    nc = np.asarray(n_ctrl, dtype=np.float64)
    np_ = np.asarray(n_pert, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        _, pvals = ttest_ind_from_stats(
            mean1=mc,
            std1=sc,
            nobs1=nc,
            mean2=mp,
            std2=sp,
            nobs2=np_,
            equal_var=False,
        )
    pvals = np.asarray(pvals, dtype=np.float64)

    # Guard against 1-ULP mean drift on identical constant columns producing p=0.
    tiny_c = sc <= 1e-14 * np.maximum(1.0, np.abs(mc))
    tiny_p = sp <= 1e-14 * np.maximum(1.0, np.abs(mp))
    effectively_equal = np.isclose(mp, mc, rtol=1e-12, atol=1e-15)
    valid_n = (nc >= 2) & (np_ >= 2)
    sig_mask = valid_n & np.isfinite(pvals) & (pvals < pvalue_threshold)
    sig_mask = sig_mask & ~(tiny_c & tiny_p & effectively_equal)
    return sig_mask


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
    sig_mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute Top-K DE F1 and Top-K DEGs direction accuracy on expression deltas.

    Observed Top-K DEGs are selected deterministically by descending ``|delta_real|``
    among genes with non-zero change (``|delta_real| > 0``). When ``sig_mask``
    (e.g. from Welch's t-test ``p < 0.05``) is provided and contains at least
    ``k = min(top_k, n_genes)`` non-zero genes, selection of observed Top-K DEGs
    is restricted to significant genes; otherwise it falls back to all non-zero
    genes (matching MAP's evaluation protocol):
      - ``de_f1_top50``: set F1 between the predicted Top-K changed genes and
        the observed Top-K DEGs.
      - ``top50_degs_dir_acc``: fraction of observed Top-K DEGs whose predicted
        delta has the same sign as the observed delta.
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
    if sig_mask is not None:
        mask = np.asarray(sig_mask, dtype=bool)
        if mask.shape != dr.shape:
            raise ValueError("sig_mask must have the same 1D shape as delta_real")
        sig_nz_real = np.flatnonzero(mask & (abs_real > 0.0))
        candidates_real = sig_nz_real if sig_nz_real.size >= k else nz_real
    else:
        candidates_real = nz_real

    if candidates_real.size > 0:
        order_r = candidates_real[
            np.argsort(-abs_real[candidates_real], kind="mergesort")[:k]
        ]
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


def get_real_stats_and_pred_means_with_cache(
    adata_real: ad.AnnData,
    adata_pred: ad.AnnData,
    pert_col: str,
    perts: np.ndarray,
    chunk_size: int,
    outdir: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(means_real, stds_real, counts_real, means_pred)`` using outdir cache."""
    p_stds = os.path.join(outdir, "_cache_stds_real.npy")
    p_counts = os.path.join(outdir, "_cache_counts_real.npy")
    cached = load_group_means_cache(outdir=outdir, perts=perts)
    if cached is not None and os.path.exists(p_stds) and os.path.exists(p_counts):
        means_real, means_pred, _ = cached
        stds_real = np.load(p_stds)
        counts_real = np.load(p_counts)
        return means_real, stds_real, counts_real, means_pred

    means_real, stds_real, counts_real = group_means_and_stds(
        adata=adata_real,
        pert_col=pert_col,
        perts=perts,
        chunk_size=chunk_size,
    )
    if cached is not None:
        _, means_pred, _ = cached
    else:
        means_pred, _ = group_means(
            adata=adata_pred,
            pert_col=pert_col,
            perts=perts,
            chunk_size=chunk_size,
        )
    save_group_means_cache(
        outdir=outdir, means_real=means_real, means_pred=means_pred, perts=perts
    )
    np.save(p_stds, stds_real)
    np.save(p_counts, counts_real)
    return means_real, stds_real, counts_real, means_pred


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
