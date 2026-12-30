from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed
from scipy.sparse import csr_matrix, issparse
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, f1_score
from sklearn.metrics.pairwise import pairwise_distances

from common import (
    compute_top_k_de_metrics,
    compute_welch_ttest_sig_mask,
    group_means_and_stds,
)
from compute_pathway_metrics import (
    _auto_config as pathway_auto_config,
    _compute_one_pert as compute_one_pathway_pert,
    count_overlapping_pathways,
    load_gene_names_from_mapping,
)


@dataclass
class EvalConfig:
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
    de_abs_logfc_threshold: float
    gmt_path: str | None
    pathway_nes_threshold: float
    mmd_sigma: float | None
    cellline_col: str | None
    method_name: str | None
    results_dir: str
    gsea_n_perm: int
    gene_name_map_path: str | None
    n_jobs: int
    no_save_intermediate: bool
    de_top_k: int = 50
    de_pvalue_threshold: float = 0.05


CELLLINE_METRIC_COLUMNS = [
    "effect_mse",
    "effect_pearson",
    "de_auprc",
    "de_f1",
    "de_f1_top50",
    "top50_degs_dir_acc",
    "logfc_spearman",
    "pathway_spearman",
    "pathway_sign_accuracy",
    "e_distance",
    "distribution_mmd2",
]

VC_CSV_METRIC_MAP = {
    "MSE Median": ("effect_mse", "50%"),
    "MSE Mean": ("effect_mse", "mean"),
    "E-distance  Median": ("e_distance", "50%"),
    "E-distance Mean": ("e_distance", "mean"),
    "Effect Pearson  Up": ("effect_pearson", "mean"),
    "DE AUPRC Up": ("de_auprc", "mean"),
    "DE F1 Up": ("de_f1", "mean"),
    "DE F1 Top-50 Up": ("de_f1_top50", "mean"),
    "Top-50 DEGs Dir Acc Up": ("top50_degs_dir_acc", "mean"),
    "logFC Spearman  Up": ("logfc_spearman", "mean"),
    "Pathway  Spearman Up": ("pathway_spearman", "mean"),
    "Pathway Sign  Accuracy Up": ("pathway_sign_accuracy", "mean"),
    "Distribution  MMD Down": ("distribution_mmd2", "mean"),
}


def _to_dense(x: Any) -> np.ndarray:
    if issparse(x):
        return x.toarray()
    return np.asarray(x)


def _read_h5ad(path: str, backed: bool):
    if backed:
        return ad.read_h5ad(path, backed="r")
    return ad.read_h5ad(path)


def _json_num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(x) else x


def _read_csv_metrics_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _merge_csv_metrics_json(path: Path, payload: dict) -> None:
    existing = _read_csv_metrics_json(path)
    merged = dict(existing)
    for key in ("metrics", "sources", "definitions"):
        value = dict(existing.get(key, {}))
        value.update(payload.get(key, {}))
        merged[key] = value
    status = dict(existing.get("status", {}))
    status.update(payload.get("status", {}))
    status["updated_at"] = datetime.now(timezone.utc).isoformat()
    metrics = merged.get("metrics", {})
    status["missing_fields"] = sorted(k for k, v in metrics.items() if v is None)
    merged["status"] = status
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2, allow_nan=False)


def _csv_metrics_parent_path(outdir: str) -> Path | None:
    out = Path(outdir)
    if out.name in {"mfs", "vc"}:
        return out.parent / "csv_metrics.json"
    return None


def write_csv_ready_metrics_json(outdir: str, agg: pd.DataFrame) -> str:
    metrics: dict[str, float | None] = {}
    sources: dict[str, dict[str, str]] = {}
    by_metric = agg.set_index("metric") if "metric" in agg.columns else pd.DataFrame()
    for out_col, (metric_name, stat_col) in VC_CSV_METRIC_MAP.items():
        value = None
        if metric_name in by_metric.index and stat_col in by_metric.columns:
            value = _json_num(by_metric.loc[metric_name, stat_col])
        metrics[out_col] = value
        sources[out_col] = {
            "file": os.path.join(outdir, "vc_metrics_aggregate.csv"),
            "metric": metric_name,
            "stat": stat_col,
        }

    payload = {
        "metrics": metrics,
        "sources": sources,
        "definitions": {
            "VC metrics": "CSV-ready VC fields derived from vc_metrics_aggregate.csv without redefining metric calculations."
        },
        "status": {
            "vc": "success",
            "generated_by": "vc_method_eval.run_vc_eval",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "missing_fields": sorted(k for k, v in metrics.items() if v is None),
        },
    }
    path = Path(outdir) / "csv_metrics.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
    parent_path = _csv_metrics_parent_path(outdir)
    if parent_path is not None:
        _merge_csv_metrics_json(parent_path, payload)
    return str(path)


def _make_obs_labels(adata: ad.AnnData, pert_col: str) -> np.ndarray:
    return adata.obs[pert_col].astype(str).to_numpy()


def _group_means(
    adata: ad.AnnData,
    pert_col: str,
    perts: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    labels = _make_obs_labels(adata, pert_col)
    p2i = {p: i for i, p in enumerate(perts)}
    n_perts = len(perts)
    n_vars = adata.shape[1]
    sums = np.zeros((n_perts, n_vars), dtype=np.float64)
    counts = np.zeros(n_perts, dtype=np.int64)
    n_obs = adata.shape[0]
    for start in range(0, n_obs, chunk_size):
        end = min(start + chunk_size, n_obs)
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


def _safe_corr(x: np.ndarray, y: np.ndarray, method: str) -> float:
    if np.allclose(x.std(), 0.0) or np.allclose(y.std(), 0.0):
        return float("nan")
    if method == "pearson":
        return float(pearsonr(x, y).statistic)
    return float(spearmanr(x, y).correlation)


def _parse_gmt(path: str | None) -> dict[str, list[str]]:
    if path is None:
        return {}
    pathways: dict[str, list[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            arr = line.rstrip("\n").split("\t")
            if len(arr) < 3:
                continue
            pathways[arr[0]] = arr[2:]
    return pathways


def _rbf_mmd2(x: np.ndarray, y: np.ndarray, sigma: float | None = None) -> float:
    if x.shape[0] < 2 or y.shape[0] < 2:
        return float("nan")
    if sigma is None:
        z = np.vstack([x, y])
        d = pairwise_distances(z, z, metric="euclidean")
        sigma = float(np.median(d[d > 0])) if np.any(d > 0) else 1.0
    gamma = 1.0 / (2.0 * sigma * sigma + 1e-12)
    k_xx = np.exp(-gamma * pairwise_distances(x, x, metric="sqeuclidean"))
    k_yy = np.exp(-gamma * pairwise_distances(y, y, metric="sqeuclidean"))
    k_xy = np.exp(-gamma * pairwise_distances(x, y, metric="sqeuclidean"))
    m = x.shape[0]
    n = y.shape[0]
    term_x = (k_xx.sum() - np.trace(k_xx)) / (m * (m - 1))
    term_y = (k_yy.sum() - np.trace(k_yy)) / (n * (n - 1))
    term_xy = k_xy.mean()
    return float(term_x + term_y - 2.0 * term_xy)


def _energy_distance(x: np.ndarray, y: np.ndarray) -> float:
    if x.shape[0] == 0 or y.shape[0] == 0:
        return float("nan")
    d_xx = pairwise_distances(x, x, metric="euclidean")
    d_yy = pairwise_distances(y, y, metric="euclidean")
    d_xy = pairwise_distances(x, y, metric="euclidean")
    value = 2.0 * d_xy.mean() - d_xx.mean() - d_yy.mean()
    return float(max(value, 0.0))


def _sample_matrix(
    adata: ad.AnnData,
    indices: np.ndarray,
    max_n: int,
    rng: np.random.Generator,
    embed_key: str | None,
) -> np.ndarray:
    if indices.size == 0:
        return np.zeros((0, 1), dtype=np.float64)
    if indices.size > max_n:
        indices = rng.choice(indices, size=max_n, replace=False)
    if embed_key is not None:
        x = _to_dense(adata.obsm[embed_key][indices])
    else:
        x = _to_dense(adata.X[indices])
    return np.asarray(x, dtype=np.float64)


def _log_stage(message: str) -> None:
    print(f"[run_vc_eval] {message}")


def _effective_n_jobs(n_jobs_arg: int, n_tasks: int) -> int:
    n_cpu = cpu_count()
    n_jobs = n_jobs_arg if n_jobs_arg > 0 else n_cpu
    return max(1, min(n_jobs, max(1, n_tasks)))


def _compute_one_mmd_pert(
    pert: str,
    idx: int,
    labels_real: np.ndarray,
    labels_pred: np.ndarray,
    adata_real: ad.AnnData,
    adata_pred: ad.AnnData,
    config: EvalConfig,
) -> dict[str, float | str]:
    seed = int(config.random_seed) + int(idx) * 20011
    rng = np.random.default_rng(seed)
    idx_real = np.flatnonzero(labels_real == pert)
    idx_pred = np.flatnonzero(labels_pred == pert)
    mat_real = _sample_matrix(
        adata=adata_real,
        indices=idx_real,
        max_n=config.max_cells_per_pert,
        rng=rng,
        embed_key=config.embed_key,
    )
    mat_pred = _sample_matrix(
        adata=adata_pred,
        indices=idx_pred,
        max_n=config.max_cells_per_pert,
        rng=rng,
        embed_key=config.embed_key,
    )
    return {
        "perturbation": pert,
        "e_distance": _energy_distance(mat_real, mat_pred),
        "distribution_mmd2": _rbf_mmd2(mat_real, mat_pred, sigma=config.mmd_sigma),
    }


def _evaluate_from_adatas(
    adata_real: ad.AnnData,
    adata_pred: ad.AnnData,
    config: EvalConfig,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    def stage(message: str) -> None:
        if show_progress:
            _log_stage(message)

    os.makedirs(config.outdir, exist_ok=True)
    stage("Validating inputs")
    if adata_real.shape[1] != adata_pred.shape[1]:
        raise ValueError("real/pred gene dimensions mismatch")
    real_genes = np.asarray(adata_real.var_names.astype(str))
    pred_genes = np.asarray(adata_pred.var_names.astype(str))
    if not np.array_equal(real_genes, pred_genes):
        raise ValueError("real/pred var_names mismatch")

    labels_real = _make_obs_labels(adata_real, config.pert_col)
    labels_pred = _make_obs_labels(adata_pred, config.pert_col)
    perts_real = np.unique(labels_real)
    perts_pred = np.unique(labels_pred)
    if not np.array_equal(perts_real, perts_pred):
        raise ValueError("real/pred perturbations mismatch")
    if config.control_pert not in perts_real:
        raise ValueError("control perturbation not found")

    perts_all = np.array(sorted(perts_real), dtype=str)
    perts_eval = np.array([p for p in perts_all if p != config.control_pert], dtype=str)
    stage(f"Number of perturbations={len(perts_eval)}; computing group means and real stds")
    means_real, stds_real, counts_real = group_means_and_stds(
        adata_real, config.pert_col, perts_all, config.chunk_size
    )
    means_pred, _ = _group_means(adata_pred, config.pert_col, perts_all, config.chunk_size)
    p2i = {p: i for i, p in enumerate(perts_all)}
    ctrl_idx = p2i[config.control_pert]
    ctrl_real = means_real[ctrl_idx]
    ctrl_real_std = stds_real[ctrl_idx]
    ctrl_real_n = counts_real[ctrl_idx]
    ctrl_pred = means_pred[ctrl_idx]

    rows_effect: list[dict[str, Any]] = []
    rows_de: list[dict[str, Any]] = []
    stage("Computing effect and DE metrics")
    for pert in perts_eval:
        i = p2i[pert]
        delta_real = means_real[i] - ctrl_real
        delta_pred = means_pred[i] - ctrl_pred
        rows_effect.append(
            {
                "perturbation": pert,
                "effect_mse": float(np.mean((delta_pred - delta_real) ** 2)),
                "effect_pearson": _safe_corr(delta_pred, delta_real, method="pearson"),
            }
        )

        eps = 1e-6
        logfc_real = np.log2((means_real[i] + eps) / (ctrl_real + eps))
        logfc_pred = np.log2((means_pred[i] + eps) / (ctrl_pred + eps))
        labels = (np.abs(logfc_real) >= config.de_abs_logfc_threshold).astype(np.int32)
        scores = np.abs(logfc_pred)
        if labels.sum() > 0 and labels.sum() < labels.size:
            de_auprc = float(average_precision_score(labels, scores))
        else:
            de_auprc = float("nan")
        pred_sig = (np.abs(logfc_pred) >= config.de_abs_logfc_threshold).astype(np.int32)
        if labels.sum() == 0 and pred_sig.sum() == 0:
            de_f1 = 1.0
        else:
            de_f1 = float(f1_score(labels, pred_sig, zero_division=0))
        sig_mask = compute_welch_ttest_sig_mask(
            mean_ctrl=ctrl_real,
            std_ctrl=ctrl_real_std,
            n_ctrl=ctrl_real_n,
            mean_pert=means_real[i],
            std_pert=stds_real[i],
            n_pert=counts_real[i],
            pvalue_threshold=config.de_pvalue_threshold,
        )
        de_f1_top50, top50_degs_dir_acc = compute_top_k_de_metrics(
            delta_real,
            delta_pred,
            top_k=config.de_top_k,
            sig_mask=sig_mask,
        )
        rows_de.append(
            {
                "perturbation": pert,
                "de_auprc": de_auprc,
                "de_f1": de_f1,
                "de_f1_top50": de_f1_top50,
                "top50_degs_dir_acc": top50_degs_dir_acc,
                "logfc_spearman": _safe_corr(logfc_pred, logfc_real, method="spearman"),
            }
        )

    effect_df = pd.DataFrame(rows_effect)
    de_df = pd.DataFrame(rows_de)
    if not config.no_save_intermediate:
        effect_path = os.path.join(config.outdir, "metric_effect.csv")
        de_path = os.path.join(config.outdir, "metric_de.csv")
        effect_df.to_csv(effect_path, index=False)
        de_df.to_csv(de_path, index=False)
        stage(f"Wrote intermediate result: {effect_path}")
        stage(f"Wrote intermediate result: {de_path}")

    stage("Computing pathway metrics using compute_pathway_metrics logic")
    pathways = _parse_gmt(config.gmt_path)
    genes = real_genes
    overlap_count = count_overlapping_pathways(genes, pathways)
    if overlap_count == 0:
        if config.gene_name_map_path is None:
            raise ValueError(
                "no overlap between adata.var_names and GMT genes; please provide --gene-name-map-path"
            )
        genes = load_gene_names_from_mapping(config.gene_name_map_path, n_vars=genes.size)
        overlap_count = count_overlapping_pathways(genes, pathways)
        if overlap_count == 0:
            raise ValueError("provided gene name mapping still has zero overlap with GMT genes")
    pathway_n_jobs = pathway_auto_config(config.n_jobs, len(perts_eval))
    rows_pathway: list[dict[str, float | str]] = Parallel(n_jobs=pathway_n_jobs)(
        delayed(compute_one_pathway_pert)(
            pert,
            p2i[pert],
            means_real[p2i[pert]],
            means_pred[p2i[pert]],
            ctrl_real,
            ctrl_pred,
            genes,
            pathways,
            config.gsea_n_perm,
            config.random_seed,
            config.pathway_nes_threshold,
        )
        for pert in perts_eval
    )
    pathway_df = pd.DataFrame(rows_pathway)
    if not config.no_save_intermediate:
        pathway_path = os.path.join(config.outdir, "metric_pathway.csv")
        pathway_df.to_csv(pathway_path, index=False)
        stage(f"Wrote intermediate result: {pathway_path}")

    stage("Computing MMD metrics in parallel")
    mmd_n_jobs = _effective_n_jobs(config.n_jobs, len(perts_eval))
    rows_mmd: list[dict[str, float | str]] = Parallel(n_jobs=mmd_n_jobs, prefer="threads")(
        delayed(_compute_one_mmd_pert)(
            pert=pert,
            idx=p2i[pert],
            labels_real=labels_real,
            labels_pred=labels_pred,
            adata_real=adata_real,
            adata_pred=adata_pred,
            config=config,
        )
        for pert in perts_eval
    )
    mmd_df = pd.DataFrame(rows_mmd)
    if not config.no_save_intermediate:
        mmd_path = os.path.join(config.outdir, "metric_mmd.csv")
        mmd_df.to_csv(mmd_path, index=False)
        stage(f"Wrote intermediate result: {mmd_path}")

    stage("Merging metrics")
    result = effect_df.merge(de_df, on="perturbation", how="outer")
    result = result.merge(pathway_df, on="perturbation", how="outer")
    result = result.merge(mmd_df, on="perturbation", how="outer")
    result = result.sort_values("perturbation").reset_index(drop=True)
    agg = result.drop(columns=["perturbation"]).describe().T
    agg.insert(0, "metric", agg.index)
    agg = agg.reset_index(drop=True)
    if not config.no_save_intermediate:
        merge_path = os.path.join(config.outdir, "vc_metrics_per_perturbation.csv")
        result.to_csv(merge_path, index=False)
        stage(f"Wrote merged result: {merge_path}")
    stage("Metric computation complete")
    return result, agg


def evaluate(config: EvalConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    os.makedirs(config.outdir, exist_ok=True)
    adata_real = _read_h5ad(config.adata_real, config.backed)
    adata_pred = _read_h5ad(config.adata_pred, config.backed)
    return _evaluate_from_adatas(adata_real=adata_real, adata_pred=adata_pred, config=config)


def evaluate_by_cellline(
    config: EvalConfig,
    adata_real: ad.AnnData | None = None,
    adata_pred: ad.AnnData | None = None,
) -> pd.DataFrame:
    if config.cellline_col is None:
        return pd.DataFrame()
    if adata_real is None:
        adata_real = _read_h5ad(config.adata_real, config.backed)
    if adata_pred is None:
        adata_pred = _read_h5ad(config.adata_pred, config.backed)
    cellline_col = config.cellline_col
    if cellline_col not in adata_real.obs.columns or cellline_col not in adata_pred.obs.columns:
        fallback_cols = ["cell_name", "celltype", "cell_type", "cellline", "cell_line_name"]
        fallback = next(
            (
                c
                for c in fallback_cols
                if c in adata_real.obs.columns and c in adata_pred.obs.columns
            ),
            None,
        )
        if fallback is None:
            cols_real = ",".join(adata_real.obs.columns.astype(str).tolist())
            cols_pred = ",".join(adata_pred.obs.columns.astype(str).tolist())
            _log_stage(
                "Skipping cell-line aggregation: no available cell-line column was found. "
                f"Requested column={cellline_col}; available real columns: {cols_real}; "
                f"available pred columns: {cols_pred}"
            )
            return pd.DataFrame()
        _log_stage(f"Automatically fell back to cell-line column: {fallback}")
        cellline_col = fallback
    real_cls = adata_real.obs[cellline_col].astype(str).to_numpy()
    pred_cls = adata_pred.obs[cellline_col].astype(str).to_numpy()
    real_set = set(real_cls.tolist())
    pred_set = set(pred_cls.tolist())
    if real_set != pred_set:
        raise ValueError("real/pred cell lines mismatch")
    rows: list[dict[str, Any]] = []
    for cell_line in sorted(real_set):
        real_mask = real_cls == cell_line
        pred_mask = pred_cls == cell_line
        real_sub = adata_real[real_mask]
        pred_sub = adata_pred[pred_mask]
        cell_cfg = replace(config, no_save_intermediate=True)
        _, agg = _evaluate_from_adatas(
            adata_real=real_sub,
            adata_pred=pred_sub,
            config=cell_cfg,
            show_progress=False,
        )
        mean_map = agg.set_index("metric")["mean"].to_dict()
        row: dict[str, Any] = {"cell_line": cell_line}
        for metric_key in CELLLINE_METRIC_COLUMNS:
            row[metric_key] = float(mean_map.get(metric_key, float("nan")))
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["cell_line"] + CELLLINE_METRIC_COLUMNS)
    result = pd.DataFrame(rows).sort_values("cell_line").reset_index(drop=True)
    mean_row: dict[str, Any] = {"cell_line": "MEAN"}
    for metric_key in CELLLINE_METRIC_COLUMNS:
        mean_row[metric_key] = float(result[metric_key].mean(skipna=True))
    result = pd.concat([result, pd.DataFrame([mean_row])], ignore_index=True)
    return result[["cell_line"] + CELLLINE_METRIC_COLUMNS]


def parse_args() -> EvalConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata-pred", type=str, required=True)
    parser.add_argument("--adata-real", type=str, required=True)
    parser.add_argument("--outdir", type=str, default="./vc_eval_output")
    parser.add_argument("--pert-col", type=str, default="pert_name")
    parser.add_argument("--control-pert", type=str, required=True)
    parser.add_argument("--backed", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--embed-key", type=str, default=None)
    parser.add_argument("--max-cells-per-pert", type=int, default=1024)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--de-abs-logfc-threshold", type=float, default=0.25)
    parser.add_argument("--de-top-k", type=int, default=50)
    parser.add_argument("--de-pvalue-threshold", type=float, default=0.05)
    parser.add_argument("--gmt-path", type=str, default=None)
    parser.add_argument("--pathway-nes-threshold", type=float, default=1.0)
    parser.add_argument("--mmd-sigma", type=float, default=None)
    parser.add_argument("--cellline-col", type=str, default=None)
    parser.add_argument("--method-name", type=str, required=False, default=None)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--gsea-n-perm", type=int, default=1000)
    parser.add_argument("--gene-name-map-path", type=str, default=None)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--no-save-intermediate", action="store_true")
    args = parser.parse_args()
    if args.gsea_n_perm <= 0:
        raise ValueError("--gsea-n-perm must be a positive integer")
    if args.de_top_k <= 0:
        raise ValueError("--de-top-k must be a positive integer")
    if not (0.0 < args.de_pvalue_threshold <= 1.0):
        raise ValueError("--de-pvalue-threshold must be in (0, 1]")
    cellline_col = args.cellline_col.strip() if args.cellline_col is not None else ""
    method_name = args.method_name.strip() if args.method_name is not None else ""
    return EvalConfig(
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
        de_abs_logfc_threshold=args.de_abs_logfc_threshold,
        gmt_path=args.gmt_path,
        pathway_nes_threshold=args.pathway_nes_threshold,
        mmd_sigma=args.mmd_sigma,
        cellline_col=cellline_col if cellline_col else None,
        method_name=method_name if method_name else None,
        results_dir=args.results_dir,
        gsea_n_perm=args.gsea_n_perm,
        gene_name_map_path=args.gene_name_map_path,
        n_jobs=args.n_jobs,
        no_save_intermediate=args.no_save_intermediate,
        de_top_k=args.de_top_k,
        de_pvalue_threshold=args.de_pvalue_threshold,
    )


def main():
    cfg = parse_args()
    os.makedirs(cfg.outdir, exist_ok=True)
    _log_stage("Loading h5ad")
    adata_real = _read_h5ad(cfg.adata_real, cfg.backed)
    adata_pred = _read_h5ad(cfg.adata_pred, cfg.backed)
    results, agg = _evaluate_from_adatas(adata_real=adata_real, adata_pred=adata_pred, config=cfg)
    by_cellline = evaluate_by_cellline(cfg, adata_real=adata_real, adata_pred=adata_pred)
    os.makedirs(cfg.outdir, exist_ok=True)
    per_path = os.path.join(cfg.outdir, "vc_metrics_per_perturbation.csv")
    agg_path = os.path.join(cfg.outdir, "vc_metrics_aggregate.csv")
    json_path = os.path.join(cfg.outdir, "vc_metrics_aggregate.json")
    cellline_path = os.path.join(cfg.outdir, "vc_metrics_by_cellline.csv")
    results.to_csv(per_path, index=False)
    agg.to_csv(agg_path, index=False)
    if not by_cellline.empty:
        by_cellline.to_csv(cellline_path, index=False)
        if cfg.method_name is not None:
            os.makedirs(cfg.results_dir, exist_ok=True)
            method_path = os.path.join(cfg.results_dir, f"{cfg.method_name}.csv")
            by_cellline.to_csv(method_path, index=False)
    payload = {
        row["metric"]: {
            "mean": row["mean"],
            "std": row["std"],
            "min": row["min"],
            "max": row["max"],
            "count": row["count"],
        }
        for _, row in agg.iterrows()
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    csv_metrics_path = write_csv_ready_metrics_json(cfg.outdir, agg)
    print(f"per-pert metrics: {per_path}")
    print(f"aggregate metrics: {agg_path}")
    print(f"aggregate json: {json_path}")
    print(f"csv-ready json: {csv_metrics_path}")
    if not by_cellline.empty:
        print(f"cell-line metrics: {cellline_path}")
        if cfg.method_name is not None:
            print(f"method metrics: {os.path.join(cfg.results_dir, f'{cfg.method_name}.csv')}")


if __name__ == "__main__":
    main()
