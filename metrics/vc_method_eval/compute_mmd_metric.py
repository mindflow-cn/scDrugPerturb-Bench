from __future__ import annotations

import argparse

import numpy as np
from sklearn.metrics.pairwise import pairwise_distances

from common import (
    add_common_arguments,
    ensure_outdir,
    make_obs_labels,
    parse_base_args,
    read_h5ad,
    to_dense,
    validate_pair,
    write_metric_csv,
)


def rbf_mmd2(x: np.ndarray, y: np.ndarray, sigma: float | None) -> float:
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


def energy_distance(x: np.ndarray, y: np.ndarray) -> float:
    if x.shape[0] == 0 or y.shape[0] == 0:
        return float("nan")
    d_xx = pairwise_distances(x, x, metric="euclidean")
    d_yy = pairwise_distances(y, y, metric="euclidean")
    d_xy = pairwise_distances(x, y, metric="euclidean")
    value = 2.0 * d_xy.mean() - d_xx.mean() - d_yy.mean()
    return float(max(value, 0.0))


def sample_matrix(
    *,
    adata,
    indices: np.ndarray,
    max_n: int,
    rng: np.random.Generator,
    embed_key: str | None,
) -> np.ndarray:
    if indices.size == 0:
        return np.zeros((0, 1), dtype=np.float64)
    if indices.size > max_n:
        indices = rng.choice(indices, size=max_n, replace=False)
    indices = np.sort(indices)
    if embed_key is not None:
        x = to_dense(adata.obsm[embed_key][indices])
    else:
        x = to_dense(adata.X[indices])
    return np.asarray(x, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument("--mmd-sigma", type=float, default=None)
    args = parser.parse_args()
    cfg = parse_base_args(args)
    ensure_outdir(cfg.outdir)
    rng = np.random.default_rng(cfg.random_seed)

    adata_real = read_h5ad(cfg.adata_real, cfg.backed)
    adata_pred = read_h5ad(cfg.adata_pred, cfg.backed)
    _, labels_real, labels_pred = validate_pair(
        adata_real=adata_real,
        adata_pred=adata_pred,
        pert_col=cfg.pert_col,
        control_pert=cfg.control_pert,
    )
    labels_real = make_obs_labels(adata_real, cfg.pert_col)
    labels_pred = make_obs_labels(adata_pred, cfg.pert_col)
    perts_all = np.array(sorted(np.unique(labels_real)), dtype=str)
    perts_eval = np.array([p for p in perts_all if p != cfg.control_pert], dtype=str)
    rows: list[dict[str, str | float]] = []
    for pert in perts_eval:
        idx_real = np.flatnonzero(labels_real == pert)
        idx_pred = np.flatnonzero(labels_pred == pert)
        mat_real = sample_matrix(
            adata=adata_real,
            indices=idx_real,
            max_n=cfg.max_cells_per_pert,
            rng=rng,
            embed_key=cfg.embed_key,
        )
        mat_pred = sample_matrix(
            adata=adata_pred,
            indices=idx_pred,
            max_n=cfg.max_cells_per_pert,
            rng=rng,
            embed_key=cfg.embed_key,
        )
        rows.append(
            {
                "perturbation": pert,
                "e_distance": energy_distance(mat_real, mat_pred),
                "distribution_mmd2": rbf_mmd2(mat_real, mat_pred, sigma=args.mmd_sigma),
            }
        )
    out = write_metric_csv(cfg.outdir, "metric_mmd.csv", rows)
    print(out)


if __name__ == "__main__":
    main()
