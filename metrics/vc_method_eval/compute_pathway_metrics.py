from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, cpu_count

from common import (
    add_common_arguments,
    ensure_outdir,
    get_means_with_cache,
    parse_base_args,
    parse_gmt,
    read_h5ad,
    safe_corr,
    validate_pair,
    write_metric_csv,
)


def _enrichment_scores_batch(
    hit_positions: np.ndarray,
    ranked_stats: np.ndarray,
) -> np.ndarray:
    hit_positions = np.asarray(hit_positions, dtype=np.int64)
    if hit_positions.ndim == 1:
        hit_positions = hit_positions[None, :]
    n_sets, n_hits = hit_positions.shape
    n_genes = ranked_stats.size
    if n_hits == 0 or n_hits >= n_genes:
        return np.full(n_sets, float("nan"), dtype=np.float64)

    miss_penalty = 1.0 / float(n_genes - n_hits)
    hit_weights = np.abs(ranked_stats[hit_positions])
    hit_weight_sum = hit_weights.sum(axis=1, keepdims=True)
    hit_increments = np.empty_like(hit_weights, dtype=np.float64)
    np.divide(
        hit_weights,
        hit_weight_sum,
        out=hit_increments,
        where=hit_weight_sum > 0.0,
    )
    zero_weight_rows = (hit_weight_sum[:, 0] <= 0.0)
    if np.any(zero_weight_rows):
        hit_increments[zero_weight_rows] = 1.0 / float(n_hits)

    prev_pos = np.empty_like(hit_positions)
    prev_pos[:, 0] = -1
    prev_pos[:, 1:] = hit_positions[:, :-1]
    gap_penalties = (hit_positions - prev_pos - 1).astype(np.float64) * miss_penalty
    cumsum_gaps = np.cumsum(gap_penalties, axis=1)
    cumsum_inc = np.cumsum(hit_increments, axis=1)

    after_gap = np.empty_like(cumsum_inc)
    after_gap[:, 0] = -cumsum_gaps[:, 0]
    after_gap[:, 1:] = -cumsum_gaps[:, 1:] + cumsum_inc[:, :-1]
    after_hit = -cumsum_gaps + cumsum_inc
    tail_score = after_hit[:, -1] - (
        n_genes - hit_positions[:, -1].astype(np.float64) - 1.0
    ) * miss_penalty

    max_running = np.maximum(
        np.maximum(after_gap.max(axis=1), after_hit.max(axis=1)),
        tail_score,
    )
    min_running = np.minimum(
        np.minimum(after_gap.min(axis=1), after_hit.min(axis=1)),
        tail_score,
    )
    return np.where(np.abs(max_running) >= np.abs(min_running), max_running, min_running)


def _random_hit_prefixes(
    n_genes: int,
    max_size: int,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if max_size <= 0:
        return np.zeros((n_perm, 0), dtype=np.int64)
    sampled = np.empty((n_perm, max_size), dtype=np.int64)
    for i in range(n_perm):
        sampled[i] = rng.choice(n_genes, size=max_size, replace=False)
    return sampled


def pathway_scores(
    gene_names: np.ndarray,
    logfc: np.ndarray,
    pathways: dict[str, list[str]],
    n_perm: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    if not pathways:
        return {}
    order = np.argsort(-logfc, kind="mergesort")
    ranked_genes = np.asarray(gene_names[order], dtype=str)
    ranked_stats = np.asarray(logfc[order], dtype=np.float64)
    n_genes = ranked_stats.size
    g2rank = {g: i for i, g in enumerate(ranked_genes)}
    es_scores: dict[str, float] = {}
    hit_positions_by_pathway: dict[str, np.ndarray] = {}

    for pathway, genes in pathways.items():
        hit_positions = np.array(
            sorted(g2rank[g] for g in genes if g in g2rank),
            dtype=np.int64,
        )
        if 0 < hit_positions.size < n_genes:
            hit_positions_by_pathway[pathway] = hit_positions
            es_scores[pathway] = float(
                _enrichment_scores_batch(hit_positions, ranked_stats)[0]
            )
    if not es_scores:
        return {}
    unique_sizes = sorted({arr.size for arr in hit_positions_by_pathway.values()})
    null_scale_by_size: dict[int, tuple[float, float, float]] = {}
    random_hit_prefixes = _random_hit_prefixes(
        n_genes=n_genes,
        max_size=max(unique_sizes),
        n_perm=n_perm,
        rng=rng,
    )
    for size in unique_sizes:
        null_scores = _enrichment_scores_batch(
            np.sort(random_hit_prefixes[:, :size], axis=1),
            ranked_stats,
        )
        finite_null = null_scores[np.isfinite(null_scores)]
        pos = finite_null[finite_null > 0]
        neg = np.abs(finite_null[finite_null < 0])
        abs_null = np.abs(finite_null[finite_null != 0])
        pos_scale = float(np.mean(pos)) if pos.size > 0 else float("nan")
        neg_scale = float(np.mean(neg)) if neg.size > 0 else float("nan")
        fallback_scale = float(np.mean(abs_null)) if abs_null.size > 0 else float("nan")
        null_scale_by_size[size] = (pos_scale, neg_scale, fallback_scale)
    nes_scores: dict[str, float] = {}
    for pathway, es in es_scores.items():
        size = hit_positions_by_pathway[pathway].size
        pos_scale, neg_scale, fallback_scale = null_scale_by_size[size]
        if es == 0:
            nes_scores[pathway] = 0.0
            continue
        scale = pos_scale if es > 0 else neg_scale
        if not (np.isfinite(scale) and scale > 1e-8):
            scale = fallback_scale
        if np.isfinite(scale) and scale > 1e-8:
            nes_scores[pathway] = float(es / scale)
        else:
            nes_scores[pathway] = float("nan")
    return nes_scores


def _compute_one_pert(
    pert: str,
    idx: int,
    mean_real: np.ndarray,
    mean_pred: np.ndarray,
    ctrl_real: np.ndarray,
    ctrl_pred: np.ndarray,
    genes: np.ndarray,
    pathways: dict,
    n_perm: int,
    random_seed: int,
    pathway_nes_threshold: float,
) -> dict:
    eps = 1e-6
    logfc_real = np.log2((mean_real + eps) / (ctrl_real + eps))
    logfc_pred = np.log2((mean_pred + eps) / (ctrl_pred + eps))
    seed_base = int(random_seed) + int(idx) * 10007
    pw_real = pathway_scores(
        genes, logfc_real, pathways,
        n_perm=n_perm, rng=np.random.default_rng(seed_base),
    )
    pw_pred = pathway_scores(
        genes, logfc_pred, pathways,
        n_perm=n_perm, rng=np.random.default_rng(seed_base + 1),
    )
    pathway_spearman = float("nan")
    pathway_sign_accuracy = float("nan")
    common = sorted(set(pw_real).intersection(pw_pred))
    if len(common) > 1:
        real_arr = np.array([pw_real[k] for k in common], dtype=np.float64)
        pred_arr = np.array([pw_pred[k] for k in common], dtype=np.float64)
        finite_mask = np.isfinite(real_arr) & np.isfinite(pred_arr)
        if finite_mask.sum() > 1:
            pathway_spearman = safe_corr(
                pred_arr[finite_mask],
                real_arr[finite_mask],
                method="spearman",
            )
        sig_mask = finite_mask & (np.abs(real_arr) >= pathway_nes_threshold)
        if sig_mask.sum() > 0:
            pathway_sign_accuracy = float(
                np.mean(np.sign(pred_arr[sig_mask]) == np.sign(real_arr[sig_mask]))
            )
    return {
        "perturbation": pert,
        "pathway_spearman": pathway_spearman,
        "pathway_sign_accuracy": pathway_sign_accuracy,
    }


def _auto_config(n_jobs_arg: int, n_perts: int) -> tuple[int, None]:
    """Compute effective n_jobs from hardware, and print detected config."""
    n_cpu = cpu_count()  # actual allocated CPUs (respects cgroup/container limits)

    # Available memory from /proc/meminfo (fallback: no limit)
    mem_gb: float | None = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    mem_kb = int(line.split()[1])
                    mem_gb = mem_kb / 1024 / 1024
                    break
    except OSError:
        pass

    # Each worker needs ~20 MB for GSEA working arrays (n_perm × pathway_size)
    mem_limit = int(mem_gb * 1024 / 20) if mem_gb is not None else n_cpu * 4

    n_jobs = n_jobs_arg if n_jobs_arg > 0 else n_cpu
    n_jobs = min(n_jobs, n_perts, mem_limit)

    print(
        f"[hardware] CPUs={n_cpu}  "
        f"MemAvail={f'{mem_gb:.1f}GB' if mem_gb else 'unknown'}  "
        f"n_perts={n_perts}  "
        f"-> n_jobs={n_jobs}"
    )
    return n_jobs


def load_gene_names_from_mapping(path: str, n_vars: int) -> np.ndarray:
    mapping_path = Path(path)
    if not mapping_path.exists():
        raise ValueError(f"gene name mapping file not found: {path}")
    suffix = mapping_path.suffix.lower()
    genes: np.ndarray
    if suffix == ".pkl":
        with open(mapping_path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict) and "gene_names" in obj:
            genes = np.asarray(obj["gene_names"], dtype=str)
            hvg_dim = obj.get("hvg_dim")
            if hvg_dim is not None and int(hvg_dim) == n_vars and genes.size >= n_vars:
                genes = genes[:n_vars]
        elif isinstance(obj, dict):
            keys = [k for k in obj.keys() if str(k).isdigit()]
            if len(keys) == 0:
                raise ValueError(f"unsupported mapping dict format in {path}")
            ordered_keys = sorted(keys, key=lambda x: int(str(x)))
            genes = np.asarray([obj[k] for k in ordered_keys], dtype=str)
        elif isinstance(obj, (list, tuple, np.ndarray)):
            genes = np.asarray(obj, dtype=str)
        else:
            raise ValueError(f"unsupported mapping format in {path}")
    else:
        rows: list[str] = []
        with open(mapping_path, "r", encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if text:
                    if "\t" in text:
                        rows.append(text.split("\t")[-1])
                    elif "," in text:
                        rows.append(text.split(",")[-1])
                    else:
                        rows.append(text.split()[-1])
        genes = np.asarray(rows, dtype=str)
    if genes.size < n_vars:
        raise ValueError(
            f"gene name mapping has {genes.size} entries, but data has {n_vars} variables"
        )
    if genes.size > n_vars:
        genes = genes[:n_vars]
    return genes


def count_overlapping_pathways(gene_names: np.ndarray, pathways: dict[str, list[str]]) -> int:
    gene_set = set(np.asarray(gene_names, dtype=str).tolist())
    return sum(1 for genes in pathways.values() if any(g in gene_set for g in genes))


def main():
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument("--gmt-path", type=str, required=True)
    parser.add_argument("--pathway-nes-threshold", type=float, default=1.0)
    parser.add_argument("--gsea-n-perm", type=int, default=1000)
    parser.add_argument("--gene-name-map-path", type=str, default=None)
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="Parallel workers for perturbation loop (-1 = all CPUs)")
    args = parser.parse_args()
    if args.gsea_n_perm <= 0:
        raise ValueError("--gsea-n-perm must be a positive integer")
    cfg = parse_base_args(args)
    ensure_outdir(cfg.outdir)
    pathways = parse_gmt(args.gmt_path)

    adata_real = read_h5ad(cfg.adata_real, cfg.backed)
    adata_pred = read_h5ad(cfg.adata_pred, cfg.backed)
    genes, labels_real, _ = validate_pair(
        adata_real=adata_real,
        adata_pred=adata_pred,
        pert_col=cfg.pert_col,
        control_pert=cfg.control_pert,
    )
    overlap_count = count_overlapping_pathways(genes, pathways)
    if overlap_count == 0:
        if args.gene_name_map_path is None:
            raise ValueError(
                "no overlap between adata.var_names and GMT genes; please provide --gene-name-map-path"
            )
        genes = load_gene_names_from_mapping(args.gene_name_map_path, n_vars=genes.size)
        overlap_count = count_overlapping_pathways(genes, pathways)
        if overlap_count == 0:
            raise ValueError(
                "provided gene name mapping still has zero overlap with GMT genes"
            )
    perts_all = np.array(sorted(np.unique(labels_real)), dtype=str)
    perts_eval = np.array([p for p in perts_all if p != cfg.control_pert], dtype=str)
    p2i = {p: i for i, p in enumerate(perts_all)}
    means_real, means_pred = get_means_with_cache(
        adata_real=adata_real,
        adata_pred=adata_pred,
        pert_col=cfg.pert_col,
        perts=perts_all,
        chunk_size=cfg.chunk_size,
        outdir=cfg.outdir,
    )
    ctrl_real = means_real[p2i[cfg.control_pert]]
    ctrl_pred = means_pred[p2i[cfg.control_pert]]
    effective_n_jobs = _auto_config(args.n_jobs, len(perts_eval))
    rows: list[dict[str, float | str]] = Parallel(n_jobs=effective_n_jobs)(
        delayed(_compute_one_pert)(
            pert,
            p2i[pert],
            means_real[p2i[pert]],
            means_pred[p2i[pert]],
            ctrl_real,
            ctrl_pred,
            genes,
            pathways,
            args.gsea_n_perm,
            cfg.random_seed,
            args.pathway_nes_threshold,
        )
        for pert in perts_eval
    )
    out = write_metric_csv(cfg.outdir, "metric_pathway.csv", rows)
    print(out)


if __name__ == "__main__":
    main()
