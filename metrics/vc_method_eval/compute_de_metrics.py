import argparse

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

from common import (
    add_common_arguments,
    compute_top_k_de_metrics,
    compute_welch_ttest_sig_mask,
    ensure_outdir,
    get_real_stats_and_pred_means_with_cache,
    parse_base_args,
    read_h5ad,
    safe_corr,
    validate_pair,
    write_metric_csv,
)


def main():
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument("--de-abs-logfc-threshold", type=float, default=0.25)
    parser.add_argument("--de-top-k", type=int, default=50)
    parser.add_argument("--de-pvalue-threshold", type=float, default=0.05)
    args = parser.parse_args()
    if args.de_top_k <= 0:
        raise ValueError("--de-top-k must be a positive integer")
    if not (0.0 < args.de_pvalue_threshold <= 1.0):
        raise ValueError("--de-pvalue-threshold must be in (0, 1]")
    cfg = parse_base_args(args)
    ensure_outdir(cfg.outdir)

    adata_real = read_h5ad(cfg.adata_real, cfg.backed)
    adata_pred = read_h5ad(cfg.adata_pred, cfg.backed)
    _, labels_real, _ = validate_pair(
        adata_real=adata_real,
        adata_pred=adata_pred,
        pert_col=cfg.pert_col,
        control_pert=cfg.control_pert,
    )
    perts_all = np.array(sorted(np.unique(labels_real)), dtype=str)
    perts_eval = np.array([p for p in perts_all if p != cfg.control_pert], dtype=str)
    p2i = {p: i for i, p in enumerate(perts_all)}
    means_real, stds_real, counts_real, means_pred = get_real_stats_and_pred_means_with_cache(
        adata_real=adata_real,
        adata_pred=adata_pred,
        pert_col=cfg.pert_col,
        perts=perts_all,
        chunk_size=cfg.chunk_size,
        outdir=cfg.outdir,
    )
    ctrl_idx = p2i[cfg.control_pert]
    ctrl_real = means_real[ctrl_idx]
    ctrl_real_std = stds_real[ctrl_idx]
    ctrl_real_n = counts_real[ctrl_idx]
    ctrl_pred = means_pred[ctrl_idx]
    eps = 1e-6
    rows: list[dict[str, float | str]] = []
    for pert in perts_eval:
        idx = p2i[pert]
        logfc_real = np.log2((means_real[idx] + eps) / (ctrl_real + eps))
        logfc_pred = np.log2((means_pred[idx] + eps) / (ctrl_pred + eps))
        labels = (np.abs(logfc_real) >= args.de_abs_logfc_threshold).astype(np.int32)
        pred_sig = (np.abs(logfc_pred) >= args.de_abs_logfc_threshold).astype(np.int32)
        if labels.sum() > 0 and labels.sum() < labels.size:
            auprc = float(average_precision_score(labels, np.abs(logfc_pred)))
        else:
            auprc = float("nan")
        if labels.sum() == 0 and pred_sig.sum() == 0:
            f1 = 1.0
        else:
            f1 = float(f1_score(labels, pred_sig, zero_division=0))
        delta_real = means_real[idx] - ctrl_real
        delta_pred = means_pred[idx] - ctrl_pred
        sig_mask = compute_welch_ttest_sig_mask(
            mean_ctrl=ctrl_real,
            std_ctrl=ctrl_real_std,
            n_ctrl=ctrl_real_n,
            mean_pert=means_real[idx],
            std_pert=stds_real[idx],
            n_pert=counts_real[idx],
            pvalue_threshold=args.de_pvalue_threshold,
        )
        de_f1_top50, top50_degs_dir_acc = compute_top_k_de_metrics(
            delta_real,
            delta_pred,
            top_k=args.de_top_k,
            sig_mask=sig_mask,
        )
        rows.append(
            {
                "perturbation": pert,
                "de_auprc": auprc,
                "de_f1": f1,
                "de_f1_top50": de_f1_top50,
                "top50_degs_dir_acc": top50_degs_dir_acc,
                "logfc_spearman": safe_corr(logfc_pred, logfc_real, method="spearman"),
            }
        )
    out = write_metric_csv(cfg.outdir, "metric_de.csv", rows)
    print(out)


if __name__ == "__main__":
    main()
