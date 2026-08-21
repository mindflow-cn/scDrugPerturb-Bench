import argparse

import numpy as np

from common import (
    add_common_arguments,
    ensure_outdir,
    get_means_with_cache,
    parse_base_args,
    read_h5ad,
    safe_corr,
    validate_pair,
    write_metric_csv,
)


def main():
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    args = parser.parse_args()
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
    rows: list[dict[str, float | str]] = []
    for pert in perts_eval:
        idx = p2i[pert]
        delta_real = means_real[idx] - ctrl_real
        delta_pred = means_pred[idx] - ctrl_pred
        rows.append(
            {
                "perturbation": pert,
                "effect_mse": float(np.mean((delta_pred - delta_real) ** 2)),
                "effect_pearson": safe_corr(delta_pred, delta_real, method="pearson"),
            }
        )
    out = write_metric_csv(cfg.outdir, "metric_effect.csv", rows)
    print(out)


if __name__ == "__main__":
    main()
