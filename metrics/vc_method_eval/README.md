# vc_method_eval

This framework evaluates drug-perturbation Virtual Cell models. Given predicted and observed gene expression profiles in H5AD format, it computes multi-dimensional evaluation metrics. MSE, E-distance, Distribution MMD, PCC-delta, logFC Spearman, DE AUPRC, and DE F1 correspond to the seven Expression Similarity Score (ESS) metrics in the manuscript. Pathway Spearman and Pathway Sign Accuracy correspond to the two pathway-level MFS metrics in the manuscript.

The expression-similarity metric implementation mainly references and builds on the [ArcInstitute/cell-eval](https://github.com/ArcInstitute/cell-eval.git) project.

## Evaluation Metrics

| Metric | Category | Description |
|------|------|------|
| `effect_mse` | Effect | Mean squared error between predicted and observed log fold-change vectors |
| `effect_pearson` | Effect | Pearson correlation between log fold-change vectors |
| `de_auprc` | Differential expression | AUPRC for differentially expressed gene detection, using threshold \|logFC\| > 0.25 |
| `de_f1` | Differential expression | Binary F1 score for DE genes |
| `de_f1_top50` | Differential expression | Set F1 between predicted Top-50 changed genes (\|delta\|) and observed Top-50 DEGs (Welch's t-test p < 0.05 filtered on real cells, falling back to all genes if fewer than 50 are significant, ranked by \|delta\|) |
| `top50_degs_dir_acc` | Differential expression | Directional sign accuracy on observed Top-50 DEGs (Welch's t-test p < 0.05 filtered on real cells, falling back to all genes if fewer than 50 are significant, ranked by \|delta\|) |
| `logfc_spearman` | Differential expression | Spearman correlation of log fold-change values |
| `pathway_spearman` | Pathway | Spearman correlation between pathway NES enrichment scores |
| `pathway_sign_accuracy` | Pathway | Directional prediction accuracy for significant pathways |
| `e_distance` | Distribution | Empirical Energy distance between predicted and observed cell distributions |
| `distribution_mmd2` | Distribution | RBF-kernel maximum mean discrepancy for cell-distribution distance |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### One-Command Evaluation (Recommended)

```bash
python run_vc_eval.py \
  --adata-pred <predicted.h5ad> \
  --adata-real <real.h5ad> \
  --outdir <output_dir> \
  --control-pert <control_pert_id> \
  --gmt-path KEGG_2021_Human.gmt
```

### Modular Evaluation

The modular scripts can also be run separately: `compute_effect_metrics.py`, `compute_de_metrics.py`, `compute_pathway_metrics.py`, and `compute_mmd_metric.py`. Use `merge_metrics.py` to merge the results at the end.

## Input Requirements

- `adata_pred` / `adata_real`: H5AD format. Gene dimensions (`var_names`) and perturbation labels must match.
- `control_pert`: control-group perturbation ID, such as DMSO.
- `gmt_path`: pathway gene-set file in GMT format, required for pathway analysis.

## Output Files

| File | Description |
|------|------|
| `vc_metrics_per_perturbation.csv` | Complete metrics for each perturbation condition |
| `vc_metrics_aggregate.csv` | Aggregate statistics for each metric, including mean and standard deviation |
| `vc_metrics_aggregate.json` | Aggregate statistics in JSON format |
