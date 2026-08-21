# vc_method_eval

评估药物扰动虚拟细胞（Virtual Cell）模型的框架。给定预测基因表达与真实基因表达（H5AD 格式），计算多维度评估指标。其中 MSE、E-distance、Distribution MMD、PCC-delta、logFC Spearman、DE AUPRC 和 DE F1 对应论文中的七项 Expression Similarity Score（ESS）指标；Pathway Spearman 和 Pathway Sign Accuracy 对应论文中的两项通路层面 MFS 指标。

## 评估指标

| 指标 | 类别 | 说明 |
|------|------|------|
| `effect_mse` | 效应 | 预测与真实 log fold-change 向量的均方误差 |
| `effect_pearson` | 效应 | log fold-change 向量的 Pearson 相关系数 |
| `de_auprc` | 差异表达 | 差异表达基因检测的 AUPRC（阈值 \|logFC\| > 0.25） |
| `de_f1` | 差异表达 | DE 基因二分类 F1 分数 |
| `logfc_spearman` | 差异表达 | log fold-change 的 Spearman 相关系数 |
| `pathway_spearman` | 通路 | 各通路 NES（富集分数）的 Spearman 相关系数 |
| `pathway_sign_accuracy` | 通路 | 显著通路方向预测准确率 |
| `e_distance` | 分布 | 预测与真实细胞分布的经验 Energy distance |
| `distribution_mmd2` | 分布 | RBF 核最大均值差异（细胞分布距离） |

## 安装

```bash
pip install -r requirements.txt
```

## 使用方法

### 一键评估（推荐）

```bash
python run_vc_eval.py \
  --adata-pred <predicted.h5ad> \
  --adata-real <real.h5ad> \
  --outdir <output_dir> \
  --control-pert <control_pert_id> \
  --gmt-path KEGG_2021_Human.gmt
```

### 模块化评估

模块化脚本可单独运行：`compute_effect_metrics.py`、`compute_de_metrics.py`、`compute_pathway_metrics.py`、`compute_mmd_metric.py`，最后用 `merge_metrics.py` 合并结果。

## 输入要求

- `adata_pred` / `adata_real`：H5AD 格式，基因维度（`var_names`）和扰动标签必须一致
- `control_pert`：对照组扰动 ID（如 DMSO）
- `gmt_path`：GMT 格式通路基因集文件（通路分析需要）

## 输出文件

| 文件 | 说明 |
|------|------|
| `vc_metrics_per_perturbation.csv` | 每个扰动条件的完整指标 |
| `vc_metrics_aggregate.csv` | 各指标汇总统计（均值、标准差等） |
| `vc_metrics_aggregate.json` | 汇总统计 JSON 格式 |
