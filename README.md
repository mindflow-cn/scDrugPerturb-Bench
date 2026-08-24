# scDrugPerturb-Bench

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b)](https://www.biorxiv.org/content/10.64898/2026.08.19.745729v1)
[![Project Website](https://img.shields.io/badge/Project-Website-2188c9)](https://mindflow-cn.github.io/simucella/index.html)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-f3b51b)](https://huggingface.co/datasets/mindflow-cn/scDrugPerturb-Bench)

A benchmark for evaluating whether single-cell perturbation models recover drug-response effects, cell-state distributions, and literature-supported molecular mechanisms.

## Overview

Single-cell perturbation models are commonly evaluated by comparing predicted and observed expression profiles. Agreement at the expression level, however, does not necessarily mean that a model has recovered the expected biological mechanism. scDrugPerturb-Bench provides two complementary evaluation axes:

1. **Mechanism Fidelity Score (MFS)** evaluates key-gene direction, effect-size recovery, gene-set coherence, mechanism specificity, and pathway-level response.
2. **Expression Similarity Score (ESS)** compares predicted and observed expression profiles using seven conventional distributional, correlation, and differential-expression metrics.

The repository also includes an evidence catalogue linking benchmark test cases to source papers, figures, quoted findings, target genes, and confidence scores.

<p align="center">
  <img src="assets/fig1.svg" alt="Overview of the scDrugPerturb-Bench data curation and evaluation framework" width="760">
</p>

## Evaluation Framework

### Mechanism Fidelity Score

MFS evaluates six complementary properties of predicted drug-response signatures at the gene and pathway levels.

| Metric | Question | Interpretation |
|---|---|---|
| **PCS** (Pattern Consistency Score) | Are key genes predicted to change in the annotated direction? | Directional consistency of literature-curated response genes |
| **ESR** (Effect Size Recovery) | Do predicted perturbation magnitudes match observed responses? | Agreement between predicted and observed key-gene effect sizes |
| **GCS** (Gene-set Coherence Score) | Are coordinated responses within annotated gene sets preserved? | Concordance of predicted and observed responses among mechanism genes |
| **MSS** (Mechanism Specificity Score) | Are predicted effects concentrated in mechanism-relevant genes? | Enrichment of key-gene effects relative to expression-matched background genes |
| **Pathway Spearman** | Are predicted and observed pathway enrichment profiles concordant? | Spearman correlation between pathway-level enrichment profiles |
| **Pathway Sign Accuracy** | Are perturbed pathways assigned the correct response direction? | Accuracy of predicted pathway activation or suppression signs |

Gene-level MFS calculations use pseudobulk expression and bootstrap confidence intervals, while pathway-level metrics compare enrichment profiles derived from predicted and observed responses. The current implementation also reports dGCS/NCS as additional gene-level diagnostics. See the [MFS documentation](metrics/mfs/README.md) and [pathway evaluation documentation](metrics/vc_method_eval/README.md) for implementation details.

### Expression Similarity Score

ESS comprises seven conventional metrics that quantify agreement between predicted and observed single-cell expression profiles.

| Category | Metrics |
|---|---|
| Global distribution | MSE, E-distance, Distribution MMD |
| Perturbation-effect correlation | PCC-delta, logFC Spearman |
| Differential-expression agreement | DE AUPRC, DE F1 |

See the [expression and pathway evaluation documentation](metrics/vc_method_eval/README.md) for module-level usage and output details.

## Benchmark Test Cases

As reported in the manuscript, scDrugPerturb-Bench was constructed from a PubMed search of 54,549 records. Full-text assessment retained 93 studies and 181 datasets, with every response case linked to matched control and drug-treated single-cell RNA-seq profiles and directionally annotated key-gene evidence.

| Item | Count |
|---|---:|
| PubMed records screened | 54,549 |
| Retained studies | 93 |
| Datasets | 181 |
| Cells | 2.5 million |
| Experimental source types | 5 |
| Cellular contexts | 137 |
| Drugs | 101 |
| Tissue groups | 13 |
| Annotated response cases | 423 |
| Unique annotated key genes | 717 |

The 181 datasets comprise 66 cell-line datasets, 47 primary-culture datasets, 47 organoid datasets, 18 patient-sample datasets, and 3 patient-derived xenograft datasets. The 423 curated response cases consist of 195 upregulated, 126 downregulated, and 102 non-significant responses. Each case records the drug, dose, time, cellular context, key genes, response direction, and supporting literature evidence.

Test-case field definitions and the current machine-readable catalogue are available in [TEST_CASE_README.md](test_cases/TEST_CASE_README.md) and [test_cases_all.json](test_cases/test_cases_all.json), respectively. scDrugPerturb-Bench is maintained as a versioned resource, so manuscript-level release statistics should be used when reporting benchmark scale.

> [!IMPORTANT]
> `test_cases/test_cases_all.json` is an evidence catalogue using the `expected_pattern` schema. The current MFS runners require an execution schema with explicit `relation`, `control`, `perturb_var`, `dose_groups`, and `time_groups` fields. Convert the selected catalogue entries to the execution schema before passing them to `run_all_metrics.py`.

## Evaluation Scenarios and Data Splits

The manuscript evaluates ten data splits across two complementary generalization regimes. The five cell-line splits isolate generalization over samples, drugs, cellular contexts, tissues, and drug--cell combinations.

| Cell-line split | Training/test separation | Evaluation target |
|---|---|---|
| **iid-sample** | Cells within each dataset are divided between training and test sets; the same drug and cellular context occur in both. | In-distribution prediction on held-out cells |
| **OOD-drug** | Test drugs are absent from training. | Generalization to unseen drugs |
| **OOD-cell** | Test cell types or cell lines are absent from training. | Generalization to unseen cellular contexts |
| **OOD-tissue** | Test tissues are absent from training. | Generalization across tissue contexts |
| **OOD-drug-cell-pair** | Specific test drug--cell combinations are absent from training, although their individual components may be observed. | Compositional generalization to unseen drug--cell pairs |

The five source-aware splits evaluate transfer across experimental source domains in the multi-source benchmark.

| Source-aware split | Training/test separation | Evaluation target |
|---|---|---|
| **IID-sample** | Samples are held out while their experimental source domains remain represented in training. | In-distribution reference for the multi-source setting |
| **OOD-cell-line** | Cell-line datasets form the unseen test source. | Transfer from other experimental sources to cell lines |
| **OOD-primary-culture** | Primary-culture datasets form the unseen test source. | Transfer to primary cultures |
| **OOD-organoid** | Organoid datasets form the unseen test source. | Transfer to organoids |
| **OOD-patient-sample** | Patient-sample datasets form the unseen test source. | Transfer to patient-derived samples |

Patient-derived xenograft datasets are retained only as a training source because the manuscript includes too few PDX datasets for a standalone test split.

## Data and Benchmark Resources

| Resource | Access |
|---|---|
| Paper, evaluation design, and selected benchmark results | [scDrugPerturb-Bench research page](https://mindflow-cn.github.io/simucella/paper.html) |
| Dataset overview and full-data access instructions | [scDrugPerturb-Bench data portal](https://mindflow-cn.github.io/simucella/scdrugperturb-bench.html) |
| Public example data | [Twenty representative cell-line cases on Hugging Face](https://huggingface.co/datasets/mindflow-cn/scDrugPerturb-Bench) |

The data portal is the authoritative access point for the current dataset release. At present, it provides a public 20-case sample and contact instructions for full-dataset access. Release-specific checksums, container images, complete model predictions, machine-readable benchmark results, and expected-output bundles will be linked here when those artifacts are publicly released.

## Benchmark Methods

The manuscript evaluates 12 published perturbation-prediction models and three baselines. Linear regression, MLP, and the mean-response predictor are implemented following the same baseline study and repository. Where available, versions identify the software release or source revision used in the evaluation.

| Method / GitHub | Article | Evaluated version | Year | Title |
|---|---|---|---:|---|
| [biolord](https://github.com/nitzanlab/biolord) | [Nature Biotechnology](https://www.nature.com/articles/s41587-023-02079-x) | | 2024 | Disentanglement of single-cell data with biolord |
| [CPA](https://github.com/theislab/cpa) | [Molecular Systems Biology](https://www.embopress.org/doi/full/10.15252/msb.202211517) | `0.8.8` | 2023 | Predicting cellular responses to complex perturbations in high-throughput screens |
| [LPM](https://github.com/perturblib/perturblib) | [Nature Computational Science](https://www.nature.com/articles/s43588-025-00870-1) | `0.1.0` | 2024 | In silico biological discovery with large perturbation models |
| [chemCPA](https://github.com/theislab/chemCPA) | [NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/file/aa933b5abc1be30baece1d230ec575a7-Paper-Conference.pdf) | `v2.0-16-g43e830e` | 2022 | Predicting Cellular Responses to Novel Drug Perturbations at a Single-Cell Resolution |
| [cycleCDR](https://github.com/hliulab/cycleCDR) | [Bioinformatics](https://academic.oup.com/bioinformatics/article/40/Supplement_1/i462/7700878) | | 2024 | Predicting single-cell cellular responses to perturbations using cycle consistency learning |
| [PRnet](https://github.com/Perturbation-Response-Prediction/PRnet) | [Nature Communications](https://www.nature.com/articles/s41467-024-53457-1) | | 2024 | Predicting transcriptional responses to novel chemical perturbations using deep generative model for drug discovery |
| [STATE / ST](https://github.com/ArcInstitute/state) | [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.06.26.661135v1) | `v0.10.2` | 2025 | Predicting cellular responses to perturbation across diverse contexts with State |
| [XPert](https://github.com/GSanShui/XPert) | [Nature Machine Intelligence](https://www.nature.com/articles/s42256-025-01165-w) | Commit `d53ff49` | 2025 | XPert: A Knowledge-Informed Dual-Branch Transformer Model for Predicting Drug-Induced Cellular Perturbation Effects |
| [Squidiff](https://github.com/siyuh/Squidiff) | [Nature Methods](https://www.nature.com/articles/s41592-025-02877-y) | `1.0.8` | 2025 | Squidiff: predicting cellular development and responses to perturbations using a diffusion model |
| [PerturbDiff](https://github.com/DeepGraphLearning/PerturbDiff) | [arXiv](https://arxiv.org/html/2602.19685v1) | `0.1.0` | 2026 | PerturbDiff: Functional Diffusion for Single-Cell Perturbation Modeling |
| [PrePR-CT](https://github.com/reem12345/Cell-Type-Specific-Graphs) | [Nature Machine Intelligence](https://www.nature.com/articles/s42256-026-01202-2) | `v1.0.0-58-g85bed30` | 2026 | Predicting and interpreting cell-type-specific drug responses in the small-data regime using inductive priors |
| [MAP](https://github.com/MAGIC-AI4Med/MAP) | [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.02.25.708091v1) | Commit `1dc276c` | 2026 | MAP: A Knowledge-driven Framework for Predicting Single-cell Responses for Unprofiled Drugs |
| [Linear regression (LR)](https://github.com/const-ae/linear_perturbation_prediction-Paper) | [Nature Methods](https://www.nature.com/articles/s41592-025-02772-6) | | 2024 | Deep learning-based predictions of gene perturbation effects do not yet outperform simple linear methods |
| [Multilayer perceptron (MLP)](https://github.com/const-ae/linear_perturbation_prediction-Paper) | [Nature Methods](https://www.nature.com/articles/s41592-025-02772-6) | | 2024 | Deep learning-based predictions of gene perturbation effects do not yet outperform simple linear methods |
| [Mean-response predictor (baseMean)](https://github.com/const-ae/linear_perturbation_prediction-Paper) | [Nature Methods](https://www.nature.com/articles/s41592-025-02772-6) | | 2024 | Deep learning-based predictions of gene perturbation effects do not yet outperform simple linear methods |

## Representation Models

The representation-model catalogue is shown below. The manuscript benchmark evaluates eight frozen single-cell foundation models (scGPT, scFoundation, Geneformer, Nicheformer, TranscriptFormer, SCimilarity, Stack, and STATE / SE) together with PCA as a non-neural baseline. scBERT, UCE, Tahoe-x1, and CellPLM are included in the catalogue for reference but are not part of the manuscript's 4,500 scored evaluations. Evaluated scFMs are used as fixed feature extractors without benchmark-specific fine-tuning.

| Method / GitHub | Article | Parameters | Evaluated version | Year | Title |
|---|---|---:|---|---:|---|
| [scGPT](https://github.com/bowang-lab/scGPT) | [Nature Methods](https://www.nature.com/articles/s41592-024-02201-0) | 51.3M | `0.2.5` | 2024 | scGPT: toward building a foundation model for single-cell multi-omics using generative AI |
| [scFoundation](https://github.com/biomap-research/scFoundation) | [Nature Methods](https://www.nature.com/articles/s41592-024-02305-7) | 119M | | 2024 | Large-scale foundation model on single-cell transcriptomics |
| [scBERT](https://github.com/TencentAILabHealthcare/scBERT) | [Nature Machine Intelligence](https://www.nature.com/articles/s42256-022-00534-z) | 8.49M | `v1.0.0` | 2022 | scBERT as a large-scale pretrained deep language model for cell type annotation of single-cell RNA-seq data |
| [UCE](https://github.com/snap-stanford/UCE) | [bioRxiv](https://www.biorxiv.org/content/10.1101/2023.11.28.568918v1) | 1.42B | `v5, 2023-12-01` | 2023 | Universal Cell Embeddings: A Foundation Model for Cell Biology |
| [Tahoe-x1](https://github.com/tahoebio/tahoe-x1) | [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.10.23.683759v1) | 3B | Commit `7dfe74f` | 2025 | Tahoe-x1: Scaling Perturbation-Trained Single-Cell Foundation Models to 3 Billion Parameters |
| [Geneformer](https://huggingface.co/ctheodoris/Geneformer) | [Nature](https://www.nature.com/articles/s41586-023-06139-9) | 10M | `0.1.0` | 2023 | Transfer learning enables predictions in network biology |
| [CellPLM](https://github.com/OmicsML/CellPLM) | [ICLR 2024](https://openreview.net/pdf?id=BKXvPDekud) | | | 2024 | CellPLM: Pre-training of Cell Language Model Beyond Single Cells |
| [Nicheformer](https://github.com/theislab/nicheformer) | [Nature Methods](https://www.nature.com/articles/s41592-025-02814-z) | 47.18M | Commit `485cadb` | 2025 | Nicheformer: a foundation model for single-cell and spatial omics |
| [TranscriptFormer](https://github.com/czi-ai/transcriptformer) | [Science](https://www.science.org/doi/epdf/10.1126/science.aec8514) | 430M | `0.6.1` | 2026 | TranscriptFormer: A generative cell atlas across 1.5 billion years of evolution |
| [SCimilarity](https://github.com/Genentech/scimilarity) | [Nature](https://www.nature.com/articles/s41586-024-08411-y) | 31.3M | `v0.4.1` | 2024 | A cell atlas foundation model for scalable search of similar human cells |
| [Stack](https://github.com/ArcInstitute/stack) | [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.01.09.698608v1) | 217.5M | `arc-stack 0.1.3` | 2026 | Stack: In-Context Learning of Single-Cell Biology |
| [STATE / SE](https://github.com/ArcInstitute/state) | [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.06.26.661135v1) | 600M | `v0.10.2` | 2025 | Predicting cellular responses to perturbation across diverse contexts with State |
| PCA | | | | | |

## Repository Structure

```text
scDrugPerturb-Bench/
├── metrics/
│   ├── mfs/                    # PCS, ESR, dGCS/NCS, and MSS
│   └── vc_method_eval/         # Expression, pathway, and distribution metrics
├── test_cases/
│   ├── test_cases_all.json     # Literature-derived evidence catalogue
│   └── TEST_CASE_README.md     # Test-case field definitions
└── README.md
```

## Installation

Python 3.11 or later is recommended.

```bash
git clone https://github.com/mindflow-cn/scDrugPerturb-Bench.git
cd scDrugPerturb-Bench

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r metrics/vc_method_eval/requirements.txt
python -m pip install matplotlib seaborn
```

## Quick Start

### 1. Run the Gene-level MFS Evaluator

Organize each benchmark as follows. Directory names must match `benchmark_id` values in the execution test-case file.

```text
data/
├── source/
│   └── MB0001SKIN001/
│       ├── control.h5ad
│       └── ground_truth.h5ad
└── predictions/
    └── MB0001SKIN001/
        └── prediction.h5ad
```

The corresponding execution test case must use the flat MFS schema:

```json
{
  "benchmark_id": "MB0001SKIN001",
  "test_cases": [
    {
      "test_id": "MB0001SKIN001_NRF2_UP",
      "target_genes": ["NFE2L2", "TKT", "TXNRD1"],
      "perturb_var": "dose",
      "control": ["C"],
      "dose_groups": ["1.0 uM", "2.0 uM", "4.0 uM"],
      "time_groups": [],
      "relation": "UP"
    }
  ]
}
```

Run PCS, ESR, dGCS/NCS, and MSS with shared precomputation:

```bash
python metrics/mfs/run_all_metrics.py \
  --test_case_file path/to/test_case.json \
  --base_data_dir data/source \
  --base_pred_dir data/predictions \
  --output_dir results/mfs
```

For a quicker validation run, reduce the resampling iterations:

```bash
python metrics/mfs/run_all_metrics.py \
  --test_case_file path/to/test_case.json \
  --base_data_dir data/source \
  --base_pred_dir data/predictions \
  --output_dir results/mfs \
  --B_bootstrap 500 \
  --B_null 500
```

### 2. Run ESS and Pathway Evaluation

The expression and pathway evaluator computes the seven ESS metrics together with Pathway Spearman and Pathway Sign Accuracy. Predicted and observed AnnData objects must have identical `var_names`, identical perturbation labels in `obs[pert_col]`, and a shared control label.

```bash
python metrics/vc_method_eval/run_vc_eval.py \
  --adata-pred path/to/predicted.h5ad \
  --adata-real path/to/observed.h5ad \
  --outdir results/vc \
  --pert-col pert_name \
  --control-pert DMSO \
  --gmt-path metrics/vc_method_eval/KEGG_2021_Human.gmt
```

For large H5AD files, add `--backed`. To evaluate an embedding instead of the expression matrix for distribution metrics, pass its `obsm` key through `--embed-key`.

## Input Conventions

### MFS

- `control.h5ad`, `ground_truth.h5ad`, and `prediction.h5ad` must contain the target genes in `var_names`.
- Treatment labels in `ground_truth.h5ad` and `prediction.h5ad` must match `dose_groups` or `time_groups` in the execution test cases.
- The grouping column defaults to `obs['orig.ident']`; change it with `--sample_col` when needed.
- Supported relations are `UP`, `DOWN`, and `NS`.
- The test-case file may be a central JSON object with a `benchmarks` array, one benchmark JSON object, or a directory containing `<benchmark_id>/test_case.json` files.

### ESS and Pathway Evaluation

- Predicted and observed H5AD files must have the same genes, gene order, and perturbation set.
- The perturbation column defaults to `obs['pert_name']`.
- Pathway evaluation uses a GMT file. The bundled KEGG file is provided for convenience.
- If GMT identifiers do not overlap `var_names`, provide a mapping with `--gene-name-map-path`.

## Outputs

The gene-level MFS evaluator writes auditable CSV files at the gene-condition, test-case, benchmark, and dataset levels, together with a shared precomputation cache and an overall text summary. The expression and pathway evaluator writes per-perturbation metrics, aggregate CSV/JSON summaries, and optional cell-line summaries.

Both evaluation tracks also emit `csv_metrics.json`, which exposes selected summary values in a common machine-readable format for downstream comparison.

## Citation

A formal manuscript citation is not yet included in this repository. Until it is available, please cite the [scDrugPerturb-Bench repository](https://github.com/mindflow-cn/scDrugPerturb-Bench) and the source articles identified by `paper_doi` for the test cases you use.

For questions or bug reports, please use the repository's [GitHub Issues](https://github.com/mindflow-cn/scDrugPerturb-Bench/issues).
