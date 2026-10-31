# MFS v2 — Gene-level Mechanism Fidelity Evaluation

This module implements the gene-level portion of the manuscript's Mechanism Fidelity Score (MFS). It reports four complementary outputs: **PCS**, **ESR**, **dGCS+NCS**, and **MSS**. Pathway Spearman and Pathway Sign Accuracy, which complete the six-metric manuscript MFS, are implemented in `../vc_method_eval/`.

## Overview

This framework evaluates predicted gene expression changes from drug perturbation models against ground truth data. It supports **UP**, **DOWN**, and **NS** (no significant change) relation types and uses hierarchical aggregation across four levels:

```
gene-condition unit → test_case → benchmark → dataset
```

Each metric targets a different facet of prediction quality, providing a comprehensive assessment of model performance.

**Key optimization (v2):** A shared precomputation step computes pseudobulk aggregation and Hedges' g + bootstrap CI **once per benchmark**, caching results for all four metrics. This eliminates redundant computation (previously each metric independently repeated the same expensive operations), reducing total runtime by 50–70%.

---

## File Structure

| File | Role |
|------|------|
| `run_all_metrics.py` | **Unified orchestrator** — precomputes shared effect sizes, then runs all four metrics |
| `precompute.py` | **Shared cache module** — computes pseudobulk + Hedges' g + bootstrap CI once, caches to CSV |
| `run_pcs_evaluation.py` | PCS runner — reads from cache (or live data), computes PCS, writes results |
| `run_esr_evaluation.py` | ESR runner — reads from cache (or live data), computes effect size recovery |
| `run_gcs_evaluation.py` | dGCS+NCS runner — reads from cache (or live data), direction-stratified coherence scoring |
| `run_mss_evaluation.py` | MSS runner — reads target gene effects from cache, computes background from live data |
| `pcs_calculator.py` | Core PCS logic + `PseudoBulkAggregator` + `HedgesGCalculator` (shared infrastructure) |
| `esr_calculator.py` | ESR computation from PCS results |
| `gcs_calculator.py` | dGCS+NCS computation with cluster bootstrap |
| `mss_calculator.py` | MSS computation with null distribution sampling |
| `test_case_loader.py` | Shared utility for loading test case definitions |

---

## Four Metrics

### 1. PCS — Pattern Consistency Score

**Goal:** Does the model predict the correct direction of gene expression change?

- **Per-unit:** Bootstrap Hedges' g + 95% CI. If CI crosses zero → direction="ns". PCS=1.0 if predicted direction matches ground truth (UP/DOWN/NS), 0.0 otherwise.
- **Gate:** Binary — always 1.0 or 0.0, no NaN for any gene with sufficient cells.
- **Aggregation:** Fraction of units with PCS=1.0, Wilson CI.
- **Hierarchy:** gene-condition → test_case (strict pass) → benchmark (weighted avg) → dataset (median)

### 2. ESR — Effect Size Recovery

**Goal:** For correctly-predicted genes, how accurately does the model recover the magnitude of effect?

- **Eligibility:** Only units with PCS=1.0, relation=UP/DOWN, and `|delta_true| > τ` (τ=0.2).
- **Formula:** `ESR = delta_pred / delta_true` (1.0 = perfect recovery).
- **Composite Score:** `Score_m = -|median(ESR) - 1| - λ × IQR` (λ=0.5, penalizes deviation from 1 and instability).
- **NS genes excluded** — no meaningful effect size to recover.

### 3. dGCS + NCS — Direction-stratified Pooled Gene-set Coherence Score

**dGCS:** Within each benchmark, for genes sharing the same expected direction (UP or DOWN), how well does the model preserve the relative ordering of effect magnitudes?

- Direction-normalized vectors: `v_dir_norm = sign × delta`
- Pooled Spearman correlation: `dGCS = Spearman(v_pred_norm, v_true_norm)`
- **Bootstrap:** Cluster bootstrap (resampling test cases) or unit bootstrap fallback.

**NCS — No-change Consistency Score:** For NS genes, does the model correctly predict no significant change?

- `NCS_u = 1` if predicted CI crosses zero, else `0`.
- `NCS_b = mean(NCS_u)` across NS units in a benchmark.

### 4. MSS — Mechanism Specificity Score

**Goal:** Is the predicted effect of target genes stronger than a random background of non-target genes?

- **Formula:** `MSS = (target_effect - null_median) / null_mad` (robust z-score)
- `target_effect = mean(|delta_pred|)` across target gene-condition units
- Null distribution: B_null times, randomly sample equal-size non-target gene sets.
- **MSS > 0:** Target gene effects exceed background. **MSS ≈ 0:** No specificity. **MSS < 0:** Weaker than background.
- **NS test cases skipped** — no target perturbation specificity to measure.

---

## Precomputation Cache (v2 Optimization)

Each metric requires the same per-unit effect sizes: pseudobulk aggregation + Hedges' g + bootstrap CI. In v1, each metric independently loaded `.h5ad` files, ran pseudobulk, and computed bootstrap CIs — repeating the same expensive operations 3–4×.

**v2 introduces a shared cache layer** that computes everything once:

```
┌──────────────────────────────────────────────────────┐
│  precompute.py (runs once, before all metrics)       │
│                                                      │
│  For each benchmark:                                 │
│    1. Load control / ground_truth / prediction .h5ad │
│    2. Pseudobulk ONCE per test_id (not per gene!)    │
│    3. Bootstrap Hedges' g per unique gene            │
│    4. Save to {benchmark_id}_precomputed_units.csv   │
└──────────────────┬───────────────────────────────────┘
                   │  cache_paths dict
    ┌──────────────┼──────────────┬──────────────┐
    ▼              ▼              ▼              ▼
  PCS runner   ESR runner   GCS runner    MSS runner
 (reads CSV,  (reads CSV,  (reads CSV,   (reads target
  skips h5ad   skips h5ad   skips h5ad    genes from
  +pseudobulk  +pseudobulk  +pseudobulk   cache; live
  +bootstrap)  +bootstrap)  +bootstrap)   pseudobulk
                                          for background)
```

**Key optimizations:**
- Pseudobulk reduced from **N_genes calls** to **1 call per test_id** (~30–100× reduction)
- Bootstrap CI computed **once** instead of 3× (PCS + ESR + dGCS each did it independently)
- All four metrics produce **identical** unit-level results (removing random seed divergence)

**Cache files** are stored as CSV per benchmark in `{output_dir}/precompute_cache/`, making them human-readable and debuggable.

---

## Data Directory Structure

The expected directory layout:

```
data/
├── source/                          # Ground truth & control data (base_data_dir)
│   ├── MB0001SKIN001/
│   │   ├── control.h5ad             # Control/untreated cells
│   │   ├── ground_truth.h5ad        # Treated cells (real data)
│   │   └── test_case.json           # Test case definition
│   ├── MB0002LUNG001/
│   │   └── ...
│   └── ...
│
└── predict_dir/                     # Prediction data (base_pred_dir)
    ├── MB0001SKIN001/
    │   └── prediction.h5ad          # Predicted treated cells
    ├── MB0002LUNG001/
    │   └── prediction.h5ad
    └── ...
```

### AnnData Requirements

- **control.h5ad** — Control/untreated single-cell data. `obs['orig.ident']` labels are normalized to `'C'`.
- **ground_truth.h5ad** — Real treated data. `obs['orig.ident']` contains dose/time labels.
- **prediction.h5ad** — Model-predicted treated data. Same `orig.ident` structure.

For `source_type: "patient_sample"`, every entry in `test_cases` must have an
explicit, nonempty string `cell_type`. Missing, null, blank, or non-string values
raise `ValueError("数据错误")` before H5AD or cache access; `default_cell_subset`
does not satisfy this requirement. All four metrics, including shared
precomputation and MSS background genes, first select experimental groups and
then retain cells whose `obs['cell_type']` exactly matches the configured value.
The selected expression matrix is `adata.X`. Cell-type labels are not split or
matched approximately. Existing behavior for other `source_type` values is
preserved.

Patient cache rows record `cell_type`. Caches without this column, or with a
different cell type for a test case, are ignored and effects are recomputed from
H5AD. Previously generated patient scores must be recomputed to apply filtering.

### Test Case JSON Format

Each benchmark has a `test_case.json`:

```json
{
  "benchmark_id": "MB0001SKIN001",
  "tissue": "Skin",
  "perturbation_type": "drug",
  "perturbation_name": "afuresertib",
  "test_cases": [
    {
      "test_id": "MB0001SKIN001_NRF2_UP",
      "target_genes": ["NFE2L2", "TKT", "TXNRD1", "FTL", "ME1", "SRXN1"],
      "perturb_var": "dose",
      "control": "[\"C\"]",
      "dose_groups": ["1.0 uM", "2.0 uM", "4.0 uM"],
      "time_groups": [],
      "relation": "UP"
    }
  ]
}
```

- **perturb_var:** `"dose"` or `"time"` — which variable defines treatment groups.
- **relation:** `"UP"`, `"DOWN"`, or `"NS"` — ground truth direction.
- **control:** JSON-encoded list of control group labels.
- **dose_groups / time_groups:** List of treatment group labels.

---

## Dependencies

```
Python 3.8+
numpy, scipy, pandas, anndata
```

Install with:
```bash
pip install numpy scipy pandas anndata
```

---

## Usage

### Unified Execution (Recommended — with cache)

Run all four metrics at once with shared precomputation:

```bash
cd metrics/mfs

python run_all_metrics.py \
    --test_case_file data/dataset/test_case.json \
    --base_data_dir data/dataset \
    --base_pred_dir data/prediction \
    --output_dir mfs/eval_results
```

**Quick test mode** (fewer bootstrap iterations):
```bash
python run_all_metrics.py \
    --test_case_file data/dataset/test_case.json \
    --base_data_dir data/dataset \
    --base_pred_dir data/prediction \
    --output_dir mfs/eval_results \
    --B_bootstrap 500 --B_null 500
```

**Disable cache** (fall back to per-metric independent computation):
```bash
python run_all_metrics.py --no_cache ...
```

**Custom cache directory:**
```bash
python run_all_metrics.py \
    --cache_dir results/cache \
    ...
```

**Run specific metrics only:**
```bash
# Only PCS and ESR
python run_all_metrics.py --metrics pcs esr ...

# Only dGCS/NCS and MSS
python run_all_metrics.py --metrics gcs mss ...
```

**High-precision mode:**
```bash
python run_all_metrics.py --B_bootstrap 5000 --B_null 2000 ...
```

### Standalone Precomputation

Precompute effect sizes independently (useful for offline preparation):

```bash
python precompute.py \
    --test_case_file data/dataset/test_case.json \
    --base_data_dir data/dataset \
    --base_pred_dir data/prediction \
    --cache_dir mfs/eval_results/precompute_cache
```

### Individual Metric Runners

Each metric can be run independently (with or without cache):

```bash
# PCS only (reads cache if available)
python run_pcs_evaluation.py \
    --test_case_file data/dataset/test_case.json \
    --base_data_dir data/dataset \
    --base_pred_dir data/prediction \
    --output_dir mfs/eval_results \
    --k_pseudo 20 --B_bootstrap 2000

# ESR only
python run_esr_evaluation.py \
    --test_case_file data/dataset/test_case.json \
    --base_data_dir data/dataset \
    --base_pred_dir data/prediction \
    --output_dir mfs/eval_results \
    --tau 0.2 --lambda_penalty 0.5

# dGCS+NCS only
python run_gcs_evaluation.py \
    --test_case_file data/dataset/test_case.json \
    --base_data_dir data/dataset \
    --base_pred_dir data/prediction \
    --output_dir mfs/eval_results \
    --m_min 5 --ns_min_units 3

# MSS only
python run_mss_evaluation.py \
    --test_case_file data/dataset/test_case.json \
    --base_data_dir data/dataset \
    --base_pred_dir data/prediction \
    --output_dir mfs/eval_results \
    --B_null 1000 --min_target_units 3
```

---

## Key Parameters

| Parameter | Default | Applies to | Description |
|-----------|---------|------------|-------------|
| `--k_pseudo` | 20 | All | Number of pseudo-replicates for pseudobulk aggregation |
| `--B_bootstrap` | 2000 | PCS, ESR, dGCS, Cache | Bootstrap iterations for CI estimation |
| `--B_null` | 1000 | MSS | Null distribution sampling iterations |
| `--ci_level` | 0.95 | PCS, dGCS, Cache | Bootstrap confidence level |
| `--min_cells_per_group` | 30 | All | Minimum cells per pseudobulk group |
| `--sample_col` | orig.ident | All | Column in `obs` for sample/dose/time labels |
| `--tau_esr` | 0.2 | ESR | Minimum `｜delta_true｜` threshold for evaluable units |
| `--lambda_penalty_esr` | 0.5 | ESR | IQR penalty coefficient in composite score |
| `--m_min` | 5 | dGCS | Minimum valid units for dGCS computation |
| `--ns_min_units` | 3 | NCS | Minimum NS units for NCS computation |
| `--min_target_units` | 3 | MSS | Minimum target gene-condition units for MSS |
| `--random_seed` | 42 | MSS | Random seed for null distribution sampling |
| `--no_cache` | (off) | All | Disable shared precomputation cache |
| `--cache_dir` | auto | All | Custom directory for precomputed cache files |

---

## Output Structure

The output directory contains:

```
eval_results/<run_name>/
├── overall_metrics_summary.txt         # Comprehensive report (all metrics)
├── precompute_cache/                   # Shared effect-size cache (v2)
│   ├── MB0001SKIN001_precomputed_units.csv
│   ├── MB0002LUNG001_precomputed_units.csv
│   └── ...
├── pcs_results/
│   ├── pcs_atomic_results.csv          # Per gene-condition unit
│   ├── pcs_testcase_results.csv        # Per test case
│   ├── pcs_benchmark_results.csv       # Per benchmark (weighted)
│   ├── pcs_dataset_summary.csv         # Dataset-level PCS
│   └── pcs_comprehensive_summary.txt
├── esr_results/
│   ├── esr_atomic_results.csv          # Per gene-condition unit
│   ├── esr_benchmark_results.csv       # Per benchmark
│   ├── esr_dataset_summary.csv         # Dataset-level ESR
│   └── esr_comprehensive_summary.txt
├── gcs_results/
│   ├── gcs_unit_results.csv            # Per gene-condition unit
│   ├── gcs_direction_group_results.csv # Per direction group
│   ├── gcs_ns_benchmark_results.csv    # Per benchmark NS
│   ├── gcs_benchmark_results.csv       # Per benchmark (dGCS+NCS)
│   ├── gcs_dataset_summary.csv         # Dataset-level dGCS+NCS
│   └── gcs_comprehensive_summary.txt
└── mss_results/
    ├── mss_unit_effects.csv            # Per gene-condition unit effects
    ├── mss_testcase_results.csv        # Per test case MSS
    ├── mss_benchmark_results.csv       # Per benchmark MSS
    ├── mss_dataset_summary.csv         # Dataset-level MSS
    └── mss_comprehensive_summary.txt
```

---

## Evaluation Strategy

The four metrics are complementary. Recommended assessment order:

1. **PCS** → Directional correctness (qualitative: fraction of genes with correct direction)
2. **dGCS** → Within-group ranking consistency (quantitative: effect size ordering among same-direction genes)
3. **NCS** → No-change consistency (does the model know which genes should not change?)
4. **ESR** → Effect size recovery precision (quantitative: how close is `delta_pred/delta_true` to 1?)
5. **MSS** → Mechanism specificity (are target gene effects distinguishable from random background?)

NS relation handling across all metrics:

| Metric | NS Handling |
|--------|-------------|
| PCS | NS units assessed by CI-crosses-zero check |
| ESR | NS units excluded (no meaningful effect size to recover) |
| NCS | NS units scored independently (consistency score) |
| MSS | NS test cases skipped (no target specificity to detect) |

---

## Example Results

Three prediction scenarios evaluated on the same 9-benchmark dataset (June 2026):

| Metric | predict_ns (all NS) | predict_dir | predict_rev_dir |
|--------|---------------------|-------------------|-----------------|
| **PCS** | 0.00 | 1.00 | 0.00 |
| **ESR** | N/A (no PCS=1 units) | 1.28 (Score: -0.78) | N/A (no PCS=1 units) |
| **dGCS** | 0.04 | 0.24 | -0.17 |
| **MSS** | 0.76 | 22.73 | 12.26 |

**Interpretation:**
- **predict_dir** — Perfect direction (PCS=1.00), moderate effect ordering (dGCS=0.24), tendency to overestimate magnitudes (ESR=1.28), strong target specificity (MSS=22.73).
- **predict_rev_dir** — All directions reversed (PCS=0.00), negative dGCS confirms inverted ordering, but retained target specificity (MSS=12.26).
- **predict_ns** — All predicted NS (PCS=0.00 for UP/DOWN ground truth), near-zero coherence (dGCS≈0), negligible specificity (MSS=0.76).

---

## Implementation Notes

### Precomputation Cache (v2)

The `UnitEffectCache` class in `precompute.py` provides the shared computation layer:

- **Pseudobulk per test_id, not per gene:** Groups units by test_id, runs `PseudoBulkAggregator.aggregate()` once per group, then extracts per-gene vectors by index. This replaces N_gene separate pseudobulk calls with 1 call per test_id.
- **Bootstrap CI once per unique gene:** Within a test_id, the same gene across multiple conditions shares the same effect size (pseudobulk is on all treatment cells). The cache computes bootstrap once per gene and replicates across conditions.
- **CSV format:** Human-readable, debuggable with standard tools. One file per benchmark at `{cache_dir}/{benchmark_id}_precomputed_units.csv`.
- **Backward compatible:** When `--no_cache` is specified, each metric falls back to its original independent computation path. Individual metric runners also work without cache.

### Pseudobulk Aggregation

Uses `PseudoBulkAggregator` from `pcs_calculator.py` (shared by all four calculators):
- Random partitioning of single cells into `k_pseudo` equal groups
- Each group's mean expression forms one pseudobulk replicate
- Falls back to per-sample aggregation if `sample_col` has multiple unique values

### Data Filtering

Uses `filter_adata_by_groups()` from `pcs_calculator.py`:
- Standardizes labels via `_normalize_label()`: JSON decode, strip `.0` from doses, map control patterns to `'C'`
- Filters all treatment groups at once (not per-condition) to match control behavior

### Gene Not Found Handling

When a target gene is absent from predicted or control data:
- PCS: Records a row with `invalid_reason` and PCS=NaN (matched with GCS behavior)
- GCS: Records `UnitResult` with `is_valid=False` and `invalid_reason`
- MSS: Records `GeneEffectUnit` with `is_valid=False` and `invalid_reason`
- These invalid units are excluded from aggregation but included in output CSVs for auditability

### Bootstrap Methods

- **PCS, ESR:** Standard unit-level bootstrap (resample pseudobulk replicates with replacement)
- **dGCS:** Cluster bootstrap (resample test cases) when ≥3 clusters; unit-level bootstrap fallback otherwise
- **MSS:** Null distribution from random sampling of non-target gene-condition units
