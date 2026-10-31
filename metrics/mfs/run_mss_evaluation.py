#!/usr/bin/env python
"""
运行 Mechanism Specificity Score (MSS) 评估
支持 UP/DOWN/NS relation 类型

基于 mfs/run_mss_evaluation.py 修改，适配 mfs_v1 框架：
  - 逐 (gene, condition) unit 计算效应量
  - relation=NS 的 test case 自动跳过
  - 4 层输出: unit → test_case → benchmark → dataset

用法:
  python run_mss_evaluation.py \
      --test_case_file data/dataset/test_case.json \
      --base_data_dir data/dataset \
      --base_pred_dir data/prediction \
      --output_dir mfs/eval_results \
      --k_pseudo 20 --B_null 1000 --min_target_units 3
"""

import os
import sys
import json
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad
from typing import List

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(__file__))

from pcs_calculator import filter_adata_by_groups, HedgesGCalculator
from mss_calculator import (
    MSSCalculator,
    GeneEffectUnit,
    MSSResult,
    BenchmarkMSSResult,
    DatasetMSSSummary,
)
from precompute import UnitEffectCache
from test_case_loader import get_test_case_cell_type, validate_benchmark_cell_types


# ---------------------------------------------------------------------------
# Helpers (shared with run_gcs_evaluation.py)
# ---------------------------------------------------------------------------

def _parse_control_for_filter(control_raw):
    """解析 control 字段为用于 AnnData 过滤的标签列表"""
    if control_raw is None:
        return []
    if isinstance(control_raw, str):
        s = control_raw.strip()
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed]
            return [str(parsed)]
        except (json.JSONDecodeError, TypeError):
            s_clean = s.replace('“', '"').replace('”', '"').replace('‘', "'").replace('’', "'")
            try:
                parsed = json.loads(s_clean)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed]
                return [str(parsed)]
            except (json.JSONDecodeError, TypeError, ValueError):
                return [s]
    if isinstance(control_raw, list):
        return [str(x).strip() for x in control_raw]
    return [str(control_raw)]


def _get_conditions(tc: dict):
    """从 test case dict 提取 (condition_labels, condition_type) 列表"""
    perturb_var = tc.get('perturb_var', 'dose')
    dose_groups = tc.get('dose_groups', [])
    time_groups = tc.get('time_groups', [])

    if perturb_var == "dose" and len(dose_groups) > 0:
        return [str(g) for g in dose_groups], "dose"
    elif perturb_var == "time" and len(time_groups) > 0:
        return [str(g) for g in time_groups], "time"
    else:
        if len(dose_groups) > 0 and len(time_groups) > 0:
            conds = [f"{d}_{t}" for d in dose_groups for t in time_groups]
            return [str(c) for c in conds], "dose_time"
        elif len(dose_groups) > 0:
            return [str(g) for g in dose_groups], "dose"
        elif len(time_groups) > 0:
            return [str(g) for g in time_groups], "time"
        else:
            return [], "none"


# ---------------------------------------------------------------------------
# Per-benchmark computation
# ---------------------------------------------------------------------------

def _compute_unit_effects_with_cache(
    adata_pred,
    adata_ctrl,
    aggregator,
    benchmark_id: str,
    test_id: str,
    condition: str,
    condition_type: str,
    relation: str,
    target_genes: List[str],
    cell_type=None,
    sample_col=None,
    cache_lookup: dict = None,
) -> List:
    """
    Compute gene effect units, using cache for target gene delta_pred values.

    Same signature as MSSCalculator.compute_unit_effects but with a cache_lookup
    dict keyed by (test_id, gene, condition) → dict with 'delta_pred', 'abs_delta_pred'.
    """
    units = []

    # Pseudobulk (needed for background genes)
    try:
        pb_pred = aggregator.aggregate(adata_pred, cell_type, sample_col=None)
        pb_ctrl = aggregator.aggregate(adata_ctrl, cell_type, sample_col=None)
    except Exception as e:
        for gene in target_genes:
            units.append(GeneEffectUnit(
                benchmark_id=benchmark_id, test_id=test_id,
                gene=gene, condition=condition,
                condition_type=condition_type, relation=relation,
                is_target=True, is_valid=False,
                invalid_reason=f"Pseudobulk failed: {e}",
            ))
        return units

    # Common genes
    pred_genes = set(adata_pred.var_names)
    ctrl_genes = set(adata_ctrl.var_names)
    common_genes = list(pred_genes & ctrl_genes)
    target_set = set(target_genes)
    all_genes_to_process = set(common_genes) | target_set

    pred_gene_to_idx = {g: i for i, g in enumerate(adata_pred.var_names)}
    ctrl_gene_to_idx = {g: i for i, g in enumerate(adata_ctrl.var_names)}

    for gene in sorted(all_genes_to_process):
        is_target = gene in target_set

        if gene not in pred_gene_to_idx:
            units.append(GeneEffectUnit(
                benchmark_id=benchmark_id, test_id=test_id,
                gene=gene, condition=condition,
                condition_type=condition_type, relation=relation,
                is_target=is_target, is_valid=False,
                invalid_reason=f"Gene '{gene}' not in adata_pred",
            ))
            continue
        if gene not in ctrl_gene_to_idx:
            units.append(GeneEffectUnit(
                benchmark_id=benchmark_id, test_id=test_id,
                gene=gene, condition=condition,
                condition_type=condition_type, relation=relation,
                is_target=is_target, is_valid=False,
                invalid_reason=f"Gene '{gene}' not in adata_ctrl",
            ))
            continue

        # Check cache for target genes
        cache_key = (test_id, gene, condition)
        if cache_lookup and is_target and cache_key in cache_lookup:
            cd = cache_lookup[cache_key]
            if cd.get('is_valid', False):
                units.append(GeneEffectUnit(
                    benchmark_id=benchmark_id, test_id=test_id,
                    gene=gene, condition=condition,
                    condition_type=condition_type, relation=relation,
                    is_target=is_target,
                    delta_pred=cd['delta_pred'],
                    abs_delta_pred=abs(cd['delta_pred']) if not pd.isna(cd['delta_pred']) else np.nan,
                    is_valid=not pd.isna(cd['delta_pred']),
                    invalid_reason="" if not pd.isna(cd['delta_pred']) else "Hedges' g is NaN",
                ))
            else:
                units.append(GeneEffectUnit(
                    benchmark_id=benchmark_id, test_id=test_id,
                    gene=gene, condition=condition,
                    condition_type=condition_type, relation=relation,
                    is_target=is_target, is_valid=False,
                    invalid_reason=cd.get('invalid_reason', 'Invalid in cache'),
                ))
            continue

        # Live computation (for background genes or cache misses)
        try:
            idx_pred = pred_gene_to_idx[gene]
            idx_ctrl = ctrl_gene_to_idx[gene]
            x_pred = pb_pred[:, idx_pred]
            x_ctrl = pb_ctrl[:, idx_ctrl]
            delta_pred = HedgesGCalculator.calculate(x_pred, x_ctrl)

            units.append(GeneEffectUnit(
                benchmark_id=benchmark_id, test_id=test_id,
                gene=gene, condition=condition,
                condition_type=condition_type, relation=relation,
                is_target=is_target,
                delta_pred=delta_pred,
                abs_delta_pred=abs(delta_pred) if not np.isnan(delta_pred) else np.nan,
                is_valid=not np.isnan(delta_pred),
                invalid_reason="" if not np.isnan(delta_pred) else "Hedges' g is NaN",
            ))
        except Exception as e:
            units.append(GeneEffectUnit(
                benchmark_id=benchmark_id, test_id=test_id,
                gene=gene, condition=condition,
                condition_type=condition_type, relation=relation,
                is_target=is_target, is_valid=False,
                invalid_reason=f"Effect computation failed: {e}",
            ))

    return units


def compute_mss_for_benchmark(
    benchmark: dict,
    data_dir: str,
    pred_path: str,
    calculator: MSSCalculator,
    sample_col: str = 'orig.ident',
    cache_path: str = None,
):
    """
    为单个 benchmark 完成完整 MSS 计算

    Returns:
        (all_gene_units, mss_results)
    """
    validate_benchmark_cell_types(benchmark)
    benchmark_id = benchmark.get('benchmark_id', 'unknown')
    test_cases = benchmark.get('test_cases', [])

    print(f"\n{'─'*60}")
    print(f"Benchmark: {benchmark_id}")
    print(f"  Test cases: {len(test_cases)}")

    # ---- 加载数据 ----
    ctrl_path = os.path.join(data_dir, 'control.h5ad')

    if not os.path.exists(ctrl_path):
        print(f"  ✗ control.h5ad not found: {ctrl_path}")
        return [], []
    if not os.path.exists(pred_path):
        print(f"  ✗ prediction.h5ad not found: {pred_path}")
        return [], []

    try:
        adata_ctrl_full = ad.read_h5ad(ctrl_path)
        adata_pred_full = ad.read_h5ad(pred_path)
        print(f"  Loaded: ctrl={adata_ctrl_full.shape}, pred={adata_pred_full.shape}")
    except Exception as e:
        print(f"  ✗ Failed to load .h5ad files: {e}")
        return [], []

    # ---- Load cache if available ----
    cache_lookup = None
    cache_df = UnitEffectCache.load_for_benchmark(cache_path, benchmark)
    if cache_df is not None:
        print(f"  [cache] Loading precomputed units from {cache_path}")
        bm_cache = cache_df[cache_df['benchmark_id'] == benchmark_id]
        # Build lookup: (test_id, gene, condition) -> dict
        cache_lookup = {}
        for _, row in bm_cache.iterrows():
            key = (row['test_id'], row['gene'], str(row['condition']))
            cache_lookup[key] = {
                'delta_pred': row['delta_pred'] if not pd.isna(row['delta_pred']) else np.nan,
                'is_valid': bool(row['is_valid']),
                'invalid_reason': str(row.get('invalid_reason', '')),
            }
        n_target = sum(1 for v in cache_lookup.values() if v['is_valid'])
        print(f"  [cache] Indexed {len(cache_lookup)} target gene-condition entries ({n_target} valid)")

    # ---- 逐 test case 计算 ----
    all_gene_units: List[GeneEffectUnit] = []
    all_mss_results: List[MSSResult] = []
    filter_cache = {}

    for tc_idx, tc in enumerate(test_cases, 1):
        test_id = tc.get('test_id', f'unknown_{tc_idx}')
        target_genes = tc.get('target_genes', [])
        cell_type = get_test_case_cell_type(tc, benchmark.get('source_type'))
        relation = tc.get('relation', '').upper()

        # 验证 relation
        if relation not in ('UP', 'DOWN', 'NS'):
            print(f"    [{tc_idx}] {test_id}: ⚠ Unknown relation '{relation}', treating as invalid")
            # 仍然尝试计算，让 calculator 决定

        conditions, condition_type = _get_conditions(tc)
        control_labels = _parse_control_for_filter(tc.get('control', ''))

        if len(control_labels) == 0 or len(conditions) == 0:
            print(f"    [{tc_idx}] {test_id}: ⚠ Cannot determine conditions/control, skipping")
            # 创建一个 invalid MSS result
            all_mss_results.append(MSSResult(
                benchmark_id=benchmark_id, test_id=test_id, relation=relation,
                n_target_genes_input=len(target_genes),
                is_valid=False, invalid_reason="Cannot determine conditions or control groups",
            ))
            continue

        # Status line
        ns_tag = " [NS→skip]" if relation == 'NS' else ""
        print(f"    [{tc_idx}] {test_id}: {len(target_genes)} genes × {len(conditions)} conds, relation={relation}{ns_tag}")

        # 对每个 condition 计算 gene effects
        tc_units = []

        # 过滤 control (缓存)
        ctrl_key = ('ctrl', tuple(sorted(control_labels)))
        if ctrl_key not in filter_cache:
            try:
                filter_cache[ctrl_key] = filter_adata_by_groups(
                    adata_ctrl_full, control_labels, sample_col
                )
            except Exception as e:
                warnings.warn(f"Control filter failed: {e}")

        adata_ctrl_filtered = filter_cache.get(ctrl_key)
        if adata_ctrl_filtered is None:
            continue

        # 与 PCS 一致：按 ALL treatment conditions 一次性过滤 pred 数据
        # （表达矩阵 orig.ident 列已按 dose/time 区分细胞来源）
        pred_key = ('pred', test_id)
        if pred_key not in filter_cache:
            try:
                filter_cache[pred_key] = filter_adata_by_groups(
                    adata_pred_full, conditions, sample_col
                )
            except Exception as e:
                warnings.warn(f"Pred filter failed for {test_id}: {e}")

        adata_pred_filtered = filter_cache.get(pred_key)
        if adata_pred_filtered is None:
            continue

        for cond in conditions:
            if cache_lookup is not None:
                units = _compute_unit_effects_with_cache(
                    adata_pred=adata_pred_filtered,
                    adata_ctrl=adata_ctrl_filtered,
                    aggregator=calculator.aggregator,
                    benchmark_id=benchmark_id,
                    test_id=test_id,
                    condition=cond,
                    condition_type=condition_type,
                    relation=relation,
                    target_genes=target_genes,
                    cell_type=cell_type,
                    sample_col=None,
                    cache_lookup=cache_lookup,
                )
            else:
                units = calculator.compute_unit_effects(
                    adata_pred=adata_pred_filtered,
                    adata_ctrl=adata_ctrl_filtered,
                    benchmark_id=benchmark_id,
                    test_id=test_id,
                    condition=cond,
                    condition_type=condition_type,
                    relation=relation,
                    target_genes=target_genes,
                    cell_type=cell_type,
                    sample_col=None,
                )
            tc_units.extend(units)

        all_gene_units.extend(tc_units)

        # 计算 test-case MSS
        mss_result = calculator.compute_mss_from_units(tc_units)
        all_mss_results.append(mss_result)

        if mss_result.is_skipped_ns:
            print(f"      ⊘ Skipped (NS relation)")
        elif mss_result.is_valid:
            print(f"      ✓ MSS={mss_result.mss_value:.4f}  target_effect={mss_result.target_effect:.4f}  "
                  f"null_med={mss_result.null_median:.4f}  null_mad={mss_result.null_mad:.4f}")
        else:
            print(f"      ✗ Invalid: {mss_result.invalid_reason}")

    # Summary
    n_valid_units = sum(1 for u in all_gene_units if u.is_valid)
    n_valid_mss = sum(1 for r in all_mss_results if r.is_valid)
    n_skipped_ns = sum(1 for r in all_mss_results if r.is_skipped_ns)
    print(f"  Total: {len(all_mss_results)} test cases ({n_valid_mss} valid, {n_skipped_ns} NS-skipped), "
          f"{len(all_gene_units)} units ({n_valid_units} valid)")

    return all_gene_units, all_mss_results


# ---------------------------------------------------------------------------
# Dataset-level runner
# ---------------------------------------------------------------------------

def run_mss_for_dataset(
    test_case_file: str,
    base_data_dir: str,
    base_pred_dir: str,
    output_dir: str,
    k_pseudo: int = 20,
    min_cells_per_group: int = 30,
    B_null: int = 1000,
    random_seed: int = 42,
    min_target_units: int = 3,
    sample_col: str = 'orig.ident',
    cache_paths: dict = None,
):
    """
    对整个 dataset 运行 MSS 评估

    Args:
        test_case_file: test_case.json 路径
        base_data_dir: 数据基础目录 (含各 benchmark 子目录)
        base_pred_dir: 预测数据基础目录
        output_dir: 输出目录
        k_pseudo: pseudobulk pseudo-replicates 数 (默认 20)
        min_cells_per_group: 每组最小细胞数 (默认 30)
        B_null: null distribution 采样次数 (默认 1000)
        random_seed: 随机种子 (默认 42)
        min_target_units: 最小 target gene-condition unit 数 (默认 3)
        sample_col: 样本 ID 列名 (默认 'orig.ident')
    """
    print("=" * 80)
    print("MSS (Mechanism Specificity Score) 评估")
    print("=" * 80)
    print(f"Configuration:")
    print(f"  k_pseudo={k_pseudo}, min_cells={min_cells_per_group}")
    print(f"  B_null={B_null}, random_seed={random_seed}")
    print(f"  min_target_units={min_target_units}")
    print(f"  sample_col='{sample_col}'")

    # 创建输出目录
    mss_results_dir = os.path.join(output_dir, 'mss_results')
    os.makedirs(mss_results_dir, exist_ok=True)

    # ---- 加载 test cases ----
    print(f"\n1. Loading test case definitions...")
    print(f"   File: {test_case_file}")

    from test_case_loader import load_test_cases
    benchmarks, description = load_test_cases(test_case_file)
    print(f"   Found {len(benchmarks)} benchmark(s)")
    if description:
        print(f"   Description: {description}")

    if not benchmarks:
        print("   ✗ No benchmarks found - exiting")
        return

    # ---- 初始化计算器 ----
    calculator = MSSCalculator(
        k_pseudo=k_pseudo,
        min_cells_per_group=min_cells_per_group,
        B_null=B_null,
        random_seed=random_seed,
        min_target_units=min_target_units,
    )

    # ---- 遍历所有 benchmarks ----
    all_gene_units_all = []
    all_mss_results_all = []

    for idx, benchmark in enumerate(benchmarks, 1):
        benchmark_id = benchmark.get('benchmark_id', f'unknown_{idx}')
        data_dir = os.path.join(base_data_dir, benchmark_id)
        pred_path = os.path.join(base_pred_dir, benchmark_id, 'prediction.h5ad')

        print(f"\n{'='*80}")
        print(f"Benchmark {idx}/{len(benchmarks)}: {benchmark_id}")
        print(f"{'='*80}")

        if not os.path.isdir(data_dir):
            print(f"  ⚠ Data directory not found: {data_dir} — skipping")
            continue
        if not os.path.exists(pred_path):
            print(f"  ⚠ Prediction file not found: {pred_path} — skipping")
            continue

        try:
            _cache_path = cache_paths.get(benchmark_id) if cache_paths else None
            units, mss_results = compute_mss_for_benchmark(
                benchmark=benchmark,
                data_dir=data_dir,
                pred_path=pred_path,
                calculator=calculator,
                sample_col=sample_col,
                cache_path=_cache_path,
            )
        except Exception as e:
            print(f"  ✗ Benchmark failed: {e}")
            import traceback
            traceback.print_exc()
            continue

        if units:
            all_gene_units_all.extend(units)
        if mss_results:
            all_mss_results_all.extend(mss_results)

    # ---- Benchmark & Dataset aggregation ----
    print(f"\n{'='*80}")
    print("Hierarchical Aggregation")
    print(f"{'='*80}")

    benchmark_results = calculator.aggregate_to_benchmark_level(all_mss_results_all)

    # Unit-level relation stats
    n_up_units = sum(1 for u in all_gene_units_all if u.relation == 'UP')
    n_down_units = sum(1 for u in all_gene_units_all if u.relation == 'DOWN')
    n_ns_units = sum(1 for u in all_gene_units_all if u.relation == 'NS')
    n_valid_units = sum(1 for u in all_gene_units_all if u.is_valid)

    # Attach unit stats to dataset summary
    dataset_summary = calculator.aggregate_to_dataset_level(
        benchmark_results, all_mss_results_all
    )
    dataset_summary.n_total_units = len(all_gene_units_all)
    dataset_summary.n_valid_units = n_valid_units
    dataset_summary.n_up_units = n_up_units
    dataset_summary.n_down_units = n_down_units
    dataset_summary.n_ns_units = n_ns_units

    print(f"\n  Total benchmarks:          {dataset_summary.n_total_benchmarks}")
    print(f"  Valid MSS benchmarks:      {dataset_summary.n_valid_benchmarks}")
    print(f"  Total test cases:          {dataset_summary.n_total_test_cases}")
    print(f"  Valid MSS test cases:      {dataset_summary.n_valid_test_cases}")
    print(f"  Skipped NS test cases:     {dataset_summary.n_skipped_ns_test_cases}")
    print(f"  Total units:               {dataset_summary.n_total_units}")
    print(f"  Valid units:               {dataset_summary.n_valid_units}")
    print(f"  UP / DOWN / NS:            {dataset_summary.n_up_units} / {dataset_summary.n_down_units} / {dataset_summary.n_ns_units}")

    if not np.isnan(dataset_summary.mss_dataset):
        print(f"\n  MSS_dataset (median):       {dataset_summary.mss_dataset:.4f}")
        print(f"  MSS Q1 / Q3 / IQR:         {dataset_summary.q1_dataset:.4f} / {dataset_summary.q3_dataset:.4f} / {dataset_summary.iqr_dataset:.4f}")
    else:
        print(f"\n  MSS_dataset: NaN (no valid MSS benchmarks)")

    # ---- Save results ----
    print(f"\n{'='*80}")
    print(f"Saving results to: {mss_results_dir}")
    print(f"{'='*80}")

    # Layer A: gene-condition unit effects
    if all_gene_units_all:
        df_units = MSSCalculator.gene_units_to_dataframe(all_gene_units_all)
        path_a = os.path.join(mss_results_dir, 'mss_unit_effects.csv')
        df_units.to_csv(path_a, index=False)
        print(f"  [A] Unit effects:         {path_a} ({len(df_units)} rows)")

    # Layer B: test-case MSS
    if all_mss_results_all:
        df_mss = MSSCalculator.results_to_dataframe(all_mss_results_all)
        path_b = os.path.join(mss_results_dir, 'mss_testcase_results.csv')
        df_mss.to_csv(path_b, index=False)
        print(f"  [B] Test-case MSS:        {path_b} ({len(df_mss)} rows)")

    # Layer C: benchmark MSS
    if benchmark_results:
        df_bench = MSSCalculator.benchmark_results_to_dataframe(benchmark_results)
        path_c = os.path.join(mss_results_dir, 'mss_benchmark_results.csv')
        df_bench.to_csv(path_c, index=False)
        print(f"  [C] Benchmark MSS:        {path_c} ({len(df_bench)} rows)")

    # Layer D: dataset summary
    ds_dict = MSSCalculator.dataset_summary_to_dict(dataset_summary)
    df_ds = pd.DataFrame([ds_dict])
    path_d = os.path.join(mss_results_dir, 'mss_dataset_summary.csv')
    df_ds.to_csv(path_d, index=False)
    print(f"  [D] Dataset summary:      {path_d}")

    # ---- Benchmark-level details ----
    print(f"\n  Benchmark MSS details:")
    for bid, br in sorted(benchmark_results.items()):
        if not np.isnan(br.mss_benchmark):
            print(f"    {bid}: MSS={br.mss_benchmark:.4f}  "
                  f"valid={br.n_valid_cases}/{br.n_total_cases}  skipped_NS={br.n_skipped_ns}")
        else:
            print(f"    {bid}: MSS=NaN  "
                  f"valid={br.n_valid_cases}/{br.n_total_cases}  skipped_NS={br.n_skipped_ns}")

    # ---- Comprehensive summary ----
    _write_comprehensive_summary(
        dataset_summary, all_gene_units_all, all_mss_results_all,
        benchmark_results, mss_results_dir,
        k_pseudo, B_null, random_seed, min_target_units,
    )

    print(f"\n{'='*80}")
    print("MSS evaluation complete!")
    print(f"{'='*80}")

    return all_gene_units_all, all_mss_results_all, benchmark_results, dataset_summary


# ---------------------------------------------------------------------------
# Comprehensive summary report
# ---------------------------------------------------------------------------

def _write_comprehensive_summary(
    summary, all_units, all_mss_results, benchmark_results, output_dir,
    k_pseudo, B_null, random_seed, min_target_units,
):
    """生成 MSS 综合评估报告"""
    path = os.path.join(output_dir, 'mss_comprehensive_summary.txt')

    with open(path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("MSS (Mechanism Specificity Score) 综合评估报告\n")
        f.write("=" * 80 + "\n\n")

        # Dataset summary
        f.write("【Dataset 级别汇总】\n")
        f.write("-" * 80 + "\n")
        if not np.isnan(summary.mss_dataset):
            f.write(f"MSS_dataset (主结果, benchmark median 的 median): {summary.mss_dataset:.4f}\n")
            f.write(f"MSS Q1 (benchmark 层 25% 分位):               {summary.q1_dataset:.4f}\n")
            f.write(f"MSS Q3 (benchmark 层 75% 分位):               {summary.q3_dataset:.4f}\n")
            f.write(f"MSS IQR (benchmark 层四分位距):               {summary.iqr_dataset:.4f}\n")
        else:
            f.write("MSS_dataset: NaN (no valid MSS benchmarks)\n")

        f.write(f"\n总 Benchmark 数:           {summary.n_total_benchmarks}\n")
        f.write(f"有效 MSS Benchmark 数:     {summary.n_valid_benchmarks}\n")
        f.write(f"\n总 Test Case 数:           {summary.n_total_test_cases}\n")
        f.write(f"有效 MSS Test Case 数:     {summary.n_valid_test_cases}\n")
        f.write(f"跳过 NS Test Case 数:      {summary.n_skipped_ns_test_cases}\n")
        f.write(f"\n总 unit 数:                {summary.n_total_units}\n")
        f.write(f"有效 unit 数:              {summary.n_valid_units}\n")
        f.write(f"UP / DOWN / NS units:      {summary.n_up_units} / {summary.n_down_units} / {summary.n_ns_units}\n")

        # Benchmark details
        f.write("\n\n【Benchmark 级别详情】\n")
        f.write("-" * 80 + "\n")
        for bid, br in sorted(benchmark_results.items()):
            if not np.isnan(br.mss_benchmark):
                f.write(f"\n{bid}:\n")
                f.write(f"  MSS_benchmark:  {br.mss_benchmark:.4f}\n")
                f.write(f"  Q1/Q3/IQR:      {br.q1:.4f} / {br.q3:.4f} / {br.iqr:.4f}\n")
                f.write(f"  Test Cases:     {br.n_valid_cases}/{br.n_total_cases} valid, {br.n_skipped_ns} NS-skipped\n")
            else:
                f.write(f"\n{bid}: 无效 (valid={br.n_valid_cases}/{br.n_total_cases}, skipped_NS={br.n_skipped_ns})\n")

        # Test case details (valid only)
        f.write("\n\n【Test Case 级别详情 (有效 MSS)】\n")
        f.write("-" * 80 + "\n")
        valid_mss = [r for r in all_mss_results if r.is_valid]
        if valid_mss:
            for r in sorted(valid_mss, key=lambda x: (x.benchmark_id, x.test_id)):
                f.write(f"\n{r.benchmark_id}/{r.test_id}:\n")
                f.write(f"  relation={r.relation}  MSS={r.mss_value:.4f}\n")
                f.write(f"  target_effect={r.target_effect:.4f}  null_median={r.null_median:.4f}  null_mad={r.null_mad:.4f}\n")
                f.write(f"  target units: {r.n_target_units_valid}  available: {r.n_available_units}\n")
        else:
            f.write("\n(无有效 MSS test case)\n")

        # Skipped NS test cases
        skipped_ns = [r for r in all_mss_results if r.is_skipped_ns]
        if skipped_ns:
            f.write("\n\n【NS Test Case (已跳过)】\n")
            f.write("-" * 80 + "\n")
            for r in sorted(skipped_ns, key=lambda x: (x.benchmark_id, x.test_id)):
                f.write(f"  {r.benchmark_id}/{r.test_id}: {r.invalid_reason}\n")

        # Algorithm description
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("算法说明\n")
        f.write("=" * 80 + "\n\n")

        f.write("MSS (Mechanism Specificity Score) 衡量目标基因集相对于随机基因集背景的\n")
        f.write("效应特异性。\n\n")

        f.write("计算流程:\n")
        f.write("  1. 对每个 (gene, condition) unit 计算 pseudobulk Hedges' g 效应量\n")
        f.write("  2. Target effect = mean(|delta_pred|) across all target gene-condition units\n")
        f.write("  3. Null distribution: B_null 次从非目标基因中随机抽取等量 units，\n")
        f.write("     计算 mean(|delta|)\n")
        f.write("  4. MSS = (target_effect - null_median) / null_mad  (robust z-score)\n\n")

        f.write("MSS > 0: 目标基因集效应强于随机背景 (具有机制特异性)\n")
        f.write("MSS ≈ 0: 目标基因集效应与随机背景无差异\n")
        f.write("MSS < 0: 目标基因集效应弱于随机背景\n\n")

        f.write("NS relation 处理:\n")
        f.write("  relation=NS 的 test case 其目标基因在真实扰动中无显著变化，\n")
        f.write("  不存在可检测的机制特异性效应，因此自动跳过 MSS 计算。\n\n")

        f.write("层级聚合:\n")
        f.write("  gene-condition unit → test_case (MSS) → benchmark (median) → dataset (median)\n\n")

        f.write(f"参数:\n")
        f.write(f"  k_pseudo        = {k_pseudo}\n")
        f.write(f"  B_null          = {B_null}\n")
        f.write(f"  random_seed     = {random_seed}\n")
        f.write(f"  min_target_units = {min_target_units}\n\n")

        f.write("=" * 80 + "\n")
        f.write("输出文件\n")
        f.write("=" * 80 + "\n")
        f.write(f"[A] Unit effects:       {os.path.join(output_dir, 'mss_unit_effects.csv')}\n")
        f.write(f"[B] Test-case MSS:      {os.path.join(output_dir, 'mss_testcase_results.csv')}\n")
        f.write(f"[C] Benchmark MSS:      {os.path.join(output_dir, 'mss_benchmark_results.csv')}\n")
        f.write(f"[D] Dataset summary:    {os.path.join(output_dir, 'mss_dataset_summary.csv')}\n")

    print(f"  Comprehensive report:    {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='MSS (Mechanism Specificity Score) 评估 — 支持 UP/DOWN/NS relation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_mss_evaluation.py \\
      --test_case_file data/dataset/test_case.json \\
      --base_data_dir data/dataset \\
      --base_pred_dir data/prediction \\
      --output_dir mfs/eval_results

  python run_mss_evaluation.py \\
      --test_case_file data/dataset/test_case.json \\
      --base_data_dir data/dataset \\
      --base_pred_dir data/prediction \\
      --output_dir mfs/eval_results \\
      --B_null 2000 --min_target_units 5
        """,
    )

    parser.add_argument('--test_case_file', type=str, default='data/dataset/test_case.json',
                        help='Test case 配置文件路径')
    parser.add_argument('--base_data_dir', type=str, default='data/dataset',
                        help='数据基础目录 (含各 benchmark 子目录)')
    parser.add_argument('--base_pred_dir', type=str, default='data/prediction',
                        help='预测数据基础目录')
    parser.add_argument('--output_dir', type=str, default='mfs/eval_results',
                        help='输出目录')

    parser.add_argument('--k_pseudo', type=int, default=20,
                        help='Pseudobulk pseudo-replicates 数 (默认: 20)')
    parser.add_argument('--min_cells_per_group', type=int, default=30,
                        help='每个 pseudobulk 组的最小细胞数 (默认: 30)')
    parser.add_argument('--B_null', type=int, default=1000,
                        help='Null distribution 采样次数 (默认: 1000)')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='随机种子 (默认: 42)')
    parser.add_argument('--min_target_units', type=int, default=3,
                        help='最小 target gene-condition unit 数 (默认: 3)')
    parser.add_argument('--sample_col', type=str, default='orig.ident',
                        help='样本 ID 列名 (默认: orig.ident)')

    args = parser.parse_args()

    run_mss_for_dataset(
        test_case_file=args.test_case_file,
        base_data_dir=args.base_data_dir,
        base_pred_dir=args.base_pred_dir,
        output_dir=args.output_dir,
        k_pseudo=args.k_pseudo,
        min_cells_per_group=args.min_cells_per_group,
        B_null=args.B_null,
        random_seed=args.random_seed,
        min_target_units=args.min_target_units,
        sample_col=args.sample_col,
    )


if __name__ == '__main__':
    main()
