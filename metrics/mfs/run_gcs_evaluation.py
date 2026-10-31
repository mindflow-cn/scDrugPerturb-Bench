#!/usr/bin/env python
"""
运行 Direction-stratified Pooled GCS (dGCS) 与 No-change Consistency Score (NCS) 评估

基于 gcs.md v1.0 技术规范实现，支持：
  - dGCS: benchmark内按UP/DOWN方向分层pooled Spearman相关
  - NCS:  NS单元检测模型是否正确预测"无显著变化"
  - 五层输出: unit → direction-group/NS-group → benchmark → dataset
  - cluster bootstrap CI for dGCS

用法:
  python run_gcs_evaluation.py \
      --test_case_file data/dataset/test_case.json \
      --base_data_dir data/dataset \
      --base_pred_dir data/prediction \
      --output_dir mfs/eval_results \
      --k_pseudo 20 --m_min 5 --ns_min_units 3 --B_bootstrap 2000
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

from pcs_calculator import filter_adata_by_groups
from gcs_calculator import (
    GCSCalculator,
    UnitExpander,
    UnitResult,
    units_to_dataframe,
    direction_groups_to_dataframe,
    ns_results_to_dataframe,
    benchmark_results_to_dataframe,
    dataset_summary_to_dict,
)
from precompute import UnitEffectCache
from test_case_loader import validate_benchmark_cell_types


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_control_for_filter(control_raw):
    """解析 control 字段为用于 AnnData 过滤的列表"""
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


def _get_treatment_groups(tc: dict):
    """从 test case dict 中提取 treatment group labels"""
    perturb_var = tc.get('perturb_var', 'dose')
    dose_groups = tc.get('dose_groups', [])
    time_groups = tc.get('time_groups', [])

    if perturb_var == "dose" and len(dose_groups) > 0:
        return [str(g) for g in dose_groups], "dose"
    elif perturb_var == "time" and len(time_groups) > 0:
        return [str(g) for g in time_groups], "time"
    else:
        # 混合或 fallback
        groups = []
        if len(dose_groups) > 0 and len(time_groups) > 0:
            for d in dose_groups:
                for t in time_groups:
                    groups.append(f"{d}_{t}")
            return [str(g) for g in groups], "dose_time"
        elif len(dose_groups) > 0:
            return [str(g) for g in dose_groups], "dose"
        elif len(time_groups) > 0:
            return [str(g) for g in time_groups], "time"
        else:
            return [], "none"


# ---------------------------------------------------------------------------
# Cache reader — build UnitResult list from precomputed CSV
# ---------------------------------------------------------------------------

def _units_from_cache(cache_df: pd.DataFrame, benchmark_id: str) -> List:
    """Build list of UnitResult objects from a precomputed cache DataFrame."""
    units = []
    bm_df = cache_df[cache_df['benchmark_id'] == benchmark_id]

    for _, row in bm_df.iterrows():
        direction_sign = {'UP': +1, 'DOWN': -1, 'NS': 0}.get(row['relation'], 0)

        unit = UnitResult(
            benchmark_id=row['benchmark_id'],
            test_id=row['test_id'],
            gene=row['gene'],
            condition=str(row['condition']),
            condition_type=row['condition_type'],
            relation=row['relation'],
            direction_sign=direction_sign,
            control=str(row.get('control', '')),
            delta_pred=row['delta_pred'] if not pd.isna(row['delta_pred']) else np.nan,
            delta_true=row['delta_true'] if not pd.isna(row['delta_true']) else np.nan,
            delta_pred_ci_lower=row['delta_pred_ci_lower'] if not pd.isna(row['delta_pred_ci_lower']) else np.nan,
            delta_pred_ci_upper=row['delta_pred_ci_upper'] if not pd.isna(row['delta_pred_ci_upper']) else np.nan,
            delta_true_ci_lower=row['delta_true_ci_lower'] if not pd.isna(row['delta_true_ci_lower']) else np.nan,
            delta_true_ci_upper=row['delta_true_ci_upper'] if not pd.isna(row['delta_true_ci_upper']) else np.nan,
            pred_ci_crosses_zero=bool(row['pred_ci_crosses_zero']),
            true_ci_crosses_zero=bool(row['true_ci_crosses_zero']),
            delta_pred_dir_norm=row['delta_pred_dir_norm'] if not pd.isna(row['delta_pred_dir_norm']) else np.nan,
            delta_true_dir_norm=row['delta_true_dir_norm'] if not pd.isna(row['delta_true_dir_norm']) else np.nan,
            ncs_unit=row['ncs_unit'] if not pd.isna(row['ncs_unit']) else np.nan,
            ns_residual_abs_delta_pred=row['ns_residual_abs_delta_pred'] if not pd.isna(row['ns_residual_abs_delta_pred']) else np.nan,
            relation_real_consistency=bool(row.get('relation_real_consistency', True)),
            relation_real_warning=str(row.get('relation_real_warning', '')),
            is_valid=bool(row['is_valid']),
            invalid_reason=str(row.get('invalid_reason', '')),
            n_pseudobulk_pred=int(row.get('n_pseudobulk_pred', 0)),
            n_pseudobulk_real=int(row.get('n_pseudobulk_real', 0)),
            n_pseudobulk_ctrl=int(row.get('n_pseudobulk_ctrl', 0)),
            n_cells_pred=int(row.get('n_cells_pred', 0)),
            n_cells_real=int(row.get('n_cells_real', 0)),
            n_cells_ctrl=int(row.get('n_cells_ctrl', 0)),
        )
        units.append(unit)

    return units


# ---------------------------------------------------------------------------
# Per-benchmark computation
# ---------------------------------------------------------------------------

def compute_gcs_for_benchmark(
    benchmark: dict,
    data_dir: str,
    pred_path: str,
    calculator: GCSCalculator,
    sample_col: str = 'orig.ident',
    cache_path: str = None,
) -> tuple:
    """
    为单个 benchmark 完成完整 dGCS + NCS 计算

    Args:
        benchmark: benchmark dict from test_case.json
        data_dir: directory containing control.h5ad and ground_truth.h5ad
        pred_path: path to prediction.h5ad
        calculator: GCSCalculator instance
        sample_col: column name for sample/batch identifier

    Returns:
        (all_units, dg_up, dg_down, ns_result, bench_result)
    """
    validate_benchmark_cell_types(benchmark)
    benchmark_id = benchmark.get('benchmark_id', 'unknown')
    test_cases = benchmark.get('test_cases', [])

    print(f"\n{'─'*60}")
    print(f"Benchmark: {benchmark_id}")
    print(f"  Test cases: {len(test_cases)}")

    # ---- Cache fast path ----
    cache_df = UnitEffectCache.load_for_benchmark(cache_path, benchmark)
    if cache_df is not None:
        print(f"  [cache] Loading precomputed units from {cache_path}")
        all_units = _units_from_cache(cache_df, benchmark_id)
        n_valid = sum(1 for u in all_units if u.is_valid)
        print(f"  [cache] Loaded {len(all_units)} units ({n_valid} valid)")

        if n_valid == 0:
            print(f"  ⚠ No valid units for benchmark {benchmark_id}")
            return all_units, None, None, None, None

        bench_result, dg_up, dg_down, ns_result = calculator.compute_benchmark(all_units)
        if bench_result is not None:
            print(f"  dGCS_benchmark = {bench_result.dgcs_benchmark:.4f}" if not np.isnan(bench_result.dgcs_benchmark) else f"  dGCS_benchmark = NaN ({bench_result.invalid_reason_dgcs})")
            if not np.isnan(bench_result.ncs_benchmark):
                print(f"  NCS_benchmark  = {bench_result.ncs_benchmark:.4f}")

        return all_units, dg_up, dg_down, ns_result, bench_result

    # ---- 加载数据 ----
    ctrl_path = os.path.join(data_dir, 'control.h5ad')
    gt_path = os.path.join(data_dir, 'ground_truth.h5ad')

    if not os.path.exists(ctrl_path):
        print(f"  ✗ control.h5ad not found: {ctrl_path}")
        return [], None, None, None, None
    if not os.path.exists(gt_path):
        print(f"  ✗ ground_truth.h5ad not found: {gt_path}")
        return [], None, None, None, None
    if not os.path.exists(pred_path):
        print(f"  ✗ prediction.h5ad not found: {pred_path}")
        return [], None, None, None, None

    try:
        adata_ctrl_full = ad.read_h5ad(ctrl_path)
        adata_real_full = ad.read_h5ad(gt_path)
        adata_pred_full = ad.read_h5ad(pred_path)
        print(f"  Loaded: ctrl={adata_ctrl_full.shape}, real={adata_real_full.shape}, pred={adata_pred_full.shape}")
    except Exception as e:
        print(f"  ✗ Failed to load .h5ad files: {e}")
        return [], None, None, None, None

    # ---- Step 1: Expand units ----
    all_units_info = UnitExpander.expand_benchmark(benchmark)
    print(f"  Expanded to {len(all_units_info)} gene-condition units")

    if len(all_units_info) == 0:
        return [], None, None, None, None

    # 统计 relation 分布
    rel_counts = {}
    for ui in all_units_info:
        rel_counts[ui['relation']] = rel_counts.get(ui['relation'], 0) + 1
    print(f"    UP={rel_counts.get('UP',0)}, DOWN={rel_counts.get('DOWN',0)}, NS={rel_counts.get('NS',0)}")

    # ---- Step 2-5: Compute each unit ----
    # 按 test_case 预过滤数据（与 PCS 一致：对所有 treatment_groups 一次性过滤，
    # 因为表达矩阵 orig.ident 列已按 dose/time 区分了细胞来源）
    tc_filter_cache = {}  # test_id -> (adata_ctrl, adata_pred, adata_real)

    all_units = []
    for i, ui in enumerate(all_units_info):
        test_id = ui['test_id']
        gene = ui['gene']
        cond = ui['condition']

        # 找到原始 test case 以获取过滤参数
        tc = None
        for t in test_cases:
            if t.get('test_id') == test_id:
                tc = t
                break
        if tc is None:
            unit = UnitResult(
                benchmark_id=benchmark_id, test_id=test_id,
                gene=gene, condition=cond,
                condition_type=ui['condition_type'],
                relation=ui['relation'],
                direction_sign={'UP': 1, 'DOWN': -1, 'NS': 0}.get(ui['relation'], 0),
                control=ui['control'],
                is_valid=False, invalid_reason="Test case not found",
            )
            all_units.append(unit)
            continue

        # 解析 control 和 treatment groups
        control_labels = _parse_control_for_filter(tc.get('control', ''))
        treatment_labels, _ = _get_treatment_groups(tc)

        if len(control_labels) == 0 or len(treatment_labels) == 0:
            unit = UnitResult(
                benchmark_id=benchmark_id, test_id=test_id,
                gene=gene, condition=cond,
                condition_type=ui['condition_type'],
                relation=ui['relation'],
                direction_sign={'UP': 1, 'DOWN': -1, 'NS': 0}.get(ui['relation'], 0),
                control=ui['control'],
                is_valid=False, invalid_reason="Cannot determine control/treatment groups",
            )
            all_units.append(unit)
            continue

        # 按 test_case 预过滤（缓存），与 PCS 一致：
        # pred/real 按 ALL treatment_groups 一次性过滤，不复用单 condition
        if test_id not in tc_filter_cache:
            try:
                adata_ctrl_tc = filter_adata_by_groups(
                    adata_ctrl_full, control_labels, sample_col
                )
            except Exception as e:
                adata_ctrl_tc = None
            try:
                adata_pred_tc = filter_adata_by_groups(
                    adata_pred_full, treatment_labels, sample_col
                )
            except Exception as e:
                adata_pred_tc = None
            try:
                adata_real_tc = filter_adata_by_groups(
                    adata_real_full, treatment_labels, sample_col
                )
            except Exception as e:
                adata_real_tc = None
            tc_filter_cache[test_id] = (adata_ctrl_tc, adata_pred_tc, adata_real_tc)

        adata_ctrl, adata_pred, adata_real = tc_filter_cache[test_id]

        if adata_ctrl is None or adata_pred is None:
            unit = UnitResult(
                benchmark_id=benchmark_id, test_id=test_id,
                gene=gene, condition=cond,
                condition_type=ui['condition_type'],
                relation=ui['relation'],
                direction_sign={'UP': 1, 'DOWN': -1, 'NS': 0}.get(ui['relation'], 0),
                control=ui['control'],
                is_valid=False, invalid_reason="Failed to filter AnnData",
            )
            all_units.append(unit)
            continue

        # 计算 unit（使用所有 treatment cells，与 PCS 一致）
        unit = calculator.compute_unit(
            ui, adata_pred, adata_ctrl, adata_real, sample_col
        )
        all_units.append(unit)

        if (i + 1) % 50 == 0 or (i + 1) == len(all_units_info):
            n_valid = sum(1 for u in all_units if u.is_valid)
            print(f"    Progress: {i+1}/{len(all_units_info)} units ({n_valid} valid)")

    # ---- Step 8-12: Aggregate ----
    n_valid = sum(1 for u in all_units if u.is_valid)
    print(f"  Total: {len(all_units)} units, {n_valid} valid")

    if n_valid == 0:
        print(f"  ⚠ No valid units for benchmark {benchmark_id}")
        return all_units, None, None, None, None

    bench_result, dg_up, dg_down, ns_result = calculator.compute_benchmark(all_units)
    if bench_result is not None:
        print(f"  dGCS_benchmark = {bench_result.dgcs_benchmark:.4f}" if not np.isnan(bench_result.dgcs_benchmark) else f"  dGCS_benchmark = NaN ({bench_result.invalid_reason_dgcs})")
        if not np.isnan(bench_result.ncs_benchmark):
            print(f"  NCS_benchmark  = {bench_result.ncs_benchmark:.4f}")

    return all_units, dg_up, dg_down, ns_result, bench_result


# ---------------------------------------------------------------------------
# Dataset-level runner
# ---------------------------------------------------------------------------

def run_gcs_for_dataset(
    test_case_file: str,
    base_data_dir: str,
    base_pred_dir: str,
    output_dir: str,
    k_pseudo: int = 20,
    m_min: int = 5,
    ns_min_units: int = 3,
    B_bootstrap: int = 2000,
    ci_level: float = 0.95,
    min_cells_per_group: int = 30,
    sample_col: str = 'orig.ident',
    cache_paths: dict = None,
):
    """
    对整个 dataset 运行 dGCS + NCS 评估

    Args:
        test_case_file: test_case.json 路径
        base_data_dir: 数据基础目录 (含各 benchmark 子目录)
        base_pred_dir: 预测数据基础目录
        output_dir: 输出目录
        k_pseudo: pseudobulk pseudo-replicates 数 (默认 20)
        m_min: dGCS 最小有效 unit 数 (默认 5)
        ns_min_units: NCS 最小 NS unit 数 (默认 3)
        B_bootstrap: bootstrap 迭代次数 (默认 2000)
        ci_level: bootstrap 置信水平 (默认 0.95)
        min_cells_per_group: 每组最小细胞数 (默认 30)
        sample_col: 样本列名 (默认 'orig.ident')
    """
    print("=" * 80)
    print("Direction-stratified Pooled GCS (dGCS) + NCS 评估")
    print("=" * 80)
    print(f"Configuration:")
    print(f"  k_pseudo={k_pseudo}, m_min={m_min}, ns_min_units={ns_min_units}")
    print(f"  B_bootstrap={B_bootstrap}, ci_level={ci_level}, min_cells={min_cells_per_group}")
    print(f"  sample_col='{sample_col}'")

    # 创建输出目录
    gcs_results_dir = os.path.join(output_dir, 'gcs_results')
    os.makedirs(gcs_results_dir, exist_ok=True)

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
    calculator = GCSCalculator(
        k_pseudo=k_pseudo,
        m_min=m_min,
        ns_min_units=ns_min_units,
        B_bootstrap=B_bootstrap,
        ci_level=ci_level,
        min_cells_per_group=min_cells_per_group,
    )

    # ---- 遍历所有 benchmarks ----
    all_units_all = []
    all_dg_results = []
    all_ns_results = []
    all_bench_results = []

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
            units, dg_up, dg_down, ns_r, bench_r = compute_gcs_for_benchmark(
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
            all_units_all.extend(units)
        if dg_up is not None:
            all_dg_results.append(dg_up)
        if dg_down is not None:
            all_dg_results.append(dg_down)
        if ns_r is not None:
            all_ns_results.append(ns_r)
        if bench_r is not None:
            all_bench_results.append(bench_r)

    # ---- Dataset-level aggregation ----
    print(f"\n{'='*80}")
    print("Dataset-level Aggregation")
    print(f"{'='*80}")

    if len(all_bench_results) > 0:
        summary = calculator.aggregate_dataset(all_bench_results, all_units_all)
    else:
        summary = calculator.aggregate_dataset([], all_units_all)

    print(f"\n  Total benchmarks:          {summary.n_total_benchmarks}")
    print(f"  Valid dGCS benchmarks:     {summary.n_valid_dgcs_benchmarks}")
    print(f"  Valid NCS benchmarks:      {summary.n_valid_ncs_benchmarks}")
    print(f"  Total units:               {summary.n_total_units}")
    print(f"  Valid units:               {summary.n_valid_units}")
    print(f"  UP / DOWN / NS:            {summary.n_up_units} / {summary.n_down_units} / {summary.n_ns_units}")

    if not np.isnan(summary.dgcs_dataset):
        print(f"\n  dGCS_dataset (median):      {summary.dgcs_dataset:.4f}")
        print(f"  dGCS Q1 / Q3 / IQR:        {summary.dgcs_q1_dataset:.4f} / {summary.dgcs_q3_dataset:.4f} / {summary.dgcs_iqr_dataset:.4f}")
    else:
        print(f"\n  dGCS_dataset: NaN (no valid dGCS benchmarks)")

    if not np.isnan(summary.ncs_dataset):
        print(f"\n  NCS_dataset (median):       {summary.ncs_dataset:.4f}")
        print(f"  NCS Q1 / Q3 / IQR:         {summary.ncs_q1_dataset:.4f} / {summary.ncs_q3_dataset:.4f} / {summary.ncs_iqr_dataset:.4f}")
    else:
        print(f"\n  NCS_dataset: NaN (no valid NCS benchmarks)")

    # ---- Save results ----
    print(f"\n{'='*80}")
    print(f"Saving results to: {gcs_results_dir}")
    print(f"{'='*80}")

    # Layer A: Unit-level
    if len(all_units_all) > 0:
        df_units = units_to_dataframe(all_units_all)
        path_a = os.path.join(gcs_results_dir, 'gcs_unit_results.csv')
        df_units.to_csv(path_a, index=False)
        print(f"  [A] Unit-level:           {path_a} ({len(df_units)} rows)")

    # Layer B: Direction-group-level
    if len(all_dg_results) > 0:
        df_dir = direction_groups_to_dataframe(all_dg_results)
        path_b = os.path.join(gcs_results_dir, 'gcs_direction_group_results.csv')
        df_dir.to_csv(path_b, index=False)
        print(f"  [B] Direction-group:      {path_b} ({len(df_dir)} rows)")

    # Layer C: NS-group-level
    if len(all_ns_results) > 0:
        df_ns = ns_results_to_dataframe(all_ns_results)
        path_c = os.path.join(gcs_results_dir, 'gcs_ns_benchmark_results.csv')
        df_ns.to_csv(path_c, index=False)
        print(f"  [C] NS-benchmark:         {path_c} ({len(df_ns)} rows)")

    # Layer D: Benchmark-level
    if len(all_bench_results) > 0:
        df_bench = benchmark_results_to_dataframe(all_bench_results)
        path_d = os.path.join(gcs_results_dir, 'gcs_benchmark_results.csv')
        df_bench.to_csv(path_d, index=False)
        print(f"  [D] Benchmark-level:      {path_d} ({len(df_bench)} rows)")

    # Layer E: Dataset summary
    ds_dict = dataset_summary_to_dict(summary)
    df_ds = pd.DataFrame([ds_dict])
    path_e = os.path.join(gcs_results_dir, 'gcs_dataset_summary.csv')
    df_ds.to_csv(path_e, index=False)
    print(f"  [E] Dataset summary:      {path_e}")

    # ---- Comprehensive summary report ----
    _write_comprehensive_summary(
        summary, all_units_all, all_dg_results, all_ns_results,
        all_bench_results, benchmarks, gcs_results_dir,
        k_pseudo, m_min, ns_min_units, B_bootstrap, ci_level,
    )

    print(f"\n{'='*80}")
    print("dGCS + NCS evaluation complete!")
    print(f"{'='*80}")

    return all_units_all, all_dg_results, all_ns_results, all_bench_results, summary


# ---------------------------------------------------------------------------
# Comprehensive summary report
# ---------------------------------------------------------------------------

def _write_comprehensive_summary(
    summary, all_units, all_dg_results, all_ns_results,
    all_bench_results, benchmarks, output_dir,
    k_pseudo, m_min, ns_min_units, B_bootstrap, ci_level,
):
    """生成综合评估报告"""
    path = os.path.join(output_dir, 'gcs_comprehensive_summary.txt')

    with open(path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("Direction-stratified Pooled GCS (dGCS) + NCS 综合评估报告\n")
        f.write("=" * 80 + "\n\n")

        # ---- Dataset Summary ----
        f.write("【Dataset 级别汇总】\n")
        f.write("-" * 80 + "\n")

        if not np.isnan(summary.dgcs_dataset):
            f.write(f"dGCS_dataset (主结果, benchmark median 的 median): {summary.dgcs_dataset:.4f}\n")
            f.write(f"dGCS Q1 (benchmark 层 25% 分位):               {summary.dgcs_q1_dataset:.4f}\n")
            f.write(f"dGCS Q3 (benchmark 层 75% 分位):               {summary.dgcs_q3_dataset:.4f}\n")
            f.write(f"dGCS IQR (benchmark 层四分位距):               {summary.dgcs_iqr_dataset:.4f}\n")
        else:
            f.write("dGCS_dataset: NaN (no valid dGCS benchmarks)\n")

        if not np.isnan(summary.ncs_dataset):
            f.write(f"\nNCS_dataset (主结果, benchmark NCS 的 median): {summary.ncs_dataset:.4f}\n")
            f.write(f"NCS Q1 (benchmark 层 25% 分位):                {summary.ncs_q1_dataset:.4f}\n")
            f.write(f"NCS Q3 (benchmark 层 75% 分位):                {summary.ncs_q3_dataset:.4f}\n")
            f.write(f"NCS IQR (benchmark 层四分位距):                {summary.ncs_iqr_dataset:.4f}\n")
        else:
            f.write("\nNCS_dataset: NaN (no valid NCS benchmarks)\n")

        f.write(f"\n总 Benchmark 数:           {summary.n_total_benchmarks}\n")
        f.write(f"有效 dGCS Benchmark 数:    {summary.n_valid_dgcs_benchmarks}\n")
        f.write(f"有效 NCS Benchmark 数:     {summary.n_valid_ncs_benchmarks}\n")
        f.write(f"\n总 unit 数:                {summary.n_total_units}\n")
        f.write(f"有效 unit 数:              {summary.n_valid_units}\n")
        f.write(f"UP / DOWN / NS units:      {summary.n_up_units} / {summary.n_down_units} / {summary.n_ns_units}\n\n")

        # ---- Benchmark details ----
        f.write("\n【Benchmark 级别详情】\n")
        f.write("-" * 80 + "\n")

        for br in all_bench_results:
            f.write(f"\n{br.benchmark_id}:\n")
            if not np.isnan(br.dgcs_benchmark):
                f.write(f"  dGCS_benchmark:  {br.dgcs_benchmark:.4f}  (UP={br.dgcs_up:.4f}, DOWN={br.dgcs_down:.4f})\n")
            else:
                f.write(f"  dGCS_benchmark:  NaN  ({br.invalid_reason_dgcs})\n")

            if not np.isnan(br.ncs_benchmark):
                f.write(f"  NCS_benchmark:   {br.ncs_benchmark:.4f}  (valid NS units={br.n_valid_ns_units})\n")
            else:
                f.write(f"  NCS_benchmark:   NaN  ({br.invalid_reason_ncs})\n")

            f.write(f"  Direction groups valid: {br.n_valid_direction_groups}/2\n")
            f.write(f"  Direction units valid:  {br.n_valid_direction_units_total}\n")

        # ---- Direction group details ----
        if all_dg_results:
            f.write("\n\n【Direction Group 详情】\n")
            f.write("-" * 80 + "\n")
            for dg in all_dg_results:
                status = "✓" if dg.is_valid else "✗"
                f.write(f"\n{dg.benchmark_id} | {dg.relation}: {status}\n")
                if dg.is_valid:
                    f.write(f"  dGCS = {dg.dgcs_value:.4f}  CI=[{dg.dgcs_ci_lower:.4f}, {dg.dgcs_ci_upper:.4f}]\n")
                    f.write(f"  {dg.n_units_valid}/{dg.n_units_total} valid units, {dg.n_test_cases} test cases\n")
                    f.write(f"  bootstrap: {dg.bootstrap_method}\n")
                else:
                    f.write(f"  {dg.invalid_reason}\n")

        # ---- NS details ----
        if all_ns_results:
            f.write("\n\n【NS Benchmark 详情】\n")
            f.write("-" * 80 + "\n")
            for ns in all_ns_results:
                status = "✓" if ns.is_valid_ns else "✗"
                f.write(f"\n{ns.benchmark_id}: {status}\n")
                if ns.is_valid_ns:
                    f.write(f"  NCS = {ns.ncs_benchmark:.4f}\n")
                    f.write(f"  residual median |delta_pred| = {ns.ns_residual_median_abs_delta_pred:.4f}\n")
                    f.write(f"  residual Q1/Q3/IQR = {ns.ns_residual_q1:.4f}/{ns.ns_residual_q3:.4f}/{ns.ns_residual_iqr:.4f}\n")
                else:
                    f.write(f"  {ns.invalid_reason}\n")

        # ---- Relation vs real consistency ----
        n_inconsistent = sum(1 for u in all_units if u.is_valid and not u.relation_real_consistency)
        if n_inconsistent > 0:
            f.write(f"\n\n【Relation vs Real Data 不一致警告】\n")
            f.write("-" * 80 + "\n")
            f.write(f"共 {n_inconsistent} 个 unit 的 relation 标注与真实数据不一致:\n\n")
            for u in all_units:
                if u.is_valid and not u.relation_real_consistency:
                    f.write(f"  {u.benchmark_id}/{u.test_id}/{u.gene}/{u.condition}: {u.relation_real_warning}\n")

        # ---- Algorithm description ----
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("算法说明\n")
        f.write("=" * 80 + "\n\n")

        f.write("本程序实现两个相关但不同的指标:\n\n")

        f.write("【dGCS (Direction-stratified pooled GCS)】\n")
        f.write("  目标: 评价模型是否恢复了同一 benchmark 内，预期上调或下调响应单元的\n")
        f.write("        相对效应强弱排序。\n\n")
        f.write("  计算流程:\n")
        f.write("    1. 展开 gene-condition units\n")
        f.write("    2. 对每个 unit 计算 pseudobulk Hedges' g + bootstrap CI\n")
        f.write("    3. 在 benchmark 内按 UP/DOWN 分层，方向归一化后构造 pooled vectors\n")
        f.write("    4. 计算 Spearman(delta_pred, delta_true) = dGCS_b,UP 和 dGCS_b,DOWN\n")
        f.write("    5. dGCS_b = median({dGCS_b,UP, dGCS_b,DOWN})\n")
        f.write("    6. dGCS_dataset = median({dGCS_b})\n\n")
        f.write("  Bootstrap CI: cluster bootstrap (以 test_case 为 cluster)\n\n")

        f.write("【NCS (No-change Consistency Score)】\n")
        f.write("  目标: 对于 relation=NS 的单元，判断模型是否也预测为无显著变化。\n\n")
        f.write("  计算:\n")
        f.write("    NCS_u = 1 if pred CI crosses zero else 0\n")
        f.write("    NCS_b = mean({NCS_u})\n")
        f.write("    NCS_dataset = median({NCS_b})\n\n")

        f.write(f"参数:\n")
        f.write(f"  k_pseudo = {k_pseudo}\n")
        f.write(f"  m_min    = {m_min}  (dGCS 最小有效 unit 数)\n")
        f.write(f"  ns_min_units = {ns_min_units}  (NCS 最小 NS unit 数)\n")
        f.write(f"  B_bootstrap = {B_bootstrap}\n")
        f.write(f"  ci_level = {ci_level}\n\n")

        f.write("=" * 80 + "\n")
        f.write("输出文件\n")
        f.write("=" * 80 + "\n")
        f.write(f"[A] Unit-level:           {os.path.join(output_dir, 'gcs_unit_results.csv')}\n")
        f.write(f"[B] Direction-group:      {os.path.join(output_dir, 'gcs_direction_group_results.csv')}\n")
        f.write(f"[C] NS-benchmark:         {os.path.join(output_dir, 'gcs_ns_benchmark_results.csv')}\n")
        f.write(f"[D] Benchmark-level:      {os.path.join(output_dir, 'gcs_benchmark_results.csv')}\n")
        f.write(f"[E] Dataset summary:      {os.path.join(output_dir, 'gcs_dataset_summary.csv')}\n")

    print(f"  Comprehensive report:    {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Direction-stratified Pooled GCS (dGCS) + NCS 评估',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_gcs_evaluation.py \\
      --test_case_file data/dataset/test_case.json \\
      --base_data_dir data/dataset \\
      --base_pred_dir data/prediction \\
      --output_dir mfs/eval_results

  python run_gcs_evaluation.py \\
      --test_case_file data/dataset/test_case.json \\
      --base_data_dir data/dataset \\
      --base_pred_dir data/prediction \\
      --output_dir mfs/eval_results \\
      --m_min 10 --ns_min_units 5 --B_bootstrap 2000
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
    parser.add_argument('--m_min', type=int, default=5,
                        help='dGCS 最小有效 unit 数 (默认: 5)')
    parser.add_argument('--ns_min_units', type=int, default=3,
                        help='NCS 最小 NS unit 数 (默认: 3)')
    parser.add_argument('--B_bootstrap', type=int, default=2000,
                        help='Bootstrap 迭代次数 (默认: 2000)')
    parser.add_argument('--ci_level', type=float, default=0.95,
                        help='Bootstrap 置信水平 (默认: 0.95)')
    parser.add_argument('--min_cells_per_group', type=int, default=30,
                        help='每组最小细胞数 (默认: 30)')
    parser.add_argument('--sample_col', type=str, default='orig.ident',
                        help='样本 ID 列名 (默认: orig.ident)')

    args = parser.parse_args()

    run_gcs_for_dataset(
        test_case_file=args.test_case_file,
        base_data_dir=args.base_data_dir,
        base_pred_dir=args.base_pred_dir,
        output_dir=args.output_dir,
        k_pseudo=args.k_pseudo,
        m_min=args.m_min,
        ns_min_units=args.ns_min_units,
        B_bootstrap=args.B_bootstrap,
        ci_level=args.ci_level,
        min_cells_per_group=args.min_cells_per_group,
        sample_col=args.sample_col,
    )


if __name__ == '__main__':
    main()
