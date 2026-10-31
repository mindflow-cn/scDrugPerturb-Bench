#!/usr/bin/env python
"""
运行PCS（Pattern Consistency Score）评估 - V3
基于ESRB v1.3技术规范
支持dose_groups和time_groups筛选
支持relation类型: UP, DOWN, NS (Not Significant)
"""

import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(__file__))

from pcs_calculator import PCSCalculator, PCSResult, filter_adata_by_groups, results_to_dataframe
from pcs_hierarchical import (
    PCSHierarchicalAggregator,
    PCSTestCaseResult,
    PCSBenchmarkResult,
    PCSDatasetSummary,
    test_case_results_to_dataframe,
    benchmark_results_to_dataframe,
    dataset_summary_to_dict
)
from precompute import UnitEffectCache
from test_case_loader import get_test_case_cell_type, validate_benchmark_cell_types


# ---------------------------------------------------------------------------
# Cache reader — build PCSResult list from precomputed CSV
# ---------------------------------------------------------------------------

def _pcs_results_from_cache(cache_df, benchmark_id: str) -> List:
    """Build list of PCSResult objects from a precomputed cache DataFrame."""
    results = []
    bm_df = cache_df[cache_df['benchmark_id'] == benchmark_id]

    for _, row in bm_df.iterrows():
        expected_direction = row['relation'].lower()

        # Determine CI behavior
        ci_lower = row['delta_pred_ci_lower']
        ci_upper = row['delta_pred_ci_upper']
        delta_pred = row['delta_pred']

        if pd.isna(delta_pred):
            # Invalid unit — data was insufficient
            is_confident = False
            predicted_direction = 'ns'
            pcs_value = np.nan
        else:
            # CI crosses zero check
            ci_crosses_zero = (ci_lower <= 0 <= ci_upper)
            is_confident = not ci_crosses_zero

            # Predicted direction
            if ci_crosses_zero:
                predicted_direction = 'ns'
            elif delta_pred > 0:
                predicted_direction = 'up'
            else:
                predicted_direction = 'down'

            # PCS adjudication (same logic as pcs_calculator.py lines 416-430)
            if expected_direction == 'ns':
                pcs_value = 1.0 if ci_crosses_zero else 0.0
            else:
                if is_confident and predicted_direction == expected_direction:
                    pcs_value = 1.0
                else:
                    pcs_value = 0.0

        result = PCSResult(
            benchmark_id=row['benchmark_id'],
            test_id=row['test_id'],
            gene=row['gene'],
            treatment_group=str(row['condition']),
            pcs_value=pcs_value,
            is_confident=is_confident,
            delta_pred=delta_pred if not pd.isna(delta_pred) else np.nan,
            delta_pred_ci_lower=ci_lower if not pd.isna(ci_lower) else np.nan,
            delta_pred_ci_upper=ci_upper if not pd.isna(ci_upper) else np.nan,
            predicted_direction=predicted_direction,
            expected_direction=expected_direction,
            n_pseudobulk=int(row.get('n_pseudobulk_pred', 0)),
            cell_count=int(row.get('n_cells_pred', 0)),
            delta_true=row['delta_true'] if not pd.isna(row['delta_true']) else None,
            delta_true_ci_lower=row['delta_true_ci_lower'] if not pd.isna(row['delta_true_ci_lower']) else None,
            delta_true_ci_upper=row['delta_true_ci_upper'] if not pd.isna(row['delta_true_ci_upper']) else None,
            invalid_reason=str(row.get('invalid_reason', '')),
        )
        results.append(result)

    return results


def run_pcs_evaluation_for_benchmark(
    benchmark_id: str,
    test_cases: list,
    pred_path: str,
    data_dir: str,
    output_dir: str,
    k_pseudo: int = 20,
    B_bootstrap: int = 2000,
    sample_col: str = 'orig.ident',
    cache_path: str = None,
    source_type: str = None,
):
    """
    运行单个benchmark的PCS评估
    
    参数:
        benchmark_id: benchmark ID
        test_cases: test case列表（从JSON中提取）
        pred_path: 预测数据路径
        data_dir: 数据目录（包含control.h5ad和ground_truth.h5ad）
        output_dir: 输出目录
        k_pseudo: pseudo-replicates数量
        B_bootstrap: bootstrap迭代次数
        sample_col: 样本列名
    """
    benchmark = {'benchmark_id': benchmark_id, 'test_cases': test_cases, 'source_type': source_type}
    validate_benchmark_cell_types(benchmark)
    print(f"\n处理 Benchmark: {benchmark_id}")
    print(f"   Test cases数: {len(test_cases)}")

    # 初始化计算器 (needed both for cache and live paths)
    calculator = PCSCalculator(k_pseudo=k_pseudo, B_bootstrap=B_bootstrap)

    # ---- Cache fast path ----
    cache_df = UnitEffectCache.load_for_benchmark(cache_path, benchmark)
    if cache_df is not None:
        print(f"\n  [cache] Loading precomputed units from {cache_path}")
        all_results = _pcs_results_from_cache(cache_df, benchmark_id)
        print(f"   完成！从缓存加载了 {len(all_results)} 个基因的PCS")

        # Proceed directly to aggregation
        print(f"\n5. 汇总结果...")
        agg_results = calculator.aggregate_pcs_results(all_results)

        print("\n" + "=" * 80)
        print("汇总统计")
        print("=" * 80)
        n_evaluable = agg_results['n_correct'] + agg_results['n_incorrect']
        print(f"总基因-处理组单元数: {agg_results['n_total']}")
        print(f"可评估单元数: {n_evaluable}")
        print(f"CI不跨零单元数 (描述性): {agg_results['n_confident']}")
        print(f"CI不跨零占比: {agg_results['confident_rate']:.2%}")
        print(f"\nPattern Consistency Score (PCS):")
        if not np.isnan(agg_results['pcs']):
            print(f"  值: {agg_results['pcs']:.4f}")
            print(f"  95% CI: [{agg_results['pcs_ci_lower']:.4f}, {agg_results['pcs_ci_upper']:.4f}]")
            print(f"  正确预测 (PCS=1.0): {agg_results['n_correct']}/{n_evaluable}")
            print(f"  错误预测 (PCS=0.0): {agg_results['n_incorrect']}/{n_evaluable}")
        else:
            print(f"  值: N/A (没有可评估单元)")

        print("\n" + "=" * 80)
        print("单个Benchmark评估完成！")
        print("=" * 80)

        return all_results, agg_results

    # 2. 加载数据文件
    print(f"\n2. 加载数据文件...")
    
    # 控制组数据
    ctrl_path = os.path.join(data_dir, 'control.h5ad')
    print(f"   控制组: {ctrl_path}")
    if not os.path.exists(ctrl_path):
        raise FileNotFoundError(f"控制组文件不存在: {ctrl_path}")
    adata_ctrl_full = ad.read_h5ad(ctrl_path)
    print(f"      形状: {adata_ctrl_full.shape}")
    
    # Ground truth数据
    gt_path = os.path.join(data_dir, 'ground_truth.h5ad')
    print(f"   Ground Truth: {gt_path}")
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"Ground truth文件不存在: {gt_path}")
    adata_real_full = ad.read_h5ad(gt_path)
    print(f"      形状: {adata_real_full.shape}")
    
    # 预测数据
    print(f"   预测数据: {pred_path}")
    if os.path.exists(pred_path):
        adata_pred_full = ad.read_h5ad(pred_path)
        print(f"      形状: {adata_pred_full.shape}")
    else:
        raise FileNotFoundError(f"预测文件不存在:{pred_path}")

    
    # 4. 逐个test case计算PCS
    print(f"\n4. 计算PCS...")
    print(f"   这可能需要几分钟，请耐心等待...")
    
    all_results = []
    
    for tc_idx, tc in enumerate(test_cases, 1):
        test_id = tc.get('test_id', f'unknown_{tc_idx}')
        print(f"\n   处理 Test Case {tc_idx}/{len(test_cases)}: {test_id}")
        
        # 提取test case信息
        target_genes = tc.get('target_genes', [])
        cell_type = get_test_case_cell_type(tc, source_type, optional=False)
        
        # 获取关系（支持两种格式）
        if 'relation' in tc:
            relation = tc['relation']
            control_group = tc.get('control', 'C')
            dose_groups = tc['dose_groups']
            time_groups = tc.get('time_groups', [])
            perturb_var = tc['perturb_var']  # 获取perturb_var字段
        else:
            raise ValueError(f"      警告: 无法解析test case格式，跳过")
       
        
        # 决定使用dose_groups还是time_groups，以及对应的列名
        if perturb_var == "dose" and len(dose_groups)>0:
            treatment_groups = dose_groups
        elif perturb_var == "time" and len(time_groups)>0:
            treatment_groups = time_groups  
        else:
            raise ValueError(f" 没有指定dose_groups或time_groups")

        print(f"      基因数: {len(target_genes)}")
        print(f"      关系: {relation}")
        print(f"      对照组: {control_group}")
        print(f"      处理组: {treatment_groups}")
        print(f"      筛选列: control用'{sample_col}', treatment用'{sample_col}'")
        
        # 筛选数据
        try:
            # 筛选对照组 - 使用sample_col（通常是orig.ident）
            adata_ctrl = filter_adata_by_groups(
                adata_ctrl_full, 
                [control_group], 
                sample_col
            )
            
            # 筛选处理组 - 使用sample_col（通常是orig.ident）
            adata_pred = filter_adata_by_groups(
                adata_pred_full, 
                treatment_groups, 
                sample_col
            )
            
            adata_real = filter_adata_by_groups(
                adata_real_full, 
                treatment_groups, 
                sample_col
            )
            
            print(f"      筛选后数据: ctrl={len(adata_ctrl)}, pred={len(adata_pred)}, real={len(adata_real)}")
            
        except Exception as e:
            print(f"      错误: 数据筛选失败 - {str(e)}")
            continue
        
        pred_sample_ids = adata_pred.obs[sample_col].dropna().unique()

        print(f"      pred中共有 {len(pred_sample_ids)} 个orig.ident: {list(pred_sample_ids)}")

        for pred_id in pred_sample_ids:
            adata_pred_i = adata_pred[adata_pred.obs[sample_col] == pred_id].copy()
    
            print(f"      当前pred样本: {pred_id}, 细胞数={len(adata_pred_i)}")
        
  
            # 对每个基因计算PCS
            for gene in target_genes:
                try:
                    result = calculator.compute_pcs_for_gene(
                        adata_pred=adata_pred,
                        adata_ctrl=adata_ctrl,
                        gene=gene,
                        treatment_group=pred_id,
                        expected_direction=relation,
                        cell_type=cell_type,
                        sample_col=None,
                        adata_real=adata_real
                    )
                    
                    # 更新结果字段
                    result.benchmark_id = benchmark_id
                    result.test_id = test_id
                    result.gene = gene
                    
                    all_results.append(result)
                    
                except Exception as e:
                    print(f"      警告: 计算 {gene} 失败 - {str(e)}")
                    continue
    
    print(f"\n   完成！共计算了 {len(all_results)} 个基因的PCS")
    
    # 5. 汇总结果
    print(f"\n5. 汇总结果...")
    
    agg_results = calculator.aggregate_pcs_results(all_results)
    
    print("\n" + "=" * 80)
    print("汇总统计")
    print("=" * 80)
    n_evaluable = agg_results['n_correct'] + agg_results['n_incorrect']
    print(f"总基因-处理组单元数: {agg_results['n_total']}")
    print(f"可评估单元数: {n_evaluable}")
    print(f"CI不跨零单元数 (描述性): {agg_results['n_confident']}")
    print(f"CI不跨零占比: {agg_results['confident_rate']:.2%}")
    print(f"\nPattern Consistency Score (PCS):")
    if not np.isnan(agg_results['pcs']):
        print(f"  值: {agg_results['pcs']:.4f}")
        print(f"  95% CI: [{agg_results['pcs_ci_lower']:.4f}, {agg_results['pcs_ci_upper']:.4f}]")
        print(f"  正确预测 (PCS=1.0): {agg_results['n_correct']}/{n_evaluable}")
        print(f"  错误预测 (PCS=0.0): {agg_results['n_incorrect']}/{n_evaluable}")
    else:
        print(f"  值: N/A (没有可评估单元)")
    
    print("\n" + "=" * 80)
    print("单个Benchmark评估完成！")
    print("=" * 80)
    
    return all_results, agg_results


def calculate_overall_pcs_score(all_gene_results):
    """
    计算PCS整体分数

    参数:
        all_gene_results: run_all_benchmarks函数返回的所有基因结果列表

    返回:
        dict: 包含整体分数和详细统计信息
    """
    # 转换为DataFrame
    df = results_to_dataframe(all_gene_results)

    print("\n" + "=" * 80)
    print("计算PCS整体分数")
    print("=" * 80)

    print(f"\n总记录数: {len(df)}")
    print(f"包含的test_id数量（即test_case总数）: {df['test_id'].nunique()}")
    print(f"包含的treatment_group数量: {df['treatment_group'].nunique()}")

    # 按 test_id 分组（一个test_id为一个test_case）
    grouped = df.groupby('test_id')

    print(f"\n说明：一个test_id代表一个test_case")

    # 统计每个test_case的情况
    test_case_results = []

    for test_id, group_df in grouped:
        # 统计该test_id下的所有记录
        total_records = len(group_df)

        # 获取该test case的expected_direction（取第一条记录的值，同一test case下应该一致）
        expected_dir = group_df['expected_direction'].iloc[0] if len(group_df) > 0 else 'unknown'

        # 筛选可评估的记录（pcs_value不为NaN）
        evaluable_records = group_df[group_df['pcs_value'].notna()]
        n_evaluable = len(evaluable_records)

        # 筛选PCS=1.0的记录（正确预测）
        correct_records = evaluable_records[evaluable_records['pcs_value'] == 1.0]
        n_correct = len(correct_records)

        # CI不跨零的记录数（描述性统计）
        n_confident = len(group_df[group_df['is_confident'] == True])

        # 判断test_case是否通过：所有可评估记录PCS都=1.0
        if n_evaluable > 0:
            passed = (n_correct == n_evaluable)
            has_evaluable = True
        else:
            # 没有可评估记录（全部NaN，数据不足等极端情况）
            passed = False
            has_evaluable = False

        # 统计treatment_group数量
        n_treatment_groups = group_df['treatment_group'].nunique()

        test_case_results.append({
            'test_id': test_id,
            'n_total_records': total_records,
            'n_treatment_groups': n_treatment_groups,
            'n_evaluable_records': n_evaluable,
            'n_correct_records': n_correct,
            'n_confident_records': n_confident,
            'has_evaluable': has_evaluable,
            'passed': passed,
            'expected_direction': expected_dir
        })

    # 转换为DataFrame
    df_test_cases = pd.DataFrame(test_case_results)

    # 计算整体分数：只统计有可评估记录的test_case
    valid_test_cases = df_test_cases[df_test_cases['has_evaluable'] == True]

    total_test_cases = len(valid_test_cases)
    passed_test_cases = valid_test_cases['passed'].sum()

    if total_test_cases > 0:
        overall_score = passed_test_cases / total_test_cases
    else:
        overall_score = 0.0

    # 打印详细信息
    print("\n" + "=" * 80)
    print("Test Case 统计")
    print("=" * 80)
    print(f"总test_case数（有可评估记录）: {total_test_cases}")
    print(f"通过的test_case数: {passed_test_cases}")
    print(f"未通过的test_case数: {total_test_cases - passed_test_cases}")
    print(f"\nPCS整体分数: {overall_score:.4f} ({overall_score*100:.2f}%)")
    print(f"即: {passed_test_cases}/{total_test_cases} test cases通过")

    # 显示详细的test_case信息
    print("\n" + "=" * 80)
    print("Test Case 详细信息")
    print("=" * 80)

    # 按通过状态排序
    df_display = valid_test_cases.sort_values('passed', ascending=False)
    display_cols = ['test_id', 'expected_direction', 'n_total_records', 'n_treatment_groups',
                    'n_evaluable_records', 'n_correct_records', 'n_confident_records', 'passed']
    # 只显示存在的列
    display_cols = [c for c in display_cols if c in df_display.columns]
    print(df_display[display_cols].to_string(index=False))

    # NS test case统计
    ns_cases = df_test_cases[df_test_cases['expected_direction'] == 'ns']
    print(f"\n  NS类型test_case数: {len(ns_cases)}")
    if len(ns_cases) > 0:
        ns_passed = ns_cases['passed'].sum()
        ns_valid = len(ns_cases[ns_cases['has_evaluable'] == True])
        print(f"  NS类型有效test_case数: {ns_valid}")
        print(f"  NS类型通过的test_case数: {int(ns_passed)}")

    # 显示未通过的test_case的详细原因
    failed_test_cases = df_test_cases[
        (df_test_cases['has_evaluable'] == True) &
        (df_test_cases['passed'] == False)
    ]

    if len(failed_test_cases) > 0:
        print("\n" + "=" * 80)
        print("未通过的Test Cases详情")
        print("=" * 80)
        for _, row in failed_test_cases.iterrows():
            print(f"\nTest ID: {row['test_id']}")
            print(f"  Relation类型: {row.get('expected_direction', 'N/A')}")
            print(f"  总记录数: {row['n_total_records']}")
            print(f"  Treatment组数: {row['n_treatment_groups']}")
            print(f"  可评估记录数: {row['n_evaluable_records']}")
            print(f"  正确记录数 (PCS=1.0): {row['n_correct_records']}")
            n_wrong = row['n_evaluable_records'] - row['n_correct_records']
            print(f"  错误记录数 (PCS=0.0): {n_wrong}")
            print(f"  CI不跨零记录数 (描述性): {row['n_confident_records']}")

    # 返回结果
    result = {
        'overall_score': overall_score,
        'total_test_cases': total_test_cases,
        'passed_test_cases': int(passed_test_cases),
        'failed_test_cases': int(total_test_cases - passed_test_cases),
        'test_case_details': df_test_cases
    }
    
    return result


def run_all_benchmarks(
    test_case_file: str,
    base_data_dir: str,
    base_pred_dir: str,
    output_dir: str,
    k_pseudo: int = 20,
    B_bootstrap: int = 2000,
    sample_col: str = 'orig.ident',
    calculate_overall: bool = True,
    cache_paths: dict = None,
):
    """
    遍历test_case.json中的所有benchmark_id并计算整个数据集的PCS
    
    参数:
        test_case_file: test case配置文件路径
        base_data_dir: 数据基础目录（每个benchmark在子目录中）
        base_pred_dir: 预测数据基础目录（每个benchmark在子目录中）
        output_dir: 输出目录
        k_pseudo: pseudo-replicates数量
        B_bootstrap: bootstrap迭代次数
        sample_col: 样本列名
        calculate_overall: 是否计算整体PCS分数（默认: True）
    """
    print("=" * 80)
    print("PCS (Pattern Consistency Score) 评估 V3 - 全数据集模式")
    print("基于 ESRB v1.3 技术规范")
    print("=" * 80)
    
    # 创建输出目录
    pcs_results_dir = os.path.join(output_dir, 'pcs_results')
    os.makedirs(pcs_results_dir, exist_ok=True)
    
    # 1. 加载test_case.json
    print(f"\n1. 加载test case配置文件...")
    print(f"   文件: {test_case_file}")
    
    from test_case_loader import load_test_cases
    benchmarks, _ = load_test_cases(test_case_file)
    print(f"   发现 {len(benchmarks)} 个benchmark(s)")
    
    if not benchmarks:
        print("   错误: 没有找到任何benchmark")
        return
    
    # 2. 遍历所有benchmark
    all_benchmark_results = []
    all_gene_results = []
    
    for idx, benchmark in enumerate(benchmarks, 1):
        benchmark_id = benchmark.get('benchmark_id')
        print(f"\n{'=' * 80}")
        print(f"处理 Benchmark {idx}/{len(benchmarks)}: {benchmark_id}")
        print(f"{'=' * 80}")
        
        # 构建数据路径
        data_dir = os.path.join(base_data_dir, benchmark_id)
        pred_path = os.path.join(base_pred_dir, benchmark_id, 'prediction.h5ad')
        
        # 检查数据目录是否存在
        if not os.path.exists(data_dir):
            print(f"   警告: 数据目录不存在，跳过: {data_dir}")
            continue
        
        try:
            # 运行单个benchmark的评估（传递test_cases而不是test_case_file）
            test_cases = benchmark.get('test_cases', [])
            _cache_path = cache_paths.get(benchmark_id) if cache_paths else None
            results, agg_results = run_pcs_evaluation_for_benchmark(
                benchmark_id=benchmark_id,
                test_cases=test_cases,
                pred_path=pred_path,
                data_dir=data_dir,
                output_dir=pcs_results_dir,  # 直接输出到pcs_results目录
                k_pseudo=k_pseudo,
                B_bootstrap=B_bootstrap,
                sample_col=sample_col,
                cache_path=_cache_path,
                source_type=benchmark.get('source_type'),
            )
            
            # 保存结果
            all_gene_results.extend(results)
            all_benchmark_results.append({
                'benchmark_id': benchmark_id,
                **agg_results
            })
            
        except Exception as e:
            print(f"   错误: Benchmark {benchmark_id} 处理失败: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # 3. 四层层级聚合
    print(f"\n{'=' * 80}")
    print("步骤6: 四层层级聚合 (gene-dose → test_case → benchmark → dataset)")
    print(f"{'=' * 80}")
    
    aggregator = PCSHierarchicalAggregator()
    
    # 6.1 Test case级别聚合
    print(f"\n6.1 Test case级别聚合（严格通过制）...")
    all_test_case_results = []
    
    # 按benchmark和test_id分组
    df_atomic = results_to_dataframe(all_gene_results)
    for (benchmark_id, test_id), group in df_atomic.groupby(['benchmark_id', 'test_id']):
        atomic_results_for_case = [all_gene_results[i] for i in group.index]
        tc_result = aggregator.compute_test_case_level(
            atomic_results_for_case,
            benchmark_id,
            test_id
        )
        all_test_case_results.append(tc_result)
    
    print(f"   计算了 {len(all_test_case_results)} 个test cases")
    valid_cases = sum(1 for r in all_test_case_results if r.is_valid_case)
    print(f"   有效test cases: {valid_cases}/{len(all_test_case_results)}")
    
    # 6.2 Benchmark级别聚合
    print(f"\n6.2 Benchmark级别聚合（加权平均）...")
    benchmark_level_results = []
    
    for benchmark_id in df_atomic['benchmark_id'].unique():
        tc_results_for_bench = [r for r in all_test_case_results if r.benchmark_id == benchmark_id]
        bench_result = aggregator.compute_benchmark_level(
            tc_results_for_bench,
            benchmark_id
        )
        benchmark_level_results.append(bench_result)
    
    print(f"   计算了 {len(benchmark_level_results)} 个benchmarks")
    valid_benchmarks = sum(1 for r in benchmark_level_results if r.is_valid_benchmark)
    print(f"   有效benchmarks: {valid_benchmarks}/{len(benchmark_level_results)}")
    
    # 6.3 Dataset级别聚合
    print(f"\n6.3 Dataset级别聚合（中位数）...")
    dataset_level_summary = aggregator.compute_dataset_level(
        benchmark_level_results,
        all_test_case_results,
        all_gene_results
    )
    
    print(f"\n   Dataset级别PCS汇总:")
    print(f"   PCS_dataset (中位数): {dataset_level_summary.pcs_dataset:.4f}")
    print(f"   PCS_dataset (加权平均): {dataset_level_summary.pcs_dataset_weighted:.4f}")
    print(f"   CR_dataset: {dataset_level_summary.cr_dataset:.4f}")
    print(f"   Q1: {dataset_level_summary.q1_dataset:.4f}")
    print(f"   Q3: {dataset_level_summary.q3_dataset:.4f}")
    print(f"   IQR: {dataset_level_summary.iqr_dataset:.4f}")
    
    # 6.4 保存四层结果到pcs_results目录
    print(f"\n6.4 保存四层层级结果到 {pcs_results_dir}...")
    
    # Layer 1: gene-dose (atomic)
    atomic_csv = os.path.join(pcs_results_dir, 'layer1_atomic_gene_dose.csv')
    df_atomic.to_csv(atomic_csv, index=False)
    print(f"   Layer 1 (gene-dose): {atomic_csv}")
    
    # Layer 2: test case
    df_test_cases = test_case_results_to_dataframe(all_test_case_results)
    testcase_csv = os.path.join(pcs_results_dir, 'layer2_test_case.csv')
    df_test_cases.to_csv(testcase_csv, index=False)
    print(f"   Layer 2 (test case): {testcase_csv}")
    
    # Layer 3: benchmark
    df_benchmarks_hier = benchmark_results_to_dataframe(benchmark_level_results)
    benchmark_csv = os.path.join(pcs_results_dir, 'layer3_benchmark.csv')
    df_benchmarks_hier.to_csv(benchmark_csv, index=False)
    print(f"   Layer 3 (benchmark): {benchmark_csv}")
    
    # Layer 4: dataset
    dataset_summary_dict = dataset_summary_to_dict(dataset_level_summary)
    df_dataset_hier = pd.DataFrame([dataset_summary_dict])
    dataset_hier_csv = os.path.join(pcs_results_dir, 'layer4_dataset_summary.csv')
    df_dataset_hier.to_csv(dataset_hier_csv, index=False)
    print(f"   Layer 4 (dataset): {dataset_hier_csv}")
    
    # 7. 生成四层综合计分总结
    print(f"\n{'=' * 80}")
    print("步骤7: 生成PCS四层综合计分总结")
    print(f"{'=' * 80}")
    
    summary_file = os.path.join(pcs_results_dir, 'pcs_comprehensive_summary.txt')
    with open(summary_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("PCS (Pattern Consistency Score) 四层综合评估报告\n")
        f.write("基于 ESRB v1.3 技术规范\n")
        f.write("=" * 80 + "\n\n")
        
        # Layer 4: Dataset级别摘要
        f.write("【Layer 4: Dataset级别汇总】\n")
        f.write("-" * 80 + "\n")
        f.write(f"PCS_dataset (中位数): {dataset_level_summary.pcs_dataset:.4f}\n")
        f.write(f"PCS_dataset (加权平均): {dataset_level_summary.pcs_dataset_weighted:.4f}\n")
        f.write(f"Confident Rate (中位数): {dataset_level_summary.cr_dataset:.4f}\n")
        f.write(f"Q1: {dataset_level_summary.q1_dataset:.4f}\n")
        f.write(f"Q3: {dataset_level_summary.q3_dataset:.4f}\n")
        f.write(f"IQR: {dataset_level_summary.iqr_dataset:.4f}\n")
        f.write(f"总Benchmark数: {dataset_level_summary.n_total_benchmarks}\n")
        f.write(f"有效Benchmark数: {dataset_level_summary.n_valid_benchmarks}\n")
        f.write(f"总Test Case数: {dataset_level_summary.n_total_cases}\n")
        f.write(f"有效Test Case数: {dataset_level_summary.n_valid_cases}\n")
        f.write(f"总Gene-Dose单元数: {dataset_level_summary.n_total_atomic_units}\n")
        f.write(f"可评估Gene-Dose单元数: {dataset_level_summary.n_confident_atomic_units}\n\n")
        
        # Layer 3: Benchmark级别详情
        f.write("【Layer 3: Benchmark级别详情】\n")
        f.write("-" * 80 + "\n")
        for bench in benchmark_level_results:
            if bench.is_valid_benchmark:
                f.write(f"\n{bench.benchmark_id}:\n")
                f.write(f"  PCS_benchmark (加权平均): {bench.pcs_benchmark:.4f}\n")
                f.write(f"  Test Cases: {bench.n_valid_cases}/{bench.n_total_cases} 有效\n")
                f.write(f"  权重总和: {bench.sum_case_weights}\n")
                f.write(f"  Confident Rate中位数: {bench.benchmark_confident_rate_median:.4f}\n")
            else:
                f.write(f"\n{bench.benchmark_id}: 无效 (没有有效test cases)\n")
        f.write("\n")
        
        # Layer 2: Test Case级别统计
        f.write("【Layer 2: Test Case级别统计】\n")
        f.write("-" * 80 + "\n")
        passed_cases = sum(1 for tc in all_test_case_results if tc.is_valid_case and tc.pcs_case == 1.0)
        failed_cases = sum(1 for tc in all_test_case_results if tc.is_valid_case and tc.pcs_case == 0.0)
        f.write(f"通过的Test Cases (PCS=1.0): {passed_cases}\n")
        f.write(f"失败的Test Cases (PCS=0.0): {failed_cases}\n")
        f.write(f"无效的Test Cases (PCS=NaN): {len(all_test_case_results) - passed_cases - failed_cases}\n")
        if dataset_level_summary.n_valid_cases > 0:
            pass_rate = passed_cases / dataset_level_summary.n_valid_cases
            f.write(f"Test Case通过率: {pass_rate:.2%}\n")

        # NS test case breakdown (from all_gene_results)
        ns_test_ids = set(r.test_id for r in all_gene_results if r.expected_direction == 'ns')
        ns_case_results = [tc for tc in all_test_case_results if tc.test_id in ns_test_ids]
        if ns_case_results:
            ns_passed = sum(1 for tc in ns_case_results if tc.is_valid_case and tc.pcs_case == 1.0)
            ns_failed = sum(1 for tc in ns_case_results if tc.is_valid_case and tc.pcs_case == 0.0)
            f.write(f"\n  NS类型Test Cases: {len(ns_case_results)} 个\n")
            f.write(f"    NS通过: {ns_passed}, NS失败: {ns_failed}\n")
        f.write("\n")
        
        # Layer 1: Gene-Dose原子层统计
        f.write("【Layer 1: Gene-Dose原子层统计】\n")
        f.write("-" * 80 + "\n")
        # 可评估单元（pcs_value不为NaN）
        evaluable_units = [r for r in all_gene_results if not np.isnan(r.pcs_value)]
        n_evaluable = len(evaluable_units)
        correct_units = sum(1 for r in evaluable_units if r.pcs_value == 1.0)
        incorrect_units = sum(1 for r in evaluable_units if r.pcs_value == 0.0)
        # 因数据不足等原因无法计算的单元
        na_units = sum(1 for r in all_gene_results if np.isnan(r.pcs_value))

        # NS类型细分统计（ground truth = NS）
        ns_units = [r for r in evaluable_units if r.expected_direction == 'ns']
        ns_correct = sum(1 for r in ns_units if r.pcs_value == 1.0)  # CI跨零
        ns_incorrect = sum(1 for r in ns_units if r.pcs_value == 0.0)  # CI不跨零

        # UP/DOWN类型细分统计（ground truth = UP/DOWN）
        ud_units = [r for r in evaluable_units if r.expected_direction in ('up', 'down')]
        ud_correct = sum(1 for r in ud_units if r.pcs_value == 1.0)  # CI不跨零且方向一致
        ud_incorrect = sum(1 for r in ud_units if r.pcs_value == 0.0)  # CI跨零或方向错误
        # UD中CI跨零(漏检) vs CI不跨零但方向错误的细分
        ud_missed = sum(1 for r in ud_units if r.pcs_value == 0.0 and not r.is_confident)
        ud_wrong_dir = sum(1 for r in ud_units if r.pcs_value == 0.0 and r.is_confident)

        f.write(f"总Gene-Dose单元数: {len(all_gene_results)}\n")
        f.write(f"可评估单元数 (PCS非NaN): {n_evaluable}\n")
        f.write(f"正确预测 (PCS=1.0): {correct_units}\n")
        f.write(f"错误预测 (PCS=0.0): {incorrect_units}\n")
        f.write(f"无法计算 (数据不足等, PCS=NaN): {na_units}\n")
        if n_evaluable > 0:
            f.write(f"原子层准确率: {correct_units / n_evaluable:.2%}\n")
        f.write(f"\n  --- 按relation类型细分 ---\n")
        f.write(f"  NS类型单元数 (ground truth=无显著变化): {len(ns_units)}\n")
        f.write(f"    NS正确 (预测CI跨零, PCS=1.0): {ns_correct}\n")
        f.write(f"    NS错误 (预测CI不跨零, PCS=0.0): {ns_incorrect}\n")
        f.write(f"  UP/DOWN类型单元数 (ground truth=有方向性变化): {len(ud_units)}\n")
        f.write(f"    UD正确 (CI不跨零且方向一致, PCS=1.0): {ud_correct}\n")
        f.write(f"    UD错误 (总计, PCS=0.0): {ud_incorrect}\n")
        f.write(f"      - 其中漏检 (CI跨零): {ud_missed}\n")
        f.write(f"      - 其中方向错误 (CI不跨零但方向反): {ud_wrong_dir}\n")
        f.write("\n")
        
        # 算法说明
        f.write("=" * 80 + "\n")
        f.write("算法说明\n")
        f.write("=" * 80 + "\n")
        f.write("relation字段定义（test_case.json）—— 该基因在药物扰动下的真实变化:\n")
        f.write("  - UP:   基因确实有显著上调   (ground truth: is_confident=True, direction=up)\n")
        f.write("  - DOWN: 基因确实有显著下调   (ground truth: is_confident=True, direction=down)\n")
        f.write("  - NS:   基因确实无显著表达变化 (ground truth: is_confident=False, CI跨零)\n\n")
        f.write("Layer 1 (Gene-Dose原子层): 每个(gene,dose)单元独立计算Hedges' g + Bootstrap CI\n")
        f.write("  PCS判定 (始终为二值 1.0/0.0, 无NaN):\n")
        f.write("  - NS ground truth:   预测CI跨零 → PCS=1.0; 预测CI不跨零 → PCS=0.0\n")
        f.write("  - UP ground truth:   预测CI不跨零且方向up → PCS=1.0; 否则 → PCS=0.0\n")
        f.write("  - DOWN ground truth: 预测CI不跨零且方向down → PCS=1.0; 否则 → PCS=0.0\n\n")
        f.write("Layer 2 (Test Case层): 严格通过制（所有可评估单元PCS=1.0方为通过）\n")
        f.write("  - PCS=1.0: 该test case下所有可评估单元PCS都=1.0\n")
        f.write("  - PCS=0.0: 至少一个可评估单元PCS=0.0\n")
        f.write("  - PCS=NaN: 没有可评估单元（全部数据不足无法计算）\n\n")
        f.write("Layer 3 (Benchmark层): 加权平均\n")
        f.write("  - 权重 = 可评估单元数 (n_evaluable)\n")
        f.write("  - PCS_benchmark = Σ(weight_i × PCS_i) / Σ(weight_i)\n\n")
        f.write("Layer 4 (Dataset层): 中位数聚合\n")
        f.write("  - PCS_dataset = median({PCS_b for all valid benchmarks})\n")
        f.write("  - 对异常值鲁棒，反映典型性能\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("详细结果文件\n")
        f.write("=" * 80 + "\n")
        f.write(f"Layer 1: {atomic_csv}\n")
        f.write(f"Layer 2: {testcase_csv}\n")
        f.write(f"Layer 3: {benchmark_csv}\n")
        f.write(f"Layer 4: {dataset_hier_csv}\n")
    
    print(f"\n四层综合计分总结已保存到: {summary_file}")
    
    print("\n" + "=" * 80)
    print("全数据集评估完成！")
    print("=" * 80)
    
    return all_gene_results, all_benchmark_results, dataset_level_summary


def main():
    parser = argparse.ArgumentParser(
        description='运行PCS (Pattern Consistency Score) 评估 - Dataset模式'
    )
    
    parser.add_argument(
        '--base_data_dir',
        type=str,
        default='data/dataset',
        help='数据基础目录（默认: data/dataset）'
    )
    
    parser.add_argument(
        '--base_pred_dir',
        type=str,
        default='data/prediction',
        help='预测数据基础目录（默认: data/prediction）'
    )
    
    parser.add_argument(
        '--test_case_file',
        type=str,
        default='data/dataset/test_case.json',
        help='Test case配置文件路径（默认: data/dataset/test_case.json）'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='mfs/eval_results',
        help='输出目录（默认: mfs/eval_results）'
    )
    
    parser.add_argument(
        '--k_pseudo',
        type=int,
        default=20,
        help='Pseudo-replicates数量（默认: 20）'
    )
    
    parser.add_argument(
        '--B_bootstrap',
        type=int,
        default=2000,
        help='Bootstrap迭代次数（默认: 2000）'
    )
    
    parser.add_argument(
        '--sample_col',
        type=str,
        default='orig.ident',
        help='样本ID列名（默认: orig.ident）'
    )
    
    args = parser.parse_args()
    
    # 运行整个数据集评估
    results, benchmark_results, dataset_agg = run_all_benchmarks(
        test_case_file=args.test_case_file,
        base_data_dir=args.base_data_dir,
        base_pred_dir=args.base_pred_dir,
        output_dir=args.output_dir,
        k_pseudo=args.k_pseudo,
        B_bootstrap=args.B_bootstrap,
        sample_col=args.sample_col
    )


if __name__ == '__main__':
    main()
