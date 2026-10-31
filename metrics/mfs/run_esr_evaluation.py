#!/usr/bin/env python
"""
运行ESR（Effect Size Recovery）评估 - V2
基于ESRB v1.3技术规范
支持relation类型: UP, DOWN, NS
NS ground truth基因不参与ESR评估（无有意义的效应量可恢复）

功能：
1. 直接运行PCS评估计算delta_pred和delta_true
2. 基于PCS结果计算ESR（仅限UP/DOWN ground truth且PCS=1.0的单元）
3. 生成ESR统计报告和可视化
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

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(__file__))

from pcs_calculator import PCSCalculator, filter_adata_by_groups
from esr_calculator import ESRCalculator, ESRResult, esr_results_to_dataframe
from precompute import UnitEffectCache
from run_pcs_evaluation import _pcs_results_from_cache
from test_case_loader import get_test_case_cell_type, validate_benchmark_cell_types


def run_esr_evaluation_for_benchmark(
    benchmark_id: str,
    test_cases: list,
    pred_path: str,
    data_dir: str,
    output_dir: str,
    k_pseudo: int = 20,
    B_bootstrap: int = 2000,
    sample_col: str = 'orig.ident',
    tau: float = 0.5,
    lambda_penalty: float = 0.5,
    cache_path: str = None,
    source_type: str = None,
):
    """
    运行单个benchmark的ESR评估（集成PCS计算）
    
    参数:
        benchmark_id: benchmark ID
        test_cases: test case列表（从JSON中提取）
        pred_path: 预测数据路径
        data_dir: 数据目录（包含control.h5ad和ground_truth.h5ad）
        output_dir: 输出目录
        k_pseudo: pseudo-replicates数量
        B_bootstrap: Bootstrap迭代次数
        sample_col: 样本列名
        tau: 最小效应量阈值
        lambda_penalty: IQR惩罚系数
    """
    benchmark = {'benchmark_id': benchmark_id, 'test_cases': test_cases, 'source_type': source_type}
    validate_benchmark_cell_types(benchmark)
    print(f"\n处理 Benchmark: {benchmark_id}")
    print(f"   Test cases数: {len(test_cases)}")

    # ---- Cache fast path ----
    cache_df = UnitEffectCache.load_for_benchmark(cache_path, benchmark)
    if cache_df is not None:
        print(f"\n  [cache] Loading precomputed units from {cache_path}")
        all_pcs_results = _pcs_results_from_cache(cache_df, benchmark_id)
        print(f"   完成！从缓存加载了 {len(all_pcs_results)} 个基因-剂量对的PCS")

        # Directly compute ESR from cached PCS results
        print(f"\n5. 计算ESR...")
        print(f"   tau (最小效应量阈值): {tau}")
        print(f"   lambda (IQR惩罚系数): {lambda_penalty}")

        esr_calculator = ESRCalculator(tau=tau, lambda_penalty=lambda_penalty)
        esr_results = esr_calculator.compute_esr_from_pcs_results(all_pcs_results)

        evaluable_count = sum(1 for r in esr_results if r.is_evaluable)
        ns_count = sum(1 for r in esr_results if r.expected_direction == 'ns')
        ud_count = len(esr_results) - ns_count
        print(f"   总单元数: {len(esr_results)}")
        print(f"   UP/DOWN ground truth单元数: {ud_count}")
        print(f"   NS ground truth单元数: {ns_count} (不参与ESR)")
        print(f"   Evaluable单元数: {evaluable_count}")
        if ud_count > 0:
            print(f"   Evaluable比例 (在UP/DOWN中): {evaluable_count/ud_count*100:.1f}%")

        print(f"\n   完成benchmark {benchmark_id} 的ESR计算")
        return esr_results

    # 2. 加载数据文件
    print(f"\n2. 加载数据文件...")
    
    ctrl_path = os.path.join(data_dir, 'control.h5ad')
    gt_path = os.path.join(data_dir, 'ground_truth.h5ad')
    
    print(f"   控制组: {ctrl_path}")
    if not os.path.exists(ctrl_path):
        raise FileNotFoundError(f"控制组文件不存在: {ctrl_path}")
    adata_ctrl_full = ad.read_h5ad(ctrl_path)
    print(f"      形状: {adata_ctrl_full.shape}")
    
    print(f"   Ground Truth: {gt_path}")
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"Ground truth文件不存在: {gt_path}")
    adata_real_full = ad.read_h5ad(gt_path)
    print(f"      形状: {adata_real_full.shape}")
    
    print(f"   预测数据: {pred_path}")
    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"预测文件不存在: {pred_path}")
    adata_pred_full = ad.read_h5ad(pred_path)
    print(f"      形状: {adata_pred_full.shape}")
    
    # 3. 创建PCS计算器
    print(f"\n3. 初始化PCS计算器...")
    print(f"   k_pseudo: {k_pseudo}")
    print(f"   B_bootstrap: {B_bootstrap}")
    
    pcs_calculator = PCSCalculator(
        k_pseudo=k_pseudo,
        B_bootstrap=B_bootstrap
    )
    
    # 4. 计算PCS（同时获取delta_pred和delta_true）
    print(f"\n4. 计算PCS和效应量...")
    print(f"   这可能需要几分钟，请耐心等待...")
    
    all_pcs_results = []
    
    for tc_idx, tc in enumerate(test_cases, 1):
        test_id = tc.get('test_id', f'unknown_{tc_idx}')
        print(f"\n   处理 Test Case {tc_idx}/{len(test_cases)}: {test_id}")
        
        target_genes = tc.get('target_genes', [])
        cell_type = get_test_case_cell_type(tc, source_type, optional=False)
        relation = tc['relation']
        control_group = tc.get('control', 'C')
        dose_groups = tc['dose_groups']
        time_groups = tc.get('time_groups', [])
        perturb_var = tc['perturb_var']
        
        # 决定使用dose_groups还是time_groups
        if perturb_var == "dose" and len(dose_groups) > 0:
            treatment_groups = dose_groups
        elif perturb_var == "time" and len(time_groups) > 0:
            treatment_groups = time_groups
        else:
            raise ValueError(f"没有指定dose_groups或time_groups")
        
        print(f"      基因数: {len(target_genes)}")
        print(f"      关系: {relation}")
        print(f"      对照组: {control_group}")
        print(f"      处理组: {treatment_groups}")
        
        # 筛选对照组
        try:
            adata_ctrl = filter_adata_by_groups(adata_ctrl_full, [control_group], sample_col)
        except Exception as e:
            print(f"      错误: 对照组筛选失败 - {str(e)}")
            continue

        # 与 PCS 一致：按 ALL treatment_groups 一次性过滤
        # （表达矩阵 orig.ident 列已按 dose/time 区分细胞来源）
        try:
            adata_pred_all = filter_adata_by_groups(adata_pred_full, treatment_groups, sample_col)
            adata_real_all = filter_adata_by_groups(adata_real_full, treatment_groups, sample_col)
            print(f"         筛选后: ctrl={len(adata_ctrl)}, pred={len(adata_pred_all)}, real={len(adata_real_all)}")
        except Exception as e:
            print(f"         错误: 数据筛选失败 - {str(e)}")
            continue

        # 对每个处理组计算（使用所有 treatment cells，与 PCS 一致）
        for treatment_group in treatment_groups:
            print(f"      处理组: {treatment_group}")

            # 对每个基因计算PCS
            for gene in target_genes:
                try:
                    result = pcs_calculator.compute_pcs_for_gene(
                        adata_pred=adata_pred_all,
                        adata_ctrl=adata_ctrl,
                        gene=gene,
                        treatment_group=treatment_group,
                        expected_direction=relation,
                        cell_type=cell_type,
                        sample_col=None,
                        adata_real=adata_real_all  # 传入真实数据以计算delta_true
                    )
                    
                    # 更新结果字段
                    result.benchmark_id = benchmark_id
                    result.test_id = test_id
                    result.gene = gene
                    
                    all_pcs_results.append(result)
                    
                except Exception as e:
                    print(f"         警告: 计算 {gene} 失败 - {str(e)}")
                    continue
    
    print(f"\n   完成！共计算了 {len(all_pcs_results)} 个基因-剂量对的PCS")
    
    # 5. 创建ESR计算器并计算ESR
    print(f"\n5. 计算ESR...")
    print(f"   tau (最小效应量阈值): {tau}")
    print(f"   lambda (IQR惩罚系数): {lambda_penalty}")
    
    esr_calculator = ESRCalculator(tau=tau, lambda_penalty=lambda_penalty)
    esr_results = esr_calculator.compute_esr_from_pcs_results(all_pcs_results)
    
    # 统计evaluable units
    evaluable_count = sum(1 for r in esr_results if r.is_evaluable)
    ns_count = sum(1 for r in esr_results if r.expected_direction == 'ns')
    ud_count = len(esr_results) - ns_count
    print(f"   总单元数: {len(esr_results)}")
    print(f"   UP/DOWN ground truth单元数: {ud_count}")
    print(f"   NS ground truth单元数: {ns_count} (不参与ESR)")
    print(f"   Evaluable单元数 (PCS=1 且 relation=UP/DOWN 且 |delta_true|>{tau}): {evaluable_count}")
    if ud_count > 0:
        print(f"   Evaluable比例 (在UP/DOWN中): {evaluable_count/ud_count*100:.1f}%")
    
    print(f"\n   完成benchmark {benchmark_id} 的ESR计算")
    
    return esr_results


def run_all_benchmarks_esr(
    test_case_file: str,
    base_data_dir: str,
    base_pred_dir: str,
    output_dir: str,
    k_pseudo: int = 20,
    B_bootstrap: int = 2000,
    sample_col: str = 'orig.ident',
    tau: float = 0.5,
    lambda_penalty: float = 0.5,
    cache_paths: dict = None,
):
    """
    遍历所有benchmark并计算ESR
    """
    print("=" * 80)
    print("ESR (Effect Size Recovery) 评估 V2 - Dataset模式")
    print("基于 ESRB v1.3 技术规范")
    print("=" * 80)
    
    # 创建esr_results子目录
    esr_results_dir = os.path.join(output_dir, 'esr_results')
    os.makedirs(esr_results_dir, exist_ok=True)
    
    # 1. 加载test_case.json（只加载一次）
    print(f"\n1. 加载test case配置文件...")
    print(f"   文件: {test_case_file}")
    
    from test_case_loader import load_test_cases
    benchmarks, _ = load_test_cases(test_case_file)
    print(f"   发现 {len(benchmarks)} 个benchmark(s)")
    
    if not benchmarks:
        print("   错误: 没有找到任何benchmark")
        return
    
    # 2. 遍历所有benchmark
    all_esr_results = []
    all_benchmark_stats = {}
    
    for idx, benchmark in enumerate(benchmarks, 1):
        benchmark_id = benchmark.get('benchmark_id')
        print(f"\n{'=' * 80}")
        print(f"处理 Benchmark {idx}/{len(benchmarks)}: {benchmark_id}")
        print(f"{'=' * 80}")
        
        data_dir = os.path.join(base_data_dir, benchmark_id)
        pred_path = os.path.join(base_pred_dir, benchmark_id, 'prediction.h5ad')
        
        if not os.path.exists(data_dir):
            print(f"   警告: 数据目录不存在，跳过: {data_dir}")
            continue
        
        try:
            # 从已加载的JSON中提取test_cases
            test_cases = benchmark.get('test_cases', [])
            _cache_path = cache_paths.get(benchmark_id) if cache_paths else None

            # 运行单个benchmark的评估
            results = run_esr_evaluation_for_benchmark(
                benchmark_id=benchmark_id,
                test_cases=test_cases,
                pred_path=pred_path,
                data_dir=data_dir,
                output_dir=esr_results_dir,  # 直接输出到esr_results目录
                k_pseudo=k_pseudo,
                B_bootstrap=B_bootstrap,
                sample_col=sample_col,
                tau=tau,
                lambda_penalty=lambda_penalty,
                cache_path=_cache_path,
                source_type=benchmark.get('source_type'),
            )
            
            all_esr_results.extend(results)
            
        except Exception as e:
            print(f"   错误: Benchmark {benchmark_id} 处理失败: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # 3. 计算整个数据集的汇总ESR（使用层级聚合）
    print(f"\n{'=' * 80}")
    print("步骤3: 计算整个数据集的汇总ESR（层级聚合）")
    print(f"{'=' * 80}")
    
    esr_calculator = ESRCalculator(tau=tau, lambda_penalty=lambda_penalty)
    dataset_stats = esr_calculator.aggregate_esr_results_hierarchical(all_esr_results)
    benchmark_stats = esr_calculator.compute_benchmark_esr(all_esr_results)
    
    print("\n整个数据集ESR统计:")
    print(f"  总单元数: {dataset_stats['n_total']}")
    print(f"  Evaluable单元数: {dataset_stats['n_evaluable']}")
    print(f"  Evaluable比例: {dataset_stats['evaluable_rate']:.2%}")
    print(f"  Test Cases数: {dataset_stats['n_test_cases']}")
    print(f"  Benchmarks数: {dataset_stats['n_benchmarks']}")
    if not np.isnan(dataset_stats['esr_median']):
        print(f"  模型中位数 (median_ESR_m): {dataset_stats['esr_median']:.4f}")
        print(f"  Q1: {dataset_stats['esr_q1']:.4f}")
        print(f"  Q3: {dataset_stats['esr_q3']:.4f}")
        print(f"  IQR: {dataset_stats['esr_iqr']:.4f}")
        print(f"  复合得分 (Score_m): {dataset_stats['composite_score']:.4f}")
    
    # 4. 保存结果文件
    print(f"\n4. 保存结果到 {esr_results_dir}...")
    
    # 详细ESR结果
    df_all = esr_results_to_dataframe(all_esr_results)
    all_csv = os.path.join(esr_results_dir, 'esr_detailed_results.csv')
    df_all.to_csv(all_csv, index=False)
    print(f"   详细结果: {all_csv}")
    
    # Dataset汇总统计
    df_dataset = pd.DataFrame([dataset_stats])
    dataset_csv = os.path.join(esr_results_dir, 'esr_dataset_summary.csv')
    df_dataset.to_csv(dataset_csv, index=False)
    print(f"   Dataset汇总: {dataset_csv}")
    
    # Benchmark统计
    if benchmark_stats:
        df_benchmark = pd.DataFrame(list(benchmark_stats.values()))
        benchmark_csv = os.path.join(esr_results_dir, 'esr_by_benchmark.csv')
        df_benchmark.to_csv(benchmark_csv, index=False)
        print(f"   Benchmark统计: {benchmark_csv}")
    
    # 5. 生成ESR综合总结文件
    print(f"\n5. 生成ESR综合总结...")
    
    summary_file = os.path.join(esr_results_dir, 'esr_comprehensive_summary.txt')
    with open(summary_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("ESR (Effect Size Recovery) 综合评估报告\n")
        f.write("基于 ESRB v1.3 技术规范\n")
        f.write("=" * 80 + "\n\n")
        
        # Dataset级别摘要
        f.write("【Dataset级别汇总】\n")
        f.write("-" * 80 + "\n")

        # NS/UP_DOWN unit breakdown
        ud_units = [r for r in all_esr_results if r.expected_direction in ('up', 'down')]
        ns_units_count = sum(1 for r in all_esr_results if r.expected_direction == 'ns')

        f.write(f"总Gene-Dose单元数: {dataset_stats['n_total']}\n")
        f.write(f"  UP/DOWN ground truth单元数: {len(ud_units)}\n")
        f.write(f"  NS ground truth单元数: {ns_units_count} (不参与ESR)\n")
        f.write(f"Evaluable单元数: {dataset_stats['n_evaluable']}\n")
        f.write(f"Evaluable比例 (在UP/DOWN中): {dataset_stats['evaluable_rate']:.2%}\n")
        f.write(f"Test Cases数: {dataset_stats['n_test_cases']}\n")
        f.write(f"Benchmarks数: {dataset_stats['n_benchmarks']}\n\n")

        if not np.isnan(dataset_stats['esr_median']):
            f.write(f"ESR统计（基于Evaluable单元）:\n")
            f.write(f"  模型中位数 (median_ESR_m): {dataset_stats['esr_median']:.4f}\n")
            f.write(f"  Q1 (Benchmark层25%分位): {dataset_stats['esr_q1']:.4f}\n")
            f.write(f"  Q3 (Benchmark层75%分位): {dataset_stats['esr_q3']:.4f}\n")
            f.write(f"  IQR (Benchmark层四分位距): {dataset_stats['esr_iqr']:.4f}\n\n")

            f.write(f"复合得分:\n")
            f.write(f"  Score_m = -|median_ESR_m - 1| - λ × IQR_m\n")
            f.write(f"  Score_m = -{abs(dataset_stats['esr_median']-1):.4f} - {lambda_penalty}×{dataset_stats['esr_iqr']:.4f}\n")
            f.write(f"  Score_m = {dataset_stats['composite_score']:.4f}\n\n")
        else:
            f.write(f"ESR统计: 无数据（没有evaluable单元）\n\n")

        # Benchmark级别详情
        f.write("【Benchmark级别详情】\n")
        f.write("-" * 80 + "\n")
        if benchmark_stats:
            for bench_id, bench_stat in benchmark_stats.items():
                # 统计该benchmark下的NS/UD分布
                bench_ud = sum(1 for r in all_esr_results if r.benchmark_id == bench_id and r.expected_direction in ('up', 'down'))
                bench_ns = sum(1 for r in all_esr_results if r.benchmark_id == bench_id and r.expected_direction == 'ns')
                f.write(f"\n{bench_id}:\n")
                f.write(f"  总单元数: {bench_stat['n_total']}\n")
                f.write(f"    UP/DOWN ground truth: {bench_ud}\n")
                f.write(f"    NS ground truth: {bench_ns} (不参与ESR)\n")
                f.write(f"  Evaluable单元数: {bench_stat['n_evaluable']}\n")
                f.write(f"  Evaluable比例: {bench_stat['evaluable_rate']:.2%}\n")
                if not np.isnan(bench_stat.get('esr_median', np.nan)):
                    f.write(f"  ESR中位数: {bench_stat['esr_median']:.4f}\n")
                    f.write(f"  Test Cases: {bench_stat.get('n_test_cases', 0)}\n")
        f.write("\n")

        # 算法说明
        f.write("=" * 80 + "\n")
        f.write("算法说明\n")
        f.write("=" * 80 + "\n")
        f.write("relation字段定义（test_case.json）:\n")
        f.write("  - UP/DOWN: 基因在药物扰动下确实有方向性变化\n")
        f.write("  - NS:      基因在药物扰动下确实无显著表达变化\n\n")
        f.write("ESR Evaluable条件（三重要求）:\n")
        f.write(f"  1. PCS=1.0 (预测与ground truth一致)\n")
        f.write(f"  2. relation=UP/DOWN (NS基因无有意义的效应量可恢复, 不参与ESR)\n")
        f.write(f"  3. |delta_true| > {tau} (真实效应量足够大, 可计算有意义的ESR)\n\n")

        f.write("ESR计算:\n")
        f.write("  - ESR = delta_pred / delta_true\n")
        f.write("  - ESR=1: 完美恢复\n")
        f.write("  - ESR<1: 低估效应量\n")
        f.write("  - ESR>1: 高估效应量\n\n")

        f.write("层级聚合:\n")
        f.write("  1. Gene-Dose层: 每个(gene, dose)单元独立计算ESR\n")
        f.write("  2. Test Case层: 取中位数\n")
        f.write("  3. Benchmark层: 取中位数\n")
        f.write("  4. Dataset层: 取中位数\n\n")

        f.write(f"复合得分 (λ={lambda_penalty}):\n")
        f.write(f"  - Score_m = -|median_ESR_m - 1| - λ × IQR_m\n")
        f.write(f"  - 惩罚偏离1和波动性\n")
        f.write(f"  - 分数越高越好（最大值=0）\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("详细结果文件\n")
        f.write("=" * 80 + "\n")
        f.write(f"详细ESR结果: {all_csv}\n")
        f.write(f"Dataset汇总: {dataset_csv}\n")
        f.write(f"Benchmark统计: {benchmark_csv}\n")
    
    print(f"\nESR综合总结已保存到: {summary_file}")
    
    print("\n" + "=" * 80)
    print("全数据集ESR评估完成！")
    print("=" * 80)
    
    return all_esr_results, dataset_stats


def main():
    parser = argparse.ArgumentParser(
        description='运行ESR (Effect Size Recovery) 评估 - Dataset模式'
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
        help='Test case配置文件路径'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='mfs/eval_results',
        help='输出目录'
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
    
    parser.add_argument(
        '--tau',
        type=float,
        default=0.5,
        help='最小效应量阈值（默认: 0.5）'
    )
    
    parser.add_argument(
        '--lambda_penalty',
        type=float,
        default=0.5,
        help='IQR惩罚系数（默认: 0.5）'
    )
    
    args = parser.parse_args()
    
    # 运行整个数据集评估
    run_all_benchmarks_esr(
        test_case_file=args.test_case_file,
        base_data_dir=args.base_data_dir,
        base_pred_dir=args.base_pred_dir,
        output_dir=args.output_dir,
        k_pseudo=args.k_pseudo,
        B_bootstrap=args.B_bootstrap,
        sample_col=args.sample_col,
        tau=args.tau,
        lambda_penalty=args.lambda_penalty
    )


if __name__ == '__main__':
    main()
