#!/usr/bin/env python
"""
Effect Size Recovery (ESR) Calculator
基于 ESRB v1.3 技术规范实现

核心功能：
1. 计算ESR (Effect Size Recovery) - 效应量恢复率
2. 仅对满足条件的evaluable units计算: PCS=1 且 relation=UP/DOWN 且 |delta_true| > τ
   (NS ground truth单元无有意义的效应量可恢复, 不在ESR评估范围内)
3. 计算中位数ESR和IQR (四分位距)
4. 计算复合得分: Score_m = -|median(ESR) - 1| - λ · IQR
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class ESRResult:
    """单个基因-剂量对的ESR结果"""
    benchmark_id: str
    test_id: str
    gene: str
    treatment_group: str
    delta_pred: float  # Hedges' g (预测)
    delta_true: float  # Hedges' g (真实)
    pcs_value: float   # PCS值 (1.0, 0.0, or np.nan)
    is_confident: bool
    expected_direction: str  # ground truth direction: 'up', 'down', or 'ns'
    is_evaluable: bool  # 是否是ESR evaluable unit
    esr_value: Optional[float] = None  # ESR = delta_pred / delta_true


class ESRCalculator:
    """
    Effect Size Recovery (ESR) 计算器
    
    按照ESRB v1.3 Section 4.3.1.2的规范实现
    """
    
    def __init__(
        self,
        tau: float = 0.2,  # 最小效应量阈值
        lambda_penalty: float = 0.5  # IQR惩罚系数
    ):
        """
        参数:
            tau: 最小效应量阈值，|delta_true| > tau 才计算ESR（默认0.2）
            lambda_penalty: IQR惩罚系数，用于复合得分计算（默认0.5）
        """
        self.tau = tau
        self.lambda_penalty = lambda_penalty
    
    def compute_esr_from_pcs_results(
        self,
        pcs_results: List
    ) -> List[ESRResult]:
        """
        从PCS结果计算ESR

        参数:
            pcs_results: PCSResult对象列表（来自pcs_calculator.py）

        返回:
            ESRResult对象列表

        Evaluable条件:
            1. PCS=1.0 (预测方向正确, 与ground truth一致)
            2. ground truth relation=UP/DOWN (NS基因无有意义的效应量可恢复)
            3. |delta_true| > tau (真实效应量足够大, 可计算有意义的ESR)
        """
        esr_results = []

        for pcs_res in pcs_results:
            # 获取ground truth方向
            expected_dir = getattr(pcs_res, 'expected_direction', 'up')

            # 检查是否是ESR evaluable unit
            # 条件: PCS=1 且 relation=UP/DOWN (非NS) 且 |delta_true| > tau
            is_evaluable = False
            esr_value = None

            if (pcs_res.pcs_value == 1.0 and
                expected_dir in ('up', 'down') and  # NS基因无效应量可恢复
                pcs_res.delta_true is not None and
                not np.isnan(pcs_res.delta_true) and
                abs(pcs_res.delta_true) > self.tau):

                is_evaluable = True

                # 计算ESR = delta_pred / delta_true
                if pcs_res.delta_true != 0:
                    esr_value = pcs_res.delta_pred / pcs_res.delta_true
                else:
                    esr_value = np.nan

            # 创建ESR结果
            esr_result = ESRResult(
                benchmark_id=pcs_res.benchmark_id,
                test_id=pcs_res.test_id,
                gene=pcs_res.gene,
                treatment_group=pcs_res.treatment_group,
                delta_pred=pcs_res.delta_pred,
                delta_true=pcs_res.delta_true if pcs_res.delta_true is not None else np.nan,
                pcs_value=pcs_res.pcs_value,
                is_confident=pcs_res.is_confident,
                expected_direction=expected_dir,
                is_evaluable=is_evaluable,
                esr_value=esr_value
            )

            esr_results.append(esr_result)

        return esr_results
    
    def aggregate_esr_results_hierarchical(
        self,
        esr_results: List[ESRResult]
    ) -> Dict:
        """
        层级聚合ESR结果（正确实现）
        
        层级顺序：gene-dose → test_case → benchmark → model
        
        参数:
            esr_results: ESRResult对象列表
            
        返回:
            模型层面的汇总统计字典
        """
        # Step 1: 筛选evaluable units (gene, dose)
        evaluable_results = [r for r in esr_results if r.is_evaluable and r.esr_value is not None and not np.isnan(r.esr_value)]
        
        if len(evaluable_results) == 0:
            return {
                'n_total': len(esr_results),
                'n_evaluable': 0,
                'n_test_cases': 0,
                'n_benchmarks': 0,
                'evaluable_rate': 0.0,
                'esr_median': np.nan,
                'esr_q1': np.nan,
                'esr_q3': np.nan,
                'esr_iqr': np.nan,
                'composite_score': np.nan
            }
        
        # Step 2: Test case层聚合
        # 对每个(benchmark_id, test_id)组合，计算median
        test_case_groups = {}
        for r in evaluable_results:
            key = (r.benchmark_id, r.test_id)
            if key not in test_case_groups:
                test_case_groups[key] = []
            test_case_groups[key].append(r.esr_value)
        
        # 计算每个test case的中位数 ESR_i
        test_case_medians = {}  # {(benchmark_id, test_id): ESR_i}
        for key, esr_values in test_case_groups.items():
            if len(esr_values) > 0:
                test_case_medians[key] = np.median(esr_values)
        
        if len(test_case_medians) == 0:
            return {
                'n_total': len(esr_results),
                'n_evaluable': len(evaluable_results),
                'n_test_cases': 0,
                'n_benchmarks': 0,
                'evaluable_rate': len(evaluable_results) / len(esr_results),
                'esr_median': np.nan,
                'esr_q1': np.nan,
                'esr_q3': np.nan,
                'esr_iqr': np.nan,
                'composite_score': np.nan
            }
        
        # Step 3: Benchmark层聚合
        # 对每个benchmark，计算其所有test case的median
        benchmark_groups = {}
        for (benchmark_id, test_id), esr_i in test_case_medians.items():
            if benchmark_id not in benchmark_groups:
                benchmark_groups[benchmark_id] = []
            benchmark_groups[benchmark_id].append(esr_i)
        
        # 计算每个benchmark的中位数 ESR_b
        benchmark_medians = []  # [ESR_b]
        for benchmark_id, esr_i_list in benchmark_groups.items():
            if len(esr_i_list) > 0:
                esr_b = np.median(esr_i_list)
                benchmark_medians.append(esr_b)
        
        if len(benchmark_medians) == 0:
            return {
                'n_total': len(esr_results),
                'n_evaluable': len(evaluable_results),
                'n_test_cases': len(test_case_medians),
                'n_benchmarks': 0,
                'evaluable_rate': len(evaluable_results) / len(esr_results),
                'esr_median': np.nan,
                'esr_q1': np.nan,
                'esr_q3': np.nan,
                'esr_iqr': np.nan,
                'composite_score': np.nan
            }
        
        # Step 4: 模型整体ESR
        # 对所有benchmark的median再取median
        median_esr_m = np.median(benchmark_medians)
        
        # Step 5: 稳定性（IQR）计算
        # 基于{ESR_b}计算
        q1 = np.percentile(benchmark_medians, 25)
        q3 = np.percentile(benchmark_medians, 75)
        iqr_m = q3 - q1
        
        # Step 6: 最终评分函数
        # Score_m = -|median_ESR_m - 1| - λ × IQR_m
        composite_score = -abs(median_esr_m - 1.0) - self.lambda_penalty * iqr_m
        
        return {
            'n_total': len(esr_results),
            'n_evaluable': len(evaluable_results),
            'n_test_cases': len(test_case_medians),
            'n_benchmarks': len(benchmark_medians),
            'evaluable_rate': len(evaluable_results) / len(esr_results),
            'esr_median': median_esr_m,
            'esr_q1': q1,
            'esr_q3': q3,
            'esr_iqr': iqr_m,
            'composite_score': composite_score
        }
    
    def compute_benchmark_esr(
        self,
        esr_results: List[ESRResult]
    ) -> Dict[str, Dict]:
        """
        按benchmark计算ESR（使用正确的层级聚合）
        
        参数:
            esr_results: ESRResult对象列表
            
        返回:
            字典，键为benchmark_id，值为汇总统计字典
        """
        benchmark_results = {}
        
        # 按benchmark_id分组
        benchmark_groups = {}
        for r in esr_results:
            if r.benchmark_id not in benchmark_groups:
                benchmark_groups[r.benchmark_id] = []
            benchmark_groups[r.benchmark_id].append(r)
        
        # 对每个benchmark分别计算
        for benchmark_id, results in benchmark_groups.items():
            # 筛选evaluable units
            evaluable_results = [r for r in results if r.is_evaluable and r.esr_value is not None and not np.isnan(r.esr_value)]
            
            if len(evaluable_results) == 0:
                benchmark_results[benchmark_id] = {
                    'benchmark_id': benchmark_id,
                    'n_total': len(results),
                    'n_evaluable': 0,
                    'n_test_cases': 0,
                    'evaluable_rate': 0.0,
                    'esr_median': np.nan
                }
                continue
            
            # Step 2: Test case层聚合
            test_case_groups = {}
            for r in evaluable_results:
                if r.test_id not in test_case_groups:
                    test_case_groups[r.test_id] = []
                test_case_groups[r.test_id].append(r.esr_value)
            
            # 计算每个test case的中位数
            test_case_medians = []
            for test_id, esr_values in test_case_groups.items():
                if len(esr_values) > 0:
                    test_case_medians.append(np.median(esr_values))
            
            # Step 3: Benchmark的ESR = median of test case medians
            if len(test_case_medians) > 0:
                esr_b = np.median(test_case_medians)
            else:
                esr_b = np.nan
            
            benchmark_results[benchmark_id] = {
                'benchmark_id': benchmark_id,
                'n_total': len(results),
                'n_evaluable': len(evaluable_results),
                'n_test_cases': len(test_case_medians),
                'evaluable_rate': len(evaluable_results) / len(results) if len(results) > 0 else 0.0,
                'esr_median': esr_b
            }
        
        return benchmark_results


def esr_results_to_dataframe(results: List[ESRResult]) -> pd.DataFrame:
    """将ESR结果转换为DataFrame"""
    data = []
    for r in results:
        data.append({
            'benchmark_id': r.benchmark_id,
            'test_id': r.test_id,
            'gene': r.gene,
            'treatment_group': r.treatment_group,
            'expected_direction': r.expected_direction,
            'delta_pred': r.delta_pred,
            'delta_true': r.delta_true,
            'pcs_value': r.pcs_value,
            'is_confident': r.is_confident,
            'is_evaluable': r.is_evaluable,
            'esr_value': r.esr_value
        })

    return pd.DataFrame(data)
