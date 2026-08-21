#!/usr/bin/env python
"""
PCS层级聚合模块
实现四层层级结构：gene-dose → test_case → benchmark → dataset

PCS判定规则（所有预测均可评估，PCS始终为二值1.0/0.0）：
- NS ground truth  → CI跨零 → PCS=1.0; CI不跨零 → PCS=0.0
- UP/DOWN ground truth → CI不跨零且方向一致 → PCS=1.0; 否则 → PCS=0.0

层级聚合规则：
- Test case-level: 严格通过制（所有可评估单元PCS=1.0方为通过）
- Benchmark-level: 加权平均（权重 = 可评估单元数）
- Dataset-level: 中位数聚合
"""

import numpy as np
import pandas as pd
from typing import List, Dict
from dataclasses import dataclass


@dataclass
class PCSTestCaseResult:
    """Test case级别的PCS结果"""
    benchmark_id: str
    test_id: str
    pcs_case: float  # 1.0, 0.0, or NaN
    is_valid_case: bool
    invalid_reason: str
    n_total_gene_dose_units: int       # 该test case下的总原子单元数
    n_confident_units: int             # CI不跨零的单元数 (is_confident=True, 描述性统计)
    n_correct_units: int               # PCS=1.0的单元数
    n_incorrect_units: int             # PCS=0.0的单元数
    confident_rate: float              # n_confident / n_total (描述性统计)
    case_weight: int                   # = 可评估单元总数 (排除NaN)


@dataclass
class PCSBenchmarkResult:
    """Benchmark级别的PCS结果"""
    benchmark_id: str
    pcs_benchmark: float  # 加权平均
    n_total_cases: int
    n_valid_cases: int
    sum_case_weights: int
    benchmark_confident_rate_median: float
    benchmark_confident_rate_q1: float
    benchmark_confident_rate_q3: float
    is_valid_benchmark: bool


@dataclass
class PCSDatasetSummary:
    """Dataset级别的PCS汇总"""
    pcs_dataset: float  # benchmark PCS的中位数
    pcs_dataset_weighted: float  # benchmark PCS的加权平均（新增）
    cr_dataset: float  # confident rate的中位数
    q1_dataset: float
    q3_dataset: float
    iqr_dataset: float
    n_total_benchmarks: int
    n_valid_benchmarks: int
    n_total_cases: int
    n_valid_cases: int
    n_total_atomic_units: int
    n_confident_atomic_units: int


class PCSHierarchicalAggregator:
    """
    PCS层级聚合器
    
    实现四层层级：
    1. gene-dose (原子层) - 由pcs_calculator计算
    2. test case (严格通过制)
    3. benchmark (加权平均)
    4. dataset (中位数)
    """
    
    @staticmethod
    def compute_test_case_level(
        atomic_results: List,
        benchmark_id: str,
        test_id: str
    ) -> PCSTestCaseResult:
        """
        计算test case-level PCS（严格通过制）

        规则（所有预测均可评估，PCS始终为二值）：
        - 所有可评估单元PCS都=1.0 → test case通过 (PCS=1.0)
        - 至少一个可评估单元PCS=0.0 → test case失败 (PCS=0.0)
        - 若没有可评估单元（均为NaN，数据不足等）→ 不参与后续统计

        参数:
            atomic_results: 该test case下的所有gene-dose结果列表
            benchmark_id: benchmark ID
            test_id: test case ID

        返回:
            PCSTestCaseResult对象
        """
        n_total = len(atomic_results)

        # 筛选可评估单元（排除因数据不足等原因导致pcs_value=NaN的单元）
        evaluable_units = [r for r in atomic_results if not np.isnan(r.pcs_value)]
        n_evaluable = len(evaluable_units)

        if n_evaluable == 0:
            # 没有可评估单元，test case不参与后续统计
            return PCSTestCaseResult(
                benchmark_id=benchmark_id,
                test_id=test_id,
                pcs_case=np.nan,
                is_valid_case=False,
                invalid_reason="No evaluable gene-dose units",
                n_total_gene_dose_units=n_total,
                n_confident_units=0,
                n_correct_units=0,
                n_incorrect_units=0,
                confident_rate=0.0,
                case_weight=0
            )

        # 统计正确和错误的可评估单元
        n_correct = sum(1 for r in evaluable_units if r.pcs_value == 1.0)
        n_incorrect = sum(1 for r in evaluable_units if r.pcs_value == 0.0)

        # CI不跨零的单元数 (is_confident=True, 描述性统计)
        n_confident = sum(1 for r in evaluable_units if r.is_confident)

        # 严格通过制：所有可评估单元都必须正确
        if n_correct == n_evaluable:
            pcs_case = 1.0
        else:
            pcs_case = 0.0

        confident_rate = n_confident / n_total if n_total > 0 else 0.0

        return PCSTestCaseResult(
            benchmark_id=benchmark_id,
            test_id=test_id,
            pcs_case=pcs_case,
            is_valid_case=True,
            invalid_reason="",
            n_total_gene_dose_units=n_total,
            n_confident_units=n_confident,
            n_correct_units=n_correct,
            n_incorrect_units=n_incorrect,
            confident_rate=confident_rate,
            case_weight=n_evaluable  # 权重 = 可评估单元总数
        )
    
    @staticmethod
    def compute_benchmark_level(
        test_case_results: List[PCSTestCaseResult],
        benchmark_id: str
    ) -> PCSBenchmarkResult:
        """
        Step 7: 计算benchmark-level PCS（加权平均）
        
        权重定义：w_i = n_confident_units
        PCS_b = sum(w_i * PCS_i) / sum(w_i)
        
        参数:
            test_case_results: 该benchmark下的所有test case结果列表
            benchmark_id: benchmark ID
            
        返回:
            PCSBenchmarkResult对象
        """
        n_total_cases = len(test_case_results)
        
        # 筛选valid test cases
        valid_cases = [r for r in test_case_results if r.is_valid_case]
        n_valid_cases = len(valid_cases)
        
        if n_valid_cases == 0:
            return PCSBenchmarkResult(
                benchmark_id=benchmark_id,
                pcs_benchmark=np.nan,
                n_total_cases=n_total_cases,
                n_valid_cases=0,
                sum_case_weights=0,
                benchmark_confident_rate_median=np.nan,
                benchmark_confident_rate_q1=np.nan,
                benchmark_confident_rate_q3=np.nan,
                is_valid_benchmark=False
            )
        
        # 计算加权平均PCS
        weights = np.array([r.case_weight for r in valid_cases])
        pcs_values = np.array([r.pcs_case for r in valid_cases])
        
        sum_weights = np.sum(weights)
        if sum_weights > 0:
            pcs_benchmark = np.sum(weights * pcs_values) / sum_weights
        else:
            pcs_benchmark = np.nan
        
        # 计算confident rate统计
        confident_rates = [r.confident_rate for r in valid_cases]
        cr_median = np.median(confident_rates)
        cr_q1 = np.percentile(confident_rates, 25)
        cr_q3 = np.percentile(confident_rates, 75)
        
        return PCSBenchmarkResult(
            benchmark_id=benchmark_id,
            pcs_benchmark=pcs_benchmark,
            n_total_cases=n_total_cases,
            n_valid_cases=n_valid_cases,
            sum_case_weights=int(sum_weights),
            benchmark_confident_rate_median=cr_median,
            benchmark_confident_rate_q1=cr_q1,
            benchmark_confident_rate_q3=cr_q3,
            is_valid_benchmark=True
        )
    
    @staticmethod
    def compute_dataset_level(
        benchmark_results: List[PCSBenchmarkResult],
        all_test_case_results: List[PCSTestCaseResult],
        all_atomic_results: List
    ) -> PCSDatasetSummary:
        """
        计算dataset-level PCS（中位数）

        PCS_dataset = median({PCS_b})

        参数:
            benchmark_results: 所有benchmark结果列表
            all_test_case_results: 所有test case结果列表
            all_atomic_results: 所有gene-dose原子结果列表

        返回:
            PCSDatasetSummary对象
        """
        n_total_benchmarks = len(benchmark_results)
        
        # 筛选valid benchmarks
        valid_benchmarks = [r for r in benchmark_results if r.is_valid_benchmark]
        n_valid_benchmarks = len(valid_benchmarks)
        
        if n_valid_benchmarks == 0:
            return PCSDatasetSummary(
                pcs_dataset=np.nan,
                pcs_dataset_weighted=np.nan,
                cr_dataset=np.nan,
                q1_dataset=np.nan,
                q3_dataset=np.nan,
                iqr_dataset=np.nan,
                n_total_benchmarks=n_total_benchmarks,
                n_valid_benchmarks=0,
                n_total_cases=len(all_test_case_results),
                n_valid_cases=0,
                n_total_atomic_units=len(all_atomic_results),
                n_confident_atomic_units=0
            )
        
        # 计算benchmark PCS的中位数
        pcs_b_values = [r.pcs_benchmark for r in valid_benchmarks]
        pcs_dataset = np.median(pcs_b_values)
        q1_dataset = np.percentile(pcs_b_values, 25)
        q3_dataset = np.percentile(pcs_b_values, 75)
        iqr_dataset = q3_dataset - q1_dataset
        
        # 计算benchmark PCS的加权平均（新增）
        # 权重 = sum_case_weights (即该benchmark下所有test case的confident单元数总和)
        weights_b = np.array([r.sum_case_weights for r in valid_benchmarks])
        pcs_b_array = np.array([r.pcs_benchmark for r in valid_benchmarks])
        
        sum_weights_b = np.sum(weights_b)
        if sum_weights_b > 0:
            pcs_dataset_weighted = np.sum(weights_b * pcs_b_array) / sum_weights_b
        else:
            pcs_dataset_weighted = np.nan
        
        # 计算confident rate的中位数
        cr_b_values = [r.benchmark_confident_rate_median for r in valid_benchmarks]
        cr_dataset = np.median(cr_b_values)
        
        # 统计所有层级的数量
        n_valid_cases = sum(1 for r in all_test_case_results if r.is_valid_case)
        # 可评估原子单元数（排除pcs_value=NaN的单元，如数据不足无法计算）
        n_confident_atomic_units = sum(1 for r in all_atomic_results if not np.isnan(r.pcs_value))
        
        return PCSDatasetSummary(
            pcs_dataset=pcs_dataset,
            pcs_dataset_weighted=pcs_dataset_weighted,
            cr_dataset=cr_dataset,
            q1_dataset=q1_dataset,
            q3_dataset=q3_dataset,
            iqr_dataset=iqr_dataset,
            n_total_benchmarks=n_total_benchmarks,
            n_valid_benchmarks=n_valid_benchmarks,
            n_total_cases=len(all_test_case_results),
            n_valid_cases=n_valid_cases,
            n_total_atomic_units=len(all_atomic_results),
            n_confident_atomic_units=n_confident_atomic_units
        )


def test_case_results_to_dataframe(results: List[PCSTestCaseResult]) -> pd.DataFrame:
    """将test case结果转换为DataFrame"""
    data = []
    for r in results:
        data.append({
            'benchmark_id': r.benchmark_id,
            'test_id': r.test_id,
            'pcs_case': r.pcs_case,
            'is_valid_case': r.is_valid_case,
            'invalid_reason': r.invalid_reason,
            'n_total_gene_dose_units': r.n_total_gene_dose_units,
            'n_confident_units': r.n_confident_units,
            'n_correct_units': r.n_correct_units,
            'n_incorrect_units': r.n_incorrect_units,
            'confident_rate': r.confident_rate,
            'case_weight': r.case_weight
        })
    return pd.DataFrame(data)


def benchmark_results_to_dataframe(results: List[PCSBenchmarkResult]) -> pd.DataFrame:
    """将benchmark结果转换为DataFrame"""
    data = []
    for r in results:
        data.append({
            'benchmark_id': r.benchmark_id,
            'pcs_benchmark': r.pcs_benchmark,
            'n_total_cases': r.n_total_cases,
            'n_valid_cases': r.n_valid_cases,
            'sum_case_weights': r.sum_case_weights,
            'benchmark_confident_rate_median': r.benchmark_confident_rate_median,
            'benchmark_confident_rate_q1': r.benchmark_confident_rate_q1,
            'benchmark_confident_rate_q3': r.benchmark_confident_rate_q3,
            'is_valid_benchmark': r.is_valid_benchmark
        })
    return pd.DataFrame(data)


def dataset_summary_to_dict(summary: PCSDatasetSummary) -> Dict:
    """将dataset摘要转换为字典"""
    return {
        'pcs_dataset': summary.pcs_dataset,
        'pcs_dataset_weighted': summary.pcs_dataset_weighted,
        'cr_dataset': summary.cr_dataset,
        'q1_dataset': summary.q1_dataset,
        'q3_dataset': summary.q3_dataset,
        'iqr_dataset': summary.iqr_dataset,
        'n_total_benchmarks': summary.n_total_benchmarks,
        'n_valid_benchmarks': summary.n_valid_benchmarks,
        'n_total_cases': summary.n_total_cases,
        'n_valid_cases': summary.n_valid_cases,
        'n_total_atomic_units': summary.n_total_atomic_units,
        'n_confident_atomic_units': summary.n_confident_atomic_units
    }
