#!/usr/bin/env python
"""
Mechanism Specificity Score (MSS) Calculator
支持 UP/DOWN/NS relation 类型

基于原 mfs/mss_calculator.py 修改，适配 mfs_v1 框架：
  - 逐 (gene, condition) unit 计算 Hedges' g 效应量
  - relation=NS 的 test case 跳过（无特异性目标效应可检测）
  - 使用 robust z-score (median + MAD) 衡量相对于随机基因集的特异性

层级架构:
  gene-condition unit → test_case → benchmark → dataset
"""

import numpy as np
import pandas as pd
import anndata as ad
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import warnings
import sys
import os

# 复用 pseudobulk 和 Hedges' g 计算器
sys.path.insert(0, os.path.dirname(__file__))
from pcs_calculator import PseudoBulkAggregator, HedgesGCalculator


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class GeneEffectUnit:
    """单个 (gene, condition) unit 的效应量 (Layer A)"""
    benchmark_id: str
    test_id: str
    gene: str
    condition: str
    condition_type: str
    relation: str           # UP / DOWN / NS (来自 test_case)
    is_target: bool         # 是否属于该 test case 的 target_genes
    delta_pred: float = np.nan
    abs_delta_pred: float = np.nan
    is_valid: bool = True
    invalid_reason: str = ""


@dataclass
class MSSResult:
    """单个 test case 的 MSS 结果 (Layer B)"""
    benchmark_id: str
    test_id: str
    relation: str                       # UP / DOWN / NS
    mss_value: float = np.nan           # robust z-score
    target_effect: float = np.nan       # mean |delta| for target gene-condition units
    null_median: float = np.nan         # median of null distribution
    null_mad: float = np.nan            # MAD of null distribution
    n_target_genes_input: int = 0
    n_target_units: int = 0             # total target gene-condition units
    n_target_units_valid: int = 0       # valid target gene-condition units
    n_available_units: int = 0          # gene-condition units for null sampling
    is_skipped_ns: bool = False         # skipped due to NS relation
    is_valid: bool = False
    invalid_reason: str = ""


@dataclass
class BenchmarkMSSResult:
    """单个 benchmark 的 MSS 汇总 (Layer C)"""
    benchmark_id: str
    mss_benchmark: float = np.nan       # median of valid test-case MSS
    q1: float = np.nan
    q3: float = np.nan
    iqr: float = np.nan
    n_total_cases: int = 0
    n_valid_cases: int = 0
    n_skipped_ns: int = 0               # NS test cases skipped


@dataclass
class DatasetMSSSummary:
    """整个 dataset 的 MSS 汇总 (Layer D)"""
    mss_dataset: float = np.nan
    q1_dataset: float = np.nan
    q3_dataset: float = np.nan
    iqr_dataset: float = np.nan
    n_total_benchmarks: int = 0
    n_valid_benchmarks: int = 0
    n_total_test_cases: int = 0
    n_valid_test_cases: int = 0
    n_skipped_ns_test_cases: int = 0
    n_total_units: int = 0
    n_valid_units: int = 0
    n_up_units: int = 0
    n_down_units: int = 0
    n_ns_units: int = 0


# ---------------------------------------------------------------------------
# Main Calculator
# ---------------------------------------------------------------------------

class MSSCalculator:
    """
    Mechanism Specificity Score (MSS) 计算器

    测度目标基因集的预测效应相对于随机基因集背景的特异性。

    MSS = (target_effect - null_median) / null_mad

    其中:
      target_effect = mean(|delta_pred|) across all target gene-condition units
      null_median   = median of null distribution (B_null size-matched random samples)
      null_mad      = median absolute deviation of null distribution

    参数:
        k_pseudo: pseudo-replicates 数量 (默认20)
        min_cells_per_group: 每个 pseudobulk 组的最小细胞数 (默认30)
        B_null: null distribution 采样次数 (默认1000)
        random_seed: 随机种子 (默认42)
        min_target_units: 最小 target gene-condition unit 数 (默认3)
    """

    def __init__(
        self,
        k_pseudo: int = 20,
        min_cells_per_group: int = 30,
        B_null: int = 1000,
        random_seed: int = 42,
        min_target_units: int = 3,
    ):
        self.aggregator = PseudoBulkAggregator(
            k_pseudo=k_pseudo, min_cells_per_group=min_cells_per_group
        )
        self.B_null = B_null
        self.random_seed = random_seed
        self.min_target_units = min_target_units
        self._rng = np.random.RandomState(random_seed)

    # ------------------------------------------------------------------
    # Compute per-condition gene effects
    # ------------------------------------------------------------------

    def compute_unit_effects(
        self,
        adata_pred: ad.AnnData,
        adata_ctrl: ad.AnnData,
        benchmark_id: str,
        test_id: str,
        condition: str,
        condition_type: str,
        relation: str,
        target_genes: List[str],
        cell_type: Optional[str] = None,
        sample_col: Optional[str] = None,
    ) -> List[GeneEffectUnit]:
        """
        对单个 condition，计算所有共同基因的 Hedges' g 效应量

        Returns:
            GeneEffectUnit 列表 — target genes 标记 is_target=True，其余为 False
        """
        units = []

        # Pseudobulk
        try:
            pb_pred = self.aggregator.aggregate(adata_pred, cell_type, sample_col=None)
            pb_ctrl = self.aggregator.aggregate(adata_ctrl, cell_type, sample_col=None)
        except Exception as e:
            # 对每个 target gene 创建一个 invalid unit
            for gene in target_genes:
                units.append(GeneEffectUnit(
                    benchmark_id=benchmark_id, test_id=test_id,
                    gene=gene, condition=condition,
                    condition_type=condition_type, relation=relation,
                    is_target=True, is_valid=False,
                    invalid_reason=f"Pseudobulk failed: {e}",
                ))
            return units

        # 共同基因
        pred_genes = set(adata_pred.var_names)
        ctrl_genes = set(adata_ctrl.var_names)
        common_genes = list(pred_genes & ctrl_genes)

        # target genes 中在 common 里的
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

    # ------------------------------------------------------------------
    # Compute MSS for a single test case
    # ------------------------------------------------------------------

    def compute_mss_from_units(
        self,
        all_gene_units: List[GeneEffectUnit],
    ) -> MSSResult:
        """
        从 gene-condition units 计算 test-case 级别 MSS

        参数:
            all_gene_units: 一个 test case 下所有 (gene, condition) units
                            (跨多个 conditions, 包含 target 和 non-target)
        """
        if not all_gene_units:
            return MSSResult(
                benchmark_id="", test_id="", relation="",
                is_valid=False, invalid_reason="No units",
            )

        bid = all_gene_units[0].benchmark_id
        tid = all_gene_units[0].test_id
        relation = all_gene_units[0].relation
        n_target_genes_input = len(set(u.gene for u in all_gene_units if u.is_target))

        # ---- NS check ----
        if relation == 'NS':
            return MSSResult(
                benchmark_id=bid, test_id=tid, relation=relation,
                n_target_genes_input=n_target_genes_input,
                is_skipped_ns=True, is_valid=False,
                invalid_reason="NS relation: no target perturbation specificity to measure",
            )

        # ---- Filter valid units ----
        valid_units = [u for u in all_gene_units if u.is_valid and not np.isnan(u.abs_delta_pred)]
        target_valid = [u for u in valid_units if u.is_target]
        n_target_units_valid = len(target_valid)

        if n_target_units_valid < self.min_target_units:
            return MSSResult(
                benchmark_id=bid, test_id=tid, relation=relation,
                n_target_genes_input=n_target_genes_input,
                n_target_units=n_target_units_valid,
                n_target_units_valid=n_target_units_valid,
                n_available_units=len(valid_units),
                is_valid=False,
                invalid_reason=f"Insufficient valid target units: {n_target_units_valid} < {self.min_target_units}",
            )

        # ---- Target effect: mean(|delta|) across all target units ----
        target_deltas = [u.abs_delta_pred for u in target_valid]
        target_effect = np.mean(target_deltas)

        # ---- Null distribution ----
        # 从所有 valid non-target units 中采样
        background_units = [u for u in valid_units if not u.is_target]

        if len(background_units) < n_target_units_valid:
            return MSSResult(
                benchmark_id=bid, test_id=tid, relation=relation,
                target_effect=target_effect,
                n_target_genes_input=n_target_genes_input,
                n_target_units=sum(1 for u in all_gene_units if u.is_target),
                n_target_units_valid=n_target_units_valid,
                n_available_units=len(valid_units),
                is_valid=False,
                invalid_reason=f"Insufficient background units: {len(background_units)} < {n_target_units_valid}",
            )

        null_effects = []
        bg_abs_deltas = [u.abs_delta_pred for u in background_units]

        for _ in range(self.B_null):
            sampled_indices = self._rng.choice(
                len(bg_abs_deltas), size=n_target_units_valid, replace=False
            )
            null_effect = np.mean([bg_abs_deltas[i] for i in sampled_indices])
            null_effects.append(null_effect)

        null_effects = np.array(null_effects)

        # ---- Robust z-score ----
        null_median = np.median(null_effects)
        null_mad = np.median(np.abs(null_effects - null_median))

        if null_mad == 0:
            if target_effect > null_median:
                return MSSResult(
                    benchmark_id=bid, test_id=tid, relation=relation,
                    target_effect=target_effect,
                    null_median=null_median, null_mad=null_mad,
                    n_target_genes_input=n_target_genes_input,
                    n_target_units=sum(1 for u in all_gene_units if u.is_target),
                    n_target_units_valid=n_target_units_valid,
                    n_available_units=len(valid_units),
                    is_valid=False,
                    invalid_reason="zero_mad_null (target > null but MAD=0)",
                )
            else:
                mss_value = 0.0
        else:
            mss_value = (target_effect - null_median) / null_mad

        return MSSResult(
            benchmark_id=bid, test_id=tid, relation=relation,
            mss_value=mss_value,
            target_effect=target_effect,
            null_median=null_median, null_mad=null_mad,
            n_target_genes_input=n_target_genes_input,
            n_target_units=sum(1 for u in all_gene_units if u.is_target),
            n_target_units_valid=n_target_units_valid,
            n_available_units=len(valid_units),
            is_valid=True, invalid_reason="",
        )

    # ------------------------------------------------------------------
    # Hierarchical aggregation
    # ------------------------------------------------------------------

    def aggregate_to_benchmark_level(
        self,
        mss_results: List[MSSResult],
    ) -> Dict[str, BenchmarkMSSResult]:
        """
        benchmark 层聚合: median of valid test-case MSS
        """
        groups: Dict[str, List[MSSResult]] = {}
        for r in mss_results:
            groups.setdefault(r.benchmark_id, []).append(r)

        benchmark_results = {}
        for bid, results in groups.items():
            n_total = len(results)
            n_skipped_ns = sum(1 for r in results if r.is_skipped_ns)
            valid = [r for r in results if r.is_valid and not np.isnan(r.mss_value)]
            n_valid = len(valid)

            if n_valid == 0:
                benchmark_results[bid] = BenchmarkMSSResult(
                    benchmark_id=bid, n_total_cases=n_total,
                    n_valid_cases=0, n_skipped_ns=n_skipped_ns,
                )
                continue

            values = [r.mss_value for r in valid]
            benchmark_results[bid] = BenchmarkMSSResult(
                benchmark_id=bid,
                mss_benchmark=np.median(values),
                q1=np.percentile(values, 25),
                q3=np.percentile(values, 75),
                iqr=np.percentile(values, 75) - np.percentile(values, 25),
                n_total_cases=n_total,
                n_valid_cases=n_valid,
                n_skipped_ns=n_skipped_ns,
            )

        return benchmark_results

    def aggregate_to_dataset_level(
        self,
        benchmark_results: Dict[str, BenchmarkMSSResult],
        mss_results: Optional[List[MSSResult]] = None,
    ) -> DatasetMSSSummary:
        """
        dataset 层聚合: median of valid benchmark MSS
        """
        n_total = len(benchmark_results)
        valid_b = [b for b in benchmark_results.values() if not np.isnan(b.mss_benchmark)]
        n_valid = len(valid_b)

        summary = DatasetMSSSummary(
            n_total_benchmarks=n_total,
            n_valid_benchmarks=n_valid,
        )

        if mss_results:
            summary.n_total_test_cases = len(mss_results)
            summary.n_valid_test_cases = sum(1 for r in mss_results if r.is_valid)
            summary.n_skipped_ns_test_cases = sum(1 for r in mss_results if r.is_skipped_ns)

        if n_valid > 0:
            values = [b.mss_benchmark for b in valid_b]
            summary.mss_dataset = np.median(values)
            summary.q1_dataset = np.percentile(values, 25)
            summary.q3_dataset = np.percentile(values, 75)
            summary.iqr_dataset = summary.q3_dataset - summary.q1_dataset

        return summary

    # ------------------------------------------------------------------
    # Static conversion helpers
    # ------------------------------------------------------------------

    @staticmethod
    def gene_units_to_dataframe(units: List[GeneEffectUnit]) -> pd.DataFrame:
        """Layer A: gene-condition unit effects"""
        data = []
        for u in units:
            data.append({
                'benchmark_id': u.benchmark_id,
                'test_id': u.test_id,
                'gene': u.gene,
                'condition': u.condition,
                'condition_type': u.condition_type,
                'relation': u.relation,
                'is_target': u.is_target,
                'delta_pred': u.delta_pred,
                'abs_delta_pred': u.abs_delta_pred,
                'is_valid': u.is_valid,
                'invalid_reason': u.invalid_reason,
            })
        return pd.DataFrame(data)

    @staticmethod
    def results_to_dataframe(results: List[MSSResult]) -> pd.DataFrame:
        """Layer B: test-case MSS results"""
        data = []
        for r in results:
            data.append({
                'benchmark_id': r.benchmark_id,
                'test_id': r.test_id,
                'relation': r.relation,
                'mss_value': r.mss_value,
                'target_effect': r.target_effect,
                'null_median': r.null_median,
                'null_mad': r.null_mad,
                'n_target_genes_input': r.n_target_genes_input,
                'n_target_units': r.n_target_units,
                'n_target_units_valid': r.n_target_units_valid,
                'n_available_units': r.n_available_units,
                'is_skipped_ns': r.is_skipped_ns,
                'is_valid': r.is_valid,
                'invalid_reason': r.invalid_reason,
            })
        return pd.DataFrame(data)

    @staticmethod
    def benchmark_results_to_dataframe(
        benchmark_results: Dict[str, BenchmarkMSSResult]
    ) -> pd.DataFrame:
        """Layer C: benchmark MSS results"""
        data = []
        for b in benchmark_results.values():
            data.append({
                'benchmark_id': b.benchmark_id,
                'mss_benchmark': b.mss_benchmark,
                'q1': b.q1,
                'q3': b.q3,
                'iqr': b.iqr,
                'n_total_cases': b.n_total_cases,
                'n_valid_cases': b.n_valid_cases,
                'n_skipped_ns': b.n_skipped_ns,
            })
        return pd.DataFrame(data)

    @staticmethod
    def dataset_summary_to_dict(summary: DatasetMSSSummary) -> Dict:
        """Layer D: dataset MSS summary"""
        return {
            'mss_dataset': summary.mss_dataset,
            'q1_dataset': summary.q1_dataset,
            'q3_dataset': summary.q3_dataset,
            'iqr_dataset': summary.iqr_dataset,
            'n_total_benchmarks': summary.n_total_benchmarks,
            'n_valid_benchmarks': summary.n_valid_benchmarks,
            'n_total_test_cases': summary.n_total_test_cases,
            'n_valid_test_cases': summary.n_valid_test_cases,
            'n_skipped_ns_test_cases': summary.n_skipped_ns_test_cases,
            'n_total_units': summary.n_total_units,
            'n_valid_units': summary.n_valid_units,
            'n_up_units': summary.n_up_units,
            'n_down_units': summary.n_down_units,
            'n_ns_units': summary.n_ns_units,
        }
