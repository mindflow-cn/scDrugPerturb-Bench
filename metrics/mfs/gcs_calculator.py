#!/usr/bin/env python
"""
Direction-stratified Pooled Gene-set Coherence Score (dGCS) Calculator
with No-change Consistency Score (NCS)

基于 gcs.md 技术规范实现：
  - dGCS: benchmark内按UP/DOWN方向分层，pooled Spearman相关
  - NCS:  NS单元检测模型是否正确预测"无显著变化"
  - 五层输出：unit → direction-group → benchmark-NS → benchmark → dataset

层级架构:
  gene-condition unit → benchmark-direction group / benchmark-NS group
      → benchmark → dataset
"""

import json
import sys
import os
import warnings
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy import stats
from dataclasses import dataclass, field
from collections import defaultdict

# 复用 pseudobulk 和 Hedges' g 计算器
sys.path.insert(0, os.path.dirname(__file__))
from pcs_calculator import PseudoBulkAggregator, HedgesGCalculator
from test_case_loader import get_test_case_cell_type, validate_benchmark_cell_types

# ---------------------------------------------------------------------------
# Dataclasses for each output level
# ---------------------------------------------------------------------------


@dataclass
class UnitResult:
    """单个 gene-condition unit 的计算结果 (Layer A)"""
    benchmark_id: str
    test_id: str
    gene: str
    condition: str
    condition_type: str
    relation: str
    direction_sign: int          # +1 for UP, -1 for DOWN, 0 for NS
    control: str

    # effect size
    delta_pred: float = np.nan
    delta_true: float = np.nan

    # bootstrap CI
    delta_pred_ci_lower: float = np.nan
    delta_pred_ci_upper: float = np.nan
    delta_true_ci_lower: float = np.nan
    delta_true_ci_upper: float = np.nan

    pred_ci_crosses_zero: bool = True
    true_ci_crosses_zero: bool = True

    # direction-normalized
    delta_pred_dir_norm: float = np.nan
    delta_true_dir_norm: float = np.nan

    # NCS (only meaningful for NS units)
    ncs_unit: float = np.nan
    ns_residual_abs_delta_pred: float = np.nan

    # relation vs truth check
    relation_real_consistency: bool = True
    relation_real_warning: str = ""

    # validity
    is_valid: bool = True
    invalid_reason: str = ""

    # cell / pseudobulk counts
    n_pseudobulk_pred: int = 0
    n_pseudobulk_real: int = 0
    n_pseudobulk_ctrl: int = 0
    n_cells_pred: int = 0
    n_cells_real: int = 0
    n_cells_ctrl: int = 0


@dataclass
class DirectionGroupResult:
    """单个 benchmark-direction group 的 dGCS (Layer B)"""
    benchmark_id: str
    relation: str                # 'UP' or 'DOWN'
    n_units_total: int
    n_units_valid: int
    n_test_cases: int
    dgcs_value: float = np.nan
    dgcs_ci_lower: float = np.nan
    dgcs_ci_upper: float = np.nan
    bootstrap_method: str = ""
    is_valid: bool = False
    invalid_reason: str = ""
    unit_ids: List[str] = field(default_factory=list)


@dataclass
class BenchmarkNSResult:
    """单个 benchmark 的 NS summary (Layer C)"""
    benchmark_id: str
    n_ns_units_total: int
    n_ns_units_valid: int
    ncs_benchmark: float = np.nan
    ns_residual_median_abs_delta_pred: float = np.nan
    ns_residual_q1: float = np.nan
    ns_residual_q3: float = np.nan
    ns_residual_iqr: float = np.nan
    is_valid_ns: bool = False
    invalid_reason: str = ""
    unit_ids: List[str] = field(default_factory=list)


@dataclass
class BenchmarkResult:
    """单个 benchmark 的综合结果 (Layer D)"""
    benchmark_id: str
    dgcs_benchmark: float = np.nan
    dgcs_up: float = np.nan
    dgcs_down: float = np.nan
    n_valid_direction_groups: int = 0
    n_valid_direction_units_total: int = 0
    ncs_benchmark: float = np.nan
    n_valid_ns_units: int = 0
    ns_residual_median_abs_delta_pred: float = np.nan
    is_valid_benchmark_dgcs: bool = False
    is_valid_benchmark_ncs: bool = False
    invalid_reason_dgcs: str = ""
    invalid_reason_ncs: str = ""


@dataclass
class DatasetSummary:
    """整个 dataset 的汇总结果 (Layer E)"""
    dgcs_dataset: float = np.nan
    dgcs_q1_dataset: float = np.nan
    dgcs_q3_dataset: float = np.nan
    dgcs_iqr_dataset: float = np.nan
    n_total_benchmarks: int = 0
    n_valid_dgcs_benchmarks: int = 0

    ncs_dataset: float = np.nan
    ncs_q1_dataset: float = np.nan
    ncs_q3_dataset: float = np.nan
    ncs_iqr_dataset: float = np.nan
    n_valid_ncs_benchmarks: int = 0

    n_total_units: int = 0
    n_valid_units: int = 0
    n_up_units: int = 0
    n_down_units: int = 0
    n_ns_units: int = 0

    m_min: int = 5
    ns_min_units: int = 3
    B_bootstrap: int = 2000


# ---------------------------------------------------------------------------
# Unit Expander – Test case → gene-condition units
# ---------------------------------------------------------------------------

class UnitExpander:
    """将 test_case.json 展开为 gene-condition units"""

    VALID_RELATIONS = {'UP', 'DOWN', 'NS'}

    @staticmethod
    def _parse_control(control_raw) -> str:
        """稳健解析 control 字段（可能是 JSON 字符串列表）"""
        if control_raw is None:
            return ""
        if isinstance(control_raw, str):
            s = control_raw.strip()
            # 尝试 JSON 解析
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return ",".join(str(x).strip() for x in parsed)
                return str(parsed)
            except (json.JSONDecodeError, TypeError):
                # 处理 curly quotes
                s_clean = s.replace('“', '"').replace('”', '"').replace('‘', "'").replace('’', "'")
                try:
                    parsed = json.loads(s_clean)
                    if isinstance(parsed, list):
                        return ",".join(str(x).strip() for x in parsed)
                    return str(parsed)
                except (json.JSONDecodeError, TypeError, ValueError):
                    return s
        if isinstance(control_raw, list):
            return ",".join(str(x).strip() for x in control_raw)
        return str(control_raw)

    @staticmethod
    def expand_benchmark(benchmark: dict) -> List[dict]:
        """展开一个 benchmark 的所有 test cases 为 gene-condition units"""
        validate_benchmark_cell_types(benchmark)
        benchmark_id = benchmark.get('benchmark_id', '')
        test_cases = benchmark.get('test_cases', [])
        units = []

        for tc in test_cases:
            test_id = tc.get('test_id', 'unknown')
            target_genes = tc.get('target_genes', [])
            relation = tc.get('relation', '').upper()
            perturb_var = tc.get('perturb_var', 'dose')
            dose_groups = tc.get('dose_groups', [])
            time_groups = tc.get('time_groups', [])
            control_raw = tc.get('control', '')
            control = UnitExpander._parse_control(control_raw)

            # 验证 relation
            if relation not in UnitExpander.VALID_RELATIONS:
                warnings.warn(f"Unknown relation '{relation}' in test_id={test_id}, marking invalid")
                relation = relation if relation else 'UNKNOWN'

            # 确定 conditions
            conditions = []
            condition_type = ""
            if perturb_var == "dose" and len(dose_groups) > 0:
                conditions = [str(d) for d in dose_groups]
                condition_type = "dose"
            elif perturb_var == "time" and len(time_groups) > 0:
                conditions = [str(t) for t in time_groups]
                condition_type = "time"
            else:
                # 二者都有或都没有
                if len(dose_groups) > 0 and len(time_groups) > 0:
                    for d in dose_groups:
                        for t in time_groups:
                            conditions.append(f"{d}_{t}")
                    condition_type = "dose_time"
                elif len(dose_groups) > 0:
                    conditions = [str(d) for d in dose_groups]
                    condition_type = "dose"
                elif len(time_groups) > 0:
                    conditions = [str(t) for t in time_groups]
                    condition_type = "time"

            for gene in target_genes:
                for cond in conditions:
                    units.append({
                        'benchmark_id': benchmark_id,
                        'test_id': test_id,
                        'gene': gene,
                        'condition': cond,
                        'condition_type': condition_type,
                        'relation': relation,
                        'control': control,
                        'cell_type': get_test_case_cell_type(tc, benchmark.get('source_type'))
                    })
        return units


# ---------------------------------------------------------------------------
# Main Calculator
# ---------------------------------------------------------------------------

class GCSCalculator:
    """
    Direction-stratified Pooled GCS Calculator

    参数:
        k_pseudo: pseudo-replicates 数量 (默认20)
        m_min: 计算 dGCS 的最小有效 unit 数 (默认5)
        ns_min_units: 计算 NCS 的最小 NS unit 数 (默认3)
        B_bootstrap: bootstrap 迭代次数 (默认2000)
        ci_level: 置信水平 (默认0.95)
        min_cells_per_group: 每个 pseudobulk 组最小细胞数 (默认30)
    """

    def __init__(
        self,
        k_pseudo: int = 20,
        m_min: int = 5,
        ns_min_units: int = 3,
        B_bootstrap: int = 2000,
        ci_level: float = 0.95,
        min_cells_per_group: int = 30,
    ):
        self.aggregator = PseudoBulkAggregator(
            k_pseudo=k_pseudo, min_cells_per_group=min_cells_per_group
        )
        self.m_min = m_min
        self.ns_min_units = ns_min_units
        self.B_bootstrap = B_bootstrap
        self.ci_level = ci_level

    # ------------------------------------------------------------------
    # Step 3-5: Compute a single gene-condition unit
    # ------------------------------------------------------------------

    def compute_unit(
        self,
        unit_info: dict,
        adata_pred,
        adata_ctrl,
        adata_real,
        sample_col: Optional[str] = None,
    ) -> UnitResult:
        """计算单个 gene-condition unit 的效应量、CI 和 NCS"""
        u = unit_info
        gene = u['gene']
        relation = u['relation']
        cell_type = u.get('cell_type')

        # 方向符号
        direction_sign = {'UP': +1, 'DOWN': -1, 'NS': 0}.get(relation, 0)

        def _make_invalid(reason):
            return UnitResult(
                benchmark_id=u['benchmark_id'], test_id=u['test_id'],
                gene=gene, condition=u['condition'],
                condition_type=u['condition_type'],
                relation=relation, direction_sign=direction_sign,
                control=u['control'], is_valid=False, invalid_reason=reason,
            )

        # 检查基因存在
        if gene not in adata_pred.var_names:
            return _make_invalid(f"Gene '{gene}' not in adata_pred")
        if gene not in adata_ctrl.var_names:
            return _make_invalid(f"Gene '{gene}' not in adata_ctrl")
        if adata_real is not None and gene not in adata_real.var_names:
            return _make_invalid(f"Gene '{gene}' not in adata_real")

        n_cells_pred = len(adata_pred)
        n_cells_real = len(adata_real) if adata_real is not None else 0
        n_cells_ctrl = len(adata_ctrl)

        # pseudobulk (use pseudo-replicates, not sample grouping)
        try:
            pb_pred = self.aggregator.aggregate(adata_pred, cell_type, sample_col=None)
            pb_ctrl = self.aggregator.aggregate(adata_ctrl, cell_type, sample_col=None)
            pb_real = None
            if adata_real is not None:
                pb_real = self.aggregator.aggregate(adata_real, cell_type, sample_col=None)
        except ValueError as e:
            return _make_invalid(f"Pseudobulk failed: {str(e)}")

        # 获取基因表达
        gene_idx_pred = list(adata_pred.var_names).index(gene)
        gene_idx_ctrl = list(adata_ctrl.var_names).index(gene)
        x_pred = pb_pred[:, gene_idx_pred]
        x_ctrl = pb_ctrl[:, gene_idx_ctrl]

        # ---- predicted effect size + bootstrap CI ----
        delta_pred, ci_pred_l, ci_pred_u = HedgesGCalculator.bootstrap_ci(
            x_pred, x_ctrl, B=self.B_bootstrap, ci_level=self.ci_level
        )
        pred_ci_crosses_zero = (ci_pred_l <= 0 <= ci_pred_u)

        # ---- true effect size + bootstrap CI (if real data available) ----
        delta_true = np.nan
        ci_true_l = np.nan
        ci_true_upper = np.nan
        true_ci_crosses_zero = True

        if pb_real is not None and gene in adata_real.var_names:
            gene_idx_real = list(adata_real.var_names).index(gene)
            x_real = pb_real[:, gene_idx_real]
            delta_true, ci_true_l, ci_true_upper = HedgesGCalculator.bootstrap_ci(
                x_real, x_ctrl, B=self.B_bootstrap, ci_level=self.ci_level
            )
            true_ci_crosses_zero = (ci_true_l <= 0 <= ci_true_upper)

        # ---- Step 6: relation vs ground-truth consistency ----
        relation_real_consistency = True
        relation_real_warning = ""
        if relation == 'UP':
            if not (delta_true > 0 and not true_ci_crosses_zero):
                relation_real_consistency = False
                relation_real_warning = (
                    f"relation=UP but delta_true={delta_true:.4f}, "
                    f"CI=({ci_true_l:.4f},{ci_true_upper:.4f}), crosses_zero={true_ci_crosses_zero}"
                )
        elif relation == 'DOWN':
            if not (delta_true < 0 and not true_ci_crosses_zero):
                relation_real_consistency = False
                relation_real_warning = (
                    f"relation=DOWN but delta_true={delta_true:.4f}, "
                    f"CI=({ci_true_l:.4f},{ci_true_upper:.4f}), crosses_zero={true_ci_crosses_zero}"
                )
        elif relation == 'NS':
            if not true_ci_crosses_zero:
                relation_real_consistency = False
                relation_real_warning = (
                    f"relation=NS but true CI ({ci_true_l:.4f},{ci_true_upper:.4f}) does not cross zero"
                )

        # ---- Step 7: 方向归一化 (only for UP/DOWN) ----
        delta_pred_dir_norm = np.nan
        delta_true_dir_norm = np.nan
        if relation in ('UP', 'DOWN'):
            delta_pred_dir_norm = direction_sign * delta_pred
            delta_true_dir_norm = direction_sign * delta_true

        # ---- Step 10: NCS (only for NS) ----
        ncs_unit = np.nan
        ns_residual = np.nan
        if relation == 'NS':
            ncs_unit = 1.0 if pred_ci_crosses_zero else 0.0
            ns_residual = abs(delta_pred)

        return UnitResult(
            benchmark_id=u['benchmark_id'], test_id=u['test_id'],
            gene=gene, condition=u['condition'],
            condition_type=u['condition_type'],
            relation=relation, direction_sign=direction_sign,
            control=u['control'],
            delta_pred=delta_pred, delta_true=delta_true,
            delta_pred_ci_lower=ci_pred_l, delta_pred_ci_upper=ci_pred_u,
            delta_true_ci_lower=ci_true_l, delta_true_ci_upper=ci_true_upper,
            pred_ci_crosses_zero=pred_ci_crosses_zero,
            true_ci_crosses_zero=true_ci_crosses_zero,
            delta_pred_dir_norm=delta_pred_dir_norm,
            delta_true_dir_norm=delta_true_dir_norm,
            ncs_unit=ncs_unit, ns_residual_abs_delta_pred=ns_residual,
            relation_real_consistency=relation_real_consistency,
            relation_real_warning=relation_real_warning,
            is_valid=True, invalid_reason="",
            n_pseudobulk_pred=len(pb_pred),
            n_pseudobulk_real=len(pb_real) if pb_real is not None else 0,
            n_pseudobulk_ctrl=len(pb_ctrl),
            n_cells_pred=n_cells_pred,
            n_cells_real=n_cells_real,
            n_cells_ctrl=n_cells_ctrl,
        )

    # ------------------------------------------------------------------
    # Step 8-9: Direction-stratified pooled GCS
    # ------------------------------------------------------------------

    def _compute_dgcs_for_group(
        self,
        units: List[UnitResult],
        benchmark_id: str,
        relation: str,
    ) -> DirectionGroupResult:
        """计算单个 benchmark-direction group 的 pooled dGCS"""
        valid_units = [u for u in units if u.is_valid]

        # 统计 test cases
        test_cases_in_group = set(u.test_id for u in valid_units)
        n_test_cases = len(test_cases_in_group)

        unit_ids = [f"{u.gene}|{u.condition}" for u in valid_units]

        if len(valid_units) < self.m_min:
            return DirectionGroupResult(
                benchmark_id=benchmark_id, relation=relation,
                n_units_total=len(units), n_units_valid=len(valid_units),
                n_test_cases=n_test_cases,
                is_valid=False,
                invalid_reason=f"Insufficient valid units: {len(valid_units)} < {self.m_min}",
                unit_ids=unit_ids,
            )

        # 构造方向归一化向量
        v_pred = np.array([u.delta_pred_dir_norm for u in valid_units])
        v_true = np.array([u.delta_true_dir_norm for u in valid_units])

        # 检查常数向量
        if np.std(v_pred) == 0 or np.std(v_true) == 0:
            return DirectionGroupResult(
                benchmark_id=benchmark_id, relation=relation,
                n_units_total=len(units), n_units_valid=len(valid_units),
                n_test_cases=n_test_cases,
                is_valid=False, invalid_reason="Constant vector (no variance in normalized effect sizes)",
                unit_ids=unit_ids,
            )

        # Spearman 相关
        try:
            dgcs_value, _ = stats.spearmanr(v_pred, v_true)
        except Exception as e:
            return DirectionGroupResult(
                benchmark_id=benchmark_id, relation=relation,
                n_units_total=len(units), n_units_valid=len(valid_units),
                n_test_cases=n_test_cases,
                is_valid=False, invalid_reason=f"Spearman failed: {str(e)}",
                unit_ids=unit_ids,
            )

        # ---- Cluster bootstrap CI ----
        ci_lower = np.nan
        ci_upper = np.nan
        bootstrap_method = "none"
        if n_test_cases >= 3 and not np.isnan(dgcs_value):
            ci_lower, ci_upper = self._cluster_bootstrap_dgcs(
                valid_units, benchmark_id, relation
            )
            bootstrap_method = "cluster"
        else:
            # fallback to unit-level bootstrap if too few clusters
            if not np.isnan(dgcs_value):
                ci_lower, ci_upper = self._unit_bootstrap_dgcs(
                    valid_units, v_pred, v_true
                )
                bootstrap_method = "unit"

        return DirectionGroupResult(
            benchmark_id=benchmark_id, relation=relation,
            n_units_total=len(units), n_units_valid=len(valid_units),
            n_test_cases=n_test_cases,
            dgcs_value=dgcs_value,
            dgcs_ci_lower=ci_lower, dgcs_ci_upper=ci_upper,
            bootstrap_method=bootstrap_method,
            is_valid=True, invalid_reason="",
            unit_ids=unit_ids,
        )

    def _cluster_bootstrap_dgcs(
        self,
        valid_units: List[UnitResult],
        benchmark_id: str,
        relation: str,
    ) -> Tuple[float, float]:
        """以 test_case 为 cluster 的 bootstrap"""
        # 按 test_id 分组
        clusters = defaultdict(list)
        for u in valid_units:
            clusters[u.test_id].append(u)
        cluster_ids = list(clusters.keys())

        gcs_boot_values = []
        for _ in range(self.B_bootstrap):
            # 有放回抽样 test cases
            sampled_ids = np.random.choice(cluster_ids, size=len(cluster_ids), replace=True)
            boot_units = []
            for tid in sampled_ids:
                boot_units.extend(clusters[tid])

            if len(boot_units) < self.m_min:
                continue

            vp = np.array([u.delta_pred_dir_norm for u in boot_units])
            vt = np.array([u.delta_true_dir_norm for u in boot_units])
            if np.std(vp) == 0 or np.std(vt) == 0:
                continue

            try:
                gcs_b, _ = stats.spearmanr(vp, vt)
                if not np.isnan(gcs_b):
                    gcs_boot_values.append(gcs_b)
            except Exception:
                continue

        if len(gcs_boot_values) < 50:
            return np.nan, np.nan

        alpha = 1 - self.ci_level
        return (
            np.percentile(gcs_boot_values, alpha / 2 * 100),
            np.percentile(gcs_boot_values, (1 - alpha / 2) * 100),
        )

    def _unit_bootstrap_dgcs(
        self,
        valid_units: List[UnitResult],
        v_pred: np.ndarray,
        v_true: np.ndarray,
    ) -> Tuple[float, float]:
        """unit-level bootstrap fallback"""
        n = len(valid_units)
        gcs_boot_values = []
        for _ in range(self.B_bootstrap):
            idx = np.random.choice(n, size=n, replace=True)
            vp = v_pred[idx]
            vt = v_true[idx]
            if np.std(vp) == 0 or np.std(vt) == 0:
                continue
            try:
                gcs_b, _ = stats.spearmanr(vp, vt)
                if not np.isnan(gcs_b):
                    gcs_boot_values.append(gcs_b)
            except Exception:
                continue

        if len(gcs_boot_values) < 50:
            return np.nan, np.nan

        alpha = 1 - self.ci_level
        return (
            np.percentile(gcs_boot_values, alpha / 2 * 100),
            np.percentile(gcs_boot_values, (1 - alpha / 2) * 100),
        )

    # ------------------------------------------------------------------
    # Step 10: NCS per benchmark
    # ------------------------------------------------------------------

    def _compute_ncs_for_benchmark(
        self,
        ns_units: List[UnitResult],
        benchmark_id: str,
    ) -> BenchmarkNSResult:
        """计算单个 benchmark 的 NCS"""
        valid_ns = [u for u in ns_units if u.is_valid]
        unit_ids = [f"{u.gene}|{u.condition}" for u in valid_ns]

        if len(valid_ns) < self.ns_min_units:
            return BenchmarkNSResult(
                benchmark_id=benchmark_id,
                n_ns_units_total=len(ns_units),
                n_ns_units_valid=len(valid_ns),
                is_valid_ns=False,
                invalid_reason=f"Insufficient NS units: {len(valid_ns)} < {self.ns_min_units}",
                unit_ids=unit_ids,
            )

        ncs_values = [u.ncs_unit for u in valid_ns]
        residuals = [u.ns_residual_abs_delta_pred for u in valid_ns if not np.isnan(u.ns_residual_abs_delta_pred)]

        ncs_benchmark = np.mean(ncs_values)
        if len(residuals) > 0:
            r_median = np.median(residuals)
            r_q1 = np.percentile(residuals, 25)
            r_q3 = np.percentile(residuals, 75)
            r_iqr = r_q3 - r_q1
        else:
            r_median = r_q1 = r_q3 = r_iqr = np.nan

        return BenchmarkNSResult(
            benchmark_id=benchmark_id,
            n_ns_units_total=len(ns_units),
            n_ns_units_valid=len(valid_ns),
            ncs_benchmark=ncs_benchmark,
            ns_residual_median_abs_delta_pred=r_median,
            ns_residual_q1=r_q1,
            ns_residual_q3=r_q3,
            ns_residual_iqr=r_iqr,
            is_valid_ns=True, invalid_reason="",
            unit_ids=unit_ids,
        )

    # ------------------------------------------------------------------
    # Step 11: Benchmark-level dGCS
    # ------------------------------------------------------------------

    def _compute_benchmark_dgcs(
        self,
        dir_groups: Dict[str, DirectionGroupResult],
        benchmark_id: str,
    ) -> Tuple[float, float, float, int, int, bool, str]:
        """
        从 direction groups 计算 benchmark-level dGCS = median({dGCS_UP, dGCS_DOWN})

        Returns: (dgcs_b, dgcs_up, dgcs_down, n_valid_groups, n_valid_units, is_valid, reason)
        """
        valid_groups = {r: g for r, g in dir_groups.items() if g.is_valid}
        n_valid_groups = len(valid_groups)
        n_valid_units = sum(g.n_units_valid for g in dir_groups.values())

        if n_valid_groups == 0:
            return np.nan, np.nan, np.nan, 0, n_valid_units, False, "No valid direction groups"

        scores = [g.dgcs_value for g in valid_groups.values()]
        dgcs_b = np.median(scores)

        dgcs_up = valid_groups['UP'].dgcs_value if 'UP' in valid_groups else np.nan
        dgcs_down = valid_groups['DOWN'].dgcs_value if 'DOWN' in valid_groups else np.nan

        return dgcs_b, dgcs_up, dgcs_down, n_valid_groups, n_valid_units, True, ""

    def compute_benchmark(
        self,
        all_units: List[UnitResult],
    ) -> Tuple[BenchmarkResult, DirectionGroupResult, DirectionGroupResult, BenchmarkNSResult]:
        """
        为单个 benchmark 完成全部计算:
          1. 按 relation 分 UP / DOWN / NS
          2. 分别计算 dGCS_UP, dGCS_DOWN, NCS
          3. 合成 BenchmarkResult
        """
        benchmark_id = all_units[0].benchmark_id if all_units else ""

        # 分组
        up_units = [u for u in all_units if u.relation == 'UP']
        down_units = [u for u in all_units if u.relation == 'DOWN']
        ns_units = [u for u in all_units if u.relation == 'NS']

        # 计算 direction groups
        dg_up = self._compute_dgcs_for_group(up_units, benchmark_id, 'UP')
        dg_down = self._compute_dgcs_for_group(down_units, benchmark_id, 'DOWN')

        # NCS
        ns_result = self._compute_ncs_for_benchmark(ns_units, benchmark_id)

        # benchmark dGCS
        dir_groups = {'UP': dg_up, 'DOWN': dg_down}
        dgcs_b, dgcs_up, dgcs_down, n_valid_groups, n_valid_units, is_valid_dgcs, reason_dgcs = (
            self._compute_benchmark_dgcs(dir_groups, benchmark_id)
        )

        bench_result = BenchmarkResult(
            benchmark_id=benchmark_id,
            dgcs_benchmark=dgcs_b,
            dgcs_up=dgcs_up,
            dgcs_down=dgcs_down,
            n_valid_direction_groups=n_valid_groups,
            n_valid_direction_units_total=n_valid_units,
            ncs_benchmark=ns_result.ncs_benchmark,
            n_valid_ns_units=ns_result.n_ns_units_valid,
            ns_residual_median_abs_delta_pred=ns_result.ns_residual_median_abs_delta_pred,
            is_valid_benchmark_dgcs=is_valid_dgcs,
            is_valid_benchmark_ncs=ns_result.is_valid_ns,
            invalid_reason_dgcs=reason_dgcs,
            invalid_reason_ncs=ns_result.invalid_reason,
        )

        return bench_result, dg_up, dg_down, ns_result

    # ------------------------------------------------------------------
    # Step 12: Dataset-level aggregation
    # ------------------------------------------------------------------

    def aggregate_dataset(
        self,
        bench_results: List[BenchmarkResult],
        all_units: List[UnitResult],
    ) -> DatasetSummary:
        """Dataset 级别聚合"""
        n_total_benchmarks = len(bench_results)
        valid_dgcs = [b for b in bench_results if b.is_valid_benchmark_dgcs]
        valid_ncs = [b for b in bench_results if b.is_valid_benchmark_ncs]

        summary = DatasetSummary(
            n_total_benchmarks=n_total_benchmarks,
            n_valid_dgcs_benchmarks=len(valid_dgcs),
            n_valid_ncs_benchmarks=len(valid_ncs),
            n_total_units=len(all_units),
            n_valid_units=sum(1 for u in all_units if u.is_valid),
            n_up_units=sum(1 for u in all_units if u.relation == 'UP'),
            n_down_units=sum(1 for u in all_units if u.relation == 'DOWN'),
            n_ns_units=sum(1 for u in all_units if u.relation == 'NS'),
            m_min=self.m_min,
            ns_min_units=self.ns_min_units,
            B_bootstrap=self.B_bootstrap,
        )

        # dGCS dataset
        if len(valid_dgcs) > 0:
            dgcs_values = [b.dgcs_benchmark for b in valid_dgcs]
            summary.dgcs_dataset = np.median(dgcs_values)
            summary.dgcs_q1_dataset = np.percentile(dgcs_values, 25)
            summary.dgcs_q3_dataset = np.percentile(dgcs_values, 75)
            summary.dgcs_iqr_dataset = summary.dgcs_q3_dataset - summary.dgcs_q1_dataset

        # NCS dataset
        if len(valid_ncs) > 0:
            ncs_values = [b.ncs_benchmark for b in valid_ncs]
            summary.ncs_dataset = np.median(ncs_values)
            summary.ncs_q1_dataset = np.percentile(ncs_values, 25)
            summary.ncs_q3_dataset = np.percentile(ncs_values, 75)
            summary.ncs_iqr_dataset = summary.ncs_q3_dataset - summary.ncs_q1_dataset

        return summary


# ---------------------------------------------------------------------------
# Dataframe conversion helpers
# ---------------------------------------------------------------------------

def units_to_dataframe(units: List[UnitResult]) -> pd.DataFrame:
    """将 gene-condition unit 结果转换为 DataFrame (Layer A)"""
    data = []
    for u in units:
        data.append({
            'benchmark_id': u.benchmark_id,
            'test_id': u.test_id,
            'gene': u.gene,
            'condition': u.condition,
            'condition_type': u.condition_type,
            'relation': u.relation,
            'direction_sign': u.direction_sign,
            'control': u.control,
            'delta_pred': u.delta_pred,
            'delta_true': u.delta_true,
            'delta_pred_ci_lower': u.delta_pred_ci_lower,
            'delta_pred_ci_upper': u.delta_pred_ci_upper,
            'delta_true_ci_lower': u.delta_true_ci_lower,
            'delta_true_ci_upper': u.delta_true_ci_upper,
            'pred_ci_crosses_zero': u.pred_ci_crosses_zero,
            'true_ci_crosses_zero': u.true_ci_crosses_zero,
            'delta_pred_dir_norm': u.delta_pred_dir_norm,
            'delta_true_dir_norm': u.delta_true_dir_norm,
            'ncs_unit': u.ncs_unit,
            'ns_residual_abs_delta_pred': u.ns_residual_abs_delta_pred,
            'relation_real_consistency': u.relation_real_consistency,
            'relation_real_warning': u.relation_real_warning,
            'is_valid': u.is_valid,
            'invalid_reason': u.invalid_reason,
            'n_pseudobulk_pred': u.n_pseudobulk_pred,
            'n_pseudobulk_real': u.n_pseudobulk_real,
            'n_pseudobulk_ctrl': u.n_pseudobulk_ctrl,
            'n_cells_pred': u.n_cells_pred,
            'n_cells_real': u.n_cells_real,
            'n_cells_ctrl': u.n_cells_ctrl,
        })
    return pd.DataFrame(data)


def direction_groups_to_dataframe(groups: List[DirectionGroupResult]) -> pd.DataFrame:
    """将 benchmark-direction group 结果转换为 DataFrame (Layer B)"""
    data = []
    for g in groups:
        data.append({
            'benchmark_id': g.benchmark_id,
            'relation': g.relation,
            'n_units_total': g.n_units_total,
            'n_units_valid': g.n_units_valid,
            'n_test_cases': g.n_test_cases,
            'dgcs_value': g.dgcs_value,
            'dgcs_ci_lower': g.dgcs_ci_lower,
            'dgcs_ci_upper': g.dgcs_ci_upper,
            'bootstrap_method': g.bootstrap_method,
            'is_valid': g.is_valid,
            'invalid_reason': g.invalid_reason,
            'unit_ids': ';'.join(g.unit_ids),
        })
    return pd.DataFrame(data)


def ns_results_to_dataframe(ns_list: List[BenchmarkNSResult]) -> pd.DataFrame:
    """将 benchmark NS 结果转换为 DataFrame (Layer C)"""
    data = []
    for n in ns_list:
        data.append({
            'benchmark_id': n.benchmark_id,
            'n_ns_units_total': n.n_ns_units_total,
            'n_ns_units_valid': n.n_ns_units_valid,
            'ncs_benchmark': n.ncs_benchmark,
            'ns_residual_median_abs_delta_pred': n.ns_residual_median_abs_delta_pred,
            'ns_residual_q1': n.ns_residual_q1,
            'ns_residual_q3': n.ns_residual_q3,
            'ns_residual_iqr': n.ns_residual_iqr,
            'is_valid_ns': n.is_valid_ns,
            'invalid_reason': n.invalid_reason,
            'unit_ids': ';'.join(n.unit_ids),
        })
    return pd.DataFrame(data)


def benchmark_results_to_dataframe(results: List[BenchmarkResult]) -> pd.DataFrame:
    """将 benchmark 综合结果转换为 DataFrame (Layer D)"""
    data = []
    for b in results:
        data.append({
            'benchmark_id': b.benchmark_id,
            'dgcs_benchmark': b.dgcs_benchmark,
            'dgcs_up': b.dgcs_up,
            'dgcs_down': b.dgcs_down,
            'n_valid_direction_groups': b.n_valid_direction_groups,
            'n_valid_direction_units_total': b.n_valid_direction_units_total,
            'ncs_benchmark': b.ncs_benchmark,
            'n_valid_ns_units': b.n_valid_ns_units,
            'ns_residual_median_abs_delta_pred': b.ns_residual_median_abs_delta_pred,
            'is_valid_benchmark_dgcs': b.is_valid_benchmark_dgcs,
            'is_valid_benchmark_ncs': b.is_valid_benchmark_ncs,
            'invalid_reason_dgcs': b.invalid_reason_dgcs,
            'invalid_reason_ncs': b.invalid_reason_ncs,
        })
    return pd.DataFrame(data)


def dataset_summary_to_dict(s: DatasetSummary) -> Dict:
    """将 dataset 汇总转换为字典 (Layer E)"""
    return {
        'dgcs_dataset': s.dgcs_dataset,
        'dgcs_q1_dataset': s.dgcs_q1_dataset,
        'dgcs_q3_dataset': s.dgcs_q3_dataset,
        'dgcs_iqr_dataset': s.dgcs_iqr_dataset,
        'n_total_benchmarks': s.n_total_benchmarks,
        'n_valid_dgcs_benchmarks': s.n_valid_dgcs_benchmarks,
        'ncs_dataset': s.ncs_dataset,
        'ncs_q1_dataset': s.ncs_q1_dataset,
        'ncs_q3_dataset': s.ncs_q3_dataset,
        'ncs_iqr_dataset': s.ncs_iqr_dataset,
        'n_valid_ncs_benchmarks': s.n_valid_ncs_benchmarks,
        'n_total_units': s.n_total_units,
        'n_valid_units': s.n_valid_units,
        'n_up_units': s.n_up_units,
        'n_down_units': s.n_down_units,
        'n_ns_units': s.n_ns_units,
        'm_min': s.m_min,
        'ns_min_units': s.ns_min_units,
        'B_bootstrap': s.B_bootstrap,
    }
