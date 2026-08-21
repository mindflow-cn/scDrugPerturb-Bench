#!/usr/bin/env python
"""
Pattern Consistency Score (PCS) Calculator
基于 ESRB v1.3 技术规范实现

核心功能：
1. Pseudobulk Aggregation（按细胞类型分层聚合）
2. Bootstrap 不确定性估计
3. Hedges' g 效应量计算
4. PCS 计算（含置信度门控）
"""

import numpy as np
import pandas as pd
import anndata as ad
from typing import Dict, List, Tuple, Optional, Union
from scipy import stats
from dataclasses import dataclass
import warnings


@dataclass
class PCSResult:
    """PCS计算结果"""
    benchmark_id: str
    test_id: str
    gene: str
    treatment_group:str
    pcs_value: float  # 1.0, 0.0, or np.nan
    is_confident: bool
    delta_pred: float  # Hedges' g
    delta_pred_ci_lower: float
    delta_pred_ci_upper: float
    predicted_direction: str  # 'up', 'down', or 'ns' (ns=CI跨零)
    expected_direction: str  # 'up', 'down', or 'ns' (ground truth from relation field)
    n_pseudobulk: int
    cell_count: int
    delta_true: Optional[float] = None  # Hedges' g (如果有真实数据)
    delta_true_ci_lower: Optional[float] = None
    delta_true_ci_upper: Optional[float] = None
    invalid_reason: Optional[str] = None  # 无效原因（如基因不在数据中），None表示有效


class PseudoBulkAggregator:
    """
    Pseudobulk聚合器
    
    按照ESRB v1.3 Section 2的规范实现
    """
    
    def __init__(self, k_pseudo: int = 20, min_cells_per_group: int = 30):
        """
        参数:
            k_pseudo: 构造pseudo-replicates时的分组数（默认20）
            min_cells_per_group: 每个pseudobulk组的最小细胞数（默认30）
        """
        self.k_pseudo = k_pseudo
        self.min_cells_per_group = min_cells_per_group
    
    def aggregate(
        self, 
        adata: ad.AnnData, 
        cell_type: Optional[str] = None,
        sample_col: Optional[str] = None
    ) -> np.ndarray:
        """
        执行pseudobulk聚合
        
        参数:
            adata: AnnData对象
            cell_type: 目标细胞类型（如果None，使用所有细胞）
            sample_col: 样本ID列名（如果有多个生物学重复）
            
        返回:
            pseudobulk矩阵，形状为 (n_pseudobulk, n_genes)
        """
        # Step 1: 按细胞类型筛选（如果指定）
        if cell_type is not None:
            if 'cell_type' not in adata.obs:
                raise ValueError("adata.obs中没有'cell_type'列")
            cells_subset = adata[adata.obs['cell_type'] == cell_type].copy()
        else:
            cells_subset = adata.copy()
        
        if len(cells_subset) == 0:
            raise ValueError(f"没有找到细胞类型 '{cell_type}' 的细胞")
        
        # 获取表达矩阵
        if hasattr(cells_subset.X, 'toarray'):
            expr_matrix = cells_subset.X.toarray()
        else:
            expr_matrix = cells_subset.X
        
        # Step 2: 根据是否有多个样本选择聚合策略
        if sample_col is not None and sample_col in cells_subset.obs.columns:
            # 情况A: 有多个生物学重复样本
            pseudobulk = self._aggregate_by_sample(
                expr_matrix, 
                cells_subset.obs[sample_col]
            )
        else:
            # 情况B: 单样本，构造pseudo-replicates
            pseudobulk = self._aggregate_by_pseudo_replicates(expr_matrix)
        
        return pseudobulk
    
    def _aggregate_by_sample(
        self, 
        expr_matrix: np.ndarray, 
        sample_ids: pd.Series
    ) -> np.ndarray:
        """按样本聚合（有多个生物学重复的情况）"""
        pseudobulk_list = []
        
        for sample_id in sample_ids.unique():
            sample_mask = (sample_ids == sample_id).values
            sample_cells = expr_matrix[sample_mask]
            
            # QC: 检查细胞数
            if len(sample_cells) < self.min_cells_per_group:
                warnings.warn(
                    f"样本 {sample_id} 的细胞数 ({len(sample_cells)}) "
                    f"少于最小要求 ({self.min_cells_per_group})，已跳过"
                )
                continue
            
            # 对该样本取均值
            pseudobulk_list.append(sample_cells.mean(axis=0))
        
        if len(pseudobulk_list) == 0:
            raise ValueError("没有样本满足最小细胞数要求")
        
        return np.array(pseudobulk_list)
    
    def _aggregate_by_pseudo_replicates(
        self, 
        expr_matrix: np.ndarray
    ) -> np.ndarray:
        """构造pseudo-replicates（单样本情况）"""
        n_cells = len(expr_matrix)
        
        # 调整k以确保每组有足够细胞
        k = min(self.k_pseudo, n_cells // 10)
        
        if k < 2:
            raise ValueError(
                f"细胞数 ({n_cells}) 太少，无法构造pseudo-replicates。"
                f"至少需要 20 个细胞。"
            )
        
        # 随机打乱并分组
        indices = np.random.permutation(n_cells)
        pseudobulk_list = []
        
        # 将细胞等分为k组
        cells_per_group = n_cells // k
        
        for i in range(k):
            start_idx = i * cells_per_group
            end_idx = start_idx + cells_per_group if i < k - 1 else n_cells
            group_indices = indices[start_idx:end_idx]
            
            # 对该组取均值
            pseudobulk_list.append(expr_matrix[group_indices].mean(axis=0))
        
        return np.array(pseudobulk_list)


class HedgesGCalculator:
    """
    Hedges' g 效应量计算器
    
    按照ESRB v1.3 附录A的公式实现
    """
    
    @staticmethod
    def calculate(x1: np.ndarray, x2: np.ndarray) -> float:
        """
        计算两组数据的 Hedges' g
        
        参数:
            x1: 第一组数据（处理组）
            x2: 第二组数据（对照组）
            
        返回:
            Hedges' g 值
        """
        n1 = len(x1)
        n2 = len(x2)
        
        if n1 < 2 or n2 < 2:
            raise ValueError(f"Sample size too small: n1={n1}, n2={n2}. Both must be >= 2.")
        
        # 计算均值
        mean1 = np.mean(x1)
        mean2 = np.mean(x2)
        
        # 计算标准差
        s1 = np.std(x1, ddof=1)
        s2 = np.std(x2, ddof=1)
        
        # 计算 pooled standard deviation
        sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
        
        if sp == 0:
            return 0.0
        
        # 计算 Cohen's d
        d = (mean1 - mean2) / sp
        
        # 计算 bias correction factor (J)
        j = 1 - (3 / (4 * (n1 + n2) - 9))
        
        # 计算 Hedges' g
        g = d * j
        
        return g
    
    @staticmethod
    def bootstrap_ci(
        x1: np.ndarray, 
        x2: np.ndarray, 
        B: int = 2000,
        ci_level: float = 0.95
    ) -> Tuple[float, float, float]:
        """
        使用Bootstrap计算Hedges' g及其置信区间
        
        参数:
            x1: 第一组数据（处理组）
            x2: 第二组数据（对照组）
            B: Bootstrap迭代次数（默认2000）
            ci_level: 置信水平（默认0.95）
            
        返回:
            (hedges_g, ci_lower, ci_upper)
        """
        # 计算原始的Hedges' g
        g_obs = HedgesGCalculator.calculate(x1, x2)
        
        # Bootstrap
        g_values = []
        n1 = len(x1)
        n2 = len(x2)
        
        for _ in range(B):
            # 有放回抽样
            x1_boot = np.random.choice(x1, size=n1, replace=True)
            x2_boot = np.random.choice(x2, size=n2, replace=True)
            
            g_boot = HedgesGCalculator.calculate(x1_boot, x2_boot)
            if not np.isnan(g_boot):
                g_values.append(g_boot)
        
        if len(g_values) == 0:
            return g_obs, np.nan, np.nan
        
        # 计算置信区间
        alpha = 1 - ci_level
        ci_lower = np.percentile(g_values, alpha / 2 * 100)
        ci_upper = np.percentile(g_values, (1 - alpha / 2) * 100)
        
        return g_obs, ci_lower, ci_upper


class PCSCalculator:
    """
    Pattern Consistency Score (PCS) 计算器
    
    按照ESRB v1.3 Section 4.1的规范实现
    """
    
    def __init__(
        self,
        k_pseudo: int = 20,
        B_bootstrap: int = 2000,
        ci_level: float = 0.95,
        min_cells: int = 50
    ):
        """
        参数:
            k_pseudo: pseudo-replicates数量（默认20）
            B_bootstrap: Bootstrap迭代次数（默认2000）
            ci_level: 置信水平（默认0.95）
            min_cells: 最小细胞数（默认50）
        """
        self.aggregator = PseudoBulkAggregator(k_pseudo=k_pseudo)
        self.B_bootstrap = B_bootstrap
        self.ci_level = ci_level
        self.min_cells = min_cells
    
    def compute_pcs_for_gene(
        self,
        adata_pred: ad.AnnData,
        adata_ctrl: ad.AnnData,
        gene: str,
        treatment_group: str,
        expected_direction: str,
        cell_type: Optional[str] = None,
        sample_col: Optional[str] = None,
        adata_real: Optional[ad.AnnData] = None
    ) -> PCSResult:
        """
        计算单个基因的PCS

        PCS评估的是预测是否与ground truth（relation字段）一致。
        relation字段定义了该基因在药物扰动下的真实变化情况：
            - 'UP':   基因确实有显著上调 (is_confident=True, direction=up)
            - 'DOWN': 基因确实有显著下调 (is_confident=True, direction=down)
            - 'NS':   基因确实无显著表达变化 (is_confident=False, CI跨零)

        PCS判定规则（始终为二值1.0/0.0，无NaN）：
            NS ground truth  → CI跨零 → PCS=1.0; CI不跨零 → PCS=0.0
            UP ground truth  → CI不跨零且方向up → PCS=1.0; 否则 → PCS=0.0
            DOWN ground truth → CI不跨零且方向down → PCS=1.0; 否则 → PCS=0.0

        参数:
            adata_pred: 预测数据
            adata_ctrl: 对照组数据
            gene: 目标基因
            expected_direction: ground truth方向 ('UP'、'DOWN' 或 'NS')
            cell_type: 细胞类型（可选）
            sample_col: 样本列名（可选）
            adata_real: 真实处理组数据（可选，用于计算delta_true）

        返回:
            PCSResult对象
        """
        # 标准化expected_direction
        expected_direction = expected_direction.upper()
        if expected_direction not in ['UP', 'DOWN', 'NS']:
            raise ValueError(f"expected_direction必须是'UP'、'DOWN'或'NS'，得到: {expected_direction}")
        
        # 检查基因是否存在 — 记录无效单元而不是抛异常，与GCS统一
        if gene not in adata_pred.var_names:
            return PCSResult(
                benchmark_id='',
                test_id='',
                gene=gene,
                treatment_group=treatment_group,
                pcs_value=np.nan,
                is_confident=False,
                delta_pred=np.nan,
                delta_pred_ci_lower=np.nan,
                delta_pred_ci_upper=np.nan,
                predicted_direction='ns',
                expected_direction=expected_direction.lower(),
                n_pseudobulk=0,
                cell_count=0,
                invalid_reason=f"Gene '{gene}' not in adata_pred"
            )
        if gene not in adata_ctrl.var_names:
            return PCSResult(
                benchmark_id='',
                test_id='',
                gene=gene,
                treatment_group=treatment_group,
                pcs_value=np.nan,
                is_confident=False,
                delta_pred=np.nan,
                delta_pred_ci_lower=np.nan,
                delta_pred_ci_upper=np.nan,
                predicted_direction='ns',
                expected_direction=expected_direction.lower(),
                n_pseudobulk=0,
                cell_count=0,
                invalid_reason=f"Gene '{gene}' not in adata_ctrl"
            )
        
        # Step 1: Pseudobulk聚合
        try:
            pb_pred = self.aggregator.aggregate(adata_pred, cell_type, sample_col)
            pb_ctrl = self.aggregator.aggregate(adata_ctrl, cell_type, sample_col)
        except ValueError as e:
            # 细胞数不足
            print("细胞数据不足，无法完成Pseudobulk聚合")
            return PCSResult(
                benchmark_id='',
                test_id='',
                gene=gene,
                treatment_group=treatment_group,
                pcs_value=np.nan,
                is_confident=False,
                delta_pred=np.nan,
                delta_pred_ci_lower=np.nan,
                delta_pred_ci_upper=np.nan,
                predicted_direction='ns',
                expected_direction=expected_direction.lower(),
                n_pseudobulk=0,
                cell_count=0
            )
        
        # 获取目标基因的表达值
        gene_idx = list(adata_pred.var_names).index(gene)
        x_pred = pb_pred[:, gene_idx]
        x_ctrl = pb_ctrl[:, gene_idx]

        
        # Step 2: 计算Hedges' g及其置信区间
        delta_pred, ci_lower, ci_upper = HedgesGCalculator.bootstrap_ci(
            x_pred, x_ctrl, B=self.B_bootstrap, ci_level=self.ci_level
        )
        
        # Step 3: 判断CI是否跨越零 → is_confident (预测的描述性属性)
        ci_crosses_zero = (ci_lower <= 0 <= ci_upper)
        is_confident = not ci_crosses_zero

        # Step 4: 判断预测方向
        if ci_crosses_zero:
            predicted_direction = 'ns'
        elif delta_pred > 0:
            predicted_direction = 'up'
        else:
            predicted_direction = 'down'

        # Step 5: PCS判定 —— 将预测与ground truth (expected_direction) 比较
        # PCS始终为二值 (1.0 或 0.0)，所有预测均可评估
        if expected_direction == 'NS':
            # Ground truth: 基因无显著表达变化
            # 正确: 预测CI跨零 (is_confident=False, 识别为无显著变化)
            # 错误: 预测CI不跨零 (is_confident=True, 错误声称有显著变化)
            pcs_value = 1.0 if ci_crosses_zero else 0.0
        else:
            # Ground truth: 基因有显著方向性变化 (UP 或 DOWN)
            # 正确: CI不跨零 且 方向与ground truth一致
            # 错误: CI跨零(漏检) 或 CI不跨零但方向相反
            if is_confident and predicted_direction == expected_direction.lower():
                pcs_value = 1.0
            else:
                pcs_value = 0.0
        
        # Step 6: 如果有真实数据，计算delta_true
        delta_true = None
        delta_true_ci_lower = None
        delta_true_ci_upper = None
        
        if adata_real is not None:
            pb_real = self.aggregator.aggregate(adata_real, cell_type, sample_col)
            if gene in adata_real.var_names:
                gene_idx_real = list(adata_real.var_names).index(gene)
                x_real = pb_real[:, gene_idx_real]
                delta_true, delta_true_ci_lower, delta_true_ci_upper = \
                    HedgesGCalculator.bootstrap_ci(x_real, x_ctrl, B=self.B_bootstrap)
        else:
            print("没有real 数据")
       
        # 收集细胞计数信息
        cell_count_pred = len(adata_pred) if cell_type is None else \
                         len(adata_pred[adata_pred.obs.get('cell_type', '') == cell_type])
        
        return PCSResult(
            benchmark_id='',
            test_id=gene,
            gene=gene,
            treatment_group=treatment_group,
            pcs_value=pcs_value,
            is_confident=is_confident,
            delta_pred=delta_pred,
            delta_pred_ci_lower=ci_lower,
            delta_pred_ci_upper=ci_upper,
            delta_true=delta_true,
            delta_true_ci_lower=delta_true_ci_lower,
            delta_true_ci_upper=delta_true_ci_upper,
            predicted_direction=predicted_direction,
            expected_direction=expected_direction.lower(),
            n_pseudobulk=len(pb_pred),
            cell_count=cell_count_pred
        )
    
    def compute_pcs_for_test_cases(
        self,
        adata_pred: ad.AnnData,
        adata_ctrl: ad.AnnData,
        test_cases: List[Dict],
        cell_type: Optional[str] = None,
        sample_col: Optional[str] = None,
        adata_real: Optional[ad.AnnData] = None
    ) -> List[PCSResult]:
        """
        批量计算多个test case的PCS
        
        参数:
            adata_pred: 预测数据
            adata_ctrl: 对照组数据
            test_cases: test case列表，每个包含 'target_genes' 和 'relation'
            cell_type: 细胞类型（可选）
            sample_col: 样本列名（可选）
            adata_real: 真实处理组数据（可选）
            
        返回:
            PCSResult对象列表
        """
        results = []
        
        for tc in test_cases:
            test_id = tc.get('test_id', 'unknown')
            target_genes = tc.get('target_genes', [])
            relation = tc.get('relation', tc.get('expected_pattern', {}).get('relation', 'UP'))
            
            # 对每个基因计算PCS
            for gene in target_genes:
                try:
                    result = self.compute_pcs_for_gene(
                        adata_pred=adata_pred,
                        adata_ctrl=adata_ctrl,
                        gene=gene,
                        expected_direction=relation,
                        cell_type=cell_type,
                        sample_col=sample_col,
                        adata_real=adata_real
                    )
                    result.test_id = f"{test_id}_{gene}"
                    results.append(result)
                except Exception as e:
                    warnings.warn(f"计算 {test_id}_{gene} 时出错: {str(e)}")
                    continue
        
        return results
    
    @staticmethod
    def aggregate_pcs_results(results: List[PCSResult]) -> Dict:
        """
        汇总PCS结果（所有可评估单元均参与，PCS始终为二值）

        参数:
            results: PCSResult对象列表

        返回:
            汇总统计字典
        """
        # 筛选可评估的结果（pcs_value不为NaN）
        evaluable_results = [r for r in results if not np.isnan(r.pcs_value)]

        if len(evaluable_results) == 0:
            return {
                'n_total': len(results),
                'n_confident': 0,
                'confident_rate': 0.0,
                'pcs': np.nan,
                'pcs_ci_lower': np.nan,
                'pcs_ci_upper': np.nan,
                'n_correct': 0,
                'n_incorrect': 0
            }

        # 计算PCS（可评估单元中PCS=1.0的比例）
        n_evaluable = len(evaluable_results)
        n_correct = sum(1 for r in evaluable_results if r.pcs_value == 1.0)
        n_incorrect = sum(1 for r in evaluable_results if r.pcs_value == 0.0)
        pcs_mean = n_correct / n_evaluable

        # CI不跨零的单元数（描述性统计）
        n_confident = sum(1 for r in evaluable_results if r.is_confident)
        
        # Wilson score interval
        from scipy.stats import beta
        if n_correct == 0:
            ci_lower = 0.0
            ci_upper = beta.ppf(0.975, n_correct + 1, n_incorrect + 1) if n_evaluable > 0 else 0.0
        elif n_incorrect == 0:
            ci_lower = beta.ppf(0.025, n_correct + 1, n_incorrect + 1) if n_evaluable > 0 else 1.0
            ci_upper = 1.0
        else:
            ci_lower = beta.ppf(0.025, n_correct + 1, n_incorrect + 1)
            ci_upper = beta.ppf(0.975, n_correct + 1, n_incorrect + 1)

        return {
            'n_total': len(results),
            'n_confident': n_confident,
            'confident_rate': n_confident / len(results) if len(results) > 0 else 0.0,
            'pcs': pcs_mean,
            'pcs_ci_lower': ci_lower,
            'pcs_ci_upper': ci_upper,
            'n_correct': n_correct,
            'n_incorrect': n_incorrect
        }


def _normalize_label(label: str) -> str:
    """Standardize sample labels: JSON decode, strip .0, map control to 'C'."""
    import re
    import json as _json

    s = str(label).strip()

    # Step 1: Try to JSON-decode the string (handles '["0 day"]' etc.)
    if (s.startswith('[') and s.endswith(']')) or \
       (s.startswith('"') and s.endswith('"')):
        s_clean = s
        for curly, straight in [('"', '"'), ('"', '"'),
                                 (''', "'"), (''', "'")]:
            s_clean = s_clean.replace(curly, straight)
        try:
            parsed = _json.loads(s_clean)
            if isinstance(parsed, list) and len(parsed) == 1:
                s = str(parsed[0]).strip()
        except (_json.JSONDecodeError, TypeError, ValueError):
            pass

    # Step 2: Strip ".0" from integer-like doses ("1.0 uM" -> "1 uM")
    s = re.sub(r'(\d+)\.0(\s)', r'\1\2', s)

    # Step 3: Map known control-label patterns to 'C'
    s_lower = s.lower()
    _CONTROL_PATTERNS = {
        '0 day', 'untreated', 'day0 untreated', 'd0 untreated',
        'c', 'control', 'vehicle', 'dmso',
    }
    if s_lower in _CONTROL_PATTERNS:
        return 'C'

    return s


def filter_adata_by_groups(
    adata: ad.AnnData,
    groups: List[str],
    sample_col: str = 'orig.ident'
) -> ad.AnnData:
    """
    根据dose_groups或time_groups筛选AnnData对象

    支持模糊匹配:
      - "1.0 uM" → "1 uM"  (去掉 .0)
      - '["0 day"]' → 'C'  (JSON 解码 + control 映射)
      - 'C' → 'C'  (标准 control)
      - 无匹配时自动回退到 'C' (处理 control 标签不一致)

    参数:
        adata: 输入的AnnData对象
        groups: 要筛选的组标签列表（如 ['T1', 'T2', 'T4'] 或 ['C']）
        sample_col: 样本列名，用于筛选

    返回:
        筛选后的AnnData对象
    """
    if not groups:
        return adata

    if sample_col not in adata.obs.columns:
        raise ValueError(f"列 '{sample_col}' 不在adata.obs中")

    # 标准化输入 groups
    groups_normalized = [_normalize_label(g) for g in groups]

    # 标准化 adata.obs 中的标签后匹配
    obs_normalized = adata.obs[sample_col].astype(str).map(_normalize_label)
    mask = obs_normalized.isin(groups_normalized)
    result = adata[mask].copy()

    # Fallback: control.h5ad 中的 orig.ident 统一写作 "C"，但 test_case.json
    # 里会保留原始 control 标签（如 Baseline/PBS/placebo 等）。当精确匹配失败
    # 且当前 AnnData 有 "C" 标签时，按 control.h5ad 的统一标签回退到 "C"。
    if result.n_obs == 0 and 'C' in set(obs_normalized):
        mask_c = obs_normalized == 'C'
        result = adata[mask_c].copy()

    return result


def results_to_dataframe(results: List[PCSResult]) -> pd.DataFrame:
    """将PCS结果转换为DataFrame"""
    data = []
    for r in results:
        data.append({
            'benchmark_id': r.benchmark_id,
            'test_id': r.test_id,
            'gene': r.gene,
            'treatment_group': r.treatment_group,
            'pcs_value': r.pcs_value,
            'is_confident': r.is_confident,
            'predicted_direction': r.predicted_direction,
            'expected_direction': r.expected_direction,
            'delta_pred': r.delta_pred,
            'delta_pred_ci_lower': r.delta_pred_ci_lower,
            'delta_pred_ci_upper': r.delta_pred_ci_upper,
            'delta_true': r.delta_true,
            'delta_true_ci_lower': r.delta_true_ci_lower,
            'delta_true_ci_upper': r.delta_true_ci_upper,
            'n_pseudobulk': r.n_pseudobulk,
            'cell_count': r.cell_count,
            'invalid_reason': r.invalid_reason
        })
    
    return pd.DataFrame(data)
