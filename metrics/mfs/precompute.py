#!/usr/bin/env python
"""
Shared unit-level effect size precomputation.

Computes pseudobulk aggregation and Hedges' g + bootstrap CI for all
(gene, condition) units across all benchmarks exactly once, then caches
results to per-benchmark CSV files.

Each metric (PCS, ESR, dGCS/NCS, MSS) can then read from the cache
instead of recomputing the same expensive operations.

Usage as standalone:
  python precompute.py \
      --test_case_file data/dataset/test_case.json \
      --base_data_dir data/dataset \
      --base_pred_dir data/prediction \
      --cache_dir mfs/eval_results/precompute_cache
"""

import os
import sys
import json
import argparse
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import anndata as ad

sys.path.insert(0, os.path.dirname(__file__))

from pcs_calculator import PseudoBulkAggregator, HedgesGCalculator, filter_adata_by_groups
from gcs_calculator import UnitExpander
from test_case_loader import get_test_case_cell_type, validate_benchmark_cell_types


# ---------------------------------------------------------------------------
# Shared helpers (adapted from run_gcs_evaluation.py / run_mss_evaluation.py)
# ---------------------------------------------------------------------------

def _parse_control(control_raw):
    """Parse control field into a list of string labels."""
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
            s_clean = s.replace('“', '"').replace('”', '"').replace(
                '‘', "'").replace('’', "'")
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
    """Extract treatment group labels and type from test case dict."""
    perturb_var = tc.get('perturb_var', 'dose')
    dose_groups = tc.get('dose_groups', [])
    time_groups = tc.get('time_groups', [])

    if perturb_var == "dose" and len(dose_groups) > 0:
        return [str(g) for g in dose_groups], "dose"
    elif perturb_var == "time" and len(time_groups) > 0:
        return [str(g) for g in time_groups], "time"
    else:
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
# UnitEffectCache
# ---------------------------------------------------------------------------

class UnitEffectCache:
    """
    Precompute and cache unit-level effect sizes for all benchmarks.

    Parameters
    ----------
    cache_dir : str
        Directory to store per-benchmark CSV cache files.
    k_pseudo : int
        Number of pseudo-replicates for pseudobulk aggregation.
    B_bootstrap : int
        Number of bootstrap iterations for CI.
    ci_level : float
        Confidence level for bootstrap CI (default 0.95).
    min_cells_per_group : int
        Minimum cells per pseudobulk group.
    """

    def __init__(
        self,
        cache_dir: str,
        k_pseudo: int = 20,
        B_bootstrap: int = 2000,
        ci_level: float = 0.95,
        min_cells_per_group: int = 30,
    ):
        self.cache_dir = cache_dir
        self.k_pseudo = k_pseudo
        self.B_bootstrap = B_bootstrap
        self.ci_level = ci_level
        self.min_cells_per_group = min_cells_per_group
        self._aggregator = PseudoBulkAggregator(
            k_pseudo=k_pseudo, min_cells_per_group=min_cells_per_group
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def precompute_all(
        self,
        benchmarks: List[dict],
        base_data_dir: str,
        base_pred_dir: str,
        sample_col: str = 'orig.ident',
    ) -> Dict[str, str]:
        """
        Precompute effect sizes for all benchmarks.

        Returns
        -------
        Dict[str, str]
            Mapping from benchmark_id to cache CSV file path.
            Benchmarks that fail are omitted from the dict.
        """
        for benchmark in benchmarks:
            validate_benchmark_cell_types(benchmark)
        os.makedirs(self.cache_dir, exist_ok=True)
        cache_paths = {}

        for idx, benchmark in enumerate(benchmarks):
            benchmark_id = benchmark.get('benchmark_id', f'unknown_{idx}')
            data_dir = os.path.join(base_data_dir, benchmark_id)
            pred_path = os.path.join(base_pred_dir, benchmark_id, 'prediction.h5ad')

            print(f"\nPrecomputing benchmark {idx+1}/{len(benchmarks)}: {benchmark_id}")

            if not os.path.isdir(data_dir):
                print(f"  ⚠ Data directory not found: {data_dir} — skipping")
                continue
            if not os.path.exists(pred_path):
                print(f"  ⚠ Prediction file not found: {pred_path} — skipping")
                continue

            try:
                cache_path = self._precompute_benchmark(
                    benchmark, data_dir, pred_path, sample_col
                )
                if cache_path:
                    cache_paths[benchmark_id] = cache_path
            except Exception as e:
                print(f"  ✗ Precomputation failed for {benchmark_id}: {e}")
                import traceback
                traceback.print_exc()

        return cache_paths

    # ------------------------------------------------------------------
    # Per-benchmark precomputation
    # ------------------------------------------------------------------

    def _precompute_benchmark(
        self,
        benchmark: dict,
        data_dir: str,
        pred_path: str,
        sample_col: str,
    ) -> Optional[str]:
        """Precompute all units for one benchmark. Returns cache file path or None."""
        validate_benchmark_cell_types(benchmark)
        benchmark_id = benchmark.get('benchmark_id', 'unknown')
        test_cases = benchmark.get('test_cases', [])

        # ---- Load data ----
        ctrl_path = os.path.join(data_dir, 'control.h5ad')
        gt_path = os.path.join(data_dir, 'ground_truth.h5ad')

        if not os.path.exists(ctrl_path):
            print(f"  ✗ control.h5ad not found")
            return None

        adata_ctrl_full = ad.read_h5ad(ctrl_path)
        adata_pred_full = ad.read_h5ad(pred_path)

        has_real = os.path.exists(gt_path)
        adata_real_full = ad.read_h5ad(gt_path) if has_real else None
        print(f"  Loaded: ctrl={adata_ctrl_full.shape}, pred={adata_pred_full.shape}"
              + (f", real={adata_real_full.shape}" if has_real else ", real=N/A"))

        # ---- Expand units ----
        all_units_info = UnitExpander.expand_benchmark(benchmark)
        print(f"  Expanded to {len(all_units_info)} gene-condition units")

        if len(all_units_info) == 0:
            return None

        # Group units by test_id
        units_by_test = {}
        for ui in all_units_info:
            tid = ui['test_id']
            units_by_test.setdefault(tid, []).append(ui)

        # ---- Process each test_id ----
        all_rows = []
        filter_cache = {}

        for test_id, units in units_by_test.items():
            # Find original test case
            tc = next((t for t in test_cases if t.get('test_id') == test_id), None)
            if tc is None:
                for ui in units:
                    all_rows.append(self._make_invalid_row(ui, "Test case not found"))
                continue

            # Filter parameters
            cell_type = get_test_case_cell_type(tc, benchmark.get('source_type'), optional=False)
            control_labels = _parse_control(tc.get('control', ''))
            treatment_labels, _ = _get_treatment_groups(tc)

            if len(control_labels) == 0 or len(treatment_labels) == 0:
                for ui in units:
                    all_rows.append(self._make_invalid_row(
                        ui, "Cannot determine control/treatment groups"))
                continue

            # Filter data (cached by test_id — same filtering for all units)
            if test_id not in filter_cache:
                try:
                    adata_ctrl = filter_adata_by_groups(
                        adata_ctrl_full, control_labels, sample_col)
                except Exception:
                    adata_ctrl = None
                try:
                    adata_pred = filter_adata_by_groups(
                        adata_pred_full, treatment_labels, sample_col)
                except Exception:
                    adata_pred = None
                if has_real:
                    try:
                        adata_real = filter_adata_by_groups(
                            adata_real_full, treatment_labels, sample_col)
                    except Exception:
                        adata_real = None
                else:
                    adata_real = None
                filter_cache[test_id] = (adata_ctrl, adata_pred, adata_real)

            adata_ctrl, adata_pred, adata_real = filter_cache[test_id]

            if adata_ctrl is None or adata_pred is None:
                for ui in units:
                    all_rows.append(self._make_invalid_row(
                        ui, "Failed to filter AnnData"))
                continue

            # ---- Pseudobulk ONCE per test_id (key optimization) ----
            try:
                pb_ctrl = self._aggregator.aggregate(adata_ctrl, cell_type, None)
                pb_pred = self._aggregator.aggregate(adata_pred, cell_type, None)
            except ValueError as e:
                for ui in units:
                    all_rows.append(self._make_invalid_row(
                        ui, f"Pseudobulk failed: {e}"))
                continue

            # Real data pseudobulk
            has_real_effective = False
            pb_real = None
            if adata_real is not None:
                try:
                    pb_real = self._aggregator.aggregate(adata_real, cell_type, None)
                    has_real_effective = True
                except ValueError:
                    pb_real = None

            # Gene index maps
            pred_gene_to_idx = {g: i for i, g in enumerate(adata_pred.var_names)}
            ctrl_gene_to_idx = {g: i for i, g in enumerate(adata_ctrl.var_names)}
            if has_real_effective:
                real_gene_to_idx = {g: i for i, g in enumerate(adata_real.var_names)}

            def selected_cell_count(adata):
                if cell_type is None:
                    return len(adata)
                return int((adata.obs['cell_type'] == cell_type).sum())

            n_cells_pred = selected_cell_count(adata_pred)
            n_cells_ctrl = selected_cell_count(adata_ctrl)
            n_cells_real = selected_cell_count(adata_real) if has_real_effective else 0

            # ---- Compute per unique gene (once, replicate across conditions) ----
            unique_genes = sorted(set(ui['gene'] for ui in units))
            gene_results = {}  # gene -> dict of computed values

            for gene in unique_genes:
                # ---- Gene existence check ----
                if gene not in pred_gene_to_idx:
                    gene_results[gene] = {'ok': False, 'reason': f"Gene not in adata_pred"}
                    continue
                if gene not in ctrl_gene_to_idx:
                    gene_results[gene] = {'ok': False, 'reason': f"Gene not in adata_ctrl"}
                    continue
                if has_real_effective and gene not in real_gene_to_idx:
                    gene_results[gene] = {'ok': False, 'reason': f"Gene not in adata_real"}
                    continue

                # ---- Extract vectors ----
                x_pred = pb_pred[:, pred_gene_to_idx[gene]]
                x_ctrl = pb_ctrl[:, ctrl_gene_to_idx[gene]]

                # ---- Predicted effect size + bootstrap CI ----
                delta_pred, ci_pred_l, ci_pred_u = HedgesGCalculator.bootstrap_ci(
                    x_pred, x_ctrl, B=self.B_bootstrap, ci_level=self.ci_level)
                pred_ci_crosses_zero = (ci_pred_l <= 0 <= ci_pred_u)

                # ---- True effect size + bootstrap CI ----
                if has_real_effective:
                    x_real = pb_real[:, real_gene_to_idx[gene]]
                    delta_true, ci_true_l, ci_true_u = HedgesGCalculator.bootstrap_ci(
                        x_real, x_ctrl, B=self.B_bootstrap, ci_level=self.ci_level)
                    true_ci_crosses_zero = (ci_true_l <= 0 <= ci_true_u)
                else:
                    delta_true = np.nan
                    ci_true_l = np.nan
                    ci_true_u = np.nan
                    true_ci_crosses_zero = True

                gene_results[gene] = {
                    'ok': True,
                    'delta_pred': delta_pred,
                    'delta_pred_ci_lower': ci_pred_l,
                    'delta_pred_ci_upper': ci_pred_u,
                    'pred_ci_crosses_zero': pred_ci_crosses_zero,
                    'delta_true': delta_true,
                    'delta_true_ci_lower': ci_true_l,
                    'delta_true_ci_upper': ci_true_u,
                    'true_ci_crosses_zero': true_ci_crosses_zero,
                }

            # ---- Create rows (one per gene-condition unit) ----
            for ui in units:
                gene = ui['gene']
                relation = ui['relation']

                if gene not in gene_results:
                    all_rows.append(self._make_invalid_row(ui, "Gene not processed"))
                    continue

                gr = gene_results[gene]
                if not gr['ok']:
                    all_rows.append(self._make_invalid_row(ui, gr['reason']))
                    continue

                # Direction normalization (only for UP/DOWN)
                direction_sign = {'UP': +1, 'DOWN': -1, 'NS': 0}.get(relation, 0)
                if relation in ('UP', 'DOWN'):
                    delta_pred_dir_norm = direction_sign * gr['delta_pred']
                    delta_true_dir_norm = direction_sign * gr['delta_true']
                else:
                    delta_pred_dir_norm = np.nan
                    delta_true_dir_norm = np.nan

                # NCS components (only for NS)
                if relation == 'NS':
                    ncs_unit = 1.0 if gr['pred_ci_crosses_zero'] else 0.0
                    ns_residual = abs(gr['delta_pred'])
                else:
                    ncs_unit = np.nan
                    ns_residual = np.nan

                # Relation vs real-data consistency
                consistency, warning = self._check_relation_consistency(
                    relation, gr['delta_true'], gr['true_ci_crosses_zero'],
                    gr['delta_true_ci_lower'], gr['delta_true_ci_upper'])

                all_rows.append({
                    'benchmark_id': ui['benchmark_id'],
                    'test_id': ui['test_id'],
                    'gene': gene,
                    'condition': ui['condition'],
                    'condition_type': ui['condition_type'],
                    'relation': relation,
                    'control': ui['control'],
                    'cell_type': cell_type,
                    'delta_pred': gr['delta_pred'],
                    'delta_pred_ci_lower': gr['delta_pred_ci_lower'],
                    'delta_pred_ci_upper': gr['delta_pred_ci_upper'],
                    'pred_ci_crosses_zero': gr['pred_ci_crosses_zero'],
                    'delta_true': gr['delta_true'],
                    'delta_true_ci_lower': gr['delta_true_ci_lower'],
                    'delta_true_ci_upper': gr['delta_true_ci_upper'],
                    'true_ci_crosses_zero': gr['true_ci_crosses_zero'],
                    'delta_pred_dir_norm': delta_pred_dir_norm,
                    'delta_true_dir_norm': delta_true_dir_norm,
                    'ncs_unit': ncs_unit,
                    'ns_residual_abs_delta_pred': ns_residual,
                    'relation_real_consistency': consistency,
                    'relation_real_warning': warning,
                    'is_valid': True,
                    'invalid_reason': '',
                    'n_pseudobulk_pred': len(pb_pred),
                    'n_pseudobulk_real': len(pb_real) if pb_real is not None else 0,
                    'n_pseudobulk_ctrl': len(pb_ctrl),
                    'n_cells_pred': n_cells_pred,
                    'n_cells_real': n_cells_real,
                    'n_cells_ctrl': n_cells_ctrl,
                })

        # ---- Save to CSV ----
        df = pd.DataFrame(all_rows)
        cache_path = os.path.join(
            self.cache_dir, f'{benchmark_id}_precomputed_units.csv')
        df.to_csv(cache_path, index=False)

        n_valid = int(df['is_valid'].sum()) if 'is_valid' in df.columns else 0
        print(f"  ✓ Saved {len(df)} rows ({n_valid} valid) → {cache_path}")

        return cache_path

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_invalid_row(ui: dict, reason: str) -> dict:
        """Create a row dict for an invalid unit."""
        return {
            'benchmark_id': ui['benchmark_id'],
            'test_id': ui['test_id'],
            'gene': ui['gene'],
            'condition': ui['condition'],
            'condition_type': ui['condition_type'],
            'relation': ui['relation'],
            'control': ui['control'],
            'cell_type': ui.get('cell_type'),
            'delta_pred': np.nan,
            'delta_pred_ci_lower': np.nan,
            'delta_pred_ci_upper': np.nan,
            'pred_ci_crosses_zero': True,
            'delta_true': np.nan,
            'delta_true_ci_lower': np.nan,
            'delta_true_ci_upper': np.nan,
            'true_ci_crosses_zero': True,
            'delta_pred_dir_norm': np.nan,
            'delta_true_dir_norm': np.nan,
            'ncs_unit': np.nan,
            'ns_residual_abs_delta_pred': np.nan,
            'relation_real_consistency': True,
            'relation_real_warning': '',
            'is_valid': False,
            'invalid_reason': reason,
            'n_pseudobulk_pred': 0,
            'n_pseudobulk_real': 0,
            'n_pseudobulk_ctrl': 0,
            'n_cells_pred': 0,
            'n_cells_real': 0,
            'n_cells_ctrl': 0,
        }

    @staticmethod
    def _check_relation_consistency(relation, delta_true, true_ci_crosses_zero,
                                     ci_lower, ci_upper):
        """Check whether the relation annotation matches the real data."""
        if np.isnan(delta_true):
            return True, ""

        if relation == 'UP':
            if not (delta_true > 0 and not true_ci_crosses_zero):
                return False, (
                    f"relation=UP but delta_true={delta_true:.4f}, "
                    f"CI=({ci_lower:.4f},{ci_upper:.4f}), crosses_zero={true_ci_crosses_zero}")
        elif relation == 'DOWN':
            if not (delta_true < 0 and not true_ci_crosses_zero):
                return False, (
                    f"relation=DOWN but delta_true={delta_true:.4f}, "
                    f"CI=({ci_lower:.4f},{ci_upper:.4f}), crosses_zero={true_ci_crosses_zero}")
        elif relation == 'NS':
            if not true_ci_crosses_zero:
                return False, (
                    f"relation=NS but true CI ({ci_lower:.4f},{ci_upper:.4f}) "
                    f"does not cross zero")
        return True, ""

    @staticmethod
    def load(cache_path: str) -> pd.DataFrame:
        """Load a precomputed cache CSV file."""
        if not os.path.exists(cache_path):
            raise FileNotFoundError(f"Cache file not found: {cache_path}")
        df = pd.read_csv(cache_path, converters={'cell_type': str})
        # Convert known boolean columns from string back to bool
        bool_cols = ['pred_ci_crosses_zero', 'true_ci_crosses_zero',
                     'relation_real_consistency', 'is_valid']
        for col in bool_cols:
            if col in df.columns:
                df[col] = df[col].astype(bool)
        return df

    @staticmethod
    def load_for_benchmark(cache_path: str, benchmark: dict) -> Optional[pd.DataFrame]:
        """Ignore patient caches that lack the requested cell-type provenance."""
        validate_benchmark_cell_types(benchmark)
        if not cache_path or not os.path.exists(cache_path):
            return None
        df = UnitEffectCache.load(cache_path)
        patient_cell_types = {}
        for tc in benchmark.get('test_cases', []):
            cell_type = get_test_case_cell_type(tc, benchmark.get('source_type'), optional=False)
            if cell_type is not None:
                patient_cell_types[tc['test_id']] = cell_type

        if patient_cell_types:
            bm_df = df[df['benchmark_id'] == benchmark['benchmark_id']]
            patient_df = bm_df[bm_df['test_id'].isin(patient_cell_types)]
            compatible = (
                'cell_type' in patient_df.columns
                and set(patient_df['test_id']) == set(patient_cell_types)
                and patient_df['cell_type'].eq(patient_df['test_id'].map(patient_cell_types)).all()
            )
            if not compatible:
                print(f"  [cache] Ignoring cache with missing/mismatched patient cell types: {cache_path}")
                return None
        return df


# ---------------------------------------------------------------------------
# CLI (for standalone use and testing)
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Precompute unit-level effect sizes for all benchmarks',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python precompute.py \\
      --test_case_file data/dataset/test_case.json \\
      --base_data_dir data/dataset \\
      --base_pred_dir data/prediction \\
      --cache_dir mfs/eval_results/precompute_cache

  python precompute.py --B_bootstrap 500  # fast mode
        """,
    )

    parser.add_argument('--test_case_file', type=str, default='data/dataset/test_case.json')
    parser.add_argument('--base_data_dir', type=str, default='data/dataset')
    parser.add_argument('--base_pred_dir', type=str, default='data/prediction')
    parser.add_argument('--cache_dir', type=str,
                        default='mfs/eval_results/precompute_cache')
    parser.add_argument('--k_pseudo', type=int, default=20)
    parser.add_argument('--B_bootstrap', type=int, default=2000)
    parser.add_argument('--ci_level', type=float, default=0.95)
    parser.add_argument('--min_cells_per_group', type=int, default=30)
    parser.add_argument('--sample_col', type=str, default='orig.ident')

    args = parser.parse_args()

    from test_case_loader import load_test_cases
    benchmarks, desc = load_test_cases(args.test_case_file)
    print(f"Loaded {len(benchmarks)} benchmark(s)")

    if desc:
        print(f"Description: {desc}")

    cache = UnitEffectCache(
        cache_dir=args.cache_dir,
        k_pseudo=args.k_pseudo,
        B_bootstrap=args.B_bootstrap,
        ci_level=args.ci_level,
        min_cells_per_group=args.min_cells_per_group,
    )

    cache_paths = cache.precompute_all(
        benchmarks=benchmarks,
        base_data_dir=args.base_data_dir,
        base_pred_dir=args.base_pred_dir,
        sample_col=args.sample_col,
    )

    print(f"\nDone. Cached {len(cache_paths)}/{len(benchmarks)} benchmarks "
          f"→ {args.cache_dir}")


if __name__ == '__main__':
    main()
