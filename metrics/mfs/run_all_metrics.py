#!/usr/bin/env python
"""
统一评估入口 — 同时计算 PCS + ESR + dGCS/NCS + MSS 四个指标

支持 UP/DOWN/NS relation 类型

用法:
  python run_all_metrics.py \\
      --test_case_file data/dataset/test_case.json \\
      --base_data_dir data/dataset \\
      --base_pred_dir data/prediction \\
      --output_dir mfs/eval_results

  # 快速模式 (较少 bootstrap)
  python run_all_metrics.py --B_bootstrap 500 --B_null 500
"""

import os
import sys
import argparse
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(__file__))

from run_pcs_evaluation import run_all_benchmarks as run_pcs_for_dataset
from run_esr_evaluation import run_all_benchmarks_esr as run_esr_for_dataset
from run_gcs_evaluation import run_gcs_for_dataset
from run_mss_evaluation import run_mss_for_dataset
from precompute import UnitEffectCache
from test_case_loader import load_test_cases


def run_all_metrics(
    test_case_file: str = 'data/dataset/test_case.json',
    base_data_dir: str = 'data/dataset',
    base_pred_dir: str = 'data/prediction',
    output_dir: str = 'mfs/eval_results',
    k_pseudo: int = 20,
    B_bootstrap: int = 2000,
    B_null: int = 1000,
    sample_col: str = 'orig.ident',
    # PCS
    calculate_overall_pcs: bool = True,
    # ESR
    tau_esr: float = 0.2,
    lambda_penalty_esr: float = 0.5,
    # dGCS/NCS
    m_min: int = 5,
    ns_min_units: int = 3,
    ci_level: float = 0.95,
    min_cells_per_group: int = 30,
    # MSS
    random_seed: int = 42,
    min_target_units: int = 3,
    # 缓存
    use_cache: bool = True,
    cache_dir: str = None,
    # 可选：只运行指定指标
    metrics: list = None,
):
    """
    运行所有四个指标的评估

    参数:
        test_case_file:     test case 配置文件
        base_data_dir:       数据基础目录 (含各 benchmark 子目录)
        base_pred_dir:       预测数据基础目录
        output_dir:          输出目录
        k_pseudo:            pseudobulk pseudo-replicates 数 (默认 20)
        B_bootstrap:          PCS/esr/dGCS Bootstrap 迭代次数 (默认 2000)
        B_null:              MSS null distribution 采样次数 (默认 1000)
        sample_col:          样本 ID 列名 (默认 'orig.ident')
        calculate_overall_pcs: 是否计算 PCS 整体分数 (默认 True)
        tau_esr:             ESR 最小效应量阈值 |delta_true| > tau (默认 0.2)
        lambda_penalty_esr:  ESR IQR 惩罚系数 (默认 0.5)
        m_min:               dGCS 最小有效 unit 数 (默认 5)
        ns_min_units:        NCS 最小 NS unit 数 (默认 3)
        ci_level:            Bootstrap 置信水平 (默认 0.95)
        min_cells_per_group: 每组最小细胞数 (默认 30)
        random_seed:          随机种子 (默认 42)
        min_target_units:     MSS 最小 target unit 数 (默认 3)
        metrics:              要运行的指标列表，None 表示全部
                              例: ['pcs', 'esr'] 只运行 PCS 和 ESR

    Returns:
        dict: {metric_name: {'status': ..., 'time': ..., 'error': ...}}
    """
    print("=" * 80)
    print("综合评估 — PCS + ESR + dGCS/NCS + MSS")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  test_case_file:  {test_case_file}")
    print(f"  base_data_dir:   {base_data_dir}")
    print(f"  base_pred_dir:   {base_pred_dir}")
    print(f"  output_dir:      {output_dir}")
    print(f"  k_pseudo:        {k_pseudo}")
    print(f"  B_bootstrap:     {B_bootstrap}")
    print(f"  B_null:          {B_null}")
    print(f"  sample_col:      '{sample_col}'")
    print(f"  min_cells:       {min_cells_per_group}")
    print(f"  dGCS: m_min={m_min}, ns_min_units={ns_min_units}")
    print(f"  use_cache:       {use_cache}")
    if metrics:
        print(f"  metrics:         {metrics}")
    else:
        print(f"  metrics:         all (PCS + ESR + dGCS/NCS + MSS)")

    # Validate patient cell types outside the per-stage error/fallback handlers.
    # A malformed configuration must stop both cached and independent runs.
    benchmarks, _ = load_test_cases(test_case_file)
    os.makedirs(output_dir, exist_ok=True)

    start_time_total = time.time()
    results = {}

    all_metrics = metrics if metrics else ['pcs', 'esr', 'gcs', 'mss']

    # ------------------------------------------------------------------
    # 0. Precomputation (shared effect-size cache)
    # ------------------------------------------------------------------
    cache_paths = {}
    if use_cache:
        print("\n" + "=" * 80)
        print("0/4: Precomputing shared unit-level effect sizes")
        print("=" * 80)
        t0 = time.time()
        _cache_dir = cache_dir or os.path.join(output_dir, 'precompute_cache')
        try:
            print(f"  Loaded {len(benchmarks)} benchmark(s)")
            print(f"  Cache directory: {_cache_dir}")
            print(f"  k_pseudo={k_pseudo}, B_bootstrap={B_bootstrap}, "
                  f"ci_level={ci_level}, min_cells={min_cells_per_group}")

            precomputer = UnitEffectCache(
                cache_dir=_cache_dir,
                k_pseudo=k_pseudo,
                B_bootstrap=B_bootstrap,
                ci_level=ci_level,
                min_cells_per_group=min_cells_per_group,
            )
            cache_paths = precomputer.precompute_all(
                benchmarks=benchmarks,
                base_data_dir=base_data_dir,
                base_pred_dir=base_pred_dir,
                sample_col=sample_col,
            )
            elapsed = time.time() - t0
            print(f"\n✓ Precomputation done ({elapsed:.1f}s) — "
                  f"{len(cache_paths)}/{len(benchmarks)} benchmark caches")
        except Exception as e:
            elapsed = time.time() - t0
            print(f"\n✗ Precomputation failed ({elapsed:.1f}s): {e}")
            print(f"  Falling back to per-metric computation (no cache)")
            import traceback
            traceback.print_exc()
            cache_paths = {}
    else:
        print(f"\n  use_cache=False — each metric will compute independently")

    # ------------------------------------------------------------------
    # 1. PCS
    # ------------------------------------------------------------------
    if 'pcs' in all_metrics:
        print("\n" + "=" * 80)
        print("1/4: PCS (Pattern Consistency Score)")
        print("=" * 80)
        t0 = time.time()
        try:
            run_pcs_for_dataset(
                test_case_file=test_case_file,
                base_data_dir=base_data_dir,
                base_pred_dir=base_pred_dir,
                output_dir=output_dir,
                k_pseudo=k_pseudo,
                B_bootstrap=B_bootstrap,
                sample_col=sample_col,
                calculate_overall=calculate_overall_pcs,
                cache_paths=cache_paths,
            )
            elapsed = time.time() - t0
            print(f"\n✓ PCS done ({elapsed:.1f}s)")
            results['pcs'] = {'status': 'success', 'time': elapsed}
        except Exception as e:
            elapsed = time.time() - t0
            print(f"\n✗ PCS failed: {e}")
            import traceback
            traceback.print_exc()
            results['pcs'] = {'status': 'failed', 'time': elapsed, 'error': str(e)}

    # ------------------------------------------------------------------
    # 2. ESR
    # ------------------------------------------------------------------
    if 'esr' in all_metrics:
        print("\n" + "=" * 80)
        print("2/4: ESR (Effect Size Recovery)")
        print("=" * 80)
        t0 = time.time()
        try:
            run_esr_for_dataset(
                test_case_file=test_case_file,
                base_data_dir=base_data_dir,
                base_pred_dir=base_pred_dir,
                output_dir=output_dir,
                k_pseudo=k_pseudo,
                B_bootstrap=B_bootstrap,
                sample_col=sample_col,
                tau=tau_esr,
                lambda_penalty=lambda_penalty_esr,
                cache_paths=cache_paths,
            )
            elapsed = time.time() - t0
            print(f"\n✓ ESR done ({elapsed:.1f}s)")
            results['esr'] = {'status': 'success', 'time': elapsed}
        except Exception as e:
            elapsed = time.time() - t0
            print(f"\n✗ ESR failed: {e}")
            import traceback
            traceback.print_exc()
            results['esr'] = {'status': 'failed', 'time': elapsed, 'error': str(e)}

    # ------------------------------------------------------------------
    # 3. dGCS + NCS
    # ------------------------------------------------------------------
    if 'gcs' in all_metrics:
        print("\n" + "=" * 80)
        print("3/4: dGCS + NCS (Direction-stratified Pooled GCS)")
        print("=" * 80)
        t0 = time.time()
        try:
            run_gcs_for_dataset(
                test_case_file=test_case_file,
                base_data_dir=base_data_dir,
                base_pred_dir=base_pred_dir,
                output_dir=output_dir,
                k_pseudo=k_pseudo,
                m_min=m_min,
                ns_min_units=ns_min_units,
                B_bootstrap=B_bootstrap,
                ci_level=ci_level,
                min_cells_per_group=min_cells_per_group,
                sample_col=sample_col,
                cache_paths=cache_paths,
            )
            elapsed = time.time() - t0
            print(f"\n✓ dGCS/NCS done ({elapsed:.1f}s)")
            results['gcs'] = {'status': 'success', 'time': elapsed}
        except Exception as e:
            elapsed = time.time() - t0
            print(f"\n✗ dGCS/NCS failed: {e}")
            import traceback
            traceback.print_exc()
            results['gcs'] = {'status': 'failed', 'time': elapsed, 'error': str(e)}

    # ------------------------------------------------------------------
    # 4. MSS
    # ------------------------------------------------------------------
    if 'mss' in all_metrics:
        print("\n" + "=" * 80)
        print("4/4: MSS (Mechanism Specificity Score)")
        print("=" * 80)
        t0 = time.time()
        try:
            run_mss_for_dataset(
                test_case_file=test_case_file,
                base_data_dir=base_data_dir,
                base_pred_dir=base_pred_dir,
                output_dir=output_dir,
                k_pseudo=k_pseudo,
                min_cells_per_group=min_cells_per_group,
                B_null=B_null,
                random_seed=random_seed,
                min_target_units=min_target_units,
                sample_col=sample_col,
                cache_paths=cache_paths,
            )
            elapsed = time.time() - t0
            print(f"\n✓ MSS done ({elapsed:.1f}s)")
            results['mss'] = {'status': 'success', 'time': elapsed}
        except Exception as e:
            elapsed = time.time() - t0
            print(f"\n✗ MSS failed: {e}")
            import traceback
            traceback.print_exc()
            results['mss'] = {'status': 'failed', 'time': elapsed, 'error': str(e)}

    # ------------------------------------------------------------------
    # Overall summary
    # ------------------------------------------------------------------
    total_time = time.time() - start_time_total

    print("\n" + "=" * 80)
    print("Overall Summary")
    print("=" * 80)

    _write_overall_summary(
        output_dir=output_dir,
        results=results,
        total_time=total_time,
        test_case_file=test_case_file,
        base_data_dir=base_data_dir,
        base_pred_dir=base_pred_dir,
        k_pseudo=k_pseudo,
        B_bootstrap=B_bootstrap,
        B_null=B_null,
        m_min=m_min,
        ns_min_units=ns_min_units,
        tau_esr=tau_esr,
        lambda_penalty_esr=lambda_penalty_esr,
        min_target_units=min_target_units,
        use_cache=use_cache,
        n_cache_benchmarks=len(cache_paths),
    )
    csv_metrics_path = _write_csv_ready_metrics_json(output_dir, results)

    # Terminal print
    print(f"\nTotal time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"\nStatus:")
    for metric, r in results.items():
        icon = "✓" if r['status'] == 'success' else "✗"
        print(f"  {icon} {metric.upper():5s}  {r['time']:6.1f}s  {r['status']}")

    print(f"\nResults:")
    print(f"  Overall summary: {output_dir}/overall_metrics_summary.txt")
    print(f"  CSV-ready JSON:  {csv_metrics_path}")
    if 'pcs' in results:
        print(f"  PCS:             {output_dir}/pcs_results/")
    if 'esr' in results:
        print(f"  ESR:             {output_dir}/esr_results/")
    if 'gcs' in results:
        print(f"  dGCS/NCS:        {output_dir}/gcs_results/")
    if 'mss' in results:
        print(f"  MSS:             {output_dir}/mss_results/")

    return results


# ---------------------------------------------------------------------------
# CSV-ready metrics JSON
# ---------------------------------------------------------------------------

MFS_CSV_METRIC_COLUMNS = [
    "Gene Direction  Acc (Layer 1)",
    "PCS Weighted",
    "PCS Median",
    "ESR Median",
    "ESR Composite  Score",
    "GCS",
    "MSS",
]


def _csv_metric_num(value):
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else x


def _csv_metric_mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _csv_metric_median(values):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2


def _csv_metric_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _csv_metric_values(path, columns):
    rows = _csv_metric_rows(path)
    for col in columns:
        vals = [_csv_metric_num(row.get(col)) for row in rows]
        vals = [v for v in vals if v is not None]
        if vals:
            return vals, col
    return [], None


def _csv_metric_first(path, columns):
    rows = _csv_metric_rows(path)
    if not rows:
        return None, None
    for col in columns:
        for row in rows:
            value = _csv_metric_num(row.get(col))
            if value is not None:
                return value, col
    return None, None


def _gene_direction_acc_from_layer1(path):
    pcs_values = [
        x
        for row in _csv_metric_rows(path)
        if (row.get("expected_direction") or row.get("relation") or "").strip().lower() in {"up", "down", "ns"}
        for x in [_csv_metric_num(row.get("pcs_value"))]
        if x is not None
    ]
    if pcs_values:
        return _csv_metric_mean(pcs_values)

    matches = []
    for row in _csv_metric_rows(path):
        expected = (row.get("expected_direction") or row.get("relation") or "").strip().lower()
        if expected not in {"up", "down", "ns"}:
            continue

        delta_pred = _csv_metric_num(row.get("delta_pred"))
        if delta_pred is None:
            delta_pred = _csv_metric_num(row.get("delta_pred_mean"))
        ci_lower = _csv_metric_num(row.get("delta_pred_ci_lower"))
        ci_upper = _csv_metric_num(row.get("delta_pred_ci_upper"))

        if delta_pred is not None and ci_lower is not None and ci_upper is not None:
            ci_crosses_zero = ci_lower <= 0 <= ci_upper
            if ci_crosses_zero or delta_pred == 0:
                predicted = "ns"
            elif delta_pred > 0:
                predicted = "up"
            else:
                predicted = "down"
        else:
            predicted = (
                row.get("predicted_direction")
                or row.get("pred_direction")
                or ""
            ).strip().lower()
            if predicted not in {"up", "down", "ns"}:
                continue

        matches.append(1.0 if predicted == expected else 0.0)
    return _csv_metric_mean(matches)


def _csv_metrics_parent_path(output_dir):
    out = Path(output_dir)
    if out.name in {"mfs", "vc"}:
        return out.parent / "csv_metrics.json"
    return None


def _read_csv_metrics_json(path):
    if path is None or not path.exists():
        return {}
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _merge_csv_metrics_json(path, payload):
    existing = _read_csv_metrics_json(path)
    merged = dict(existing)
    for key in ("metrics", "sources", "definitions"):
        value = dict(existing.get(key, {}))
        value.update(payload.get(key, {}))
        merged[key] = value
    status = dict(existing.get("status", {}))
    status.update(payload.get("status", {}))
    status["updated_at"] = datetime.now(timezone.utc).isoformat()
    metrics = merged.get("metrics", {})
    status["missing_fields"] = sorted(k for k, v in metrics.items() if v is None)
    merged["status"] = status
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2, allow_nan=False)


def _write_csv_ready_metrics_json(output_dir, results):
    out = Path(output_dir)
    pcs_dir = out / "pcs_results"
    esr_dir = out / "esr_results"
    gcs_dir = out / "gcs_results"
    mss_dir = out / "mss_results"

    atomic_path = pcs_dir / "layer1_atomic_gene_dose.csv"
    case_path = pcs_dir / "layer2_test_case.csv"
    benchmark_path = pcs_dir / "layer3_benchmark.csv"
    dataset_path = pcs_dir / "layer4_dataset_summary.csv"

    pcs_weighted_dataset, pcs_weighted_dataset_col = _csv_metric_first(
        dataset_path, ["pcs_dataset_weighted"]
    )
    pcs_dataset_value, pcs_dataset_col = _csv_metric_first(
        dataset_path, ["pcs_dataset"]
    )
    esr_median, esr_median_col = _csv_metric_first(
        esr_dir / "esr_dataset_summary.csv", ["esr_median", "median"]
    )
    esr_composite, esr_composite_col = _csv_metric_first(
        esr_dir / "esr_dataset_summary.csv", ["composite_score", "esr_composite_score"]
    )
    gcs_value, gcs_col = _csv_metric_first(
        gcs_dir / "gcs_dataset_summary.csv", ["dgcs_dataset", "gcs_dataset"]
    )
    mss_value, mss_col = _csv_metric_first(
        mss_dir / "mss_dataset_summary.csv", ["mss_dataset"]
    )

    metrics = {
        "Gene Direction  Acc (Layer 1)": _gene_direction_acc_from_layer1(atomic_path),
        "PCS Weighted": pcs_weighted_dataset,
        "PCS Median": pcs_dataset_value,
        "ESR Median": esr_median,
        "ESR Composite  Score": esr_composite,
        "GCS": gcs_value,
        "MSS": mss_value,
    }
    sources = {
        "Gene Direction  Acc (Layer 1)": {
            "file": str(atomic_path),
            "column": "pcs_value",
            "preferred_column": "pcs_value",
            "calculation": "mean pcs_value over UP/DOWN/NS units; equivalent to CI-gated predicted_direction matching expected_direction",
        },
        "PCS Weighted": {
            "file": str(dataset_path),
            "column": pcs_weighted_dataset_col or "pcs_dataset_weighted",
            "preferred_column": "pcs_dataset_weighted",
            "calculation": "read Layer 4 dataset-level weighted PCS directly",
        },
        "PCS Median": {
            "file": str(dataset_path),
            "column": pcs_dataset_col or "pcs_dataset",
            "preferred_column": "pcs_dataset",
            "calculation": "read Layer 4 dataset-level PCS directly",
        },
        "ESR Median": {
            "file": str(esr_dir / "esr_dataset_summary.csv"),
            "column": esr_median_col,
        },
        "ESR Composite  Score": {
            "file": str(esr_dir / "esr_dataset_summary.csv"),
            "column": esr_composite_col,
        },
        "GCS": {
            "file": str(gcs_dir / "gcs_dataset_summary.csv"),
            "column": gcs_col or "dgcs_dataset",
            "preferred_column": "dgcs_dataset",
            "fallback_columns": ["gcs_dataset"],
            "calculation": "read dataset-level dGCS directly; do not average gcs_benchmark_results.csv",
        },
        "MSS": {
            "file": str(mss_dir / "mss_dataset_summary.csv"),
            "column": mss_col,
        },
    }
    payload = {
        "metrics": metrics,
        "sources": sources,
        "definitions": {
            "Gene Direction  Acc (Layer 1)": (
                "Per-gene three-class direction accuracy. Use pcs_results/layer1_atomic_gene_dose.csv "
                "column pcs_value averaged over expected_direction in {up, down, ns}. This is equivalent "
                "to setting predicted direction to ns when the predicted-effect CI crosses zero, otherwise "
                "up/down from the predicted effect sign, then comparing to expected_direction."
            ),
            "GCS": (
                "Dataset-level direction-stratified pooled GCS. Use gcs_results/gcs_dataset_summary.csv "
                "column dgcs_dataset as the CSV value. Do not compute this field as a mean over "
                "gcs_benchmark_results.csv; the benchmark rows are summarized by the GCS evaluator."
            ),
            "PCS Weighted": (
                "Layer 4 dataset-level weighted PCS. Use pcs_results/layer4_dataset_summary.csv "
                "column pcs_dataset_weighted."
            ),
            "PCS Median": (
                "Layer 4 dataset-level PCS. Use pcs_results/layer4_dataset_summary.csv "
                "column pcs_dataset."
            ),
        },
        "status": {
            "mfs": "success" if all(r.get("status") == "success" for r in results.values()) else "partial",
            "metric_status": results,
            "generated_by": "mfs.run_all_metrics",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "missing_fields": sorted(k for k, v in metrics.items() if v is None),
        },
    }

    path = out / "csv_metrics.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)

    parent_path = _csv_metrics_parent_path(out)
    if parent_path is not None:
        _merge_csv_metrics_json(parent_path, payload)
    return path


# ---------------------------------------------------------------------------
# Overall summary report
# ---------------------------------------------------------------------------

def _write_overall_summary(
    output_dir, results, total_time,
    test_case_file, base_data_dir, base_pred_dir,
    k_pseudo, B_bootstrap, B_null,
    m_min, ns_min_units, tau_esr, lambda_penalty_esr, min_target_units,
    use_cache=False, n_cache_benchmarks=0,
):
    """生成综合评估报告"""
    path = os.path.join(output_dir, 'overall_metrics_summary.txt')

    with open(path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("综合评估报告 — PCS + ESR + dGCS/NCS + MSS\n")
        f.write("=" * 80 + "\n\n")

        # Overview
        f.write("【评估概览】\n")
        f.write("-" * 80 + "\n")
        f.write(f"Test case 配置:  {test_case_file}\n")
        f.write(f"数据目录:        {base_data_dir}\n")
        f.write(f"预测目录:        {base_pred_dir}\n")
        f.write(f"输出目录:        {output_dir}\n")
        f.write(f"总用时:          {total_time:.1f}s ({total_time/60:.1f} min)\n\n")

        f.write(f"使用缓存:        {'是' if use_cache else '否'}\n")
        if use_cache and n_cache_benchmarks > 0:
            f.write(f"缓存benchmark数:  {n_cache_benchmarks}\n")
        f.write(f"k_pseudo:        {k_pseudo}\n")
        f.write(f"B_bootstrap:     {B_bootstrap}\n")
        f.write(f"B_null:          {B_null}\n\n")

        # Status
        f.write("【评估状态】\n")
        f.write("-" * 80 + "\n")
        for metric, r in results.items():
            icon = "✓" if r['status'] == 'success' else "✗"
            f.write(f"  {icon} {metric.upper()}: {r['status']}")
            f.write(f" ({r['time']:.1f}s)\n")
            if r['status'] == 'failed':
                f.write(f"      Error: {r.get('error', 'unknown')}\n")
        f.write("\n")

        # Per-metric description
        f.write("【指标说明】\n")
        f.write("-" * 80 + "\n\n")

        f.write("1. PCS (Pattern Consistency Score)\n")
        f.write("   目标: 验证预测方向与 ground truth 方向是否一致\n")
        f.write("   支持: UP / DOWN / NS 三种 relation\n")
        f.write("   层级: gene-condition → test_case → benchmark → dataset (4 层)\n")
        f.write("   结果: {output_dir}/pcs_results/\n")
        f.write("   主文件: pcs_comprehensive_summary.txt, pcs_dataset_summary.csv\n\n")

        f.write("2. ESR (Effect Size Recovery)\n")
        f.write("   目标: 验证预测效应量的恢复精度\n")
        f.write("   Evaluable: PCS=1.0 且 relation=UP/DOWN 且 |delta_true| > tau\n")
        f.write(f"   tau={tau_esr}, lambda_penalty={lambda_penalty_esr}\n")
        f.write("   NS 单元不纳入 ESR (无有意义的效应量可恢复)\n")
        f.write("   层级: gene-condition → test_case → benchmark → dataset\n")
        f.write("   结果: {output_dir}/esr_results/\n")
        f.write("   主文件: esr_comprehensive_summary.txt\n\n")

        f.write("3. dGCS + NCS (Direction-stratified Pooled GCS)\n")
        f.write("   dGCS: benchmark 内按 UP/DOWN 分层 pooled Spearman 相关\n")
        f.write("         方向归一化后衡量效应强弱排序恢复度\n")
        f.write("   NCS:  NS units 的一致性 — 模型是否正确预测\"无显著变化\"\n")
        f.write(f"   m_min={m_min}, ns_min_units={ns_min_units}\n")
        f.write("   Bootstrap: cluster bootstrap (以 test_case 为 cluster)\n")
        f.write("   层级: unit → direction-group/NS-group → benchmark → dataset\n")
        f.write("   结果: {output_dir}/gcs_results/\n")
        f.write("   主文件: gcs_comprehensive_summary.txt\n\n")

        f.write("4. MSS (Mechanism Specificity Score)\n")
        f.write("   目标: 验证靶标基因集的效应是否特异于随机基因集背景\n")
        f.write("   MSS = (target_effect - null_median) / null_mad (robust z-score)\n")
        f.write(f"   B_null={B_null}, min_target_units={min_target_units}\n")
        f.write("   NS test case 自动跳过\n")
        f.write("   层级: gene-condition → test_case → benchmark → dataset\n")
        f.write("   结果: {output_dir}/mss_results/\n")
        f.write("   主文件: mss_comprehensive_summary.txt\n\n")

        # Output structure
        f.write("【输出目录结构】\n")
        f.write("-" * 80 + "\n")
        f.write(f"{output_dir}/\n")
        f.write(f"├── overall_metrics_summary.txt    ← 本文件\n")
        f.write(f"├── pcs_results/                   ← PCS 结果\n")
        f.write(f"│   ├── pcs_atomic_results.csv\n")
        f.write(f"│   ├── pcs_testcase_results.csv\n")
        f.write(f"│   ├── pcs_benchmark_results.csv\n")
        f.write(f"│   ├── pcs_dataset_summary.csv\n")
        f.write(f"│   └── pcs_comprehensive_summary.txt\n")
        f.write(f"├── esr_results/                   ← ESR 结果\n")
        f.write(f"│   ├── esr_atomic_results.csv\n")
        f.write(f"│   ├── esr_benchmark_results.csv\n")
        f.write(f"│   ├── esr_dataset_summary.csv\n")
        f.write(f"│   └── esr_comprehensive_summary.txt\n")
        f.write(f"├── gcs_results/                   ← dGCS + NCS 结果\n")
        f.write(f"│   ├── gcs_unit_results.csv\n")
        f.write(f"│   ├── gcs_direction_group_results.csv\n")
        f.write(f"│   ├── gcs_ns_benchmark_results.csv\n")
        f.write(f"│   ├── gcs_benchmark_results.csv\n")
        f.write(f"│   ├── gcs_dataset_summary.csv\n")
        f.write(f"│   └── gcs_comprehensive_summary.txt\n")
        f.write(f"└── mss_results/                   ← MSS 结果\n")
        f.write(f"    ├── mss_unit_effects.csv\n")
        f.write(f"    ├── mss_testcase_results.csv\n")
        f.write(f"    ├── mss_benchmark_results.csv\n")
        f.write(f"    ├── mss_dataset_summary.csv\n")
        f.write(f"    └── mss_comprehensive_summary.txt\n\n")

        # Strategy
        f.write("【评估策略建议】\n")
        f.write("-" * 80 + "\n")
        f.write("四个指标相互补充，建议按以下顺序评估:\n")
        f.write("  1. PCS    → 方向正确性 (定性：预测对方向的基因比例)\n")
        f.write("  2. dGCS   → 组内排序一致性 (定量：同方向基因的效应强弱排序)\n")
        f.write("  3. NCS    → 无变化一致性 (模型是否知道哪些基因不该变)\n")
        f.write("  4. ESR    → 效应量恢复精度 (定量：|delta_pred/delta_true| 接近1)\n")
        f.write("  5. MSS    → 机制特异性 (靶标基因效应是否超越随机背景)\n\n")

        f.write("NS relation 贯穿全部 4 个指标:\n")
        f.write("  - PCS: NS units 的 CI cross zero 判定\n")
        f.write("  - ESR: NS units 排除 (无效应量可恢复)\n")
        f.write("  - NCS: NS units 一致性独立评分\n")
        f.write("  - MSS: NS test case 跳过 (无机制特异性可检测)\n")

    print(f"  Overall report: {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='统一评估入口 — 同时计算 PCS + ESR + dGCS/NCS + MSS 四个指标',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 全部指标, 默认参数
  python run_all_metrics.py

  # 指定输入输出
  python run_all_metrics.py \\
      --test_case_file data/dataset/test_case.json \\
      --base_data_dir data/dataset \\
      --base_pred_dir data/prediction \\
      --output_dir mfs/eval_results

  # 快速模式 (较少 bootstrap)
  python run_all_metrics.py --B_bootstrap 500 --B_null 500

  # 只运行 PCS 和 ESR
  python run_all_metrics.py --metrics pcs esr

  # 高精度模式
  python run_all_metrics.py --B_bootstrap 5000 --B_null 2000

  # 只刷新 CSV-ready JSON，不重新读取 h5ad 或重算指标
  python run_all_metrics.py --refresh_csv_metrics_only \\
      --output_dir mfs/eval_results
        """,
    )

    # 路径
    parser.add_argument('--test_case_file', type=str, default='data/dataset/test_case.json',
                        help='Test case 配置文件路径')
    parser.add_argument('--base_data_dir', type=str, default='data/dataset',
                        help='数据基础目录 (含各 benchmark 子目录)')
    parser.add_argument('--base_pred_dir', type=str, default='data/prediction',
                        help='预测数据基础目录')
    parser.add_argument('--output_dir', type=str, default='mfs/eval_results',
                        help='输出目录')
    parser.add_argument('--refresh_csv_metrics_only', action='store_true',
                        help='只从已有 mfs/*_results CSV 刷新 csv_metrics.json，不读取 h5ad、不重算 MFS')

    # 公共参数
    parser.add_argument('--k_pseudo', type=int, default=20,
                        help='Pseudobulk pseudo-replicates 数 (默认: 20)')
    parser.add_argument('--B_bootstrap', type=int, default=2000,
                        help='PCS/ESR/dGCS Bootstrap 迭代次数 (默认: 2000)')
    parser.add_argument('--B_null', type=int, default=1000,
                        help='MSS null distribution 采样次数 (默认: 1000)')
    parser.add_argument('--sample_col', type=str, default='orig.ident',
                        help='样本 ID 列名 (默认: orig.ident)')
    parser.add_argument('--min_cells_per_group', type=int, default=30,
                        help='每组最小细胞数 (默认: 30)')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='随机种子 (默认: 42)')

    # PCS
    parser.add_argument('--no_overall_pcs', action='store_true',
                        help='PCS: 不计算 overall score')

    # ESR
    parser.add_argument('--tau_esr', type=float, default=0.2,
                        help='ESR 最小效应量阈值 (默认: 0.2)')
    parser.add_argument('--lambda_penalty_esr', type=float, default=0.5,
                        help='ESR IQR 惩罚系数 (默认: 0.5)')

    # dGCS/NCS
    parser.add_argument('--m_min', type=int, default=5,
                        help='dGCS 最小有效 unit 数 (默认: 5)')
    parser.add_argument('--ns_min_units', type=int, default=3,
                        help='NCS 最小 NS unit 数 (默认: 3)')
    parser.add_argument('--ci_level', type=float, default=0.95,
                        help='Bootstrap 置信水平 (默认: 0.95)')

    # MSS
    parser.add_argument('--min_target_units', type=int, default=3,
                        help='MSS 最小 target unit 数 (默认: 3)')

    # 缓存
    parser.add_argument('--no_cache', action='store_true',
                        help='禁用预计算缓存，每个指标独立计算')
    parser.add_argument('--cache_dir', type=str, default=None,
                        help='预计算缓存目录 (默认: {output_dir}/precompute_cache)')

    # 指标选择
    parser.add_argument('--metrics', nargs='+', default=None,
                        choices=['pcs', 'esr', 'gcs', 'mss'],
                        help='指定运行的指标 (默认: 全部). 例: --metrics pcs esr')

    args = parser.parse_args()

    if args.refresh_csv_metrics_only:
        path = _write_csv_ready_metrics_json(
            args.output_dir,
            {
                'pcs': {'status': 'not_rerun', 'time': 0.0},
                'esr': {'status': 'not_rerun', 'time': 0.0},
                'gcs': {'status': 'not_rerun', 'time': 0.0},
                'mss': {'status': 'not_rerun', 'time': 0.0},
            },
        )
        print(f"CSV-ready JSON refreshed from existing MFS CSV files: {path}")
        parent_path = _csv_metrics_parent_path(args.output_dir)
        if parent_path is not None:
            print(f"Parent CSV-ready JSON updated: {parent_path}")
        return

    run_all_metrics(
        test_case_file=args.test_case_file,
        base_data_dir=args.base_data_dir,
        base_pred_dir=args.base_pred_dir,
        output_dir=args.output_dir,
        k_pseudo=args.k_pseudo,
        B_bootstrap=args.B_bootstrap,
        B_null=args.B_null,
        sample_col=args.sample_col,
        calculate_overall_pcs=not args.no_overall_pcs,
        tau_esr=args.tau_esr,
        lambda_penalty_esr=args.lambda_penalty_esr,
        m_min=args.m_min,
        ns_min_units=args.ns_min_units,
        ci_level=args.ci_level,
        min_cells_per_group=args.min_cells_per_group,
        random_seed=args.random_seed,
        min_target_units=args.min_target_units,
        use_cache=not args.no_cache,
        cache_dir=args.cache_dir,
        metrics=args.metrics,
    )


if __name__ == '__main__':
    main()
