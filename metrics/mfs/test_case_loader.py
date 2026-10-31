"""Shared utility for loading test case definitions.

Accepts a central JSON file, a single per-benchmark file, or a directory
of per-benchmark files.
"""

import json
from pathlib import Path


def get_test_case_cell_type(
    test_case: dict, source_type: str = None, *, optional: bool = True
):
    """Require an explicit cell type for patient samples.

    ``optional`` preserves each runner's existing behavior for other sources:
    GCS/MSS accept optional cell-type filters; PCS/ESR/precompute do not.
    Patient samples never fall back to ``default_cell_subset``.
    """
    if source_type == 'patient_sample' or test_case.get('source_type') == 'patient_sample':
        cell_type = test_case.get('cell_type')
        if not isinstance(cell_type, str) or not cell_type.strip():
            raise ValueError("数据错误")
        return cell_type
    if optional:
        return test_case.get('cell_type', test_case.get('default_cell_subset'))
    return None


def validate_benchmark_cell_types(benchmark: dict):
    """Validate every patient test case before reading data or using caches."""
    for test_case in benchmark.get('test_cases', []):
        get_test_case_cell_type(test_case, benchmark.get('source_type'), optional=False)


def load_test_cases(path: str) -> tuple[list[dict], str]:
    """Load benchmark definitions from path.

    Returns (benchmarks_list, description_string).
    """
    p = Path(path)

    if p.is_dir():
        benchmarks = []
        for tc_file in sorted(p.glob("*/test_case.json")):
            with open(tc_file, encoding="utf-8") as f:
                benchmarks.append(json.load(f))
        for benchmark in benchmarks:
            validate_benchmark_cell_types(benchmark)
        return benchmarks, "Aggregated from per-benchmark test_case.json files."

    with open(p, encoding="utf-8") as f:
        data = json.load(f)

    if "benchmarks" in data:
        for benchmark in data["benchmarks"]:
            validate_benchmark_cell_types(benchmark)
        return data["benchmarks"], data.get("description", "")

    # Single per-benchmark file
    if "benchmark_id" in data:
        validate_benchmark_cell_types(data)
        return [data], ""

    return [], ""
