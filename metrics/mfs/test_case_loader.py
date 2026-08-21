"""Shared utility for loading test case definitions.

Accepts a central JSON file, a single per-benchmark file, or a directory
of per-benchmark files.
"""

import json
from pathlib import Path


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
        return benchmarks, "Aggregated from per-benchmark test_case.json files."

    with open(p, encoding="utf-8") as f:
        data = json.load(f)

    if "benchmarks" in data:
        return data["benchmarks"], data.get("description", "")

    # Single per-benchmark file
    if "benchmark_id" in data:
        return [data], ""

    return [], ""
