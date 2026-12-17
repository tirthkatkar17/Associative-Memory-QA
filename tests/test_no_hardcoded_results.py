"""
Enforces the strict project rule: NO HARD-CODED BENCHMARK RESULTS IN UI SOURCE FILES.
All numbers, tables, CIs, and verdicts must be read dynamically from JSON artifacts at runtime.
"""

import re
from pathlib import Path
import pytest

UI_FILES = [
    Path("static/index.html"),
    Path("static/benchmark_dashboard.js"),
    Path("app.py")
]

# Characteristic reference benchmark numbers that must NEVER appear as hardcoded strings/literals in UI markup
DISTINCTIVE_BENCHMARK_VALUES = [
    "79.67%",
    "30.33%",
    "60.67%",
    "85.00%",
    "82.67%",
    "33.67%",
    "64.00%",
    "83.67%",
    "36.67%",
    "65.00%",
    "81.67%",
    "32.67%",
    "56.00%",
    "+5.33 pt",
    "+6.67 pt",
    "+3.33 pt",
    "+17.54 pt",
    "0.8504",
    "0.7863",
    "0.9003"
]


def test_ui_contains_no_hardcoded_benchmark_metrics():
    """Scans frontend UI source files for any hardcoded reference benchmark metrics."""
    violations = []

    for file_path in UI_FILES:
        if not file_path.exists():
            continue
        content = file_path.read_text(encoding="utf-8")
        
        for val in DISTINCTIVE_BENCHMARK_VALUES:
            # Check for direct occurrences in UI markup
            if val in content:
                violations.append(f"{file_path}: found hardcoded benchmark value '{val}'")

    assert not violations, "Violations of 'no hardcoded results' rule found:\n" + "\n".join(violations)
