"""
Registry and schema validation tests for all 20 benchmark result files.
Ensures that missing keys yield a clear informative message rather than unhandled crashes.
"""

import json
from pathlib import Path
import pytest

from core.benchmark_api import REGISTRY_PATH, get_benchmark_registry


def test_registry_file_validity():
    """Verify registry exists and specifies 20 valid studies."""
    assert REGISTRY_PATH.exists(), f"Missing registry at {REGISTRY_PATH}"
    reg = get_benchmark_registry()
    studies = reg.get("studies", {})
    assert len(studies) == 20, f"Expected 20 registered studies, found {len(studies)}"

    for study_id, meta in studies.items():
        assert "file_path" in meta, f"Study {study_id} missing file_path"
        assert "producing_script" in meta, f"Study {study_id} missing producing_script"
        assert "metric_keys" in meta, f"Study {study_id} missing metric_keys"
        assert "datasets" in meta, f"Study {study_id} missing datasets"
        assert meta["status"] == "found", f"Study {study_id} status is not found: {meta.get('status')}"


def has_key_recursive(obj, target_key):
    if isinstance(obj, dict):
        if target_key in obj:
            return True
        return any(has_key_recursive(v, target_key) for v in obj.values())
    elif isinstance(obj, list):
        return any(has_key_recursive(item, target_key) for item in obj)
    return False


def test_all_registered_files_exist_and_match_schema():
    """Validates that each result file contains its required metric keys without crashing."""
    reg = get_benchmark_registry()
    studies = reg["studies"]

    for study_id, meta in studies.items():
        p = Path(meta["file_path"])
        assert p.exists(), f"File {p} for study {study_id} does not exist"

        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            pytest.fail(f"Failed to parse JSON for {study_id} at {p}: {e}")

        # Check keys recursively
        for req_key in meta.get("metric_keys", []):
            found_key = has_key_recursive(data, req_key)
            assert found_key, f"Expected metric key '{req_key}' anywhere in {study_id} ({p})"
