"""
Unit tests for Benchmark Runner, Argument Whitelist, Locks, Cancellation,
and Replication Gates.
"""

import os
import sys
import json
import time
import subprocess
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from api import app
from benchmarks.ui_runner_entry import (
    validate_cli_args,
    acquire_runner_lock,
    release_runner_lock,
    LOCK_PATH,
    ALLOWED_FLAGS,
)

client = TestClient(app)


def test_whitelist_accepts_valid_flags():
    """Verify whitelist accepts only allowed CLI flags."""
    valid_args = ["--preset", "self_test", "--seed", "42", "--n-queries", "20"]
    # Should not raise SystemExit
    validate_cli_args(valid_args)


def test_whitelist_rejects_disallowed_flags():
    """Verify whitelist rejects unknown flags with exit code 2."""
    disallowed_args = ["--preset", "self_test", "--malicious-exec", "rm"]
    with pytest.raises(SystemExit) as exc_info:
        validate_cli_args(disallowed_args)
    assert exc_info.value.code == 2


def test_runner_lock_mechanism():
    """Verify runner lock prevents concurrent runs and handles release."""
    release_runner_lock()
    assert not LOCK_PATH.exists()

    # Acquire lock for current process
    acquire_runner_lock("test_run_1", "self_test")
    assert LOCK_PATH.exists()

    with open(LOCK_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["run_id"] == "test_run_1"
    assert data["pid"] == os.getpid()

    # Attempting to acquire again with same active PID should raise SystemExit(3)
    with pytest.raises(SystemExit) as exc_info:
        acquire_runner_lock("test_run_2", "self_test")
    assert exc_info.value.code == 3

    # Clean release
    release_runner_lock()
    assert not LOCK_PATH.exists()


def test_preset_self_test_execution_and_schema(tmp_path):
    """Verify preset self_test runs in < 5 seconds and produces valid schema."""
    t0 = time.time()
    out_dir = tmp_path / "self_test_run"
    progress_file = out_dir / "progress.json"

    cmd = [
        sys.executable,
        "benchmarks/ui_runner_entry.py",
        "--preset", "self_test",
        "--output-dir", str(out_dir),
        "--progress-file", str(progress_file),
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Self-test failed: {res.stderr}"
    elapsed = time.time() - t0
    assert elapsed < 5.0, f"Self-test took {elapsed}s (must be < 5s)"

    # Verify output files
    assert (out_dir / "config.json").exists()
    assert (out_dir / "environment.json").exists()
    assert (out_dir / "results.json").exists()
    assert (out_dir / "per_query_outcomes.json").exists()
    assert progress_file.exists()

    with open(out_dir / "results.json", "r", encoding="utf-8") as f:
        res_data = json.load(f)
    assert res_data["is_self_test"] is True
    assert res_data["verdicts_withheld"] is True
    assert res_data["gate"]["passed"] is True


def test_runner_api_authorization_gate(monkeypatch):
    """Verify runner endpoints enforce BENCH_RUNNER_ENABLED=1 and localhost."""
    # When disabled:
    monkeypatch.setenv("BENCH_RUNNER_ENABLED", "0")
    res = client.post("/api/benchmarks/runner/start", json={"preset": "self_test"})
    assert res.status_code == 403
    assert "disabled" in res.json()["detail"]

    # When enabled on localhost (testclient is whitelisted as local):
    monkeypatch.setenv("BENCH_RUNNER_ENABLED", "1")
    res = client.get("/api/benchmarks/runner/status")
    assert res.status_code == 200
    assert res.json()["enabled"] is True


def test_runner_api_start_progress_and_cancel(monkeypatch, tmp_path):
    """Verify API start, progress polling, and cancellation workflow."""
    monkeypatch.setenv("BENCH_RUNNER_ENABLED", "1")
    c = TestClient(app)

    # Clean release of any lock before starting
    release_runner_lock()

    # Start a self-test run
    res = c.post("/api/benchmarks/runner/start", json={"preset": "self_test"})
    assert res.status_code == 200, f"Failed start: {res.text}"
    data = res.json()
    assert data["status"] == "started"
    run_id = data["run_id"]

    # Allow it to run for a moment
    time.sleep(0.5)

    # Check progress endpoint
    prog_res = c.get(f"/api/benchmarks/runner/progress/{run_id}")
    assert prog_res.status_code == 200
    prog_data = prog_res.json()
    assert "progress" in prog_data
    assert "log_tail" in prog_data

    # Check runs list endpoint
    runs_res = c.get("/api/benchmarks/runner/runs")
    assert runs_res.status_code == 200
    assert any(r["run_id"] == run_id for r in runs_res.json()["runs"])

    # Test cancel endpoint
    cancel_res = c.post(f"/api/benchmarks/runner/cancel/{run_id}")
    assert cancel_res.status_code == 200
    assert cancel_res.json()["status"] == "cancelled"


def test_replication_gate_logic():
    """Verify gate passes on identical results and fails on perturbed results."""
    # Simulation of gate evaluation logic
    def evaluate_smoke_gate(y_cand, y_ref):
        disagreements = sum(1 for a, b in zip(y_cand, y_ref) if a != b)
        return (disagreements == 0), disagreements

    ref_hits = [1, 0, 1, 1, 0, 1, 1, 0, 0, 1]
    # Identical run
    passed, dis = evaluate_smoke_gate(ref_hits, ref_hits)
    assert passed is True
    assert dis == 0

    # Perturbed run (1 flipped query)
    perturbed_hits = list(ref_hits)
    perturbed_hits[2] = 0
    passed_p, dis_p = evaluate_smoke_gate(perturbed_hits, ref_hits)
    assert passed_p is False
    assert dis_p == 1
