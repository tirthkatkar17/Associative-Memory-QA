"""
Tests frontend integration for the Benchmark Dashboard.
Verifies that static/index.html and static/benchmark_dashboard.js contain all required
Page A, Page C, and Page F elements, subtabs, scripts, and endpoints.
"""

from pathlib import Path
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

INDEX_PATH = Path("static/index.html")
JS_PATH = Path("static/benchmark_dashboard.js")


def test_index_html_contains_benchmark_navigation_and_containers():
    assert INDEX_PATH.exists(), "static/index.html must exist"
    html = INDEX_PATH.read_text(encoding="utf-8")

    # Navigation rail button
    assert 'id="nav-btn-benchmarks"' in html
    assert "switchMainWorkspace('benchmarks')" in html
    assert 'id="rail-active-benchmarks"' in html

    # Main view container
    assert 'id="view-benchmarks"' in html

    # Sub-tabs
    assert 'id="bench-tab-overview"' in html
    assert 'id="bench-tab-explorer"' in html
    assert 'id="bench-tab-methodology"' in html

    # Page A (Overview)
    assert 'id="benchmarks-preflight-banner"' in html
    assert 'id="equation-proposed-container"' in html
    assert 'id="equation-revised-container"' in html
    assert 'id="claims-cards-grid"' in html
    assert 'id="summary-what-helped"' in html
    assert 'id="summary-what-did-not"' in html
    assert 'id="summary-limitations"' in html

    # Page C (Results Explorer)
    assert 'id="explorer-study-select"' in html
    assert 'id="explorer-dataset-filter"' in html
    assert 'id="explorer-diff-toggle"' in html
    assert 'id="explorer-provenance-box"' in html
    assert 'id="explorer-table-container"' in html
    assert 'id="chart-all10-bars"' in html
    assert 'id="chart-pareto-scatter"' in html

    # Page F (Methodology & Provenance)
    assert 'id="methodology-registry-table"' in html
    assert 'id="methodology-open-items-container"' in html

    # Script tag
    assert '<script src="/benchmark_dashboard.js"></script>' in html


def test_benchmark_dashboard_js_served_and_valid():
    assert JS_PATH.exists(), "static/benchmark_dashboard.js must exist"
    js_code = JS_PATH.read_text(encoding="utf-8")

    # Key functions present
    assert "function initBenchmarkDashboard" in js_code
    assert "function switchBenchmarkTab" in js_code
    assert "function loadBenchmarkOverview" in js_code
    assert "function loadResultsExplorer" in js_code
    assert "function loadMethodology" in js_code
    assert "function exportTableToCSV" in js_code

    # Static file serving via FastAPI
    res = client.get("/benchmark_dashboard.js")
    assert res.status_code == 200
    assert "initBenchmarkDashboard" in res.text


def test_switch_main_workspace_handles_benchmarks():
    html = INDEX_PATH.read_text(encoding="utf-8")
    assert "'benchmarks'" in html
    assert "if (view === 'benchmarks') initBenchmarkDashboard();" in html
