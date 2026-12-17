"""
Unit tests for the Benchmark Dashboard backend endpoints.
Verifies registry loading, dynamic claims generation, preflight, and schema integrity.
"""

import pytest
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)


def test_get_benchmark_registry():
    res = client.get("/api/benchmarks/registry")
    assert res.status_code == 200
    data = res.json()
    assert "studies" in data
    assert len(data["studies"]) == 20
    assert "reranked_phase3_results" in data["studies"]
    assert "phase0_replication_results" in data["studies"]


def test_get_study_results():
    res = client.get("/api/benchmarks/results/reranked_phase3_results")
    assert res.status_code == 200
    data = res.json()
    assert "provenance" in data
    assert "git_commit" in data["provenance"]
    assert "data" in data
    assert "datasets" in data["data"]


def test_get_benchmark_claims():
    res = client.get("/api/benchmarks/claims")
    assert res.status_code == 200
    data = res.json()
    assert "claims" in data
    assert len(data["claims"]) == 5
    claim_titles = [c["title"] for c in data["claims"]]
    assert any("Claim 1" in t for t in claim_titles)
    assert any("Claim 2" in t for t in claim_titles)
    assert any("Claim 3" in t for t in claim_titles)
    assert any("Claim 4" in t for t in claim_titles)
    assert any("Claim 5" in t for t in claim_titles)
    # Check claim 1 verdict
    c1 = next(c for c in data["claims"] if "Claim 1" in c["title"])
    assert c1["verdict"] == "SUPPORTED"
    # Check claim 3 verdict
    c3 = next(c for c in data["claims"] if "Claim 3" in c["title"])
    assert c3["verdict"] == "NOT SUPPORTED"
    # Check claim 4 verdict
    c4 = next(c for c in data["claims"] if "Claim 4" in c["title"])
    assert c4["verdict"] == "NOT DEMONSTRATED" or c4["verdict"] == "NOT SUPPORTED"


def test_get_preflight_and_open_items():
    res_pf = client.get("/api/benchmarks/preflight")
    assert res_pf.status_code == 200
    pf = res_pf.json()
    assert "offline_ready" in pf
    assert "cpu" in pf["environment"]
    assert "hardware_note" in pf["environment"]
    assert "embedding_caches" in pf


def test_get_benchmark_families():
    res = client.get("/api/benchmarks/families")
    assert res.status_code == 200
    data = res.json()
    assert "families" in data
    fam_dict = {f["family_id"]: f["size"] for f in data["families"]}
    assert fam_dict["Family 1"] == 12
    assert fam_dict["Family 2"] == 9
    assert fam_dict["Family 3"] == 6
    assert fam_dict["Family S"] == 36
    assert fam_dict["Family C"] == 21
    assert fam_dict["Phase 4 Family"] == 15

    res_oi = client.get("/api/benchmarks/open-items")
    assert res_oi.status_code == 200
    oi = res_oi.json()
    assert "markdown" in oi
    assert "MuSiQue Dev Baseline Differences" in oi["markdown"]


def test_get_summary_table():
    res = client.get("/api/benchmarks/summary-table")
    assert res.status_code == 200
    data = res.json()
    assert "rows" in data
    assert "provenance" in data
    assert len(data["rows"]) == 18  # 3 datasets x 6 finalist methods
    methods = set(r["method"] for r in data["rows"])
    assert "Baseline G2->E" in methods
    assert "R1-K10" in methods
    assert "R1-K50" in methods
    assert "R3 (Hopfield Readout)" in methods
    assert "R4 (Gated Iteration)" in methods
