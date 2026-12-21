"""
Unit tests for Page B: Mathematical Formulation & Interactive Explorer.
Verifies all 5 formal invariant properties, length bias, and API endpoints.
"""

import json
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import app
from core.benchmark_api import (
    _run_explorer_simulation,
    TOY_CORPUS_PATH,
    IDENTITY_AUDIT_PATH,
)

client = TestClient(app)


@pytest.fixture(scope="module")
def toy_corpus():
    assert TOY_CORPUS_PATH.exists(), "Toy corpus must exist"
    with open(TOY_CORPUS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def test_identity_audit_endpoint():
    """Verify identity audit endpoint reports PASS across all 5 conditions."""
    res = client.get("/api/benchmarks/identity-audit")
    assert res.status_code == 200
    data = res.json()
    assert "datasets" in data
    assert "HotpotQA (Distractor)" in data["datasets"]
    for ds, val in data["datasets"].items():
        audits = val["identity_audits"]
        assert audits["test_a_cosine_equivalence"]["status"] == "PASS"
        assert audits["test_b_beta_infinity_limit"]["status"] == "PASS"
        assert audits["test_c_hybrid_logit_fusion"]["status"] == "PASS"
        assert audits["test_d_single_vector_invariance"]["status"] == "PASS"
        assert audits["test_e_corpus_only_transforms"]["status"] == "PASS"


def test_explorer_corpus_endpoint():
    """Verify toy corpus metadata endpoint."""
    res = client.get("/api/benchmarks/explorer/corpus")
    assert res.status_code == 200
    data = res.json()
    assert data["passages_count"] == 12
    assert len(data["queries"]) == 3


def test_toy_explorer_cosine_equivalence_m1(toy_corpus):
    """Property 1: When m_d=1 for all passages and eta=gamma=0, ranking is identical to cosine."""
    passages = toy_corpus["passages"]
    query = toy_corpus["queries"][0]

    # Create synthetic single-vector passages (m_d=1, sentence_vector == doc_vector)
    passages_m1 = []
    for p in passages:
        p_copy = dict(p)
        p_copy["m_d"] = 1
        p_copy["sentence_vectors"] = [p["doc_vector"]]
        passages_m1.append(p_copy)

    # Test with varying beta
    for beta in [0.1, 1.0, 10.0, 50.0]:
        res = _run_explorer_simulation(
            passages=passages_m1,
            query_obj=query,
            beta=beta,
            eta=0.0,
            gamma=0.0,
            pooling="log_mean_exp",
            n_iter=0,
            alpha=0.5,
        )
        assert res["identical_to_cosine"] is True, f"Failed cosine equivalence at beta={beta}"


def test_toy_explorer_large_beta_equals_max(toy_corpus):
    """Property 2: Large beta (>= 30) produces rankings equivalent to max-pooling."""
    passages = toy_corpus["passages"]
    query = toy_corpus["queries"][0]

    # Compute with large beta and log_mean_exp
    res_large_beta = _run_explorer_simulation(
        passages=passages,
        query_obj=query,
        beta=40.0,
        eta=0.0,
        gamma=0.0,
        pooling="log_mean_exp",
        n_iter=0,
        alpha=0.5,
    )
    ranking_large_beta = [r["id"] for r in res_large_beta["ranking"]]

    # Compute with exact max pooling
    res_max = _run_explorer_simulation(
        passages=passages,
        query_obj=query,
        beta=1.0,
        eta=0.0,
        gamma=0.0,
        pooling="max",
        n_iter=0,
        alpha=0.5,
    )
    ranking_max = [r["id"] for r in res_max["ranking"]]

    assert ranking_large_beta == ranking_max, "Large beta must equal max-pooling ranking"


def test_toy_explorer_small_beta_lme_equals_mean(toy_corpus):
    """Property 3: Small beta (<= 0.05) with Log-Mean-Exp produces rankings equivalent to mean-pooling."""
    passages = toy_corpus["passages"]
    query = toy_corpus["queries"][0]

    # Compute with small beta and log_mean_exp
    res_small_beta = _run_explorer_simulation(
        passages=passages,
        query_obj=query,
        beta=0.01,
        eta=0.0,
        gamma=0.0,
        pooling="log_mean_exp",
        n_iter=0,
        alpha=0.5,
    )
    ranking_small_beta = [r["id"] for r in res_small_beta["ranking"]]

    # Compute with exact mean pooling
    res_mean = _run_explorer_simulation(
        passages=passages,
        query_obj=query,
        beta=1.0,
        eta=0.0,
        gamma=0.0,
        pooling="mean",
        n_iter=0,
        alpha=0.5,
    )
    ranking_mean = [r["id"] for r in res_mean["ranking"]]

    assert ranking_small_beta == ranking_mean, "Small beta LME must equal mean-pooling ranking"


def test_toy_explorer_raw_lse_differs_from_mean_due_to_length_bias(toy_corpus):
    """Property 4: Raw LSE at small beta differs from mean-pooling when m_d varies (length bias)."""
    passages = toy_corpus["passages"]
    query = toy_corpus["queries"][0]

    # Compute with small beta and raw_lse
    res_raw_lse = _run_explorer_simulation(
        passages=passages,
        query_obj=query,
        beta=0.05,
        eta=0.0,
        gamma=0.0,
        pooling="raw_lse",
        n_iter=0,
        alpha=0.5,
    )
    ranking_raw_lse = [r["id"] for r in res_raw_lse["ranking"]]

    # Compute with mean pooling
    res_mean = _run_explorer_simulation(
        passages=passages,
        query_obj=query,
        beta=1.0,
        eta=0.0,
        gamma=0.0,
        pooling="mean",
        n_iter=0,
        alpha=0.5,
    )
    ranking_mean = [r["id"] for r in res_mean["ranking"]]

    # Because m_d varies from 1 to 6, raw LSE heavily shifts long passages up
    assert ranking_raw_lse != ranking_mean, "Raw LSE at small beta must differ from mean-pooling due to length bias"
    assert res_raw_lse["length_bias_summary"]["max_rank_shift"] > 0


def test_single_vector_invariant_to_beta(toy_corpus):
    """Property 5: Single vector per document is invariant to beta."""
    passages = toy_corpus["passages"]
    query = toy_corpus["queries"][1]

    # Take the single-sentence passages (m_d=1)
    p_single = [p for p in passages if p["m_d"] == 1]
    assert len(p_single) >= 2

    scores_beta_low = []
    scores_beta_high = []
    for p in p_single:
        res_low = _run_explorer_simulation(
            passages=[p],
            query_obj=query,
            beta=0.1,
            eta=0.0,
            gamma=0.0,
            pooling="log_mean_exp",
            n_iter=0,
            alpha=0.5,
        )
        res_high = _run_explorer_simulation(
            passages=[p],
            query_obj=query,
            beta=25.0,
            eta=0.0,
            gamma=0.0,
            pooling="log_mean_exp",
            n_iter=0,
            alpha=0.5,
        )
        scores_beta_low.append(res_low["ranking"][0]["total_score"])
        scores_beta_high.append(res_high["ranking"][0]["total_score"])

    # For m_d=1, score is invariant to beta (within float precision)
    for s_low, s_high in zip(scores_beta_low, scores_beta_high):
        assert abs(s_low - s_high) < 1e-4, f"Single vector score changed with beta: {s_low} vs {s_high}"


def test_explorer_post_endpoint():
    """Verify HTTP POST /api/benchmarks/explorer with parameters."""
    payload = {
        "query_idx": 0,
        "beta": 2.5,
        "eta": 0.2,
        "gamma": 0.3,
        "pooling": "log_mean_exp",
        "n_iter": 1,
        "alpha": 0.5,
    }
    res = client.post("/api/benchmarks/explorer", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "ranking" in data
    assert len(data["ranking"]) == 12
    assert "identical_to_cosine" in data
    assert "length_bias_summary" in data
    assert data["parameters"]["beta"] == 2.5
