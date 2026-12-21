"""
Unit tests for the live demo retrieval endpoints and engine (Part 3).
"""

import pytest
from fastapi.testclient import TestClient
from api import app
from core.demo_engine import DemoEngine

client = TestClient(app)


def test_demo_status_endpoint():
    resp = client.get("/api/benchmarks/demo/status")
    assert resp.status_code == 200
    data = resp.json()
    assert "status" in data
    assert data["corpus_ready"] is True
    assert data["questions_ready"] is True
    assert data["corpus_size"] > 0
    assert data["questions_count"] >= 20


def test_demo_questions_endpoint():
    resp = client.get("/api/benchmarks/demo/questions")
    assert resp.status_code == 200
    data = resp.json()
    assert "questions" in data
    assert len(data["questions"]) >= 20
    q0 = data["questions"][0]
    assert "id" in q0
    assert "question" in q0
    assert "gold_titles" in q0
    assert "question_type" in q0


def test_demo_query_multihop_r1_k10():
    payload = {
        "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
        "pipeline": "r1_k10",
        "gold_titles": ["Scott Derrickson", "Ed Wood"],
        "show_gold": True
    }
    resp = client.post("/api/benchmarks/demo/query", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "disclaimer" in data
    assert "demo, not a benchmark result" in data["disclaimer"].lower()
    assert data["pipeline"] == "r1_k10"
    assert data["p1"] is not None
    assert "title" in data["p1"]
    assert data["step2_query"] is not None
    assert len(data["top10"]) == 10
    assert "latency_split" in data
    assert data["latency_split"]["total_ms"] > 0
    assert data["gold_found_in_top10"] >= 1


def test_demo_query_single_hop_cosine():
    payload = {
        "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
        "pipeline": "cosine",
        "gold_titles": ["Scott Derrickson", "Ed Wood"],
        "show_gold": False
    }
    resp = client.post("/api/benchmarks/demo/query", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["pipeline"] == "cosine"
    assert data["p1"] is None
    assert data["step2_query"] is None
    assert len(data["top10"]) == 10


def test_demo_query_custom_text():
    payload = {
        "question": "What is the capital of Belarus?",
        "pipeline": "hybrid",
        "gold_titles": ["Minsk"],
        "show_gold": True
    }
    resp = client.post("/api/benchmarks/demo/query", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["top10"]) == 10


def test_demo_empty_query_rejected():
    payload = {
        "question": "   ",
        "pipeline": "r1_k10"
    }
    resp = client.post("/api/benchmarks/demo/query", json=payload)
    assert resp.status_code == 400
