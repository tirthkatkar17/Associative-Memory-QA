"""
Hopfield Memory Benchmark Evaluation Suite
==========================================
Computes standard information retrieval metrics and thermodynamic stability:
- Recall@1, Recall@3, Recall@5
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG@5)
- Attractor Basin Stability & Convergence Depth
- Retrieval Latency (ms)
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Union

import numpy as np
import torch

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.embeddings import EmbeddingEngine
from core.hopfield_hierarchical import HierarchicalHopfieldMemory


def compute_dcg_at_k(relevance_scores: List[float], k: int) -> float:
    """Computes Discounted Cumulative Gain at rank k."""
    r = np.asarray(relevance_scores, dtype=float)[:k]
    if r.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, r.size + 2))
    return float(np.sum(r / discounts))


def compute_ndcg_at_k(retrieved_ids: List[str], gold_ids: Set[str], k: int) -> float:
    """
    Computes Normalized Discounted Cumulative Gain at rank k with binary relevance.
    If no relevant items are retrieved, returns 0.0.
    """
    if not gold_ids or not retrieved_ids:
        return 0.0

    retrieved_k = retrieved_ids[:k]
    relevance = [1.0 if rid in gold_ids else 0.0 for rid in retrieved_k]
    dcg = compute_dcg_at_k(relevance, k)

    # Ideal DCG: top items are all relevant up to min(|gold|, k)
    ideal_count = min(len(gold_ids), k)
    ideal_relevance = [1.0] * ideal_count + [0.0] * (k - ideal_count)
    idcg = compute_dcg_at_k(ideal_relevance, k)

    if idcg <= 0.0:
        return 0.0
    return float(dcg / idcg)


def compute_reciprocal_rank(retrieved_ids: List[str], gold_ids: Set[str]) -> float:
    """Computes Reciprocal Rank (1/rank). Returns 0.0 on a miss."""
    for idx, rid in enumerate(retrieved_ids):
        if rid in gold_ids:
            return 1.0 / (idx + 1)
    return 0.0


def compute_recall_at_k(retrieved_ids: List[str], gold_ids: Set[str], k: int) -> float:
    """Computes Recall@k: 1.0 if any gold ID is in top-k, else 0.0."""
    retrieved_k = set(retrieved_ids[:k])
    if any(gid in retrieved_k for gid in gold_ids):
        return 1.0
    return 0.0


def run_hopfield_benchmark(
    output_json: Optional[str] = None,
    include_negative_distractor: bool = True
) -> Dict[str, Any]:
    """
    Runs benchmark evaluation across ground-truth target documents.
    Unlike legacy code, misses are NOT forced to rank 1; standard IR definitions are enforced.
    """
    embedder = EmbeddingEngine(model_name="all-MiniLM-L6-v2")
    memory = HierarchicalHopfieldMemory(embedding_dim=embedder.embedding_dim)

    # Benchmark corpus with explicit unique chunk_id and doc_id
    corpus = [
        {
            "chunk_id": "chunk_yarn",
            "doc_id": "d1",
            "text": "Yet Another Resource Negotiator (YARN) coordinates Hadoop compute resources and schedules batch jobs.",
            "source": "yarn.txt"
        },
        {
            "chunk_id": "chunk_spark",
            "doc_id": "d2",
            "text": "Apache Spark uses Resilient Distributed Datasets (RDD) for fast in-memory fault-tolerant parallel computation.",
            "source": "spark.txt"
        },
        {
            "chunk_id": "chunk_hopfield",
            "doc_id": "d3",
            "text": "Continuous modern Hopfield networks store patterns with exponential storage capacity governed by temperature inverse beta.",
            "source": "hopfield.txt"
        },
        {
            "chunk_id": "chunk_postgres",
            "doc_id": "d4",
            "text": "PostgreSQL provides relational ACID guarantees, transactional isolation, and multi-version concurrency control.",
            "source": "postgres.txt"
        },
        {
            "chunk_id": "chunk_k8s",
            "doc_id": "d5",
            "text": "Kubernetes container orchestration automates scaling, rolling deployments, and self-healing container pods.",
            "source": "k8s.txt"
        }
    ]

    texts = [c["text"] for c in corpus]
    embeddings = embedder.embed_texts(texts)
    memory.ingest_chunks(corpus, embeddings)

    # Queries with known ground-truth targets (using both chunk_id and doc_id)
    eval_queries = [
        {
            "query": "What does YARN coordinate in Hadoop clusters?",
            "gold_ids": {"chunk_yarn", "d1"}
        },
        {
            "query": "How does Apache Spark achieve in-memory distributed computation?",
            "gold_ids": {"chunk_spark", "d2"}
        },
        {
            "query": "What is the storage capacity of continuous modern Hopfield networks?",
            "gold_ids": {"chunk_hopfield", "d3"}
        },
        {
            "query": "How does PostgreSQL handle ACID transactions and concurrency?",
            "gold_ids": {"chunk_postgres", "d4"}
        },
        {
            "query": "What system automates container deployment and self-healing pods?",
            "gold_ids": {"chunk_k8s", "d5"}
        }
    ]

    if include_negative_distractor:
        # Deliberate out-of-domain query with nonexistent target to test miss handling
        eval_queries.append({
            "query": "What is the atmospheric composition of Jupiter's moon Europa?",
            "gold_ids": {"nonexistent_doc_id"}
        })

    recall_at_1: List[float] = []
    recall_at_3: List[float] = []
    recall_at_5: List[float] = []
    rr_scores: List[float] = []
    ndcg_scores: List[float] = []
    latencies_ms: List[float] = []
    energies: List[float] = []
    query_details: List[Dict[str, Any]] = []

    for item in eval_queries:
        q = item["query"]
        gold_ids = item["gold_ids"]

        t0 = time.perf_counter()
        q_emb = embedder.embed_query(q)
        res = memory.retrieve(q, q_emb, top_k=5)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        latencies_ms.append(dt_ms)
        energies.append(float(res.energy))

        # Collect retrieved IDs preserving rank order
        seen_ids = set()
        ordered_ids: List[str] = []
        for c in (res.core_attractors + res.associative_bridges):
            cid = c.get("chunk_id") or c.get("doc_id")
            if cid and cid not in seen_ids:
                seen_ids.add(cid)
                ordered_ids.append(cid)
            did = c.get("doc_id")
            if did and did not in seen_ids:
                seen_ids.add(did)
                ordered_ids.append(did)

        # Standard IR metrics
        r1 = compute_recall_at_k(ordered_ids, gold_ids, 1)
        r3 = compute_recall_at_k(ordered_ids, gold_ids, 3)
        r5 = compute_recall_at_k(ordered_ids, gold_ids, 5)
        rr = compute_reciprocal_rank(ordered_ids, gold_ids)
        ndcg5 = compute_ndcg_at_k(ordered_ids, gold_ids, 5)

        recall_at_1.append(r1)
        recall_at_3.append(r3)
        recall_at_5.append(r5)
        rr_scores.append(rr)
        ndcg_scores.append(ndcg5)

        query_details.append({
            "query": q,
            "gold_ids": list(gold_ids),
            "retrieved_ids": ordered_ids,
            "recall@1": r1,
            "recall@3": r3,
            "recall@5": r5,
            "reciprocal_rank": rr,
            "ndcg@5": ndcg5,
            "latency_ms": round(dt_ms, 2),
            "attractor_energy": float(res.energy),
            "is_grounded": bool(res.is_grounded)
        })

    metrics = {
        "num_queries": len(eval_queries),
        "recall_at_1": float(np.mean(recall_at_1)),
        "recall_at_3": float(np.mean(recall_at_3)),
        "recall_at_5": float(np.mean(recall_at_5)),
        "mean_reciprocal_rank_mrr": float(np.mean(rr_scores)),
        "ndcg_at_5": float(np.mean(ndcg_scores)),
        "avg_latency_ms": float(np.mean(latencies_ms)),
        "mean_attractor_energy": float(np.mean(energies)),
        "memory_stats": memory.get_stats(),
        "query_details": query_details
    }

    if output_json:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved benchmark results to {out_path}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hopfield Memory Benchmark Evaluation Suite")
    parser.add_argument("--output", type=str, default="eval/benchmark_results.json", help="Path to save JSON metrics")
    parser.add_argument("--no-distractor", action="store_true", help="Exclude negative distractor query")
    args = parser.parse_args()

    results = run_hopfield_benchmark(
        output_json=args.output,
        include_negative_distractor=not args.no_distractor
    )
    print("\nHopfield Benchmark Results:")
    for k, v in results.items():
        if k != "query_details":
            print(f"  {k}: {v}")
