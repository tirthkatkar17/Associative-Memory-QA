"""
Benchmark FaissHNSW and FaissIVF against FlatCosine ground truth on >= 10k real vectors.
Tests RerankerWrapper with a real CrossEncoder model.
Saves results to benchmarks/faiss_benchmark_results.json.
"""

import sys
import os
import json
import time
from pathlib import Path
import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.memory.embedding_cache import EmbeddingCache
from core.memory.flat_cosine import FlatCosineBackend
from core.memory.faiss_backend import FaissHNSWBackend, FaissIVFBackend, is_faiss_available
from core.memory.reranker import RerankerWrapper


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_benchmark(num_vectors=10000, num_queries=100, seed=42):
    set_seed(seed)
    print(f"=== Starting FAISS & Reranker Benchmark (N={num_vectors}, Q={num_queries}, Seed={seed}) ===")
    assert is_faiss_available(), "FAISS must be installed for this benchmark."

    cache = EmbeddingCache()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using compute device: {device}")

    # 1. Load real corpus text (SQuAD train paragraphs)
    print("Loading SQuAD train corpus...")
    squad_train = load_dataset("squad", split="train")
    
    unique_contexts = []
    seen = set()
    for item in squad_train:
        ctx = item["context"].strip()
        if ctx not in seen:
            seen.add(ctx)
            unique_contexts.append(ctx)
        if len(unique_contexts) >= num_vectors:
            break

    print(f"Collected {len(unique_contexts)} unique real passages.")
    corpus_ids = [f"squad_doc_{i}" for i in range(len(unique_contexts))]
    corpus_metadata = [{"id": cid, "text": txt} for cid, txt in zip(corpus_ids, unique_contexts)]

    # 2. Embed corpus using EmbeddingCache
    embedder_name = "sentence-transformers/all-MiniLM-L6-v2"
    corpus_cache_key = EmbeddingCache.build_key("squad_train_10k", embedder_name, "1.0")

    cached_data = cache.get(corpus_cache_key)
    if cached_data is not None:
        print(f"Loaded cached embeddings from: {cache.get_paths(corpus_cache_key)[0]}")
        corpus_embeddings, _, _ = cached_data
    else:
        print(f"Encoding {len(unique_contexts)} passages with {embedder_name}...")
        model = SentenceTransformer(embedder_name, device=device)
        corpus_embeddings = model.encode(
            unique_contexts,
            batch_size=128,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        cache.put(corpus_cache_key, corpus_embeddings, corpus_ids, corpus_metadata)
        print("Embeddings cached successfully.")

    # 3. Load queries from SQuAD dev
    print("Loading SQuAD dev queries...")
    squad_dev = load_dataset("squad", split="validation")
    queries = []
    for item in squad_dev:
        q = item["question"].strip()
        if q not in queries:
            queries.append(q)
        if len(queries) >= num_queries:
            break

    query_cache_key = EmbeddingCache.build_key("squad_dev_100q", embedder_name, "1.0")
    cached_queries = cache.get(query_cache_key)
    if cached_queries is not None:
        query_embeddings, _, _ = cached_queries
    else:
        model = SentenceTransformer(embedder_name, device=device)
        query_embeddings = model.encode(
            queries,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        cache.put(query_cache_key, query_embeddings, [f"q_{i}" for i in range(len(queries))])

    dim = corpus_embeddings.shape[1]

    # 4. Initialize backends
    print("Initializing backends...")
    flat_cosine = FlatCosineBackend(device="cpu", normalize=True)
    faiss_hnsw = FaissHNSWBackend(dimension=dim, m=32, ef_construction=64, ef_search=64, metric="cosine")
    faiss_ivf = FaissIVFBackend(dimension=dim, nlist=100, nprobe=10, metric="cosine")

    # Ingest data
    print("Ingesting 10k vectors into FlatCosine...")
    t0 = time.perf_counter()
    flat_cosine.add(corpus_embeddings, metadata=corpus_metadata)
    flat_build_time = time.perf_counter() - t0

    print("Ingesting 10k vectors into FaissHNSW...")
    t0 = time.perf_counter()
    faiss_hnsw.add(corpus_embeddings, metadata=corpus_metadata)
    hnsw_build_time = time.perf_counter() - t0

    print("Ingesting 10k vectors into FaissIVF...")
    t0 = time.perf_counter()
    faiss_ivf.add(corpus_embeddings, metadata=corpus_metadata)
    ivf_build_time = time.perf_counter() - t0

    print(f"Build times -> Flat: {flat_build_time:.3f}s | HNSW: {hnsw_build_time:.3f}s | IVF: {ivf_build_time:.3f}s")

    # 5. Execute search and measure Recall@10 vs FlatCosine ground truth
    top_k = 10
    flat_latencies = []
    hnsw_latencies = []
    ivf_latencies = []

    hnsw_recalls = []
    ivf_recalls = []

    for i in range(num_queries):
        q_emb = query_embeddings[i:i+1]

        # Ground truth: FlatCosine
        t_start = time.perf_counter()
        flat_results = flat_cosine.query(q_emb, top_k=top_k)
        flat_latencies.append((time.perf_counter() - t_start) * 1000.0)
        gold_ids = set([r.id for r in flat_results])

        # FaissHNSW
        t_start = time.perf_counter()
        hnsw_results = faiss_hnsw.query(q_emb, top_k=top_k)
        hnsw_latencies.append((time.perf_counter() - t_start) * 1000.0)
        hnsw_ids = set([r.id for r in hnsw_results])
        hnsw_recall = len(gold_ids.intersection(hnsw_ids)) / float(top_k)
        hnsw_recalls.append(hnsw_recall)

        # FaissIVF
        t_start = time.perf_counter()
        ivf_results = faiss_ivf.query(q_emb, top_k=top_k)
        ivf_latencies.append((time.perf_counter() - t_start) * 1000.0)
        ivf_ids = set([r.id for r in ivf_results])
        ivf_recall = len(gold_ids.intersection(ivf_ids)) / float(top_k)
        ivf_recalls.append(ivf_recall)

    mean_hnsw_recall = float(np.mean(hnsw_recalls))
    mean_ivf_recall = float(np.mean(ivf_recalls))

    results_summary = {
        "num_vectors": num_vectors,
        "num_queries": num_queries,
        "dimension": dim,
        "seed": seed,
        "hnsw": {
            "recall@10_vs_flat_cosine": mean_hnsw_recall,
            "p50_latency_ms": float(np.percentile(hnsw_latencies, 50)),
            "p95_latency_ms": float(np.percentile(hnsw_latencies, 95)),
            "build_time_s": hnsw_build_time
        },
        "ivf": {
            "recall@10_vs_flat_cosine": mean_ivf_recall,
            "p50_latency_ms": float(np.percentile(ivf_latencies, 50)),
            "p95_latency_ms": float(np.percentile(ivf_latencies, 95)),
            "build_time_s": ivf_build_time
        },
        "flat_cosine": {
            "p50_latency_ms": float(np.percentile(flat_latencies, 50)),
            "p95_latency_ms": float(np.percentile(flat_latencies, 95)),
            "build_time_s": flat_build_time
        }
    }

    print("\n--- FAISS ANN Accuracy vs FlatCosine Ground Truth ---")
    print(f"FaissHNSW Recall@10: {mean_hnsw_recall * 100:.2f}% (p50: {results_summary['hnsw']['p50_latency_ms']:.2f}ms, p95: {results_summary['hnsw']['p95_latency_ms']:.2f}ms)")
    print(f"FaissIVF  Recall@10: {mean_ivf_recall * 100:.2f}% (p50: {results_summary['ivf']['p50_latency_ms']:.2f}ms, p95: {results_summary['ivf']['p95_latency_ms']:.2f}ms)")
    print(f"FlatCosine Latency: (p50: {results_summary['flat_cosine']['p50_latency_ms']:.2f}ms, p95: {results_summary['flat_cosine']['p95_latency_ms']:.2f}ms)")

    # 6. Test RerankerWrapper with real CrossEncoder
    print("\n--- Testing RerankerWrapper with real CrossEncoder ---")
    reranker_model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker = RerankerWrapper(
        base_backend=flat_cosine,
        model_name_or_scorer=reranker_model_name,
        overfetch_factor=3,
        device=device
    )

    test_query = queries[0]
    test_q_emb = query_embeddings[0:1]
    print(f"Query: '{test_query}'")

    raw_candidates = flat_cosine.query(test_q_emb, top_k=5)
    reranked_results = reranker.query(test_query, query_embedding=test_q_emb, top_k=5)

    print("Top 3 before reranking (Cosine similarity):")
    for r in raw_candidates[:3]:
        print(f"  [{r.rank}] id={r.id}, score={r.score:.4f}, snippet={r.text[:60]}...")

    print("Top 3 after CrossEncoder reranking:")
    for r in reranked_results[:3]:
        print(f"  [{r.rank}] id={r.id}, score={r.score:.4f}, snippet={r.text[:60]}...")

    results_summary["reranker_test"] = {
        "model": reranker_model_name,
        "query": test_query,
        "top1_before_id": raw_candidates[0].id,
        "top1_before_score": float(raw_candidates[0].score),
        "top1_after_id": reranked_results[0].id,
        "top1_after_score": float(reranked_results[0].score),
        "order_reordered": [r.id for r in raw_candidates[:5]] != [r.id for r in reranked_results[:5]]
    }

    # Save results
    out_path = PROJECT_ROOT / "benchmarks" / "faiss_benchmark_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)
    print(f"\nSaved benchmark results to {out_path}")
    return results_summary


if __name__ == "__main__":
    run_benchmark(num_vectors=10000, num_queries=100, seed=42)
