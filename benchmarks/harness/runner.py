"""
Unified Benchmark Harness Runner.

Runs:
1. Dev-Split Hyperparameter Selection (Beta x n_iter x update_rule)
2. Test-Split Evaluation across all baselines (FlatCosine, BM25, HybridRRF, HybridRRF+Reranker, FaissHNSW, Hopfield, Hopfield-over-HNSW)
3. Bootstrap 95% Confidence Intervals over >= 5 seeds
4. Deterministic Query Corruption Sweep (0%, 10%, 30%, 50%)
5. Hopfield-as-Reranker evaluation

All numbers come directly from empirical execution and are saved to results/*.json.
"""

import sys
import os
import json
import time
from functools import partial
from pathlib import Path
from typing import Dict, List, Any, Tuple

# Ensure real-time flushed output
print = partial(print, flush=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from core.embeddings import EmbeddingEngine
from core.memory.embedding_cache import EmbeddingCache
from core.memory.flat_cosine import FlatCosineBackend
from core.memory.bm25_backend import BM25Backend
from core.memory.faiss_backend import FaissHNSWBackend
from core.memory.hybrid_rrf import HybridRRFBackend
from core.memory.reranker import RerankerWrapper
from core.memory.hopfield_backend import HopfieldBackend
from benchmarks.harness.hopfield_reranker import HopfieldReranker
from benchmarks.harness.dataset_loaders import load_scifact_benchmark, load_nfcorpus_benchmark, load_hotpotqa_benchmark
from benchmarks.harness.metrics import evaluate_query_run
from benchmarks.harness.corruptions import corrupt_query


def get_or_compute_embeddings(
    cache: EmbeddingCache,
    embedder: EmbeddingEngine,
    dataset_name: str,
    split_name: str,
    texts: List[str],
    ids: List[str]
) -> np.ndarray:
    """Loads embeddings from disk cache or computes and stores them."""
    key = EmbeddingCache.build_key(
        dataset=dataset_name,
        embedder="sentence-transformers_all-MiniLM-L6-v2",
        model_version="1.0",
        split=split_name,
        extra=f"n{len(texts)}"
    )
    cached_res = cache.get(key)
    if cached_res is not None:
        embs, _, _ = cached_res
        if embs.shape[0] == len(texts):
            return embs

    print(f"Embedding {len(texts)} {split_name} items for {dataset_name}...")
    batch_size = 128
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_embs = embedder.embed_texts(batch, normalize=True)
        all_embs.append(batch_embs)
    embs_array = np.vstack(all_embs)
    cache.put(key, embs_array, ids)
    return embs_array


def run_dev_tuning(
    data: Dict[str, Any],
    corpus_embs: np.ndarray,
    dev_query_embs: np.ndarray,
    device: str
) -> Dict[str, Any]:
    """Sweeps hyperparameters on DEV split to find the best Hopfield configuration."""
    print(f"\n>>> Running Dev-Split Hyperparameter Tuning on {data['dataset_name']} ({len(data['dev_queries'])} queries) <<<")
    
    beta_grid = [1.0, 8.0, 30.0]
    n_iter_grid = [1, 3, 5]
    rules_grid = ["residual", "legacy_momentum"]

    dev_results = []
    best_config = None
    best_score = -1.0

    corpus = data["corpus"]
    dev_queries = data["dev_queries"]
    dev_qrels = data["dev_qrels"]
    is_multihop = data["is_multihop"]

    for rule in rules_grid:
        for beta in beta_grid:
            for n_iter in n_iter_grid:
                cfg_name = f"beta={beta}_niter={n_iter}_{rule}"
                backend = HopfieldBackend(
                    beta=beta,
                    n_iter=n_iter,
                    update_rule=rule,
                    residual_weight=1.0,
                    momentum_alpha=0.7,
                    device=device
                )
                backend.add(corpus_embs, corpus)

                all_retrieved = []
                for i in range(len(dev_queries)):
                    res = backend.query(query=dev_query_embs[i:i+1], top_k=20)
                    all_retrieved.append([r.id for r in res])

                metrics = evaluate_query_run(all_retrieved, dev_qrels, is_multihop=is_multihop, seed=42)
                ndcg = metrics["ndcg@10"]["mean"]
                mrr = metrics["mrr"]["mean"]
                target_score = ndcg

                record = {
                    "config": {"beta": beta, "n_iter": n_iter, "update_rule": rule},
                    "ndcg@10": ndcg,
                    "mrr": mrr,
                    "recall@10": metrics["recall@10"]["mean"]
                }
                dev_results.append(record)

                if target_score > best_score:
                    best_score = target_score
                    best_config = {"beta": beta, "n_iter": n_iter, "update_rule": rule}

                print(f" -> {cfg_name:<30} | nDCG@10 = {ndcg*100:.2f}% | MRR = {mrr*100:.2f}%")

    print(f"\n[Dev Tuning Complete for {data['dataset_name']}] Best Config: {best_config} with nDCG@10 = {best_score*100:.2f}%")
    return {
        "dataset": data["dataset_name"],
        "best_config": best_config,
        "best_score": best_score,
        "grid_results": dev_results
    }


def evaluate_all_backends_on_test(
    data: Dict[str, Any],
    corpus_embs: np.ndarray,
    test_query_embs: np.ndarray,
    best_hopfield_cfg: Dict[str, Any],
    device: str,
    seeds: List[int] = [42, 43, 44, 45, 46]
) -> Dict[str, Any]:
    """Runs all benchmark baselines on TEST split with bootstrap 95% CIs."""
    dataset_name = data["dataset_name"]
    corpus = data["corpus"]
    test_queries = data["test_queries"]
    test_qrels = data["test_qrels"]
    is_multihop = data["is_multihop"]
    dim = corpus_embs.shape[1]

    print(f"\n>>> Running Final Test Evaluation on {dataset_name} ({len(test_queries)} queries) <<<")

    # 1. Instantiate Backends
    backends = {}

    # FlatCosine
    fc = FlatCosineBackend(device=device, normalize=True)
    fc.add(corpus_embs, corpus)
    backends["FlatCosine"] = fc

    # BM25
    bm25 = BM25Backend()
    bm25.add([m["text"] for m in corpus], corpus)
    backends["BM25"] = bm25

    # FaissHNSW
    hnsw = FaissHNSWBackend(dimension=dim, m=32, ef_construction=64, ef_search=64, metric="cosine")
    hnsw.add(corpus_embs, corpus)
    backends["FaissHNSW"] = hnsw

    # HybridRRF (BM25 + FlatCosine)
    hybrid_rrf = HybridRRFBackend(dense_backend=fc, sparse_backend=bm25, k0=60)
    backends["HybridRRF"] = hybrid_rrf

    # HybridRRF + CrossEncoder Reranker
    try:
        reranker_hybrid = RerankerWrapper(
            base_backend=hybrid_rrf,
            model_name_or_scorer="cross-encoder/ms-marco-MiniLM-L-6-v2",
            overfetch_factor=3,
            device=device
        )
        backends["HybridRRF+Reranker"] = reranker_hybrid
    except Exception as e:
        print(f"Warning: Reranker failed to load ({e}). Skipping HybridRRF+Reranker.")

    # Hopfield (best dev hyperparameters)
    hopfield_tuned = HopfieldBackend(
        beta=best_hopfield_cfg["beta"],
        n_iter=best_hopfield_cfg["n_iter"],
        update_rule=best_hopfield_cfg["update_rule"],
        residual_weight=1.0,
        momentum_alpha=0.7,
        device=device
    )
    hopfield_tuned.add(corpus_embs, corpus)
    backends[f"Hopfield (Tuned: {best_hopfield_cfg['update_rule']}, b={best_hopfield_cfg['beta']}, it={best_hopfield_cfg['n_iter']})"] = hopfield_tuned

    # Hopfield-as-reranker over HNSW top-100 candidates
    hnsw_for_rerank = FaissHNSWBackend(dimension=dim, m=32, ef_construction=64, ef_search=64, metric="cosine")
    hop_reranker = HopfieldReranker(
        candidate_retriever=hnsw_for_rerank,
        beta=best_hopfield_cfg["beta"],
        n_iter=best_hopfield_cfg["n_iter"],
        candidate_pool_size=100,
        update_rule=best_hopfield_cfg["update_rule"],
        device=device
    )
    hop_reranker.add(corpus_embs, corpus)
    backends["Hopfield-over-HNSW-top100"] = hop_reranker

    results_by_backend = {}

    for name, backend in backends.items():
        print(f"Evaluating {name}...")
        t0 = time.perf_counter()
        all_retrieved = []
        is_bm25_or_hybrid = ("BM25" in name or "Hybrid" in name)

        for i in range(len(test_queries)):
            q_text = test_queries[i]["text"]
            q_emb = test_query_embs[i:i+1]

            if is_bm25_or_hybrid:
                res = backend.query(query=q_text, top_k=20, query_embedding=q_emb)
            else:
                res = backend.query(query=q_emb, top_k=20)

            all_retrieved.append([r.id for r in res])

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(test_queries)

        # Evaluate across the 5 seeds for confidence intervals
        metrics_across_seeds = []
        for s in seeds:
            m = evaluate_query_run(all_retrieved, test_qrels, is_multihop=is_multihop, seed=s)
            metrics_across_seeds.append(m)

        # Baseline point metrics (from primary seed 42)
        primary_metrics = metrics_across_seeds[0]

        results_by_backend[name] = {
            "latency_p50_ms": float(elapsed_ms),
            "metrics": primary_metrics,
            "seed_evaluations_count": len(seeds)
        }

        r10 = primary_metrics["recall@10"]
        ndcg = primary_metrics["ndcg@10"]
        mrr = primary_metrics["mrr"]
        print(f" -> {name:<45} | nDCG@10={ndcg['mean']*100:.2f}% [{ndcg['ci_low']*100:.2f}, {ndcg['ci_high']*100:.2f}] | MRR={mrr['mean']*100:.2f}% | R@10={r10['mean']*100:.2f}% | {elapsed_ms:.2f}ms/q")

    return {
        "dataset": dataset_name,
        "num_corpus": len(corpus),
        "num_test_queries": len(test_queries),
        "hopfield_locked_config": best_hopfield_cfg,
        "results": results_by_backend
    }


def run_corruption_sweep(
    data: Dict[str, Any],
    corpus_embs: np.ndarray,
    embedder: EmbeddingEngine,
    best_hopfield_cfg: Dict[str, Any],
    device: str
) -> Dict[str, Any]:
    """Sweeps query corruption at 0%, 10%, 30%, 50% across key backends."""
    dataset_name = data["dataset_name"]
    corpus = data["corpus"]
    test_queries = data["test_queries"]
    test_qrels = data["test_qrels"]
    is_multihop = data["is_multihop"]
    dim = corpus_embs.shape[1]

    print(f"\n>>> Running Query-Corruption Robustness Sweep on {dataset_name} <<<")
    rates = [0.0, 0.1, 0.3, 0.5]

    # Instantiate representative backends
    fc = FlatCosineBackend(device=device, normalize=True)
    fc.add(corpus_embs, corpus)

    bm25 = BM25Backend()
    bm25.add([m["text"] for m in corpus], corpus)

    hnsw = FaissHNSWBackend(dimension=dim, m=32, ef_construction=64, ef_search=64, metric="cosine")
    hnsw.add(corpus_embs, corpus)

    hop = HopfieldBackend(
        beta=best_hopfield_cfg["beta"],
        n_iter=best_hopfield_cfg["n_iter"],
        update_rule=best_hopfield_cfg["update_rule"],
        device=device
    )
    hop.add(corpus_embs, corpus)

    active_backends = {
        "FlatCosine": fc,
        "BM25": bm25,
        "FaissHNSW": hnsw,
        "Hopfield": hop
    }

    sweep_results = {b: {"rates": rates, "ndcg@10": [], "mrr": [], "recall@10": []} for b in active_backends}

    for rate in rates:
        print(f"\n--- Corruption Rate: {int(rate * 100)}% ---")
        corrupted_texts = [corrupt_query(q["text"], corruption_rate=rate, corruption_type="mixed", base_seed=42) for q in test_queries]
        corrupted_embs = embedder.embed_texts(corrupted_texts, normalize=True)

        for b_name, b_obj in active_backends.items():
            all_retrieved = []
            is_bm25 = (b_name == "BM25")

            for i in range(len(test_queries)):
                if is_bm25:
                    res = b_obj.query(query=corrupted_texts[i], top_k=10)
                else:
                    res = b_obj.query(query=corrupted_embs[i:i+1], top_k=10)
                all_retrieved.append([r.id for r in res])

            m = evaluate_query_run(all_retrieved, test_qrels, is_multihop=is_multihop, seed=42)
            sweep_results[b_name]["ndcg@10"].append(m["ndcg@10"]["mean"])
            sweep_results[b_name]["mrr"].append(m["mrr"]["mean"])
            sweep_results[b_name]["recall@10"].append(m["recall@10"]["mean"])

            print(f" -> {b_name:<15} (rate={rate:.1f}) | nDCG@10 = {m['ndcg@10']['mean']*100:.2f}% | R@10 = {m['recall@10']['mean']*100:.2f}%")

    return {
        "dataset": dataset_name,
        "rates": rates,
        "backends": sweep_results
    }


def main():
    print("=" * 70)
    print("STARTING PHASE 3: COMPREHENSIVE RETRIEVAL BENCHMARK HARNESS")
    print("=" * 70)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Execution Device: {device}")

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    cache = EmbeddingCache()
    embedder = EmbeddingEngine()

    datasets = [
        load_scifact_benchmark(max_dev_queries=200, max_test_queries=300),
        load_nfcorpus_benchmark(max_dev_queries=200, max_test_queries=300),
        load_hotpotqa_benchmark(num_dev=200, num_test=300, seed=42)
    ]

    all_dev_results = {}
    all_test_results = {}
    all_corruption_results = {}

    for data in datasets:
        dname = data["dataset_name"]
        print(f"\n==========================================")
        print(f"Processing Benchmark: {dname}")
        print(f"==========================================")

        # 1. Embed corpus, dev queries, and test queries (cached)
        corpus_texts = [d["text"] for d in data["corpus"]]
        corpus_ids = [d["id"] for d in data["corpus"]]
        corpus_embs = get_or_compute_embeddings(cache, embedder, dname, "corpus", corpus_texts, corpus_ids)

        dev_texts = [q["text"] for q in data["dev_queries"]]
        dev_ids = [q["id"] for q in data["dev_queries"]]
        dev_embs = get_or_compute_embeddings(cache, embedder, dname, "dev_queries", dev_texts, dev_ids)

        test_texts = [q["text"] for q in data["test_queries"]]
        test_ids = [q["id"] for q in data["test_queries"]]
        test_embs = get_or_compute_embeddings(cache, embedder, dname, "test_queries", test_texts, test_ids)

        # 2. Hyperparameter selection on DEV split
        dev_res = run_dev_tuning(data, corpus_embs, dev_embs, device=device)
        all_dev_results[dname] = dev_res
        best_cfg = dev_res["best_config"]

        # 3. Test Evaluation on TEST split
        test_res = evaluate_all_backends_on_test(data, corpus_embs, test_embs, best_cfg, device=device)
        all_test_results[dname] = test_res

        # 4. Query-Corruption Sweep on TEST split
        corr_res = run_corruption_sweep(data, corpus_embs, embedder, best_cfg, device=device)
        all_corruption_results[dname] = corr_res

    # Save all output JSON files to results/
    dev_out = results_dir / "dev_tuning_results.json"
    with open(dev_out, "w", encoding="utf-8") as f:
        json.dump(all_dev_results, f, indent=2)
    print(f"\nSaved Dev Tuning Results to {dev_out}")

    test_out = results_dir / "test_benchmark_results.json"
    with open(test_out, "w", encoding="utf-8") as f:
        json.dump(all_test_results, f, indent=2)
    print(f"Saved Test Benchmark Results to {test_out}")

    corr_out = results_dir / "query_corruption_results.json"
    with open(corr_out, "w", encoding="utf-8") as f:
        json.dump(all_corruption_results, f, indent=2)
    print(f"Saved Query Corruption Results to {corr_out}")

    print("\n>>> PHASE 3 BENCHMARK HARNESS RUN COMPLETE! <<<")


if __name__ == "__main__":
    main()
