"""
100k Real Passage Scaling Benchmark.

Loads 100,000 real, unique text passages from SQuAD + HotpotQA (local cache),
embeds them with sentence-transformers/all-MiniLM-L6-v2 on CUDA,
and evaluates:
- FlatCosine-CPU
- FlatCosine-GPU
- FaissHNSW-CPU
- FaissIVF-CPU
- Hopfield-GPU (n_iter=1, residual)
- Hopfield-GPU (n_iter=3, residual)
- Hopfield-GPU (n_iter=3, anchored_l0.3)

Measures p50/p95 latency, peak RAM/VRAM, overlap@10 with exact cosine,
and gold passage recall@10 on 1,000 real labeled queries.
"""

import sys
import os
import gc
import json
import time
import psutil
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.memory.embedding_cache import EmbeddingCache
from core.memory.flat_cosine import FlatCosineBackend
from core.memory.faiss_backend import FaissHNSWBackend, FaissIVFBackend
from core.memory.hopfield_backend import HopfieldBackend
from benchmarks.run_scaling_sweep import build_real_dataset


def get_process_memory_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def get_vram_mb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0


def build_100k_corpus(target_n: int = 100000):
    cache = EmbeddingCache()
    key = f"real_corpus_{target_n}_all-MiniLM-L6-v2_1.0"
    cached = cache.get(key)
    if cached is not None:
        print(f"Loaded 100k real corpus embeddings from disk cache: {cached[0].shape}", flush=True)
        return cached[0], cached[2]

    print(f"Collecting {target_n} real unique passages from SQuAD + HotpotQA...", flush=True)
    # 1. Base 10k SQuAD dataset with queries and gold passages
    base_embs, base_meta, q_embs, queries, gold_ids = build_real_dataset(num_corpus=10000, num_queries=1000, seed=42)

    all_texts = [m["text"] for m in base_meta]
    all_metas = list(base_meta)
    seen = set(all_texts)

    # 2. Add HotpotQA Wikipedia contexts to reach 100k
    hp = load_dataset("hotpot_qa", "distractor", split="train")
    for row in hp:
        for title, sentences in zip(row["context"]["title"], row["context"]["sentences"]):
            txt = " ".join(sentences).strip()
            if txt and txt not in seen:
                seen.add(txt)
                cid = f"wiki_{len(all_texts)}"
                all_texts.append(txt)
                all_metas.append({"id": cid, "text": txt, "title": title})
                if len(all_texts) >= target_n:
                    break
        if len(all_texts) >= target_n:
            break

    print(f"Collected {len(all_texts)} unique real passages. Encoding on CUDA...", flush=True)
    model = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")
    embs = model.encode(all_texts, batch_size=256, device="cuda", normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)

    cache.put(key, embs, [m["id"] for m in all_metas], all_metas)
    print(f"Cached 100k embeddings to disk: {embs.shape}", flush=True)
    return embs, all_metas


def run_100k_scaling_sweep():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=== 100,000 Real Passage Scaling Benchmark ===", flush=True)
    print(f"Device: {device}", flush=True)

    corpus_embs, corpus_meta = build_100k_corpus(target_n=100000)
    N = len(corpus_embs)
    dim = corpus_embs.shape[1]

    # Load 1,000 real labeled queries
    _, _, query_embs, queries, query_gold_ids = build_real_dataset(num_corpus=10000, num_queries=1000, seed=42)
    Q = len(queries)
    print(f"Loaded {Q} labeled test queries.", flush=True)

    # Reference exact cosine results for overlap@10
    print("Computing exact brute-force cosine top-10 ground truth...", flush=True)
    fc_exact = FlatCosineBackend(device=device, normalize=True)
    fc_exact.add(corpus_embs, corpus_meta)
    exact_top10 = []
    gold_in_exact = 0
    for i in range(Q):
        res = fc_exact.query(query_embs[i:i+1], top_k=10)
        ids = [r.id for r in res]
        exact_top10.append(set(ids))
        if query_gold_ids[i] in ids:
            gold_in_exact += 1
    print(f"Exact Cosine Gold Recall@10 = {gold_in_exact / Q * 100:.2f}%", flush=True)

    backends_spec = [
        ("FlatCosine-GPU", lambda: FlatCosineBackend(device=device, normalize=True), 0.0),
        ("FaissHNSW-CPU", lambda: FaissHNSWBackend(dimension=dim, m=32, ef_construction=64, ef_search=64), 0.0),
        ("FaissIVF-CPU", lambda: FaissIVFBackend(dimension=dim, nlist=256, nprobe=16), 0.0),
        ("Hopfield-GPU (n_iter=1, residual)", lambda: HopfieldBackend(beta=8.0, n_iter=1, update_rule="residual", device=device), 8.0),
        ("Hopfield-GPU (n_iter=3, residual)", lambda: HopfieldBackend(beta=8.0, n_iter=3, update_rule="residual", device=device), 8.0),
        ("Hopfield-GPU (n_iter=3, anchored_l0.3)", lambda: HopfieldBackend(beta=8.0, n_iter=3, update_rule="anchored", anchor_lambda=0.3, device=device), 8.0),
    ]

    results = {
        "benchmark": "100k Real Passage Scaling Benchmark",
        "num_corpus": N,
        "num_queries": Q,
        "dimension": dim,
        "embedder": "sentence-transformers/all-MiniLM-L6-v2",
        "backends": {}
    }

    for b_name, b_factory, beta_val in backends_spec:
        print(f"\nEvaluating {b_name} on {N} passages...", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        t0_build = time.perf_counter()
        backend = b_factory()
        backend.add(corpus_embs, corpus_meta)
        build_time = time.perf_counter() - t0_build

        # Warmup (50 queries)
        for i in range(50):
            backend.query(query_embs[i:i+1], top_k=10)

        # Timed queries
        latencies = []
        overlap_counts = []
        gold_hits = 0

        for i in range(Q):
            t0 = time.perf_counter()
            res = backend.query(query_embs[i:i+1], top_k=10)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)

            ret_ids = [r.id for r in res]
            overlap = len(exact_top10[i].intersection(ret_ids)) / 10.0
            overlap_counts.append(overlap)
            if query_gold_ids[i] in ret_ids:
                gold_hits += 1

        p50 = float(np.percentile(latencies, 50))
        p95 = float(np.percentile(latencies, 95))
        mean_overlap = float(np.mean(overlap_counts))
        gold_rec = float(gold_hits / Q)
        peak_vram = get_vram_mb()

        print(f" -> {b_name:<38} | p50={p50:5.2f}ms | p95={p95:5.2f}ms | Overlap@10={mean_overlap*100:5.1f}% | Gold R@10={gold_rec*100:5.1f}% | Peak VRAM={peak_vram:.1f}MB", flush=True)

        results["backends"][b_name] = {
            "build_time_s": build_time,
            "p50_latency_ms": p50,
            "p95_latency_ms": p95,
            "overlap@10_exact_cosine": mean_overlap,
            "gold_recall@10": gold_rec,
            "peak_vram_mb": peak_vram
        }

    out_file = PROJECT_ROOT / "benchmarks" / "scaling_100k_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved 100k scaling results to {out_file}", flush=True)


if __name__ == "__main__":
    run_100k_scaling_sweep()
