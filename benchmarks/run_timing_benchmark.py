"""
Timing Benchmark: 10,000 Real Passages, 1,000 Real Queries, 3 Repeats.

Measures mean and std of p50 and p95 query latency (ms) across 3 clean repeats
with 50 warmup queries prior to timing.
Holds the update rule CONSTANT across n_iter rows (e.g. residual gamma=1.0 for n_iter in {1, 2, 3, 5}).
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.memory.flat_cosine import FlatCosineBackend
from core.memory.faiss_backend import FaissHNSWBackend, FaissIVFBackend
from core.memory.hopfield_backend import HopfieldBackend
from benchmarks.run_scaling_sweep import build_real_dataset


def time_backend_queries(backend, queries, query_embs, is_text_backend=False) -> List[float]:
    """Runs queries and returns list of individual latencies in milliseconds."""
    latencies = []
    num_q = len(queries)
    for i in range(num_q):
        t0 = time.perf_counter()
        if is_text_backend:
            backend.query(queries[i], top_k=10)
        else:
            backend.query(query_embs[i:i+1], top_k=10)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
    return latencies


def run_timing_benchmark(num_repeats: int = 3):
    print("=== Isolated Latency Timing Benchmark (N=10,000, Q=1,000, 3 Repeats) ===", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"CUDA Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}", flush=True)

    corpus_embs, corpus_meta, query_embs, queries, query_gold_ids = build_real_dataset(
        num_corpus=10000,
        num_queries=1000,
        seed=42
    )
    dim = corpus_embs.shape[1]

    # Warmup set (50 queries)
    warmup_queries = queries[:50]
    warmup_embs = query_embs[:50]

    backends_spec = [
        ("FlatCosine-CPU", lambda: FlatCosineBackend(device="cpu", normalize=True), False),
        ("FlatCosine-GPU", lambda: FlatCosineBackend(device=device, normalize=True), False),
        ("FaissHNSW-CPU", lambda: FaissHNSWBackend(dimension=dim, m=32, ef_construction=64, ef_search=64), False),
        ("FaissIVF-CPU", lambda: FaissIVFBackend(dimension=dim, nlist=100, nprobe=10), False),
        ("Hopfield-GPU (residual, n_iter=1)", lambda: HopfieldBackend(beta=8.0, n_iter=1, update_rule="residual", device=device), False),
        ("Hopfield-GPU (residual, n_iter=2)", lambda: HopfieldBackend(beta=8.0, n_iter=2, update_rule="residual", device=device), False),
        ("Hopfield-GPU (residual, n_iter=3)", lambda: HopfieldBackend(beta=8.0, n_iter=3, update_rule="residual", device=device), False),
        ("Hopfield-GPU (residual, n_iter=5)", lambda: HopfieldBackend(beta=8.0, n_iter=5, update_rule="residual", device=device), False),
        ("Hopfield-GPU (anchored_l0.3, n_iter=3)", lambda: HopfieldBackend(beta=8.0, n_iter=3, update_rule="anchored", anchor_lambda=0.3, device=device), False),
        ("Hopfield-CPU (residual, n_iter=1)", lambda: HopfieldBackend(beta=8.0, n_iter=1, update_rule="residual", device="cpu"), False),
        ("Hopfield-CPU (residual, n_iter=3)", lambda: HopfieldBackend(beta=8.0, n_iter=3, update_rule="residual", device="cpu"), False),
    ]

    results = {
        "benchmark": "Isolated 10k Latency Benchmark",
        "num_corpus": len(corpus_embs),
        "num_queries": len(queries),
        "num_repeats": num_repeats,
        "device": device,
        "backends": {}
    }

    for b_name, b_factory, is_text in backends_spec:
        print(f"\nEvaluating {b_name} across {num_repeats} repeats...", flush=True)
        backend = b_factory()
        backend.add(corpus_embs, corpus_meta)

        # Warmup
        for i in range(len(warmup_queries)):
            if is_text:
                backend.query(warmup_queries[i], top_k=10)
            else:
                backend.query(warmup_embs[i:i+1], top_k=10)

        p50_runs = []
        p95_runs = []

        for r_i in range(num_repeats):
            latencies = time_backend_queries(backend, queries, query_embs, is_text_backend=is_text)
            p50 = float(np.percentile(latencies, 50))
            p95 = float(np.percentile(latencies, 95))
            p50_runs.append(p50)
            p95_runs.append(p95)
            print(f"  Repeat {r_i + 1}: p50 = {p50:.2f} ms | p95 = {p95:.2f} ms", flush=True)

        mean_p50 = float(np.mean(p50_runs))
        std_p50 = float(np.std(p50_runs))
        mean_p95 = float(np.mean(p95_runs))
        std_p95 = float(np.std(p95_runs))

        print(f" -> {b_name:<38} | p50 = {mean_p50:.2f} +/- {std_p50:.2f} ms | p95 = {mean_p95:.2f} +/- {std_p95:.2f} ms", flush=True)

        results["backends"][b_name] = {
            "p50_mean_ms": mean_p50,
            "p50_std_ms": std_p50,
            "p95_mean_ms": mean_p95,
            "p95_std_ms": std_p95,
            "p50_runs": p50_runs,
            "p95_runs": p95_runs
        }

    out_file = PROJECT_ROOT / "benchmarks" / "timing_benchmark_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved timing benchmark results to {out_file}", flush=True)


if __name__ == "__main__":
    run_timing_benchmark()
