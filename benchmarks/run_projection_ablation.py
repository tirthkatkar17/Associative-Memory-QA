"""
Projection Ablation Benchmark: FlatCosine vs FlatCosine+Projection vs Hopfield+Projection.

Evaluates whether learned/random QueryProjectionLayer helps or hurts retrieval performance
on BEIR-SciFact, BEIR-NFCorpus, and HotpotQA test splits.
"""

import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.memory.embedding_cache import EmbeddingCache
from core.embeddings import EmbeddingEngine
from core.memory.flat_cosine import FlatCosineBackend
from core.memory.hopfield_backend import HopfieldBackend
from benchmarks.harness.dataset_loaders import (
    load_scifact_benchmark,
    load_nfcorpus_benchmark,
    load_hotpotqa_benchmark,
)
from benchmarks.harness.metrics import evaluate_query_run, extract_per_query_metrics, compute_paired_bootstrap_difference


class ProjectedFlatCosineBackend(FlatCosineBackend):
    def __init__(self, projection: nn.Module, device: str = "cpu", normalize: bool = True):
        super().__init__(device=device, normalize=normalize)
        self.projection = projection.to(self.device)
        self.projection.eval()

    def query(self, query, top_k=10, **kwargs):
        if isinstance(query, np.ndarray):
            q_t = torch.from_numpy(query).float()
        elif isinstance(query, torch.Tensor):
            q_t = query.float()
        else:
            raise TypeError("Expected vector query")

        if q_t.ndim == 1:
            q_t = q_t.unsqueeze(0)
        q_t = q_t.to(self.device)

        with torch.no_grad():
            q_proj = self.projection(q_t)
            q_proj = F.normalize(q_proj, p=2, dim=-1)

        return super().query(q_proj.cpu().numpy(), top_k=top_k, **kwargs)


def run_projection_ablation():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Projection Layer Ablation Benchmark ===", flush=True)
    print(f"Device: {device}", flush=True)

    cache = EmbeddingCache()
    embedder = EmbeddingEngine(model_name="all-MiniLM-L6-v2")

    datasets_to_run = [
        ("BEIR-SciFact", load_scifact_benchmark(max_dev_queries=200, max_test_queries=300)),
        ("BEIR-NFCorpus", load_nfcorpus_benchmark(max_dev_queries=200, max_test_queries=300)),
        ("HotpotQA", load_hotpotqa_benchmark(num_dev=200, num_test=300, seed=42)),
    ]

    results = {
        "benchmark": "Projection Layer Ablation",
        "description": "Compares FlatCosine (no projection) vs FlatCosine+Projection vs Hopfield+Projection on test splits.",
        "datasets": {}
    }

    torch.manual_seed(42)
    dim = 384
    # Standard QueryProjectionLayer architecture matching core/hopfield_torch.py
    projection_net = nn.Sequential(
        nn.Linear(dim, dim),
        nn.LayerNorm(dim),
        nn.Dropout(0.1)
    )
    projection_net.eval()

    for ds_name, data in datasets_to_run:
        print(f"\n--- Dataset: {ds_name} ---", flush=True)
        corpus = data["corpus"]
        test_queries = data["test_queries"]
        test_qrels = data["test_qrels"]
        is_multihop = data.get("is_multihop", False)

        corpus_texts = [d["text"] for d in corpus]
        test_query_texts = [q["text"] for q in test_queries]

        key_c = f"{ds_name}_corpus_{len(corpus_texts)}_{embedder.model_name}_1.0"
        key_q = f"{ds_name}_test_queries_{len(test_query_texts)}_{embedder.model_name}_1.0"

        corpus_embs = cache.get(key_c)[0]
        test_q_embs = cache.get(key_q)[0]

        # 1. FlatCosine (raw embeddings)
        fc_raw = FlatCosineBackend(device=device, normalize=True)
        fc_raw.add(corpus_embs, corpus)
        fc_raw_ret = []
        for i in range(len(test_queries)):
            res = fc_raw.query(query=test_q_embs[i:i+1], top_k=20)
            fc_raw_ret.append([r.id for r in res])
        fc_raw_m = evaluate_query_run(fc_raw_ret, test_qrels, is_multihop=is_multihop, seed=42)

        # 2. FlatCosine + Projection
        fc_proj = ProjectedFlatCosineBackend(projection=projection_net, device=device, normalize=True)
        fc_proj.add(corpus_embs, corpus)
        fc_proj_ret = []
        for i in range(len(test_queries)):
            res = fc_proj.query(query=test_q_embs[i:i+1], top_k=20)
            fc_proj_ret.append([r.id for r in res])
        fc_proj_m = evaluate_query_run(fc_proj_ret, test_qrels, is_multihop=is_multihop, seed=42)

        # 3. Hopfield + Projection (beta=8.0, n_iter=1, residual)
        hop_proj = HopfieldBackend(
            beta=8.0,
            n_iter=1,
            update_rule="residual",
            use_projection=True,
            projection_layer=projection_net,
            device=device
        )
        hop_proj.add(corpus_embs, corpus)
        hop_proj_ret = []
        for i in range(len(test_queries)):
            res = hop_proj.query(query=test_q_embs[i:i+1], top_k=20)
            hop_proj_ret.append([r.id for r in res])
        hop_proj_m = evaluate_query_run(hop_proj_ret, test_qrels, is_multihop=is_multihop, seed=42)

        print(f"  FlatCosine (Raw):         nDCG@10 = {fc_raw_m['ndcg@10']['mean']*100:.2f}% | R@10 = {fc_raw_m['recall@10']['mean']*100:.2f}% | MRR = {fc_raw_m['mrr']['mean']*100:.2f}%", flush=True)
        print(f"  FlatCosine + Projection:  nDCG@10 = {fc_proj_m['ndcg@10']['mean']*100:.2f}% | R@10 = {fc_proj_m['recall@10']['mean']*100:.2f}% | MRR = {fc_proj_m['mrr']['mean']*100:.2f}%", flush=True)
        print(f"  Hopfield + Projection:    nDCG@10 = {hop_proj_m['ndcg@10']['mean']*100:.2f}% | R@10 = {hop_proj_m['recall@10']['mean']*100:.2f}% | MRR = {hop_proj_m['mrr']['mean']*100:.2f}%", flush=True)

        results["datasets"][ds_name] = {
            "flat_cosine_raw": fc_raw_m,
            "flat_cosine_projection": fc_proj_m,
            "hopfield_projection": hop_proj_m
        }

    out_file = PROJECT_ROOT / "benchmarks" / "projection_ablation_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved projection ablation results to {out_file}", flush=True)


if __name__ == "__main__":
    run_projection_ablation()
