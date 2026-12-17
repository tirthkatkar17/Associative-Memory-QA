"""
Per-Type Query Corruption Robustness Sweep.

Separately evaluates three distinct corruption modalities:
1. 'typo': Character swaps, deletions, and QWERTY neighbor substitutions.
   (Rate r means ~ r * len(query) character edits).
2. 'masking': Word-level dropout or replacement with [MASK].
   (Rate r means each word has probability r of being masked/dropped).
3. 'truncation': Query length reduction from either prefix or suffix.
   (Rate r means keep_fraction = 1 - r, dropping r * len(words) tokens).

Evaluates FlatCosine, BM25, and Hopfield across corruption rates in {0.0, 0.1, 0.3, 0.5}
on BEIR-SciFact, BEIR-NFCorpus, and HotpotQA test splits.
"""

import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.memory.embedding_cache import EmbeddingCache
from core.embeddings import EmbeddingEngine
from core.memory.flat_cosine import FlatCosineBackend
from core.memory.bm25_backend import BM25Backend
from core.memory.hopfield_backend import HopfieldBackend
from benchmarks.harness.dataset_loaders import (
    load_scifact_benchmark,
    load_nfcorpus_benchmark,
    load_hotpotqa_benchmark,
)
from benchmarks.harness.corruptions import corrupt_query
from benchmarks.harness.metrics import evaluate_query_run


def run_per_type_corruption_sweep():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=== Per-Type Query Corruption Robustness Sweep ===", flush=True)
    print(f"Device: {device}", flush=True)

    cache = EmbeddingCache()
    embedder = EmbeddingEngine(model_name="all-MiniLM-L6-v2")

    datasets_to_run = [
        ("BEIR-SciFact", load_scifact_benchmark(max_dev_queries=200, max_test_queries=300)),
        ("BEIR-NFCorpus", load_nfcorpus_benchmark(max_dev_queries=200, max_test_queries=300)),
        ("HotpotQA", load_hotpotqa_benchmark(num_dev=200, num_test=300, seed=42)),
    ]

    corruption_types = ["typo", "masking", "truncation"]
    rates = [0.0, 0.1, 0.3, 0.5]

    # Locked dev configs from dev tuning
    hopfield_configs = {
        "BEIR-SciFact": {"beta": 1.0, "n_iter": 1, "update_rule": "residual"},
        "BEIR-NFCorpus": {"beta": 30.0, "n_iter": 3, "update_rule": "residual"},
        "HotpotQA": {"beta": 1.0, "n_iter": 1, "update_rule": "residual"},
    }

    results = {
        "benchmark": "Per-Type Query Corruption Sweep",
        "rates": rates,
        "corruption_types": corruption_types,
        "datasets": {}
    }

    for ds_name, data in datasets_to_run:
        print(f"\n==========================================", flush=True)
        print(f"Dataset: {ds_name}", flush=True)
        print(f"==========================================", flush=True)

        corpus = data["corpus"]
        test_queries = data["test_queries"]
        test_qrels = data["test_qrels"]
        is_multihop = data.get("is_multihop", False)

        corpus_texts = [d["text"] for d in corpus]
        key_c = f"{ds_name}_corpus_{len(corpus_texts)}_{embedder.model_name}_1.0"
        corpus_embs = cache.get(key_c)[0]

        # Initialize backends
        fc = FlatCosineBackend(device=device, normalize=True)
        fc.add(corpus_embs, corpus)

        bm25 = BM25Backend()
        bm25.add(corpus_texts, corpus)

        h_cfg = hopfield_configs[ds_name]
        hop = HopfieldBackend(
            beta=h_cfg["beta"],
            n_iter=h_cfg["n_iter"],
            update_rule=h_cfg["update_rule"],
            device=device
        )
        hop.add(corpus_embs, corpus)

        ds_record = {}

        for c_type in corruption_types:
            print(f"\n--- Corruption Modality: {c_type.upper()} ---", flush=True)
            ds_record[c_type] = {
                "rates": rates,
                "FlatCosine": {"ndcg@10": [], "recall@10": []},
                "BM25": {"ndcg@10": [], "recall@10": []},
                "Hopfield": {"ndcg@10": [], "recall@10": []},
            }

            for rate in rates:
                # 1. Corrupt queries
                corrupted_texts = [
                    corrupt_query(q["text"], corruption_rate=rate, corruption_type=c_type, base_seed=42)
                    for q in test_queries
                ]

                # 2. Embed corrupted queries
                corrupted_embs = embedder.embed_texts(corrupted_texts, normalize=True)

                # 3. Evaluate FlatCosine
                fc_ret = []
                for i in range(len(test_queries)):
                    res = fc.query(query=corrupted_embs[i:i+1], top_k=10)
                    fc_ret.append([r.id for r in res])
                fc_m = evaluate_query_run(fc_ret, test_qrels, is_multihop=is_multihop, seed=42)

                # 4. Evaluate BM25
                bm25_ret = []
                for i in range(len(test_queries)):
                    res = bm25.query(query=corrupted_texts[i], top_k=10)
                    bm25_ret.append([r.id for r in res])
                bm25_m = evaluate_query_run(bm25_ret, test_qrels, is_multihop=is_multihop, seed=42)

                # 5. Evaluate Hopfield
                hop_ret = []
                for i in range(len(test_queries)):
                    res = hop.query(query=corrupted_embs[i:i+1], top_k=10)
                    hop_ret.append([r.id for r in res])
                hop_m = evaluate_query_run(hop_ret, test_qrels, is_multihop=is_multihop, seed=42)

                ds_record[c_type]["FlatCosine"]["ndcg@10"].append(fc_m["ndcg@10"]["mean"])
                ds_record[c_type]["FlatCosine"]["recall@10"].append(fc_m["recall@10"]["mean"])

                ds_record[c_type]["BM25"]["ndcg@10"].append(bm25_m["ndcg@10"]["mean"])
                ds_record[c_type]["BM25"]["recall@10"].append(bm25_m["recall@10"]["mean"])

                ds_record[c_type]["Hopfield"]["ndcg@10"].append(hop_m["ndcg@10"]["mean"])
                ds_record[c_type]["Hopfield"]["recall@10"].append(hop_m["recall@10"]["mean"])

                print(f"Rate={rate:3.1f} | FC nDCG={fc_m['ndcg@10']['mean']*100:5.1f}% | BM25 nDCG={bm25_m['ndcg@10']['mean']*100:5.1f}% | Hopfield nDCG={hop_m['ndcg@10']['mean']*100:5.1f}%", flush=True)

        results["datasets"][ds_name] = ds_record

    out_file = PROJECT_ROOT / "benchmarks" / "per_type_corruption_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved per-type corruption results to {out_file}", flush=True)


if __name__ == "__main__":
    run_per_type_corruption_sweep()
