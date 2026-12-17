"""
Extended Hopfield Dev Grid Search & Rocchio Baseline Evaluation with Paired Bootstrap CIs.

Grid:
- beta in {1, 8, 30, 100, 300, 1000} (6)
- n_iter in {1, 2, 3, 5} (4)
- update rules:
    - 'residual' (gamma=1.0)
    - 'anchored' with lambda in {0.1, 0.3, 0.5} (3)
  Total Hopfield configs = 6 * 4 * 4 = 96 configs.
- Rocchio baseline:
    - alpha in {0.2, 0.5, 0.8} (3)
    - k_feedback in {3, 5} (2)
  Total Rocchio configs = 6 configs.
Total dev configs searched = 96 + 6 = 102 configs.

Protocol:
1. Load BEIR-SciFact, BEIR-NFCorpus, and HotpotQA.
2. Evaluate all 102 configs on dev split (200 queries).
3. Select best Hopfield config and best Rocchio config on dev (by nDCG@10).
4. Evaluate FlatCosine, Best Hopfield, and Best Rocchio on test split (300 queries).
5. Compute paired bootstrap difference vs FlatCosine per query with 95% paired CI
   and Bonferroni-adjusted CI (num_hypotheses = 102).
6. Save results to results/extended_dev_grid_results.json.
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
from core.memory.hopfield_backend import HopfieldBackend
from core.memory.rocchio_backend import RocchioBackend
from benchmarks.harness.dataset_loaders import (
    load_scifact_benchmark,
    load_nfcorpus_benchmark,
    load_hotpotqa_benchmark,
)
from benchmarks.harness.metrics import (
    evaluate_query_run,
    extract_per_query_metrics,
    compute_paired_bootstrap_difference,
)


def get_cached_embeddings(dataset_name: str, split_name: str, texts: List[str], embedder: EmbeddingEngine, cache: EmbeddingCache):
    key = f"{dataset_name}_{split_name}_{len(texts)}_{embedder.model_name}_1.0"
    cached = cache.get(key)
    if cached is not None:
        return cached[0]
    print(f"Embedding {len(texts)} {split_name} items for {dataset_name}...", flush=True)
    embs = embedder.embed_texts(texts, normalize=True)
    cache.put(key, embs, [str(i) for i in range(len(texts))], [{} for _ in range(len(texts))])
    return embs


def run_extended_dev_grid():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Extended Hopfield Dev Grid & Paired Bootstrap CI Evaluation ===", flush=True)
    print(f"Device: {device}", flush=True)

    cache = EmbeddingCache()
    embedder = EmbeddingEngine(model_name="all-MiniLM-L6-v2")

    datasets_to_run = [
        ("BEIR-SciFact", load_scifact_benchmark(max_dev_queries=200, max_test_queries=300)),
        ("BEIR-NFCorpus", load_nfcorpus_benchmark(max_dev_queries=200, max_test_queries=300)),
        ("HotpotQA", load_hotpotqa_benchmark(num_dev=200, num_test=300, seed=42)),
    ]

    betas = [1.0, 8.0, 30.0, 100.0, 300.0, 1000.0]
    n_iters = [1, 2, 3, 5]
    rules = [
        ("residual", {"residual_weight": 1.0, "anchor_lambda": None}),
        ("anchored_l0.1", {"residual_weight": None, "anchor_lambda": 0.1}),
        ("anchored_l0.3", {"residual_weight": None, "anchor_lambda": 0.3}),
        ("anchored_l0.5", {"residual_weight": None, "anchor_lambda": 0.5}),
    ]

    rocchio_alphas = [0.2, 0.5, 0.8]
    rocchio_ks = [3, 5]

    total_hopfield_configs = len(betas) * len(n_iters) * len(rules)
    total_rocchio_configs = len(rocchio_alphas) * len(rocchio_ks)
    total_configs_searched = total_hopfield_configs + total_rocchio_configs

    print(f"Total dev configurations in grid: {total_configs_searched} ({total_hopfield_configs} Hopfield + {total_rocchio_configs} Rocchio)", flush=True)

    master_results = {
        "metadata": {
            "total_configs_searched": total_configs_searched,
            "hopfield_configs_count": total_hopfield_configs,
            "rocchio_configs_count": total_rocchio_configs,
            "betas": betas,
            "n_iters": n_iters,
            "rules": [r[0] for r in rules],
            "rocchio_alphas": rocchio_alphas,
            "rocchio_ks": rocchio_ks,
            "device": device
        },
        "datasets": {}
    }

    for ds_name, data in datasets_to_run:
        print(f"\n=======================================================", flush=True)
        print(f"Processing Dataset: {ds_name}", flush=True)
        print(f"=======================================================", flush=True)

        corpus = data["corpus"]
        dev_queries = data["dev_queries"]
        test_queries = data["test_queries"]
        dev_qrels = data["dev_qrels"]
        test_qrels = data["test_qrels"]
        is_multihop = data.get("is_multihop", False)

        corpus_texts = [d["text"] for d in corpus]
        dev_query_texts = [q["text"] for q in dev_queries]
        test_query_texts = [q["text"] for q in test_queries]

        corpus_embs = get_cached_embeddings(ds_name, "corpus", corpus_texts, embedder, cache)
        dev_q_embs = get_cached_embeddings(ds_name, "dev_queries", dev_query_texts, embedder, cache)
        test_q_embs = get_cached_embeddings(ds_name, "test_queries", test_query_texts, embedder, cache)

        # Baseline: FlatCosine on Dev
        fc_dev = FlatCosineBackend(device=device, normalize=True)
        fc_dev.add(corpus_embs, corpus)
        fc_dev_retrieved = []
        for i in range(len(dev_queries)):
            res = fc_dev.query(query=dev_q_embs[i:i+1], top_k=20)
            fc_dev_retrieved.append([r.id for r in res])
        fc_dev_metrics = evaluate_query_run(fc_dev_retrieved, dev_qrels, is_multihop=is_multihop, seed=42)
        print(f"FlatCosine Dev Baseline: nDCG@10 = {fc_dev_metrics['ndcg@10']['mean']*100:.2f}% | MRR = {fc_dev_metrics['mrr']['mean']*100:.2f}%", flush=True)

        # 1. Dev Grid Search for Hopfield
        print(f"\n>>> Running Extended Hopfield Dev Grid Search ({total_hopfield_configs} configs) on {ds_name} <<<", flush=True)
        best_hop_score = -1.0
        best_hop_cfg = None
        hop_dev_records = []

        for rule_name, rule_params in rules:
            base_rule = "residual" if "residual" in rule_name else "anchored"
            a_lambda = rule_params["anchor_lambda"]

            for it in n_iters:
                for b in betas:
                    cfg_id = f"b={b}_it={it}_{rule_name}"
                    hop = HopfieldBackend(
                        beta=b,
                        n_iter=it,
                        update_rule=base_rule,
                        anchor_lambda=a_lambda if a_lambda is not None else 0.3,
                        device=device
                    )
                    hop.add(corpus_embs, corpus)

                    retrieved = []
                    for i in range(len(dev_queries)):
                        res = hop.query(query=dev_q_embs[i:i+1], top_k=20)
                        retrieved.append([r.id for r in res])

                    m = evaluate_query_run(retrieved, dev_qrels, is_multihop=is_multihop, seed=42)
                    score = m["ndcg@10"]["mean"]
                    rec = {
                        "config_id": cfg_id,
                        "beta": b,
                        "n_iter": it,
                        "rule": rule_name,
                        "base_rule": base_rule,
                        "anchor_lambda": a_lambda,
                        "ndcg@10": score,
                        "mrr": m["mrr"]["mean"],
                        "recall@10": m["recall@10"]["mean"]
                    }
                    hop_dev_records.append(rec)

                    if score > best_hop_score:
                        best_hop_score = score
                        best_hop_cfg = rec

        print(f"Best Hopfield Dev Config: {best_hop_cfg['config_id']} with nDCG@10 = {best_hop_score*100:.2f}% (vs FlatCosine {fc_dev_metrics['ndcg@10']['mean']*100:.2f}%)", flush=True)

        # 2. Dev Grid Search for Rocchio
        print(f"\n>>> Running Rocchio Dev Grid Search ({total_rocchio_configs} configs) on {ds_name} <<<", flush=True)
        best_rocchio_score = -1.0
        best_rocchio_cfg = None
        rocchio_dev_records = []

        for a in rocchio_alphas:
            for k_fb in rocchio_ks:
                cfg_id = f"rocchio_a={a}_k={k_fb}"
                rocchio = RocchioBackend(alpha=a, k_feedback=k_fb, device=device)
                rocchio.add(corpus_embs, corpus)

                retrieved = []
                for i in range(len(dev_queries)):
                    res = rocchio.query(query=dev_q_embs[i:i+1], top_k=20)
                    retrieved.append([r.id for r in res])

                m = evaluate_query_run(retrieved, dev_qrels, is_multihop=is_multihop, seed=42)
                score = m["ndcg@10"]["mean"]
                rec = {
                    "config_id": cfg_id,
                    "alpha": a,
                    "k_feedback": k_fb,
                    "ndcg@10": score,
                    "mrr": m["mrr"]["mean"],
                    "recall@10": m["recall@10"]["mean"]
                }
                rocchio_dev_records.append(rec)

                if score > best_rocchio_score:
                    best_rocchio_score = score
                    best_rocchio_cfg = rec

        print(f"Best Rocchio Dev Config: {best_rocchio_cfg['config_id']} with nDCG@10 = {best_rocchio_score*100:.2f}%", flush=True)

        # 3. Test Evaluation on Unseen Test Split (300 queries)
        print(f"\n>>> Evaluating Selected Models on Test Split ({len(test_queries)} queries) for {ds_name} <<<", flush=True)

        # (a) FlatCosine Baseline on Test
        fc_test = FlatCosineBackend(device=device, normalize=True)
        fc_test.add(corpus_embs, corpus)
        fc_test_retrieved = []
        for i in range(len(test_queries)):
            res = fc_test.query(query=test_q_embs[i:i+1], top_k=20)
            fc_test_retrieved.append([r.id for r in res])
        fc_test_metrics = evaluate_query_run(fc_test_retrieved, test_qrels, is_multihop=is_multihop, seed=42)
        fc_test_per_query = extract_per_query_metrics(fc_test_retrieved, test_qrels, is_multihop=is_multihop)

        # (b) Best Hopfield on Test
        hop_test = HopfieldBackend(
            beta=best_hop_cfg["beta"],
            n_iter=best_hop_cfg["n_iter"],
            update_rule=best_hop_cfg["base_rule"],
            anchor_lambda=best_hop_cfg["anchor_lambda"] if best_hop_cfg["anchor_lambda"] is not None else 0.3,
            device=device
        )
        hop_test.add(corpus_embs, corpus)
        hop_test_retrieved = []
        for i in range(len(test_queries)):
            res = hop_test.query(query=test_q_embs[i:i+1], top_k=20)
            hop_test_retrieved.append([r.id for r in res])
        hop_test_metrics = evaluate_query_run(hop_test_retrieved, test_qrels, is_multihop=is_multihop, seed=42)
        hop_test_per_query = extract_per_query_metrics(hop_test_retrieved, test_qrels, is_multihop=is_multihop)

        # (c) Best Rocchio on Test
        roc_test = RocchioBackend(
            alpha=best_rocchio_cfg["alpha"],
            k_feedback=best_rocchio_cfg["k_feedback"],
            device=device
        )
        roc_test.add(corpus_embs, corpus)
        roc_test_retrieved = []
        for i in range(len(test_queries)):
            res = roc_test.query(query=test_q_embs[i:i+1], top_k=20)
            roc_test_retrieved.append([r.id for r in res])
        roc_test_metrics = evaluate_query_run(roc_test_retrieved, test_qrels, is_multihop=is_multihop, seed=42)
        roc_test_per_query = extract_per_query_metrics(roc_test_retrieved, test_qrels, is_multihop=is_multihop)

        # 4. Compute Paired Differences vs FlatCosine per query
        hop_vs_fc_ndcg = compute_paired_bootstrap_difference(
            hop_test_per_query["ndcg@10"],
            fc_test_per_query["ndcg@10"],
            num_bootstraps=2000,
            num_hypotheses=total_configs_searched,
            seed=42
        )
        hop_vs_fc_r10 = compute_paired_bootstrap_difference(
            hop_test_per_query["recall@10"],
            fc_test_per_query["recall@10"],
            num_bootstraps=2000,
            num_hypotheses=total_configs_searched,
            seed=42
        )

        roc_vs_fc_ndcg = compute_paired_bootstrap_difference(
            roc_test_per_query["ndcg@10"],
            fc_test_per_query["ndcg@10"],
            num_bootstraps=2000,
            num_hypotheses=total_configs_searched,
            seed=42
        )

        print(f"\n--- TEST RESULTS: {ds_name} ---", flush=True)
        print(f"FlatCosine: nDCG@10 = {fc_test_metrics['ndcg@10']['mean']*100:.2f}% | R@10 = {fc_test_metrics['recall@10']['mean']*100:.2f}%", flush=True)
        print(f"Best Hopfield ({best_hop_cfg['config_id']}): nDCG@10 = {hop_test_metrics['ndcg@10']['mean']*100:.2f}% | R@10 = {hop_test_metrics['recall@10']['mean']*100:.2f}%", flush=True)
        print(f"  -> Paired Diff (Hopfield - FlatCosine) nDCG@10: {hop_vs_fc_ndcg['mean_diff']*100:+.2f}% [95% CI: {hop_vs_fc_ndcg['ci_low']*100:+.2f}%, {hop_vs_fc_ndcg['ci_high']*100:+.2f}%]", flush=True)
        print(f"  -> Bonferroni-Adjusted CI (M={total_configs_searched}): [{hop_vs_fc_ndcg['bonf_ci_low']*100:+.2f}%, {hop_vs_fc_ndcg['bonf_ci_high']*100:+.2f}%]", flush=True)
        print(f"  -> Statistically Significant (Unadjusted)? {hop_vs_fc_ndcg['sig_unadjusted']} | (Bonferroni)? {hop_vs_fc_ndcg['sig_bonferroni']}", flush=True)
        print(f"Best Rocchio ({best_rocchio_cfg['config_id']}): nDCG@10 = {roc_test_metrics['ndcg@10']['mean']*100:.2f}% | R@10 = {roc_test_metrics['recall@10']['mean']*100:.2f}%", flush=True)
        print(f"  -> Paired Diff (Rocchio - FlatCosine) nDCG@10: {roc_vs_fc_ndcg['mean_diff']*100:+.2f}% [95% CI: {roc_vs_fc_ndcg['ci_low']*100:+.2f}%, {roc_vs_fc_ndcg['ci_high']*100:+.2f}%]", flush=True)

        master_results["datasets"][ds_name] = {
            "dev_evaluations": {
                "flat_cosine_ndcg10": fc_dev_metrics["ndcg@10"]["mean"],
                "best_hopfield": best_hop_cfg,
                "best_rocchio": best_rocchio_cfg,
                "all_hopfield_dev_records": hop_dev_records,
                "all_rocchio_dev_records": rocchio_dev_records
            },
            "test_evaluations": {
                "flat_cosine": fc_test_metrics,
                "best_hopfield": hop_test_metrics,
                "best_rocchio": roc_test_metrics,
                "paired_difference_hopfield_vs_fc": {
                    "ndcg@10": hop_vs_fc_ndcg,
                    "recall@10": hop_vs_fc_r10
                },
                "paired_difference_rocchio_vs_fc": {
                    "ndcg@10": roc_vs_fc_ndcg
                }
            }
        }

    out_file = PROJECT_ROOT / "results" / "extended_dev_grid_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(master_results, f, indent=2)

    print(f"\n=======================================================", flush=True)
    print(f"Saved Extended Dev Grid Results to {out_file}", flush=True)
    print(f"=======================================================", flush=True)


if __name__ == "__main__":
    run_extended_dev_grid()
