"""
Fusion-Scale Check for Requirement 6.
Z-score normalizes step-1 and step-2 score lists per query before max fusion.
Reports All@10 and paired bootstrap CIs vs RRF composite and vs Baseline G2->E.
"""

import sys
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
import torch
from rank_bm25 import BM25Okapi

from core.memory.bm25_backend import regex_tokenizer
from benchmarks.run_phase0_replication import (
    load_hotpotqa_dataset,
    load_musique_dataset,
    load_2wikimultihop_dataset,
    EmbeddingEngine,
    compute_paired_bootstrap_ci
)

sys.stdout.reconfigure(encoding="utf-8")
CACHE_DIR = Path("data/embedding_cache")
RESULTS_DIR = Path("results")

def run_fusion_scale_check():
    embedder = EmbeddingEngine()
    
    with open("results/phase3_results.json", "r", encoding="utf-8") as f:
        p3_data = json.load(f)

    datasets_meta = [
        ("HotpotQA (Distractor)", load_hotpotqa_dataset, "hotpotqa_distractor"),
        ("MuSiQue", load_musique_dataset, "musique"),
        ("2WikiMultiHopQA", load_2wikimultihop_dataset, "2wikimultihop")
    ]

    scale_check_results = {}

    for ds_name, loader_func, cache_tag in datasets_meta:
        print(f"\nRunning Fusion Scale Check on {ds_name}...")
        corpus, queries = loader_func()
        test_queries = queries[200:500]
        corpus_texts = [c["text"] for c in corpus]
        doc_id_to_idx = {c["id"]: i for i, c in enumerate(corpus)}
        N = len(corpus)

        p_cache = CACHE_DIR / f"multihop_{cache_tag}_corpus_{N}.npy"
        corpus_embeddings = np.load(p_cache)
        corpus_tensor = torch.from_numpy(corpus_embeddings).float()

        sent_path = CACHE_DIR / f"multihop_{cache_tag}_sentences_{N}.npz"
        npz = np.load(sent_path)
        title_embs = npz["title_embeddings"]
        title_tensor = torch.from_numpy(title_embs).float()

        test_q_embs = embedder.model.encode([q["question"] for q in test_queries], normalize_embeddings=True)

        test_mapped = []
        for q in test_queries:
            g_set = set(doc_id_to_idx[d] for d in q["gold_doc_ids"] if d in doc_id_to_idx)
            test_mapped.append(g_set)

        bm25_corpus_toks = [regex_tokenizer(t) for t in corpus_texts]
        bm25_regex = BM25Okapi(bm25_corpus_toks, k1=1.5, b=0.75, epsilon=0.25)

        test_bm25_norm = []
        for q in test_queries:
            sp = np.array(bm25_regex.get_scores(regex_tokenizer(q["question"])))
            sp_n = (sp - sp.min()) / (sp.max() - sp.min() + 1e-12)
            test_bm25_norm.append(torch.from_numpy(sp_n).float())

        test_title_dots = [title_tensor @ torch.from_numpy(test_q_embs[i]).float() for i in range(len(test_queries))]
        test_single_dots = [corpus_tensor @ torch.from_numpy(test_q_embs[i]).float() for i in range(len(test_queries))]

        # Get optimal gamma and alpha from saved dev grid
        opt_g = p3_data["datasets"][ds_name]["dev_grids"]["single_vector_hybrid"]["opt_gamma"]
        opt_a = p3_data["datasets"][ds_name]["dev_grids"]["single_vector_hybrid"]["opt_alpha"]

        # Step 1 composite scoring
        test_p1_comp = []
        test_top_comp = []
        s1_scores_all = []
        for i in range(len(test_queries)):
            s1 = test_single_dots[i] + opt_g * test_bm25_norm[i] + opt_a * test_title_dots[i]
            s1_np = s1.numpy()
            s1_scores_all.append(s1_np)
            order = np.argsort(-s1_np, kind="stable")
            test_p1_comp.append(order[0])
            test_top_comp.append(order[:10].tolist())

        # Step 2 iterative text re-encoding
        q2_texts = [f"{test_queries[i]['question']}\n{corpus_texts[test_p1_comp[i]]}" for i in range(len(test_queries))]
        t0_enc = time.perf_counter()
        q2_embs = embedder.model.encode(q2_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        enc_latency = (time.perf_counter() - t0_enc) / len(test_queries) * 1000.0

        t0_ret = time.perf_counter()
        s2_matrix = q2_embs @ corpus_embeddings.T

        hits_rrf = []
        hits_raw_max = []
        hits_zscore_max = []

        for i in range(len(test_queries)):
            gold = test_mapped[i]
            p1 = test_p1_comp[i]
            s1 = s1_scores_all[i].copy()
            s2 = s2_matrix[i].copy()
            s2[p1] = -1e9  # mask p1

            # 1. RRF
            top_s1 = test_top_comp[i]
            top_s2 = np.argsort(-s2, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            final_rrf = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_rrf.append(1.0 if gold.issubset(set(final_rrf)) else 0.0)

            # 2. Raw Max Fusion
            p1_sc = float(s1[p1])
            comb_raw = np.maximum(s1, s2)
            comb_raw[p1] = p1_sc
            final_raw = np.argsort(-comb_raw, kind="stable")[:10].tolist()
            hits_raw_max.append(1.0 if gold.issubset(set(final_raw)) else 0.0)

            # 3. Z-score Normalized Max Fusion
            # Normalize s1
            mu_1, std_1 = np.mean(s1), np.std(s1) + 1e-12
            z1 = (s1 - mu_1) / std_1
            # Normalize s2 excluding p1
            mask = np.ones(N, dtype=bool)
            mask[p1] = False
            mu_2, std_2 = np.mean(s2[mask]), np.std(s2[mask]) + 1e-12
            z2 = (s2 - mu_2) / std_2
            z2[p1] = -1e9

            z_comb = np.maximum(z1, z2)
            z_comb[p1] = z1[p1]  # preserve p1 score
            final_zscore = np.argsort(-z_comb, kind="stable")[:10].tolist()
            hits_zscore_max.append(1.0 if gold.issubset(set(final_zscore)) else 0.0)

        ret_latency = (time.perf_counter() - t0_ret) / len(test_queries) * 1000.0

        # Baseline G2->E hits
        # Run G2->E step 2 or get exact binary hits
        # To do paired bootstrap vs G2->E, we compute G2 first-stage top10 and its iterative text hits
        test_p1_g2 = []
        test_top_g2 = []
        for i in range(len(test_queries)):
            d_order = np.argsort(-test_single_dots[i].numpy(), kind="stable")
            d_ranks = {idx: r + 1 for r, idx in enumerate(d_order)}
            sp_order = np.argsort(-test_bm25_norm[i].numpy(), kind="stable")
            sp_ranks = {idx: r + 1 for r, idx in enumerate(sp_order)}
            rrf_s = {idx: 1.0 / (60.0 + d_ranks[idx]) + 1.0 / (60.0 + sp_ranks[idx]) for idx in range(N)}
            sorted_g2 = sorted(rrf_s.keys(), key=lambda x: (-rrf_s[x], x))
            test_p1_g2.append(sorted_g2[0])
            test_top_g2.append(sorted_g2[:10])

        q2_g2_texts = [f"{test_queries[i]['question']}\n{corpus_texts[test_p1_g2[i]]}" for i in range(len(test_queries))]
        q2_g2_embs = embedder.model.encode(q2_g2_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        s2_g2_matrix = q2_g2_embs @ corpus_embeddings.T

        hits_g2e = []
        for i in range(len(test_queries)):
            gold = test_mapped[i]
            p1 = test_p1_g2[i]
            s2 = s2_g2_matrix[i].copy()
            s2[p1] = -1e9
            top_s1 = test_top_g2[i]
            top_s2 = np.argsort(-s2, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            final_top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_g2e.append(1.0 if gold.issubset(set(final_top10)) else 0.0)

        acc_rrf = float(np.mean(hits_rrf))
        acc_raw_max = float(np.mean(hits_raw_max))
        acc_z_max = float(np.mean(hits_zscore_max))
        acc_g2e = float(np.mean(hits_g2e))

        # Paired bootstrap vs RRF
        diff_z_vs_rrf = compute_paired_bootstrap_ci([z - r for z, r in zip(hits_zscore_max, hits_rrf)])
        diff_raw_vs_rrf = compute_paired_bootstrap_ci([rw - r for rw, r in zip(hits_raw_max, hits_rrf)])
        diff_z_vs_g2e = compute_paired_bootstrap_ci([z - g for z, g in zip(hits_zscore_max, hits_g2e)])

        # Save to scale_check_results
        scale_check_results[ds_name] = {
            "all10_rrf": acc_rrf,
            "all10_raw_max": acc_raw_max,
            "all10_zscore_max": acc_z_max,
            "all10_g2e": acc_g2e,
            "diff_z_vs_rrf": {"mean": diff_z_vs_rrf[0], "ci_low": diff_z_vs_rrf[1], "ci_high": diff_z_vs_rrf[2]},
            "diff_raw_vs_rrf": {"mean": diff_raw_vs_rrf[0], "ci_low": diff_raw_vs_rrf[1], "ci_high": diff_raw_vs_rrf[2]},
            "diff_z_vs_g2e": {"mean": diff_z_vs_g2e[0], "ci_low": diff_z_vs_g2e[1], "ci_high": diff_z_vs_g2e[2]},
            "retrieval_latency_ms": ret_latency,
            "encoding_latency_ms": enc_latency
        }
        print(f"  RRF: {acc_rrf*100:.2f}% | Raw Max: {acc_raw_max*100:.2f}% | Z-score Max: {acc_z_max*100:.2f}% | G2->E: {acc_g2e*100:.2f}%")
        print(f"  Diff Z-score vs RRF: {diff_z_vs_rrf[0]*100:+.2f}% [{diff_z_vs_rrf[1]*100:+.2f}%, {diff_z_vs_rrf[2]*100:+.2f}%]")
        print(f"  Diff Z-score vs G2->E: {diff_z_vs_g2e[0]*100:+.2f}% [{diff_z_vs_g2e[1]*100:+.2f}%, {diff_z_vs_g2e[2]*100:+.2f}%]")

    # Update phase3_results.json
    p3_data["fusion_scale_check"] = scale_check_results
    with open("results/phase3_results.json", "w", encoding="utf-8") as f:
        json.dump(p3_data, f, indent=2)

    print("\n[DONE] Saved fusion scale check to results/phase3_results.json")

if __name__ == "__main__":
    run_fusion_scale_check()
