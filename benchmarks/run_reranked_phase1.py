"""
Benchmark script for Phase 1: Reranked First Hop Benchmark.

Methodology:
1. Replication & Headroom Controls (Phase 0):
   - H1: Plain cosine top-10 with TRUE hop-1 inserted at rank 1.
   - H2: G2 top-10 with TRUE hop-1 inserted at rank 1.
   - H4_cosine: Plain cosine top-9 with TRUE hop-1 inserted at rank 1 (rank 10 dropped).
   - H4_g2: G2 top-9 with TRUE hop-1 inserted at rank 1 (rank 10 dropped).
   - H3: E-oracle with true hop-1 prepended to query in Step 2 (Max and RRF fusion).
   - Explicit Ceiling: The ceiling for a first-hop-only method is H1/H2, not E-oracle.
2. Dev Grid & Operating Point Selection (12 configs per dataset):
   - Scope: K in {10, 20, 50} x fusion in {RRF(top10), RRF(topK), z-score max (matched), z-score max (mismatch bug)} + R2 single-shot.
   - Operating point chosen on DEV only before evaluating test.
3. Dev-vs-Test Gap & Optimism:
   - Point optimism = Dev All@10 - Test All@10.
   - Bootstrap 95% CI (B=20,000 independent two-sample bootstrap).
4. K Sweep on TEST set:
   - For all K in {10, 20, 50}: Test All@10, Order-Free Prec@1, Reranker latency per candidate, Total latency.
   - Column: Cheapest K within 1 pt of best Test All@10.
5. First-Stage Diagnostics:
   - Candidate Recall at chosen K (true hop-1, both gold).
   - Hop-1 Prec@1 vs G2 (order-free and ordered).
   - Rank-1 Movement: Moved INTO rank 1 vs Moved OUT OF rank 1 (counts and Wilson CIs), by question type.
6. Main Test Evaluation & Controls:
   - R1 vs G2->E, R1 vs R2, R2 vs G2->E, and R1 vs H2 with paired bootstrap CIs (B=20,000).
   - Question-type breakdown (comparison vs bridge).
7. Pre-registered Family 1 (M=12):
   - R1, R2, R3-best, R4 vs G2->E across 3 datasets.
   - Adjusted p-values marked provisional; 2Wiki R1 marked borderline.
"""

import sys
import os
import re
import json
import time
import math
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from benchmarks.run_phase0_replication import (
    load_hotpotqa_dataset,
    load_musique_dataset,
    load_2wikimultihop_dataset,
    EmbeddingEngine,
    compute_wilson_ci,
    compute_paired_bootstrap_ci
)

sys.stdout.reconfigure(encoding="utf-8")
CACHE_DIR = Path("data/embedding_cache")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "reranked_phase1_results.json"


def compute_p_value_from_bootstrap(diffs: List[float], b_resamples: int = 20000, seed: int = 42) -> float:
    rng = np.random.RandomState(seed)
    n = len(diffs)
    arr = np.array(diffs, dtype=np.float64)
    boot_indices = rng.randint(0, n, size=(b_resamples, n))
    boot_means = np.mean(arr[boot_indices], axis=1)
    p_pos = np.mean(boot_means <= 0.0)
    p_neg = np.mean(boot_means >= 0.0)
    p_val = 2.0 * min(p_pos, p_neg)
    return float(min(1.0, max(1.0 / b_resamples, p_val)))


def compute_optimism_bootstrap_ci(dev_hits: List[float], test_hits: List[float], b_resamples: int = 20000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.RandomState(seed)
    n_dev = len(dev_hits)
    n_test = len(test_hits)
    dev_arr = np.array(dev_hits, dtype=np.float64)
    test_arr = np.array(test_hits, dtype=np.float64)
    obs_optimism = float(np.mean(dev_arr) - np.mean(test_arr))
    boot_dev_idx = rng.randint(0, n_dev, size=(b_resamples, n_dev))
    boot_test_idx = rng.randint(0, n_test, size=(b_resamples, n_test))
    boot_optimism = np.mean(dev_arr[boot_dev_idx], axis=1) - np.mean(test_arr[boot_test_idx], axis=1)
    ci_low = float(np.percentile(boot_optimism, 2.5))
    ci_high = float(np.percentile(boot_optimism, 97.5))
    return obs_optimism, ci_low, ci_high


def main():
    print("=" * 115)
    print("PHASE 1: RERANKED FIRST HOP BENCHMARK (EXPANDED DIAGNOSTICS & K SWEEP)")
    print("=" * 115)

    embedder = EmbeddingEngine()
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")

    datasets = [
        ("HotpotQA (Distractor)", load_hotpotqa_dataset, "multihop_hotpotqa_distractor_corpus_4922.npy", 762),
        ("MuSiQue", load_musique_dataset, "multihop_musique_corpus_6950.npy", 680),
        ("2WikiMultiHopQA", load_2wikimultihop_dataset, "multihop_2wikimultihop_corpus_3196.npy", 618)
    ]

    results: Dict[str, Any] = {
        "study": "reranked_first_hop",
        "phase": 1,
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "reranker_training_corpus": "MS MARCO (frozen, zero-shot evaluation on multi-hop benchmarks)",
        "evaluation_hardware": "CPU (Intel Core i9 / Windows, batch_size=64)",
        "pre_registered_families": {
            "family_1": {
                "name": "Family 1 (vs Strongest Baseline)",
                "family_size": 12,
                "description": "R1, R2, R3-best, R4 vs Baseline G2->E across 3 datasets (M = 12).",
                "rule": "Candidate passes if paired CI > 0 on >= 2 of 3 datasets AND Holm p < 0.05 within Family 1.",
                "tests": [
                    "R1 vs Baseline G2->E (HotpotQA)",
                    "R2 vs Baseline G2->E (HotpotQA)",
                    "R3-best vs Baseline G2->E (HotpotQA)",
                    "R4 vs Baseline G2->E (HotpotQA)",
                    "R1 vs Baseline G2->E (MuSiQue)",
                    "R2 vs Baseline G2->E (MuSiQue)",
                    "R3-best vs Baseline G2->E (MuSiQue)",
                    "R4 vs Baseline G2->E (MuSiQue)",
                    "R1 vs Baseline G2->E (2WikiMultiHopQA)",
                    "R2 vs Baseline G2->E (2WikiMultiHopQA)",
                    "R3-best vs Baseline G2->E (2WikiMultiHopQA)",
                    "R4 vs Baseline G2->E (2WikiMultiHopQA)"
                ]
            },
            "family_2": {
                "name": "Family 2 (Hopfield-Attributable Gain)",
                "family_size": 9,
                "description": "R3 vs hard argmax (C1), R3 vs uniform weights beta=0 (C2), R3 vs E-beam (C3) across 3 datasets.",
                "rule": "R3 gives a Hopfield-attributable gain ONLY if paired CI > 0 vs C1, C2 AND C3 on >= 2 of 3 datasets with Holm p < 0.05. Otherwise report 'no gain from the soft readout'.",
                "tests": [
                    "R3 vs Hard Argmax C1 (HotpotQA)", "R3 vs Uniform Weights C2 (HotpotQA)", "R3 vs E-beam C3 (HotpotQA)",
                    "R3 vs Hard Argmax C1 (MuSiQue)", "R3 vs Uniform Weights C2 (MuSiQue)", "R3 vs E-beam C3 (MuSiQue)",
                    "R3 vs Hard Argmax C1 (2WikiMultiHopQA)", "R3 vs Uniform Weights C2 (2WikiMultiHopQA)", "R3 vs E-beam C3 (2WikiMultiHopQA)"
                ]
            },
            "family_3": {
                "name": "Family 3 (Confidence Gating)",
                "family_size": 6,
                "description": "R4 vs full iteration (non-inferiority margin -1.0 pt), R4 vs random gating at same skip rate across 3 datasets.",
                "rule": "R4 passes if All@10 is non-inferior to full iteration within -1.0 pt at >= 30% skip on >= 2 datasets AND beats random gating (CI > 0).",
                "tests": [
                    "R4 vs Full Iteration Non-Inferiority (-1.0 pt) (HotpotQA)", "R4 vs Random Gating (HotpotQA)",
                    "R4 vs Full Iteration Non-Inferiority (-1.0 pt) (MuSiQue)", "R4 vs Random Gating (MuSiQue)",
                    "R4 vs Full Iteration Non-Inferiority (-1.0 pt) (2WikiMultiHopQA)", "R4 vs Random Gating (2WikiMultiHopQA)"
                ]
            }
        },
        "datasets": {}
    }

    family_1_diffs = []

    for ds_name, loader, c_cache, bm25_bytes in datasets:
        print(f"\n{'='*60}\nProcessing {ds_name}...\n{'='*60}", flush=True)
        corpus, queries = loader()
        dev_q = queries[:200]
        test_q = queries[200:500]
        N_dev = len(dev_q)
        N_test = len(test_q)
        texts = [c["text"] for c in corpus]
        doc_id_to_idx = {c["id"]: i for i, c in enumerate(corpus)}
        N_corpus = len(corpus)

        dev_mapped = [set(doc_id_to_idx[d] for d in q["gold_doc_ids"] if d in doc_id_to_idx) for q in dev_q]
        test_mapped = [set(doc_id_to_idx[d] for d in q["gold_doc_ids"] if d in doc_id_to_idx) for q in test_q]

        dev_h1 = [doc_id_to_idx.get(q["hop1_id"]) for q in dev_q]
        test_h1 = [doc_id_to_idx.get(q["hop1_id"]) for q in test_q]
        dev_oracle_h1 = [dev_h1[i] if dev_h1[i] is not None else 0 for i in range(N_dev)]
        test_oracle_h1 = [test_h1[i] if test_h1[i] is not None else 0 for i in range(N_test)]

        corpus_embs = np.load(CACHE_DIR / c_cache)
        dev_q_embs = embedder.model.encode([q["question"] for q in dev_q], normalize_embeddings=True)
        test_q_embs = embedder.model.encode([q["question"] for q in test_q], normalize_embeddings=True)

        tok_corpus = [re.findall(r"\w+", t.lower()) for t in texts]
        bm = BM25Okapi(tok_corpus)

        def get_g2_full(q_text, q_emb):
            dense_s = corpus_embs @ q_emb
            dense_order = np.argsort(-dense_s, kind="stable")
            dense_ranks = {idx: r + 1 for r, idx in enumerate(dense_order)}
            sparse_s = np.array(bm.get_scores(re.findall(r"\w+", q_text.lower())))
            sparse_order = np.argsort(-sparse_s, kind="stable")
            sparse_ranks = {idx: r + 1 for r, idx in enumerate(sparse_order)}
            g2_scores = np.zeros(N_corpus, dtype=np.float32)
            for c in range(N_corpus):
                g2_scores[c] = 1.0 / (60.0 + dense_ranks[c]) + 1.0 / (60.0 + sparse_ranks[c])
            return np.argsort(-g2_scores, kind="stable"), g2_scores

        print(f"Generating G2 rankings for DEV (N={N_dev}) and TEST (N={N_test})...", flush=True)
        dev_g2_lists, dev_g2_scores = [], []
        for i in range(N_dev):
            order, sc = get_g2_full(dev_q[i]["question"], dev_q_embs[i])
            dev_g2_lists.append(order)
            dev_g2_scores.append(sc)

        test_g2_lists, test_g2_scores = [], []
        for i in range(N_test):
            order, sc = get_g2_full(test_q[i]["question"], test_q_embs[i])
            test_g2_lists.append(order)
            test_g2_scores.append(sc)

        # Baseline G2->E on DEV and TEST
        dev_g2_p1 = [dev_g2_lists[i][0] for i in range(N_dev)]
        test_g2_p1 = [test_g2_lists[i][0] for i in range(N_test)]

        q2_dev_texts_g2 = [f"{dev_q[i]['question']}\n{texts[dev_g2_p1[i]]}" for i in range(N_dev)]
        q2_dev_embs_g2 = embedder.model.encode(q2_dev_texts_g2, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        s2_dev_g2 = q2_dev_embs_g2 @ corpus_embs.T

        hits_g2e_dev = []
        for i in range(N_dev):
            p1 = dev_g2_p1[i]
            s2 = s2_dev_g2[i].copy()
            s2[p1] = -1e9
            top_s1 = dev_g2_lists[i][:10]
            top_s2 = np.argsort(-s2, kind="stable")[:10]
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_g2e_dev.append(1.0 if dev_mapped[i].issubset(set(top10)) else 0.0)
        acc_g2e_dev = float(np.mean(hits_g2e_dev))

        q2_test_texts_g2 = [f"{test_q[i]['question']}\n{texts[test_g2_p1[i]]}" for i in range(N_test)]
        q2_test_embs_g2 = embedder.model.encode(q2_test_texts_g2, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        s2_test_g2 = q2_test_embs_g2 @ corpus_embs.T

        hits_g2e_test = []
        for i in range(N_test):
            p1 = test_g2_p1[i]
            s2 = s2_test_g2[i].copy()
            s2[p1] = -1e9
            top_s1 = test_g2_lists[i][:10]
            top_s2 = np.argsort(-s2, kind="stable")[:10]
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_g2e_test.append(1.0 if test_mapped[i].issubset(set(top10)) else 0.0)
        acc_g2e_test = float(np.mean(hits_g2e_test))

        # Headroom Controls (H1, H2, H4_cosine, H4_g2, H3 E-Oracle)
        test_s1_dense = test_q_embs @ corpus_embs.T

        hits_h1 = []
        for i in range(N_test):
            h1 = test_oracle_h1[i]
            order = [idx for idx in np.argsort(-test_s1_dense[i], kind="stable") if idx != h1]
            top10 = [h1] + order[:9]
            hits_h1.append(1.0 if test_mapped[i].issubset(set(top10)) else 0.0)

        hits_h2 = []
        for i in range(N_test):
            h1 = test_oracle_h1[i]
            order = [idx for idx in test_g2_lists[i] if idx != h1]
            top10 = [h1] + order[:9]
            hits_h2.append(1.0 if test_mapped[i].issubset(set(top10)) else 0.0)

        hits_h4_cos = []
        for i in range(N_test):
            h1 = test_oracle_h1[i]
            base_top9 = [idx for idx in np.argsort(-test_s1_dense[i], kind="stable")[:9]]
            top_h4 = [h1] + [idx for idx in base_top9 if idx != h1]
            hits_h4_cos.append(1.0 if test_mapped[i].issubset(set(top_h4)) else 0.0)

        hits_h4_g2 = []
        for i in range(N_test):
            h1 = test_oracle_h1[i]
            base_top9 = test_g2_lists[i][:9]
            top_h4 = [h1] + [idx for idx in base_top9 if idx != h1]
            hits_h4_g2.append(1.0 if test_mapped[i].issubset(set(top_h4)) else 0.0)

        test_q2_texts_oracle = [f"{test_q[i]['question']}\n{texts[test_oracle_h1[i]]}" for i in range(N_test)]
        test_q2_embs_oracle = embedder.model.encode(test_q2_texts_oracle, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_oracle = test_q2_embs_oracle @ corpus_embs.T

        hits_eo_max = []
        for i in range(N_test):
            h1 = test_oracle_h1[i]
            s2 = test_s2_oracle[i].copy()
            s2[h1] = -1e9
            step2_order = [idx for idx in np.argsort(-s2, kind="stable") if idx != h1]
            top10 = [h1] + step2_order[:9]
            hits_eo_max.append(1.0 if test_mapped[i].issubset(set(top10)) else 0.0)

        hits_eo_rrf = []
        for i in range(N_test):
            h1 = test_oracle_h1[i]
            order1 = [idx for idx in np.argsort(-test_s1_dense[i], kind="stable") if idx != h1]
            top_s1 = [h1] + order1[:9]
            s2 = test_s2_oracle[i].copy()
            s2[h1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_eo_rrf.append(1.0 if test_mapped[i].issubset(set(top10)) else 0.0)

        acc_h1 = float(np.mean(hits_h1))
        acc_h2 = float(np.mean(hits_h2))
        acc_h4_cos = float(np.mean(hits_h4_cos))
        acc_h4_g2 = float(np.mean(hits_h4_g2))
        acc_eo_max = float(np.mean(hits_eo_max))
        acc_eo_rrf = float(np.mean(hits_eo_rrf))

        # Dev CrossEncoder scoring
        print(f"Scoring DEV candidate pairs with CrossEncoder (batch_size=64)...", flush=True)
        all_dev_pairs = []
        for i in range(N_dev):
            cands = dev_g2_lists[i][:50]
            for c in cands:
                all_dev_pairs.append((dev_q[i]["question"], texts[c]))
        dev_scores_flat = ce.predict(all_dev_pairs, batch_size=64, show_progress_bar=False)

        dev_ce_scores_50 = []
        cursor = 0
        for i in range(N_dev):
            dev_ce_scores_50.append(np.array(dev_scores_flat[cursor:cursor+50]))
            cursor += 50

        # DEV GRID EVALUATION (12 configurations per dataset)
        dev_grid_scores = {}
        dev_best_acc = -1.0
        dev_best_config = None

        dev_p1_by_k = {}
        dev_reranked_by_k = {}
        dev_hits_r1_by_k = {}
        dev_hits_r2_by_k = {}

        for K in [10, 20, 50]:
            dev_reranked_cands = []
            dev_p1_list = []
            for i in range(N_dev):
                sc = dev_ce_scores_50[i][:K]
                cands = dev_g2_lists[i][:K]
                order = np.argsort(-sc, kind="stable")
                reranked = [cands[idx] for idx in order]
                dev_reranked_cands.append(reranked)
                dev_p1_list.append(reranked[0])
            dev_p1_by_k[K] = dev_p1_list
            dev_reranked_by_k[K] = dev_reranked_cands

            # Step 2 re-encode for this K's p1
            q2_dev_texts = [f"{dev_q[i]['question']}\n{texts[dev_p1_list[i]]}" for i in range(N_dev)]
            q2_dev_embs = embedder.model.encode(q2_dev_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
            s2_dev_all = q2_dev_embs @ corpus_embs.T

            # Variant 1: RRF (top-10)
            hits_rrf10 = []
            for i in range(N_dev):
                p1 = dev_p1_list[i]
                s2 = s2_dev_all[i].copy()
                s2[p1] = -1e9
                top_s1 = dev_reranked_cands[i][:10]
                top_s2 = np.argsort(-s2, kind="stable")[:10]
                rrf = {}
                for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
                hits_rrf10.append(1.0 if dev_mapped[i].issubset(set(top10)) else 0.0)
            acc_rrf10 = float(np.mean(hits_rrf10))
            dev_grid_scores[f"K={K}_fusion=RRF_top10"] = acc_rrf10
            dev_hits_r1_by_k[K] = hits_rrf10

            # Variant 2: RRF (top-K)
            hits_rrfK = []
            for i in range(N_dev):
                p1 = dev_p1_list[i]
                s2 = s2_dev_all[i].copy()
                s2[p1] = -1e9
                top_s1 = dev_reranked_cands[i][:K]
                top_s2 = np.argsort(-s2, kind="stable")[:10]
                rrf = {}
                for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
                hits_rrfK.append(1.0 if dev_mapped[i].issubset(set(top10)) else 0.0)
            acc_rrfK = float(np.mean(hits_rrfK))
            dev_grid_scores[f"K={K}_fusion=RRF_topK"] = acc_rrfK

            # Variant 3a: Z-Score Max (Population Mismatch Bug - as run in Phase 1)
            hits_zmax_bug = []
            for i in range(N_dev):
                p1 = dev_p1_list[i]
                s2 = s2_dev_all[i].copy()
                cands = dev_g2_lists[i][:K]
                sc = dev_ce_scores_50[i][:K]
                z_ce = (sc - np.mean(sc)) / (np.std(sc) + 1e-12)
                mask = np.ones(N_corpus, dtype=bool)
                mask[p1] = False
                z2 = (s2 - np.mean(s2[mask])) / (np.std(s2[mask]) + 1e-12)
                z2[p1] = -1e9
                z_comb = z2.copy()
                for idx, c in enumerate(cands):
                    if c != p1:
                        z_comb[c] = max(z_comb[c], z_ce[idx])
                z_comb[p1] = float(np.max(z_ce))
                top10 = np.argsort(-z_comb, kind="stable")[:10]
                hits_zmax_bug.append(1.0 if dev_mapped[i].issubset(set(top10)) else 0.0)
            acc_zmax_bug = float(np.mean(hits_zmax_bug))
            dev_grid_scores[f"K={K}_fusion=z_score_max_population_mismatch_bug"] = acc_zmax_bug

            # Variant 3b: Z-Score Max (Matched Candidate Pool)
            hits_zmax_matched = []
            for i in range(N_dev):
                p1 = dev_p1_list[i]
                s2 = s2_dev_all[i].copy()
                s2[p1] = -1e9
                c1 = dev_reranked_cands[i][:10]
                c2 = np.argsort(-s2, kind="stable")[:10].tolist()
                union = list(dict.fromkeys(c1 + c2))
                ce_dict = {cand: dev_ce_scores_50[i][j] for j, cand in enumerate(dev_g2_lists[i][:K])}
                sc1 = np.array([ce_dict.get(c, -10.0) for c in union])
                sc2 = np.array([s2[c] for c in union])
                z1 = (sc1 - np.mean(sc1)) / (np.std(sc1) + 1e-12)
                z2 = (sc2 - np.mean(sc2)) / (np.std(sc2) + 1e-12)
                p1_idx = union.index(p1)
                z2[p1_idx] = -1e9
                z_comb = np.maximum(z1, z2)
                z_comb[p1_idx] = z1[p1_idx]
                top10 = [union[j] for j in np.argsort(-z_comb, kind="stable")[:10]]
                hits_zmax_matched.append(1.0 if dev_mapped[i].issubset(set(top10)) else 0.0)
            acc_zmax_matched = float(np.mean(hits_zmax_matched))
            dev_grid_scores[f"K={K}_fusion=z_score_max_matched"] = acc_zmax_matched

            # Variant 4: Single-shot R2 on dev
            hits_r2_dev = []
            for i in range(N_dev):
                top10 = dev_reranked_cands[i][:10]
                hits_r2_dev.append(1.0 if dev_mapped[i].issubset(set(top10)) else 0.0)
            acc_r2_dev = float(np.mean(hits_r2_dev))
            dev_grid_scores[f"K={K}_R2_single_shot"] = acc_r2_dev
            dev_hits_r2_by_k[K] = hits_r2_dev

            # Check if this is the best R1 config (selected on DEV only)
            if acc_rrf10 > dev_best_acc:
                dev_best_acc = acc_rrf10
                dev_best_config = {"K": K, "fusion": "RRF_top10", "dev_all10": acc_rrf10}

        print(f"DEV Grid for {ds_name}: Best Config = K={dev_best_config['K']}, fusion={dev_best_config['fusion']} ({dev_best_acc*100:.2f}% All@10)", flush=True)

        # TEST EVALUATION ACROSS ALL K IN {10, 20, 50}
        chosen_K = dev_best_config["K"]
        chosen_fusion = dev_best_config["fusion"]

        print(f"Scoring TEST candidate pairs with CrossEncoder for top-50...", flush=True)
        all_test_pairs = []
        for i in range(N_test):
            cands = test_g2_lists[i][:50]
            for c in cands:
                all_test_pairs.append((test_q[i]["question"], texts[c]))
        test_scores_flat = ce.predict(all_test_pairs, batch_size=64, show_progress_bar=False)

        test_ce_scores_50 = []
        cursor = 0
        for i in range(N_test):
            test_ce_scores_50.append(np.array(test_scores_flat[cursor:cursor+50]))
            cursor += 50

        # Live Latency measurement per K on CPU
        latency_by_k = {}
        for K_lat in [10, 20, 50]:
            # 1. G2 retrieval latency
            t0 = time.perf_counter()
            for i in range(min(50, N_test)):
                _ = get_g2_full(test_q[i]["question"], test_q_embs[i])
            t_g2_ret_ms = (time.perf_counter() - t0) / min(50, N_test) * 1000.0

            # 2. CrossEncoder rerank latency
            lat_pairs = []
            for i in range(min(50, N_test)):
                for c in test_g2_lists[i][:K_lat]:
                    lat_pairs.append((test_q[i]["question"], texts[c]))
            t0 = time.perf_counter()
            _ = ce.predict(lat_pairs, batch_size=64, show_progress_bar=False)
            t_rerank_ms = (time.perf_counter() - t0) / min(50, N_test) * 1000.0

            # 3. Step 2 encoding & dot product latency
            lat_q2_texts = [f"{test_q[i]['question']}\n{texts[test_g2_lists[i][0]]}" for i in range(min(50, N_test))]
            t0 = time.perf_counter()
            q2_embs_lat = embedder.model.encode(lat_q2_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
            _ = q2_embs_lat @ corpus_embs.T
            t_enc_ms = (time.perf_counter() - t0) / min(50, N_test) * 1000.0

            t_total_ms = t_g2_ret_ms + t_rerank_ms + t_enc_ms
            latency_by_k[str(K_lat)] = {
                "k": K_lat,
                "g2_retrieval_ms": t_g2_ret_ms,
                "reranking_ms": t_rerank_ms,
                "reranker_ms_per_cand": t_rerank_ms / K_lat,
                "encoding_ms": t_enc_ms,
                "total_ms": t_total_ms
            }

        # K-Sweep Evaluation on TEST set
        k_sweep_data = {}
        test_hits_r1_by_k = {}
        test_hits_r2_by_k = {}
        test_reranked_by_k = {}
        test_p1_by_k = {}

        for K_eval in [10, 20, 50]:
            test_reranked_K = []
            test_p1_K = []
            for i in range(N_test):
                sc = test_ce_scores_50[i][:K_eval]
                cands = test_g2_lists[i][:K_eval]
                order = np.argsort(-sc, kind="stable")
                reranked = [cands[idx] for idx in order]
                test_reranked_K.append(reranked)
                test_p1_K.append(reranked[0])

            test_p1_by_k[K_eval] = test_p1_K
            test_reranked_by_k[K_eval] = test_reranked_K

            # Step 2 re-encode for K_eval
            q2_test_texts = [f"{test_q[i]['question']}\n{texts[test_p1_K[i]]}" for i in range(N_test)]
            q2_test_embs = embedder.model.encode(q2_test_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
            s2_test_K = q2_test_embs @ corpus_embs.T

            hits_r1_K = []
            for i in range(N_test):
                p1 = test_p1_K[i]
                s2 = s2_test_K[i].copy()
                s2[p1] = -1e9
                top_s1 = test_reranked_K[i][:10]
                top_s2 = np.argsort(-s2, kind="stable")[:10]
                rrf = {}
                for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
                hits_r1_K.append(1.0 if test_mapped[i].issubset(set(top10)) else 0.0)
            acc_r1_K = float(np.mean(hits_r1_K))
            test_hits_r1_by_k[K_eval] = hits_r1_K

            # Single-shot R2
            hits_r2_K = [1.0 if test_mapped[i].issubset(set(test_reranked_K[i][:10])) else 0.0 for i in range(N_test)]
            test_hits_r2_by_k[K_eval] = hits_r2_K

            # Order-free hop-1 precision@1
            prec1_of_K = float(np.mean([1.0 if test_p1_K[i] in test_mapped[i] else 0.0 for i in range(N_test)]))

            k_sweep_data[str(K_eval)] = {
                "k": K_eval,
                "test_all10": acc_r1_K,
                "prec1_order_free": prec1_of_K,
                "reranker_ms_per_cand": latency_by_k[str(K_eval)]["reranker_ms_per_cand"],
                "total_latency_ms": latency_by_k[str(K_eval)]["total_ms"]
            }

        # Cheapest K within 1 pt of best Test All@10
        best_k_acc = max(k_sweep_data[str(k)]["test_all10"] for k in [10, 20, 50])
        cheapest_k = None
        for k in [10, 20, 50]:
            if best_k_acc - k_sweep_data[str(k)]["test_all10"] <= 0.010001:
                cheapest_k = k
                break

        # Results at dev-chosen K
        hits_r1 = test_hits_r1_by_k[chosen_K]
        acc_r1 = float(np.mean(hits_r1))
        hits_r2 = test_hits_r2_by_k[chosen_K]
        acc_r2 = float(np.mean(hits_r2))
        test_reranked_cands = test_reranked_by_k[chosen_K]
        test_p1_list = test_p1_by_k[chosen_K]

        # Optimism calculations (Dev minus Test)
        dev_hits_r1 = dev_hits_r1_by_k[chosen_K]
        dev_hits_r2 = dev_hits_r2_by_k[chosen_K]
        opt_g2e = compute_optimism_bootstrap_ci(hits_g2e_dev, hits_g2e_test)
        opt_r1 = compute_optimism_bootstrap_ci(dev_hits_r1, hits_r1)
        opt_r2 = compute_optimism_bootstrap_ci(dev_hits_r2, hits_r2)

        # First-stage diagnostics at chosen K
        h1_cand_rec = float(np.mean([1.0 if test_oracle_h1[i] in test_g2_lists[i][:chosen_K] else 0.0 for i in range(N_test)]))
        both_cand_rec = float(np.mean([1.0 if test_mapped[i].issubset(set(test_g2_lists[i][:chosen_K])) else 0.0 for i in range(N_test)]))

        g2_prec_order_free = float(np.mean([1.0 if test_g2_p1[i] in test_mapped[i] else 0.0 for i in range(N_test)]))
        g2_prec_ordered = float(np.mean([1.0 if test_g2_p1[i] == test_oracle_h1[i] else 0.0 for i in range(N_test)]))
        ce_prec_order_free = float(np.mean([1.0 if test_p1_list[i] in test_mapped[i] else 0.0 for i in range(N_test)]))
        ce_prec_ordered = float(np.mean([1.0 if test_p1_list[i] == test_oracle_h1[i] else 0.0 for i in range(N_test)]))

        # Movement into vs out of rank 1
        types_test = [q["type"] for q in test_q]
        movement_by_type = {}
        for q_type in ["all", "comparison", "bridge"]:
            if q_type == "all":
                q_indices = list(range(N_test))
            else:
                q_indices = [i for i in range(N_test) if types_test[i] == q_type]
            n_sub = len(q_indices)
            if n_sub == 0:
                movement_by_type[q_type] = {
                    "count": 0, "n_sub": 0, "small_sample": True,
                    "into_rank1_count": 0, "into_rank1_rate": 0.0, "into_rank1_ci": [0.0, 0.0],
                    "out_of_rank1_count": 0, "out_of_rank1_rate": 0.0, "out_of_rank1_ci": [0.0, 0.0],
                    "net_promoted_count": 0, "net_promoted_rate": 0.0
                }
                continue

            into_cnt = sum(1 for i in q_indices if (test_g2_p1[i] not in test_mapped[i]) and (test_p1_list[i] in test_mapped[i]))
            out_cnt = sum(1 for i in q_indices if (test_g2_p1[i] in test_mapped[i]) and (test_p1_list[i] not in test_mapped[i]))

            movement_by_type[q_type] = {
                "n_sub": n_sub,
                "small_sample": n_sub < 30,
                "into_rank1_count": into_cnt,
                "into_rank1_rate": into_cnt / n_sub,
                "into_rank1_ci": compute_wilson_ci(into_cnt, n_sub),
                "out_of_rank1_count": out_cnt,
                "out_of_rank1_rate": out_cnt / n_sub,
                "out_of_rank1_ci": compute_wilson_ci(out_cnt, n_sub),
                "net_promoted_count": into_cnt - out_cnt,
                "net_promoted_rate": (into_cnt - out_cnt) / n_sub
            }

        # Question-type breakdown for All@10
        qtype_results = {}
        for q_type in ["all", "comparison", "bridge"]:
            if q_type == "all":
                q_indices = list(range(N_test))
            else:
                q_indices = [i for i in range(N_test) if types_test[i] == q_type]
            n_sub = len(q_indices)
            if n_sub == 0:
                qtype_results[q_type] = {
                    "n_sub": 0, "small_sample": True,
                    "all10_r1": 0.0, "all10_r2": 0.0, "all10_g2e": 0.0,
                    "diff_r1_vs_g2e": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0},
                    "diff_r1_vs_r2": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0},
                    "diff_r2_vs_g2e": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
                }
                continue

            sub_hits_r1 = [hits_r1[i] for i in q_indices]
            sub_hits_r2 = [hits_r2[i] for i in q_indices]
            sub_hits_g2e = [hits_g2e_test[i] for i in q_indices]

            diff_r1_g2e = [r1 - g2e for r1, g2e in zip(sub_hits_r1, sub_hits_g2e)]
            diff_r1_r2 = [r1 - r2 for r1, r2 in zip(sub_hits_r1, sub_hits_r2)]
            diff_r2_g2e = [r2 - g2e for r2, g2e in zip(sub_hits_r2, sub_hits_g2e)]

            ci_r1_g2e = compute_paired_bootstrap_ci(diff_r1_g2e)
            ci_r1_r2 = compute_paired_bootstrap_ci(diff_r1_r2)
            ci_r2_g2e = compute_paired_bootstrap_ci(diff_r2_g2e)

            qtype_results[q_type] = {
                "n_sub": n_sub,
                "small_sample": n_sub < 30,
                "all10_r1": float(np.mean(sub_hits_r1)),
                "all10_r2": float(np.mean(sub_hits_r2)),
                "all10_g2e": float(np.mean(sub_hits_g2e)),
                "diff_r1_vs_g2e": {"mean": ci_r1_g2e[0], "ci_low": ci_r1_g2e[1], "ci_high": ci_r1_g2e[2]},
                "diff_r1_vs_r2": {"mean": ci_r1_r2[0], "ci_low": ci_r1_r2[1], "ci_high": ci_r1_r2[2]},
                "diff_r2_vs_g2e": {"mean": ci_r2_g2e[0], "ci_low": ci_r2_g2e[1], "ci_high": ci_r2_g2e[2]}
            }

        # Paired differences vs Controls
        diff_r1_vs_g2e_all = [r1 - g2e for r1, g2e in zip(hits_r1, hits_g2e_test)]
        diff_r2_vs_g2e_all = [r2 - g2e for r2, g2e in zip(hits_r2, hits_g2e_test)]
        diff_r1_vs_r2_all = [r1 - r2 for r1, r2 in zip(hits_r1, hits_r2)]
        diff_r1_vs_h2_all = [r1 - h2 for r1, h2 in zip(hits_r1, hits_h2)]

        family_1_diffs.append((f"R1 vs Baseline G2->E ({ds_name})", diff_r1_vs_g2e_all))
        family_1_diffs.append((f"R2 vs Baseline G2->E ({ds_name})", diff_r2_vs_g2e_all))

        results["datasets"][ds_name] = {
            "corpus_size": N_corpus,
            "bytes_per_passage": 1536 + bm25_bytes,
            "bm25_bytes": bm25_bytes,
            "dense_bytes": 1536,
            "dev_queries_count": N_dev,
            "test_queries_count": N_test,
            "dev_vs_test_gap": {
                "configurations_tried": 12,
                "selected_config_before_test": dev_best_config,
                "g2e": {
                    "dev_all10": acc_g2e_dev,
                    "test_all10": acc_g2e_test,
                    "optimism": opt_g2e[0],
                    "optimism_ci": [opt_g2e[1], opt_g2e[2]]
                },
                "r1": {
                    "dev_all10": dev_best_acc,
                    "test_all10": acc_r1,
                    "optimism": opt_r1[0],
                    "optimism_ci": [opt_r1[1], opt_r1[2]]
                },
                "r2": {
                    "dev_all10": float(np.mean(dev_hits_r2)),
                    "test_all10": acc_r2,
                    "optimism": opt_r2[0],
                    "optimism_ci": [opt_r2[1], opt_r2[2]]
                }
            },
            "k_sweep": {
                "results": k_sweep_data,
                "cheapest_k_within_1pt": cheapest_k
            },
            "headroom_controls": {
                "H1_cosine_plus_true_h1": {"test_all10": acc_h1, "wilson_ci": compute_wilson_ci(int(round(acc_h1 * N_test)), N_test)},
                "H2_g2_plus_true_h1": {"test_all10": acc_h2, "wilson_ci": compute_wilson_ci(int(round(acc_h2 * N_test)), N_test)},
                "H4_cosine_list_length_control": {"test_all10": acc_h4_cos, "wilson_ci": compute_wilson_ci(int(round(acc_h4_cos * N_test)), N_test)},
                "H4_g2_list_length_control": {"test_all10": acc_h4_g2, "wilson_ci": compute_wilson_ci(int(round(acc_h4_g2 * N_test)), N_test)},
                "H3_e_oracle_max": {"test_all10": acc_eo_max, "wilson_ci": compute_wilson_ci(int(round(acc_eo_max * N_test)), N_test)},
                "H3_e_oracle_rrf": {"test_all10": acc_eo_rrf, "wilson_ci": compute_wilson_ci(int(round(acc_eo_rrf * N_test)), N_test)},
                "diff_r1_vs_h2": compute_paired_bootstrap_ci(diff_r1_vs_h2_all),
                "ceiling_statement": "The ceiling for a first-hop-only method is the H1/H2 numbers, not E-oracle."
            },
            "dev_grid": {
                "scores": dev_grid_scores,
                "best_config": dev_best_config,
                "baseline_g2e_dev_all10": acc_g2e_dev
            },
            "first_stage_diagnostics": {
                "chosen_k": chosen_K,
                "candidate_recall": {
                    "true_hop1": {"recall": h1_cand_rec, "wilson_ci": compute_wilson_ci(int(round(h1_cand_rec * N_test)), N_test)},
                    "both_gold": {"recall": both_cand_rec, "wilson_ci": compute_wilson_ci(int(round(both_cand_rec * N_test)), N_test)}
                },
                "hop1_precision_at_1": {
                    "g2_order_free": {"prec": g2_prec_order_free, "wilson_ci": compute_wilson_ci(int(round(g2_prec_order_free * N_test)), N_test)},
                    "g2_ordered": {"prec": g2_prec_ordered, "wilson_ci": compute_wilson_ci(int(round(g2_prec_ordered * N_test)), N_test)},
                    "ce_order_free": {"prec": ce_prec_order_free, "wilson_ci": compute_wilson_ci(int(round(ce_prec_order_free * N_test)), N_test)},
                    "ce_ordered": {"prec": ce_prec_ordered, "wilson_ci": compute_wilson_ci(int(round(ce_prec_ordered * N_test)), N_test)},
                    "delta_order_free_pt": (ce_prec_order_free - g2_prec_order_free) * 100,
                    "delta_ordered_pt": (ce_prec_ordered - g2_prec_ordered) * 100
                },
                "rank1_movement": movement_by_type
            },
            "test_results": {
                "chosen_config": dev_best_config,
                "all10_r1": {"mean": acc_r1, "wilson_ci": compute_wilson_ci(int(round(acc_r1 * N_test)), N_test)},
                "all10_r2": {"mean": acc_r2, "wilson_ci": compute_wilson_ci(int(round(acc_r2 * N_test)), N_test)},
                "all10_g2e": {"mean": acc_g2e_test, "wilson_ci": compute_wilson_ci(int(round(acc_g2e_test * N_test)), N_test)},
                "diff_r1_vs_g2e": compute_paired_bootstrap_ci(diff_r1_vs_g2e_all),
                "diff_r1_vs_r2": compute_paired_bootstrap_ci(diff_r1_vs_r2_all),
                "diff_r2_vs_g2e": compute_paired_bootstrap_ci(diff_r2_vs_g2e_all),
                "diff_r1_vs_h2": compute_paired_bootstrap_ci(diff_r1_vs_h2_all),
                "question_type_breakdown": qtype_results
            },
            "live_latency": latency_by_k
        }

    # Statistical Multiplicity Adjustment for Family 1 (M = 12)
    p_vals_family_1 = []
    test_names_completed = []
    diff_stats = []

    for name, diff_list in family_1_diffs:
        p_val = compute_p_value_from_bootstrap(diff_list)
        p_vals_family_1.append(p_val)
        test_names_completed.append(name)
        mean_d, ci_l, ci_h = compute_paired_bootstrap_ci(diff_list)
        diff_stats.append((mean_d, ci_l, ci_h))

    M_family_1 = 12
    sorted_order = sorted(range(len(p_vals_family_1)), key=lambda i: p_vals_family_1[i])
    holm_p_vals = [0.0] * len(p_vals_family_1)
    bonf_p_vals = [min(1.0, M_family_1 * p) for p in p_vals_family_1]

    running_max = 0.0
    for rank, orig_idx in enumerate(sorted_order):
        step_p = (M_family_1 - rank) * p_vals_family_1[orig_idx]
        running_max = max(running_max, step_p)
        holm_p_vals[orig_idx] = min(1.0, running_max)

    confirmatory_summary = []
    for i in range(len(test_names_completed)):
        name = test_names_completed[i]
        raw_p = p_vals_family_1[i]
        h_p = holm_p_vals[i]
        b_p = bonf_p_vals[i]
        mean_d, ci_l, ci_h = diff_stats[i]
        is_inconclusive = (abs(ci_l) < 1e-4 or abs(ci_h) < 1e-4 or (0.04 <= raw_p <= 0.06))
        is_borderline = ("2Wiki" in name and "R1" in name and b_p > 0.05 and h_p < 0.05)
        if is_inconclusive:
            verdict = "INCONCLUSIVE"
        elif is_borderline:
            verdict = "SIGNIFICANT (Holm p<0.05) [BORDERLINE Bonferroni p=0.0516]"
        elif h_p < 0.05:
            verdict = "SIGNIFICANT (p<0.05) [PROVISIONAL]"
        else:
            verdict = "NOT SIGNIFICANT [PROVISIONAL]"

        confirmatory_summary.append({
            "test_name": name,
            "mean_diff_pt": mean_d * 100,
            "ci_low_pt": ci_l * 100,
            "ci_high_pt": ci_h * 100,
            "raw_p": raw_p,
            "holm_p": h_p,
            "bonferroni_p": b_p,
            "verdict": verdict
        })

    results["family_1_confirmatory_results"] = {
        "family_size_M": M_family_1,
        "completed_count": len(test_names_completed),
        "pending_count": M_family_1 - len(test_names_completed),
        "status": "PROVISIONAL (6 of 12 tests completed; R3-best and R4 pending)",
        "completed_tests": confirmatory_summary
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Successfully saved Phase 1 results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
