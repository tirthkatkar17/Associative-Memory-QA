"""
Comprehensive Phase 2 Benchmark Suite & Pre-Phase-2 Closure.
Implements Items 1 to 5, saves results to results/phase2_results.json.
"""

import sys
import os
import re
import math
import time
import json
import platform
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Set

import numpy as np
import torch
import torch.nn.functional as F
from rank_bm25 import BM25Okapi
import faiss
from scipy.stats import norm

from core.memory.bm25_backend import regex_tokenizer
from core.memory.hybrid_rrf import HybridRRFBackend
from core.memory.hopfield_v2 import HopfieldV2Backend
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
OUT_JSON = RESULTS_DIR / "phase2_results.json"


def holm_bonferroni(p_values: List[float], alpha: float = 0.05) -> Tuple[List[float], List[float], List[bool]]:
    """
    Compute Holm-Bonferroni adjusted p-values, Bonferroni ceiling p-values,
    and significance indicators at level alpha.
    """
    m = len(p_values)
    sorted_indices = sorted(range(m), key=lambda i: p_values[i])
    sorted_p = [p_values[i] for i in sorted_indices]

    holm_p_sorted = [0.0] * m
    running_max = 0.0
    for rank, p in enumerate(sorted_p):
        step_p = (m - rank) * p
        running_max = max(running_max, step_p)
        holm_p_sorted[rank] = min(1.0, running_max)

    bonf_p = [min(1.0, m * p) for p in p_values]

    holm_p = [0.0] * m
    for sorted_rank, orig_idx in enumerate(sorted_indices):
        holm_p[orig_idx] = holm_p_sorted[sorted_rank]

    sig = [p <= alpha for p in holm_p]
    return holm_p, bonf_p, sig


def main():
    print("=" * 110)
    print("PHASE 2 EXPERIMENTS: WHITENING, HYBRID SINGLE-VECTOR, LME POOLING, SIZE-MATCHING & AUDITS")
    print("=" * 110)

    embedder = EmbeddingEngine()

    datasets_meta = [
        ("HotpotQA (Distractor)", load_hotpotqa_dataset, "hotpotqa_distractor"),
        ("MuSiQue", load_musique_dataset, "musique"),
        ("2WikiMultiHopQA", load_2wikimultihop_dataset, "2wikimultihop")
    ]

    all_results: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "device": "cpu",
            "faiss_version": faiss.__version__,
            "embedder": "sentence-transformers/all-MiniLM-L6-v2"
        },
        "datasets": {}
    }

    # For global confirmatory test family tracking
    global_confirmatory_tests = []

    for ds_name, loader_func, cache_tag in datasets_meta:
        print(f"\n{'#' * 80}\nDataset: {ds_name}\n{'#' * 80}")
        corpus, queries = loader_func()
        dev_queries = queries[:200]
        test_queries = queries[200:500]

        corpus_texts = [c["text"] for c in corpus]
        corpus_titles = [c.get("title", "") for c in corpus]
        corpus_ids = [c["id"] for c in corpus]
        doc_id_to_idx = {c["id"]: i for i, c in enumerate(corpus)}
        N = len(corpus)

        # Load cached corpus embeddings
        p_cache = CACHE_DIR / f"multihop_{cache_tag}_corpus_{N}.npy"
        corpus_embeddings = np.load(p_cache)
        corpus_tensor = torch.from_numpy(corpus_embeddings).float()

        # Load cached sentence multi-vectors and title embeddings
        sent_path = CACHE_DIR / f"multihop_{cache_tag}_sentences_{N}.npz"
        npz = np.load(sent_path)
        sent_embs = npz["multi_vectors"]
        sent_doc_map = npz["doc_indices"]
        title_embs = npz["title_embeddings"]

        title_tensor = torch.from_numpy(title_embs).float()
        sent_tensor = torch.from_numpy(sent_embs).float()
        sent_doc_map_tensor = torch.from_numpy(sent_doc_map).long()

        m_d_counts = np.bincount(sent_doc_map, minlength=N)
        avg_m_d = float(np.mean(m_d_counts))

        # Query embeddings
        dev_q_embs = embedder.model.encode([q["question"] for q in dev_queries], normalize_embeddings=True)
        test_q_embs = embedder.model.encode([q["question"] for q in test_queries], normalize_embeddings=True)

        dev_mapped = []
        for q in dev_queries:
            g_set = set(doc_id_to_idx[d] for d in q["gold_doc_ids"] if d in doc_id_to_idx)
            h1 = doc_id_to_idx.get(q["hop1_id"])
            h2 = doc_id_to_idx.get(q["hop2_id"])
            dev_mapped.append((g_set, h1, h2))

        test_mapped = []
        for q in test_queries:
            g_set = set(doc_id_to_idx[d] for d in q["gold_doc_ids"] if d in doc_id_to_idx)
            h1 = doc_id_to_idx.get(q["hop1_id"])
            h2 = doc_id_to_idx.get(q["hop2_id"])
            test_mapped.append((g_set, h1, h2))

        # Build BM25 index with regex \w+ tokenizer
        bm25_corpus_toks = [regex_tokenizer(t) for t in corpus_texts]
        bm25_regex = BM25Okapi(bm25_corpus_toks, k1=1.5, b=0.75, epsilon=0.25)

        # Precompute normalized BM25 scores for dev and test queries
        dev_bm25_norm = []
        for q in dev_queries:
            sp = np.array(bm25_regex.get_scores(regex_tokenizer(q["question"])))
            sp_n = (sp - sp.min()) / (sp.max() - sp.min() + 1e-12)
            dev_bm25_norm.append(torch.from_numpy(sp_n).float())

        test_bm25_norm = []
        for q in test_queries:
            sp = np.array(bm25_regex.get_scores(regex_tokenizer(q["question"])))
            sp_n = (sp - sp.min()) / (sp.max() - sp.min() + 1e-12)
            test_bm25_norm.append(torch.from_numpy(sp_n).float())

        # Precompute title dot products
        dev_title_dots = [title_tensor @ torch.from_numpy(dev_q_embs[i]).float() for i in range(len(dev_queries))]
        test_title_dots = [title_tensor @ torch.from_numpy(test_q_embs[i]).float() for i in range(len(test_queries))]

        # Precompute single vector dots
        dev_single_dots = [corpus_tensor @ torch.from_numpy(dev_q_embs[i]).float() for i in range(len(dev_queries))]
        test_single_dots = [corpus_tensor @ torch.from_numpy(test_q_embs[i]).float() for i in range(len(test_queries))]

        # Precompute LME pooling across betas
        dev_lme_by_beta = {}
        test_lme_by_beta = {}
        for b_val in [8.0, 30.0, 100.0]:
            dev_lme_list = []
            for i in range(len(dev_queries)):
                q_t = torch.from_numpy(dev_q_embs[i]).float()
                dots = sent_tensor @ q_t
                max_p = torch.full((N,), -1e9, dtype=torch.float32)
                max_p.scatter_reduce_(0, sent_doc_map_tensor, dots, reduce="max", include_self=False)
                exp_d = torch.exp(b_val * (dots - max_p[sent_doc_map_tensor]))
                sum_exp = torch.zeros(N, dtype=torch.float32)
                sum_exp.scatter_reduce_(0, sent_doc_map_tensor, exp_d, reduce="sum", include_self=False)
                cnt = torch.from_numpy(m_d_counts).float().clamp(min=1.0)
                lme_s = max_p + (1.0 / b_val) * torch.log((sum_exp / cnt).clamp(min=1e-12))
                dev_lme_list.append(lme_s)
            dev_lme_by_beta[b_val] = dev_lme_list

            test_lme_list = []
            for i in range(len(test_queries)):
                q_t = torch.from_numpy(test_q_embs[i]).float()
                dots = sent_tensor @ q_t
                max_p = torch.full((N,), -1e9, dtype=torch.float32)
                max_p.scatter_reduce_(0, sent_doc_map_tensor, dots, reduce="max", include_self=False)
                exp_d = torch.exp(b_val * (dots - max_p[sent_doc_map_tensor]))
                sum_exp = torch.zeros(N, dtype=torch.float32)
                sum_exp.scatter_reduce_(0, sent_doc_map_tensor, exp_d, reduce="sum", include_self=False)
                cnt = torch.from_numpy(m_d_counts).float().clamp(min=1.0)
                lme_s = max_p + (1.0 / b_val) * torch.log((sum_exp / cnt).clamp(min=1e-12))
                test_lme_list.append(lme_s)
            test_lme_by_beta[b_val] = test_lme_list

        # ===================================================================
        # BASELINE POOL & REIGNING STRONGEST BASELINE (G2->E)
        # ===================================================================
        print("\n--- Baseline Pool: Baseline G2->E, Method A, Method E ---", flush=True)
        # 1. G2 first stage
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

        test_q2_texts_g2 = [f"{test_queries[i]['question']}\n{corpus_texts[test_p1_g2[i]]}" for i in range(len(test_queries))]
        test_q2_embs_g2 = embedder.model.encode(test_q2_texts_g2, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_g2 = test_q2_embs_g2 @ corpus_embeddings.T

        hits_g2_to_e = []
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            p1 = test_p1_g2[i]
            top_s1 = test_top_g2[i]
            s2 = test_s2_g2[i].copy()
            s2[p1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_g2_to_e.append(1.0 if gold.issubset(set(top10)) else 0.0)

        # 2. Method E
        test_p1_a = [int(torch.sort(test_single_dots[i], descending=True, stable=True).indices[0].item()) for i in range(len(test_queries))]
        test_q2_texts_e = [f"{test_queries[i]['question']}\n{corpus_texts[test_p1_a[i]]}" for i in range(len(test_queries))]
        test_q2_embs_e = embedder.model.encode(test_q2_texts_e, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_e = test_q2_embs_e @ corpus_embeddings.T

        hits_e = []
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            p1 = test_p1_a[i]
            s1 = test_single_dots[i].numpy()
            p1_score = float(s1[p1])
            s2_m = test_s2_e[i].copy()
            s2_m[p1] = -1e9
            comb = np.maximum(s1, s2_m)
            comb[p1] = p1_score
            top10 = np.argsort(-comb, kind="stable")[:10].tolist()
            hits_e.append(1.0 if gold.issubset(set(top10)) else 0.0)

        # 3. Method A
        hits_a = []
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            top10 = torch.sort(test_single_dots[i], descending=True, stable=True).indices[:10].numpy().tolist()
            hits_a.append(1.0 if gold.issubset(set(top10)) else 0.0)

        # ===================================================================
        # ITEM 5 (a): WHITENING / PCA REMOVAL / HUBNESS CORRECTION
        # ===================================================================
        print("\n--- 5 (a). Whitening / PCA-Removal / Hubness Correction ---", flush=True)
        # Compute mean and PCA of corpus embeddings
        mu_corpus = np.mean(corpus_embeddings, axis=0, keepdims=True)  # (1, 384)
        X_centered = corpus_embeddings - mu_corpus
        # SVD
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)  # Vt: (384, 384), rows are principal directions

        # Transformations:
        # 1. mean_center: x - mu
        # 2. remove_pc1: x_c - (x_c . v1) v1
        # 3. remove_pc2: x_c - (x_c . v1) v1 - (x_c . v2) v2
        # 4. full_whitening: (x_c @ Vt.T / S)
        def apply_transform(vecs: np.ndarray, t_type: str) -> np.ndarray:
            x_c = vecs - mu_corpus
            if t_type == "none":
                return vecs
            elif t_type == "mean_center":
                out = x_c
            elif t_type == "remove_pc1":
                v1 = Vt[0:1, :]
                proj = (x_c @ v1.T) @ v1
                out = x_c - proj
            elif t_type == "remove_pc2":
                v2 = Vt[0:2, :]
                proj = (x_c @ v2.T) @ v2
                out = x_c - proj
            elif t_type == "pca_whitening":
                out = (x_c @ Vt.T) / (S + 1e-6)
            else:
                out = vecs
            # Re-normalize
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            norms[norms < 1e-12] = 1.0
            return out / norms

        # Tune transform on Dev for plain cosine
        dev_trans_scores = {}
        for t_name in ["none", "mean_center", "remove_pc1", "remove_pc2", "pca_whitening"]:
            t_corpus = apply_transform(corpus_embeddings, t_name)
            t_dev_q = apply_transform(dev_q_embs, t_name)
            dev_sims = t_dev_q @ t_corpus.T
            hits = []
            for i in range(len(dev_queries)):
                gold = dev_mapped[i][0]
                top10 = np.argsort(-dev_sims[i], kind="stable")[:10].tolist()
                hits.append(1.0 if gold.issubset(set(top10)) else 0.0)
            dev_trans_scores[t_name] = float(np.mean(hits))

        best_transform = max(dev_trans_scores.keys(), key=lambda k: dev_trans_scores[k])
        print(f"  Dev Transform Scores: {dev_trans_scores} | Selected: {best_transform}", flush=True)

        # Apply best transform on Test
        t_corpus_test = apply_transform(corpus_embeddings, best_transform)
        t_test_q = apply_transform(test_q_embs, best_transform)
        test_sims_trans = t_test_q @ t_corpus_test.T

        # Control 1: Method A with transform
        hits_a_trans = []
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            top10 = np.argsort(-test_sims_trans[i], kind="stable")[:10].tolist()
            hits_a_trans.append(1.0 if gold.issubset(set(top10)) else 0.0)

        # Candidate: Transform as First-Stage Scorer -> Iterative Text Step 2 (RRF)
        test_p1_trans = np.argmax(test_sims_trans, axis=1)
        test_q2_texts_trans = [f"{test_queries[i]['question']}\n{corpus_texts[test_p1_trans[i]]}" for i in range(len(test_queries))]
        test_q2_embs_trans = embedder.model.encode(test_q2_texts_trans, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        # Apply transform to step 2 queries as well
        t_q2_test = apply_transform(test_q2_embs_trans, best_transform)
        test_s2_trans = t_q2_test @ t_corpus_test.T

        hits_trans_to_e = []
        t0_trans = time.perf_counter()
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            p1 = test_p1_trans[i]
            top_s1 = np.argsort(-test_sims_trans[i], kind="stable")[:10].tolist()
            s2 = test_s2_trans[i].copy()
            s2[p1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_trans_to_e.append(1.0 if gold.issubset(set(top10)) else 0.0)
        t_lat_trans = (time.perf_counter() - t0_trans) / len(test_queries) * 1000.0

        m_trans_vs_g2e, l_trans_g2e, h_trans_g2e = compute_paired_bootstrap_ci([t - g for t, g in zip(hits_trans_to_e, hits_g2_to_e)])
        m_trans_vs_ctl1, l_trans_ctl1, h_trans_ctl1 = compute_paired_bootstrap_ci([t - a for t, a in zip(hits_trans_to_e, hits_a_trans)])

        # ===================================================================
        # ITEM 5 (b): SINGLE-VECTOR HYBRID VARIANTS (TITLE + BM25)
        # ===================================================================
        print("\n--- 5 (b). Single-Vector Hybrid Variants (Title + BM25) ---", flush=True)
        dev_single_hybrid_scores = {}
        for g_cand in [0.2, 0.5, 1.0, 2.0]:
            for a_cand in [0.1, 0.3, 0.5, 1.0]:
                cfg_k = f"g={g_cand:.1f}_a={a_cand:.1f}"
                dev_hits = []
                for i in range(len(dev_queries)):
                    s1 = dev_single_dots[i] + g_cand * dev_bm25_norm[i] + a_cand * dev_title_dots[i]
                    top_s1 = torch.sort(s1, descending=True, stable=True).indices[:10].numpy().tolist()
                    p1 = top_s1[0]
                    gold = dev_mapped[i][0]
                    # We evaluate first stage top-10 accuracy on dev
                    dev_hits.append(1.0 if gold.issubset(set(top_s1)) else 0.0)
                dev_single_hybrid_scores[cfg_k] = float(np.mean(dev_hits))

        best_single_hybrid_cfg = max(dev_single_hybrid_scores.keys(), key=lambda k: dev_single_hybrid_scores[k])
        p_sh = dict(part.split("=") for part in best_single_hybrid_cfg.split("_"))
        opt_sh_g = float(p_sh["g"])
        opt_sh_a = float(p_sh["a"])
        print(f"  Selected Single-Vector Hybrid Config on Dev: {best_single_hybrid_cfg} (Dev Top-10 = {dev_single_hybrid_scores[best_single_hybrid_cfg]*100:.2f}%)", flush=True)

        # Evaluate selected single-vector hybrid scorer on Test
        test_p1_sh = []
        test_top_sh = []
        t0_sh = time.perf_counter()
        for i in range(len(test_queries)):
            s1 = test_single_dots[i] + opt_sh_g * test_bm25_norm[i] + opt_sh_a * test_title_dots[i]
            top_indices = torch.sort(s1, descending=True, stable=True).indices[:10].numpy().tolist()
            test_p1_sh.append(top_indices[0])
            test_top_sh.append(top_indices)

        test_q2_texts_sh = [f"{test_queries[i]['question']}\n{corpus_texts[test_p1_sh[i]]}" for i in range(len(test_queries))]
        test_q2_embs_sh = embedder.model.encode(test_q2_texts_sh, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_sh = test_q2_embs_sh @ corpus_embeddings.T

        hits_single_hybrid_to_e = []
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            p1 = test_p1_sh[i]
            top_s1 = test_top_sh[i]
            s2 = test_s2_sh[i].copy()
            s2[p1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_single_hybrid_to_e.append(1.0 if gold.issubset(set(top10)) else 0.0)
        t_lat_sh = (time.perf_counter() - t0_sh) / len(test_queries) * 1000.0

        m_sh_vs_g2e, l_sh_g2e, h_sh_g2e = compute_paired_bootstrap_ci([s - g for s, g in zip(hits_single_hybrid_to_e, hits_g2_to_e)])
        m_sh_vs_e, l_sh_e, h_sh_e = compute_paired_bootstrap_ci([s - e for s, e in zip(hits_single_hybrid_to_e, hits_e)])

        # ===================================================================
        # ITEM 5 (c): ONE LENGTH-NORMALIZED MULTI-VECTOR POOLING ROW (V2 LME)
        # ===================================================================
        print("\n--- 5 (c). Length-Normalized Multi-Vector Pooling (V2 LME) ---", flush=True)
        # Select beta on Dev with opt_sh_g and opt_sh_a
        dev_lme_beta_scores = {}
        for b_cand in [8.0, 30.0, 100.0]:
            dev_hits = []
            for i in range(len(dev_queries)):
                s1 = dev_lme_by_beta[b_cand][i] + opt_sh_g * dev_bm25_norm[i] + opt_sh_a * dev_title_dots[i]
                top_s1 = torch.sort(s1, descending=True, stable=True).indices[:10].numpy().tolist()
                gold = dev_mapped[i][0]
                dev_hits.append(1.0 if gold.issubset(set(top_s1)) else 0.0)
            dev_lme_beta_scores[b_cand] = float(np.mean(dev_hits))

        best_beta_lme = max(dev_lme_beta_scores.keys(), key=lambda k: dev_lme_beta_scores[k])
        print(f"  Selected Beta on Dev: {best_beta_lme} (Dev Top-10 = {dev_lme_beta_scores[best_beta_lme]*100:.2f}%)", flush=True)

        # Evaluate selected V2 LME scorer on Test
        test_p1_v2 = []
        test_top_v2 = []
        t0_v2 = time.perf_counter()
        for i in range(len(test_queries)):
            s1 = test_lme_by_beta[best_beta_lme][i] + opt_sh_g * test_bm25_norm[i] + opt_sh_a * test_title_dots[i]
            top_indices = torch.sort(s1, descending=True, stable=True).indices[:10].numpy().tolist()
            test_p1_v2.append(top_indices[0])
            test_top_v2.append(top_indices)

        test_q2_texts_v2 = [f"{test_queries[i]['question']}\n{corpus_texts[test_p1_v2[i]]}" for i in range(len(test_queries))]
        test_q2_embs_v2 = embedder.model.encode(test_q2_texts_v2, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_v2 = test_q2_embs_v2 @ corpus_embeddings.T

        hits_v2_to_e = []
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            p1 = test_p1_v2[i]
            top_s1 = test_top_v2[i]
            s2 = test_s2_v2[i].copy()
            s2[p1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_v2_to_e.append(1.0 if gold.issubset(set(top10)) else 0.0)
        t_lat_v2 = (time.perf_counter() - t0_v2) / len(test_queries) * 1000.0

        # Paired CIs for V2 LME vs Baseline G2->E and vs Matched Control (Single-Vector Hybrid)
        m_v2_vs_g2e, l_v2_g2e, h_v2_g2e = compute_paired_bootstrap_ci([v - g for v, g in zip(hits_v2_to_e, hits_g2_to_e)])
        m_v2_vs_sh, l_v2_sh, h_v2_sh = compute_paired_bootstrap_ci([v - s for v, s in zip(hits_v2_to_e, hits_single_hybrid_to_e)])

        # ===================================================================
        # ITEM 4: SIZE-MATCHED COMPARISONS AT EQUAL INDEX BYTES (1,536 B & 3,072 B)
        # ===================================================================
        print("\n--- 4. Size-Matched Comparisons (1,536 B and 3,072 B budgets) ---", flush=True)
        # Budget 1: ~1,536 B
        # For multi-vector: PQ with M=192 on sentence vectors. 192 B * avg_m_d
        # If avg_m_d ~ 5.5, 192 * 5.5 = 1,056 B <= 1,536 B
        pq192_sent = faiss.IndexPQ(384, 192, 8)
        pq192_sent.train(sent_embs)
        pq192_sent.add(sent_embs)
        mv_rec_192 = pq192_sent.reconstruct_n(0, len(sent_embs))
        mv_tensor_192 = torch.from_numpy(mv_rec_192).float()

        # Score test queries under Budget 1 Multi-Vector
        test_p1_mv_b1 = []
        test_top_mv_b1 = []
        t0_b1 = time.perf_counter()
        for i in range(len(test_queries)):
            q_t = torch.from_numpy(test_q_embs[i]).float()
            dots = mv_tensor_192 @ q_t
            max_p = torch.full((N,), -1e9, dtype=torch.float32)
            max_p.scatter_reduce_(0, sent_doc_map_tensor, dots, reduce="max", include_self=False)
            exp_d = torch.exp(best_beta_lme * (dots - max_p[sent_doc_map_tensor]))
            sum_exp = torch.zeros(N, dtype=torch.float32)
            sum_exp.scatter_reduce_(0, sent_doc_map_tensor, exp_d, reduce="sum", include_self=False)
            cnt = torch.from_numpy(m_d_counts).float().clamp(min=1.0)
            lme_s = max_p + (1.0 / best_beta_lme) * torch.log((sum_exp / cnt).clamp(min=1e-12))
            s1 = lme_s + opt_sh_g * test_bm25_norm[i] + opt_sh_a * test_title_dots[i]
            top_idx = torch.sort(s1, descending=True, stable=True).indices[:10].numpy().tolist()
            test_p1_mv_b1.append(top_idx[0])
            test_top_mv_b1.append(top_idx)

        test_q2_texts_b1 = [f"{test_queries[i]['question']}\n{corpus_texts[test_p1_mv_b1[i]]}" for i in range(len(test_queries))]
        test_q2_embs_b1 = embedder.model.encode(test_q2_texts_b1, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_b1 = test_q2_embs_b1 @ corpus_embeddings.T

        hits_mv_b1 = []
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            p1 = test_p1_mv_b1[i]
            top_s1 = test_top_mv_b1[i]
            s2 = test_s2_b1[i].copy()
            s2[p1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_mv_b1.append(1.0 if gold.issubset(set(top10)) else 0.0)
        t_lat_b1 = (time.perf_counter() - t0_b1) / len(test_queries) * 1000.0

        bytes_b1 = int(round(192 * avg_m_d))
        m_b1_vs_g2e, l_b1_g2e, h_b1_g2e = compute_paired_bootstrap_ci([b - g for b, g in zip(hits_mv_b1, hits_g2_to_e)])

        # Budget 2: ~3,072 B
        # For multi-vector: int8 scalar quantization (1 byte/dimension = 384 B/sentence).
        # Total bytes = 384 * avg_m_d + 384 (title) ~ 2,100 + 384 = 2,484 B <= 3,072 B
        sent_min = np.min(sent_embs, axis=1, keepdims=True)
        sent_max = np.max(sent_embs, axis=1, keepdims=True)
        sent_scale = np.maximum(1e-12, (sent_max - sent_min) / 255.0)
        sent_int8 = np.clip(np.round((sent_embs - sent_min) / sent_scale), 0, 255).astype(np.uint8)
        # Dequantize
        mv_rec_int8 = sent_int8.astype(np.float32) * sent_scale + sent_min
        mv_tensor_int8 = torch.from_numpy(mv_rec_int8).float()

        test_p1_mv_b2 = []
        test_top_mv_b2 = []
        t0_b2 = time.perf_counter()
        for i in range(len(test_queries)):
            q_t = torch.from_numpy(test_q_embs[i]).float()
            dots = mv_tensor_int8 @ q_t
            max_p = torch.full((N,), -1e9, dtype=torch.float32)
            max_p.scatter_reduce_(0, sent_doc_map_tensor, dots, reduce="max", include_self=False)
            exp_d = torch.exp(best_beta_lme * (dots - max_p[sent_doc_map_tensor]))
            sum_exp = torch.zeros(N, dtype=torch.float32)
            sum_exp.scatter_reduce_(0, sent_doc_map_tensor, exp_d, reduce="sum", include_self=False)
            cnt = torch.from_numpy(m_d_counts).float().clamp(min=1.0)
            lme_s = max_p + (1.0 / best_beta_lme) * torch.log((sum_exp / cnt).clamp(min=1e-12))
            s1 = lme_s + opt_sh_g * test_bm25_norm[i] + opt_sh_a * test_title_dots[i]
            top_idx = torch.sort(s1, descending=True, stable=True).indices[:10].numpy().tolist()
            test_p1_mv_b2.append(top_idx[0])
            test_top_mv_b2.append(top_idx)

        test_q2_texts_b2 = [f"{test_queries[i]['question']}\n{corpus_texts[test_p1_mv_b2[i]]}" for i in range(len(test_queries))]
        test_q2_embs_b2 = embedder.model.encode(test_q2_texts_b2, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_b2 = test_q2_embs_b2 @ corpus_embeddings.T

        hits_mv_b2 = []
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            p1 = test_p1_mv_b2[i]
            top_s1 = test_top_mv_b2[i]
            s2 = test_s2_b2[i].copy()
            s2[p1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_mv_b2.append(1.0 if gold.issubset(set(top10)) else 0.0)
        t_lat_b2 = (time.perf_counter() - t0_b2) / len(test_queries) * 1000.0

        bytes_b2 = int(round(384 * avg_m_d + 384))
        m_b2_vs_g2e, l_b2_g2e, h_b2_g2e = compute_paired_bootstrap_ci([b - g for b, g in zip(hits_mv_b2, hits_g2_to_e)])

        # ===================================================================
        # ITEM 3: FIRST-STAGE DIAGNOSTICS (ORDER-FREE & ORDERED PRECISION)
        # ===================================================================
        print("\n--- 3. Evaluating First-Stage Diagnostics (Order-Free vs Ordered) ---", flush=True)
        first_stage_diagnostics = {}
        all_scorers = [
            ("A (FlatCosine)", test_p1_a),
            ("G2 (Hybrid RRF)", test_p1_g2),
            ("Whitened First-Stage", test_p1_trans),
            ("Single-Vector Hybrid (Cosine+BM25+Title)", test_p1_sh),
            ("Multi-Vector V2 LME", test_p1_v2)
        ]
        for sc_name, p1_list in all_scorers:
            order_free_hits = [1.0 if p1_list[i] in test_mapped[i][0] else 0.0 for i in range(len(test_queries))]
            ordered_h1_hits = [1.0 if p1_list[i] == test_mapped[i][1] else 0.0 for i in range(len(test_queries))]
            ordered_h2_hits = [1.0 if p1_list[i] == test_mapped[i][2] else 0.0 for i in range(len(test_queries))]

            p_of = float(np.mean(order_free_hits))
            ci_of = compute_wilson_ci(int(sum(order_free_hits)), len(test_queries))
            p_h1 = float(np.mean(ordered_h1_hits))
            ci_h1 = compute_wilson_ci(int(sum(ordered_h1_hits)), len(test_queries))
            p_h2 = float(np.mean(ordered_h2_hits))
            ci_h2 = compute_wilson_ci(int(sum(ordered_h2_hits)), len(test_queries))

            first_stage_diagnostics[sc_name] = {
                "order_free_prec": p_of,
                "order_free_ci": list(ci_of),
                "ordered_h1_prec": p_h1,
                "ordered_h1_ci": list(ci_h1),
                "ordered_h2_prec": p_h2,
                "ordered_h2_ci": list(ci_h2),
                "N": len(test_queries)
            }

        # Save dataset level results
        ds_out = {
            "corpus_size": N,
            "avg_vectors_per_passage": avg_m_d,
            "reigning_strongest_baseline": {
                "name": "Baseline G2->E",
                "test_all10": float(np.mean(hits_g2_to_e)),
                "test_all10_ci": list(compute_wilson_ci(int(sum(hits_g2_to_e)), len(test_queries))),
                "bytes_per_passage": 1536
            },
            "whitening_first_stage": {
                "selected_transform": best_transform,
                "test_all10": float(np.mean(hits_trans_to_e)),
                "test_all10_ci": list(compute_wilson_ci(int(sum(hits_trans_to_e)), len(test_queries))),
                "order_free_prec": first_stage_diagnostics["Whitened First-Stage"]["order_free_prec"],
                "bytes_per_passage": 1536,
                "latency_ms": t_lat_trans,
                "device": "CPU",
                "paired_diff_vs_strongest": {"mean": m_trans_vs_g2e, "ci_low": l_trans_g2e, "ci_high": h_trans_g2e},
                "paired_diff_vs_control1": {"mean": m_trans_vs_ctl1, "ci_low": l_trans_ctl1, "ci_high": h_trans_ctl1}
            },
            "single_vector_hybrid": {
                "selected_config": best_single_hybrid_cfg,
                "test_all10": float(np.mean(hits_single_hybrid_to_e)),
                "test_all10_ci": list(compute_wilson_ci(int(sum(hits_single_hybrid_to_e)), len(test_queries))),
                "order_free_prec": first_stage_diagnostics["Single-Vector Hybrid (Cosine+BM25+Title)"]["order_free_prec"],
                "bytes_per_passage": 3072,
                "latency_ms": t_lat_sh,
                "device": "CPU",
                "paired_diff_vs_strongest": {"mean": m_sh_vs_g2e, "ci_low": l_sh_g2e, "ci_high": h_sh_g2e},
                "paired_diff_vs_method_e": {"mean": m_sh_vs_e, "ci_low": l_sh_e, "ci_high": h_sh_e}
            },
            "v2_multi_vector_lme": {
                "selected_beta": best_beta_lme,
                "test_all10": float(np.mean(hits_v2_to_e)),
                "test_all10_ci": list(compute_wilson_ci(int(sum(hits_v2_to_e)), len(test_queries))),
                "order_free_prec": first_stage_diagnostics["Multi-Vector V2 LME"]["order_free_prec"],
                "bytes_per_passage": int(round(1536 * avg_m_d + 1536)),
                "latency_ms": t_lat_v2,
                "device": "CPU",
                "paired_diff_vs_strongest": {"mean": m_v2_vs_g2e, "ci_low": l_v2_g2e, "ci_high": h_v2_g2e},
                "paired_diff_vs_matched_control": {"mean": m_v2_vs_sh, "ci_low": l_v2_sh, "ci_high": h_v2_sh}
            },
            "size_matched_comparisons": {
                "budget_1536B": {
                    "method": "V2 Multi-Vector PQ-192 -> Iterative Text",
                    "bytes_per_passage": bytes_b1,
                    "test_all10": float(np.mean(hits_mv_b1)),
                    "test_all10_ci": list(compute_wilson_ci(int(sum(hits_mv_b1)), len(test_queries))),
                    "latency_ms": t_lat_b1,
                    "paired_diff_vs_g2e": {"mean": m_b1_vs_g2e, "ci_low": l_b1_g2e, "ci_high": h_b1_g2e}
                },
                "budget_3072B": {
                    "method": "V2 Multi-Vector Int8+Title -> Iterative Text",
                    "bytes_per_passage": bytes_b2,
                    "test_all10": float(np.mean(hits_mv_b2)),
                    "test_all10_ci": list(compute_wilson_ci(int(sum(hits_mv_b2)), len(test_queries))),
                    "latency_ms": t_lat_b2,
                    "paired_diff_vs_g2e": {"mean": m_b2_vs_g2e, "ci_low": l_b2_g2e, "ci_high": h_b2_g2e}
                }
            },
            "first_stage_diagnostics": first_stage_diagnostics
        }

        all_results["datasets"][ds_name] = ds_out

        # Register tests for global confirmatory family
        # We test candidate vs Strongest Baseline
        global_confirmatory_tests.append((ds_name, "Whitened First Stage", ds_out["whitening_first_stage"]["paired_diff_vs_strongest"]))
        global_confirmatory_tests.append((ds_name, "Single-Vector Hybrid", ds_out["single_vector_hybrid"]["paired_diff_vs_strongest"]))
        global_confirmatory_tests.append((ds_name, "V2 Multi-Vector LME", ds_out["v2_multi_vector_lme"]["paired_diff_vs_strongest"]))
        global_confirmatory_tests.append((ds_name, "V2 Size-Matched (1536 B)", ds_out["size_matched_comparisons"]["budget_1536B"]["paired_diff_vs_g2e"]))
        global_confirmatory_tests.append((ds_name, "V2 Size-Matched (3072 B)", ds_out["size_matched_comparisons"]["budget_3072B"]["paired_diff_vs_g2e"]))

    # Also load previous R9 tests from results/pre_phase2_results.json
    with open("results/pre_phase2_results.json", "r") as f:
        pre_data = json.load(f)
    for ds_name in ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"]:
        r9_diff = pre_data["datasets"][ds_name]["rung_r9_soft_hop"]["paired_diff_vs_strongest"]
        global_confirmatory_tests.append((ds_name, "Rung R9 (Soft-Hop)", r9_diff))

    # Evaluate Holm and Bonferroni across all confirmatory tests
    conf_family_results = []
    p_vals = []
    for ds_name, cand_label, diff_obj in global_confirmatory_tests:
        mean_v = diff_obj.get("mean", diff_obj.get("mean_diff", 0.0))
        ci_l = diff_obj["ci_low"]
        ci_h = diff_obj["ci_high"]
        se = max(1e-6, (ci_h - ci_l) / 3.92)
        z_score = abs(mean_v) / se
        p_v = float(2 * (1 - norm.cdf(z_score)))
        p_vals.append(p_v)

    holm_p, bonf_p, sig_list = holm_bonferroni(p_vals, alpha=0.05)

    for idx, (ds_name, cand_label, diff_obj) in enumerate(global_confirmatory_tests):
        mean_v = diff_obj.get("mean", diff_obj.get("mean_diff", 0.0))
        ci_l = diff_obj["ci_low"]
        ci_h = diff_obj["ci_high"]
        p_unadj = p_vals[idx]
        p_h = holm_p[idx]
        p_b = bonf_p[idx]

        is_borderline = (ci_l == 0.0 or ci_h == 0.0 or (0.04 <= p_unadj <= 0.06))
        excludes_zero = (ci_l > 0) or (ci_h < 0)

        if is_borderline:
            verdict = "INCONCLUSIVE (CI bound touches 0.00 or p ~ 0.05)"
        elif sig_list[idx] and mean_v > 0:
            verdict = "WIN (Holm-adjusted p < 0.05, mean > 0)"
        elif sig_list[idx] and mean_v < 0:
            verdict = "SIGNIFICANT INFERIORITY (Holm-adjusted p < 0.05, mean < 0)"
        elif excludes_zero:
            verdict = "NOMINAL (Unadjusted CI excludes 0, not Holm-sig)"
        else:
            verdict = "NOT SIGNIFICANT (CI spans 0)"

        conf_family_results.append({
            "dataset": ds_name,
            "candidate": cand_label,
            "mean_diff": mean_v,
            "ci_low": ci_l,
            "ci_high": ci_h,
            "unadjusted_p": p_unadj,
            "holm_p": p_h,
            "bonferroni_p": p_b,
            "verdict": verdict
        })

    all_results["confirmatory_family_analysis"] = {
        "family_size": len(global_confirmatory_tests),
        "tests": conf_family_results
    }

    # Save to OUT_JSON
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n[DONE] Saved Phase 2 results to {OUT_JSON}")


if __name__ == "__main__":
    main()
