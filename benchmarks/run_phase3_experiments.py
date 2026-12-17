"""
Phase 3 Experiments, Pre-Phase-3 Fixes, Leave-One-Out Ablation Suite, and Claims Verification.
Saves comprehensive results to results/phase3_results.json.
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
OUT_JSON = RESULTS_DIR / "phase3_results.json"


def holm_bonferroni(p_values: List[float], alpha: float = 0.05) -> Tuple[List[float], List[float], List[bool]]:
    """Compute Holm-Bonferroni and Bonferroni ceiling adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return [], [], []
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
    print("=" * 115)
    print("PHASE 3: COMPOSITE, LEAVE-ONE-OUT SUITE, PRE-PHASE-3 FIXES & CLAIMS VERIFICATION")
    print("=" * 115)

    embedder = EmbeddingEngine()

    datasets_meta = [
        ("HotpotQA (Distractor)", load_hotpotqa_dataset, "hotpotqa_distractor", 762),
        ("MuSiQue", load_musique_dataset, "musique", 680),
        ("2WikiMultiHopQA", load_2wikimultihop_dataset, "2wikimultihop", 618)
    ]

    all_phase3_results: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "device": "cpu",
            "faiss_version": faiss.__version__,
            "embedder": "sentence-transformers/all-MiniLM-L6-v2",
            "batch_size_text_encoding": 64
        },
        "datasets": {}
    }

    # Tracking for full confirmatory family
    full_confirmatory_tests = []

    for ds_name, loader_func, cache_tag, bm25_bytes_const in datasets_meta:
        print(f"\n{'#' * 80}\nDataset: {ds_name}\n{'#' * 80}")
        corpus, queries = loader_func()
        dev_queries = queries[:200]
        test_queries = queries[200:500]

        corpus_texts = [c["text"] for c in corpus]
        corpus_titles = [c.get("title", "") for c in corpus]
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

        # Precompute normalized BM25 scores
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

        # Precompute dot products
        dev_title_dots = [title_tensor @ torch.from_numpy(dev_q_embs[i]).float() for i in range(len(dev_queries))]
        test_title_dots = [title_tensor @ torch.from_numpy(test_q_embs[i]).float() for i in range(len(test_queries))]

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

        # -------------------------------------------------------------------
        # Helper: Run iterative text step 2 given p1 list and top_s1 lists
        # -------------------------------------------------------------------
        cached_step2_embs = {}

        def run_iterative_step2(p1_list: List[int], top_s1_list: List[List[int]], fusion: str = "rrf", queries_embs: np.ndarray = test_q_embs, q_list: List[Dict] = test_queries) -> Tuple[List[float], float, float]:
            """Returns (hits, retrieval_latency_ms, total_latency_ms)."""
            t0_retrieval_start = time.perf_counter()
            p1_key = tuple(p1_list)
            if p1_key not in cached_step2_embs:
                t0_enc = time.perf_counter()
                q2_texts = [f"{q_list[i]['question']}\n{corpus_texts[p1_list[i]]}" for i in range(len(q_list))]
                q2_embs = embedder.model.encode(q2_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
                t_enc_elapsed = time.perf_counter() - t0_enc
                cached_step2_embs[p1_key] = (q2_embs, t_enc_elapsed)

            q2_embs, enc_time = cached_step2_embs[p1_key]
            
            t0_ret = time.perf_counter()
            s2_matrix = q2_embs @ corpus_embeddings.T

            hits = []
            for i in range(len(q_list)):
                gold = test_mapped[i][0]
                p1 = p1_list[i]
                top_s1 = top_s1_list[i]
                s2 = s2_matrix[i].copy()
                s2[p1] = -1e9
                top_s2 = np.argsort(-s2, kind="stable")[:10].tolist()

                if fusion == "rrf":
                    rrf = {}
                    for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                    for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                    final_top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
                elif fusion == "max":
                    # Max raw score fusion
                    s1 = test_single_dots[i].numpy().copy()
                    p1_sc = float(s1[p1])
                    comb = np.maximum(s1, s2)
                    comb[p1] = p1_sc
                    final_top10 = np.argsort(-comb, kind="stable")[:10].tolist()
                else:
                    raise ValueError(f"Unknown fusion: {fusion}")

                hits.append(1.0 if gold.issubset(set(final_top10)) else 0.0)

            ret_time = (time.perf_counter() - t0_ret)
            ret_latency_per_q = (ret_time / len(q_list)) * 1000.0
            total_latency_per_q = ((ret_time + enc_time) / len(q_list)) * 1000.0
            return hits, ret_latency_per_q, total_latency_per_q

        # ===================================================================
        # BASELINE POOL EVALUATION: G2->E, Method A, Method E'
        # ===================================================================
        print("\n--- Baseline Evaluations: Baseline G2->E, Method A, Method E' ---", flush=True)
        # G2 First Stage
        test_p1_g2 = []
        test_top_g2 = []
        t0_g2_ret = time.perf_counter()
        for i in range(len(test_queries)):
            d_order = np.argsort(-test_single_dots[i].numpy(), kind="stable")
            d_ranks = {idx: r + 1 for r, idx in enumerate(d_order)}
            sp_order = np.argsort(-test_bm25_norm[i].numpy(), kind="stable")
            sp_ranks = {idx: r + 1 for r, idx in enumerate(sp_order)}
            rrf_s = {idx: 1.0 / (60.0 + d_ranks[idx]) + 1.0 / (60.0 + sp_ranks[idx]) for idx in range(N)}
            sorted_g2 = sorted(rrf_s.keys(), key=lambda x: (-rrf_s[x], x))
            test_p1_g2.append(sorted_g2[0])
            test_top_g2.append(sorted_g2[:10])
        t_g2_s1_ret = (time.perf_counter() - t0_g2_ret) / len(test_queries) * 1000.0

        hits_g2_to_e, ret_lat_g2e, tot_lat_g2e = run_iterative_step2(test_p1_g2, test_top_g2, fusion="rrf")
        tot_lat_g2e += t_g2_s1_ret
        ret_lat_g2e += t_g2_s1_ret

        # Method A (Single-shot FlatCosine)
        t0_a_ret = time.perf_counter()
        hits_a = []
        test_p1_a = []
        test_top_a = []
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            top10 = torch.sort(test_single_dots[i], descending=True, stable=True).indices[:10].numpy().tolist()
            hits_a.append(1.0 if gold.issubset(set(top10)) else 0.0)
            test_p1_a.append(top10[0])
            test_top_a.append(top10)
        ret_lat_a = (time.perf_counter() - t0_a_ret) / len(test_queries) * 1000.0

        # Method E' (Cosine first stage -> Iterative text with RRF)
        hits_e_prime, ret_lat_ep, tot_lat_ep = run_iterative_step2(test_p1_a, test_top_a, fusion="rrf")

        # ===================================================================
        # PRE-PHASE-3 FIX 1 (a): WHITENING WITH MATCHED CONTROL (METHOD E')
        # ===================================================================
        print("\n--- Pre-Phase-3 Fix 1 (a): Whitened First Stage with Matched Controls ---", flush=True)
        # SVD of centered corpus embeddings
        mu_corpus = np.mean(corpus_embeddings, axis=0, keepdims=True)
        X_c = corpus_embeddings - mu_corpus
        U, S, Vt = np.linalg.svd(X_c, full_matrices=False)

        def apply_whitening_transform(vecs: np.ndarray, t_name: str) -> np.ndarray:
            x_c = vecs - mu_corpus
            if t_name == "none":
                return vecs
            elif t_name == "mean_center":
                out = x_c
            elif t_name == "remove_pc1":
                v1 = Vt[0:1, :]
                out = x_c - (x_c @ v1.T) @ v1
            elif t_name == "remove_pc2":
                v2 = Vt[0:2, :]
                out = x_c - (x_c @ v2.T) @ v2
            elif t_name == "pca_whitening":
                out = (x_c @ Vt.T) / (S + 1e-6)
            else:
                out = vecs
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            norms[norms < 1e-12] = 1.0
            return out / norms

        dev_grid_whitening = {}
        for t_opt in ["none", "mean_center", "remove_pc1", "remove_pc2", "pca_whitening"]:
            t_corp = apply_whitening_transform(corpus_embeddings, t_opt)
            t_q = apply_whitening_transform(dev_q_embs, t_opt)
            sims = t_q @ t_corp.T
            hits = []
            for i in range(len(dev_queries)):
                gold = dev_mapped[i][0]
                top10 = np.argsort(-sims[i], kind="stable")[:10].tolist()
                hits.append(1.0 if gold.issubset(set(top10)) else 0.0)
            dev_grid_whitening[t_opt] = float(np.mean(hits))

        selected_whitening = max(dev_grid_whitening.keys(), key=lambda k: dev_grid_whitening[k])
        is_dev_none = (selected_whitening == "none")

        t_corp_test = apply_whitening_transform(corpus_embeddings, selected_whitening)
        t_q_test = apply_whitening_transform(test_q_embs, selected_whitening)
        t0_w_ret = time.perf_counter()
        sims_trans = t_q_test @ t_corp_test.T

        test_p1_w = []
        test_top_w = []
        for i in range(len(test_queries)):
            top10 = np.argsort(-sims_trans[i], kind="stable")[:10].tolist()
            test_p1_w.append(top10[0])
            test_top_w.append(top10)
        t_w_s1_ret = (time.perf_counter() - t0_w_ret) / len(test_queries) * 1000.0

        hits_whitened_to_e, ret_lat_w, tot_lat_w = run_iterative_step2(test_p1_w, test_top_w, fusion="rrf")
        ret_lat_w += t_w_s1_ret
        tot_lat_w += t_w_s1_ret

        # Matched Control (i) is Method E' (identical pipeline with no transform)
        m_w_vs_ep, l_w_ep, h_w_ep = compute_paired_bootstrap_ci([w - e for w, e in zip(hits_whitened_to_e, hits_e_prime)])
        # Comparison (ii) vs Baseline G2->E
        m_w_vs_g2e, l_w_g2e, h_w_g2e = compute_paired_bootstrap_ci([w - g for w, g in zip(hits_whitened_to_e, hits_g2_to_e)])

        # ===================================================================
        # PRE-PHASE-3 FIX 1 (b): SINGLE-VECTOR HYBRID WITH TITLE & BM25 ABLATIONS
        # ===================================================================
        print("\n--- Pre-Phase-3 Fix 1 (b): Single-Vector Hybrid & Ablations ---", flush=True)
        dev_grid_hybrid = {}
        for g_cand in [0.2, 0.5, 1.0, 2.0]:
            for a_cand in [0.1, 0.3, 0.5, 1.0]:
                cfg_k = f"g={g_cand:.1f}_a={a_cand:.1f}"
                hits = []
                for i in range(len(dev_queries)):
                    s1 = dev_single_dots[i] + g_cand * dev_bm25_norm[i] + a_cand * dev_title_dots[i]
                    top10 = torch.sort(s1, descending=True, stable=True).indices[:10].numpy().tolist()
                    hits.append(1.0 if dev_mapped[i][0].issubset(set(top10)) else 0.0)
                dev_grid_hybrid[cfg_k] = float(np.mean(hits))

        best_hybrid_cfg = max(dev_grid_hybrid.keys(), key=lambda k: dev_grid_hybrid[k])
        p_sh = dict(part.split("=") for part in best_hybrid_cfg.split("_"))
        opt_g = float(p_sh["g"])
        opt_a = float(p_sh["a"])

        # Check flatness of dev grid
        hybrid_scores = list(dev_grid_hybrid.values())
        max_diff_queries = (max(hybrid_scores) - min(hybrid_scores)) * len(dev_queries)
        dev_landscape_flat = (max_diff_queries <= 2.0)

        # 1. Full Composite Single-Vector Hybrid (Cosine + opt_g*BM25 + opt_a*Title) -> Iter Text (RRF)
        t0_sh_ret = time.perf_counter()
        test_p1_composite = []
        test_top_composite = []
        for i in range(len(test_queries)):
            s1 = test_single_dots[i] + opt_g * test_bm25_norm[i] + opt_a * test_title_dots[i]
            top10 = torch.sort(s1, descending=True, stable=True).indices[:10].numpy().tolist()
            test_p1_composite.append(top10[0])
            test_top_composite.append(top10)
        t_sh_s1_ret = (time.perf_counter() - t0_sh_ret) / len(test_queries) * 1000.0

        hits_composite, ret_lat_comp, tot_lat_comp = run_iterative_step2(test_p1_composite, test_top_composite, fusion="rrf")
        ret_lat_comp += t_sh_s1_ret
        tot_lat_comp += t_sh_s1_ret

        # 2. Title Ablation: alpha = 0 (Cosine + opt_g*BM25 -> Iter Text)
        test_p1_no_title = []
        test_top_no_title = []
        for i in range(len(test_queries)):
            s1 = test_single_dots[i] + opt_g * test_bm25_norm[i]
            top10 = torch.sort(s1, descending=True, stable=True).indices[:10].numpy().tolist()
            test_p1_no_title.append(top10[0])
            test_top_no_title.append(top10)
        hits_no_title, ret_lat_notitle, tot_lat_notitle = run_iterative_step2(test_p1_no_title, test_top_no_title, fusion="rrf")

        # 3. BM25 Ablation: gamma = 0 (Cosine + opt_a*Title -> Iter Text)
        test_p1_no_bm25 = []
        test_top_no_bm25 = []
        for i in range(len(test_queries)):
            s1 = test_single_dots[i] + opt_a * test_title_dots[i]
            top10 = torch.sort(s1, descending=True, stable=True).indices[:10].numpy().tolist()
            test_p1_no_bm25.append(top10[0])
            test_top_no_bm25.append(top10)
        hits_no_bm25, ret_lat_nobm25, tot_lat_nobm25 = run_iterative_step2(test_p1_no_bm25, test_top_no_bm25, fusion="rrf")

        # 4. RRF Ablation: Max Fusion instead of RRF on Composite
        hits_max_fusion, ret_lat_maxf, tot_lat_maxf = run_iterative_step2(test_p1_composite, test_top_composite, fusion="max")

        # 5. Iterative Text Ablation: Single-Shot (Step 1 Top-10 only)
        hits_single_shot = []
        for i in range(len(test_queries)):
            hits_single_shot.append(1.0 if test_mapped[i][0].issubset(set(test_top_composite[i])) else 0.0)

        # 6. Add-One-In Variants from Cosine (Method A):
        # AOI: +BM25 (Single-shot G2)
        hits_aoi_bm25 = []
        for i in range(len(test_queries)):
            hits_aoi_bm25.append(1.0 if test_mapped[i][0].issubset(set(test_top_g2[i])) else 0.0)

        # AOI: +Title (Single-shot Cosine + Title)
        hits_aoi_title = []
        for i in range(len(test_queries)):
            s1 = test_single_dots[i] + opt_a * test_title_dots[i]
            top10 = torch.sort(s1, descending=True, stable=True).indices[:10].numpy().tolist()
            hits_aoi_title.append(1.0 if test_mapped[i][0].issubset(set(top10)) else 0.0)

        # AOI: +Iteration (Method E', already computed as hits_e_prime)
        # AOI: +Both (+BM25 and +Title Single-Shot, identical to hits_single_shot)

        # 7. Optional Multi-Vector Row: LME Multi-Vector Pooling with Matched Single-Vector Control
        dev_grid_lme = {}
        for b_cand in [8.0, 30.0, 100.0]:
            hits = []
            for i in range(len(dev_queries)):
                s1 = dev_lme_by_beta[b_cand][i] + opt_g * dev_bm25_norm[i] + opt_a * dev_title_dots[i]
                top10 = torch.sort(s1, descending=True, stable=True).indices[:10].numpy().tolist()
                hits.append(1.0 if dev_mapped[i][0].issubset(set(top10)) else 0.0)
            dev_grid_lme[f"beta={b_cand:.0f}"] = float(np.mean(hits))

        best_beta_k = max(dev_grid_lme.keys(), key=lambda k: dev_grid_lme[k])
        opt_beta = float(best_beta_k.split("=")[1])

        t0_v2_ret = time.perf_counter()
        test_p1_v2 = []
        test_top_v2 = []
        for i in range(len(test_queries)):
            s1 = test_lme_by_beta[opt_beta][i] + opt_g * test_bm25_norm[i] + opt_a * test_title_dots[i]
            top10 = torch.sort(s1, descending=True, stable=True).indices[:10].numpy().tolist()
            test_p1_v2.append(top10[0])
            test_top_v2.append(top10)
        t_v2_s1_ret = (time.perf_counter() - t0_v2_ret) / len(test_queries) * 1000.0

        hits_v2_lme, ret_lat_v2, tot_lat_v2 = run_iterative_step2(test_p1_v2, test_top_v2, fusion="rrf")
        ret_lat_v2 += t_v2_s1_ret
        tot_lat_v2 += t_v2_s1_ret

        # ===================================================================
        # DIAGNOSTICS & PAIRWISE DIFFERENCES (B=20,000)
        # ===================================================================
        def calc_order_free_prec(p1_list):
            return float(np.mean([1.0 if p1_list[i] in test_mapped[i][0] else 0.0 for i in range(len(test_queries))]))

        of_comp = calc_order_free_prec(test_p1_composite)
        of_notitle = calc_order_free_prec(test_p1_no_title)
        of_nobm25 = calc_order_free_prec(test_p1_no_bm25)
        of_g2e = calc_order_free_prec(test_p1_g2)
        of_ep = calc_order_free_prec(test_p1_a)
        of_w = calc_order_free_prec(test_p1_w)
        of_v2 = calc_order_free_prec(test_p1_v2)

        # Paired differences vs G2->E
        diff_comp_vs_g2e = compute_paired_bootstrap_ci([c - g for c, g in zip(hits_composite, hits_g2_to_e)])
        diff_notitle_vs_g2e = compute_paired_bootstrap_ci([nt - g for nt, g in zip(hits_no_title, hits_g2_to_e)])
        diff_nobm25_vs_g2e = compute_paired_bootstrap_ci([nb - g for nb, g in zip(hits_no_bm25, hits_g2_to_e)])
        diff_maxf_vs_g2e = compute_paired_bootstrap_ci([mf - g for mf, g in zip(hits_max_fusion, hits_g2_to_e)])
        diff_ss_vs_g2e = compute_paired_bootstrap_ci([ss - g for ss, g in zip(hits_single_shot, hits_g2_to_e)])
        diff_aoi_bm25_vs_g2e = compute_paired_bootstrap_ci([b - g for b, g in zip(hits_aoi_bm25, hits_g2_to_e)])
        diff_aoi_title_vs_g2e = compute_paired_bootstrap_ci([t - g for t, g in zip(hits_aoi_title, hits_g2_to_e)])
        diff_ep_vs_g2e = compute_paired_bootstrap_ci([e - g for e, g in zip(hits_e_prime, hits_g2_to_e)])
        diff_v2_vs_g2e = compute_paired_bootstrap_ci([v - g for v, g in zip(hits_v2_lme, hits_g2_to_e)])

        # Paired differences vs Composite
        diff_notitle_vs_comp = compute_paired_bootstrap_ci([nt - c for nt, c in zip(hits_no_title, hits_composite)])
        diff_nobm25_vs_comp = compute_paired_bootstrap_ci([nb - c for nb, c in zip(hits_no_bm25, hits_composite)])
        diff_maxf_vs_comp = compute_paired_bootstrap_ci([mf - c for mf, c in zip(hits_max_fusion, hits_composite)])
        diff_ss_vs_comp = compute_paired_bootstrap_ci([ss - c for ss, c in zip(hits_single_shot, hits_composite)])
        diff_aoi_bm25_vs_comp = compute_paired_bootstrap_ci([b - c for b, c in zip(hits_aoi_bm25, hits_composite)])
        diff_aoi_title_vs_comp = compute_paired_bootstrap_ci([t - c for t, c in zip(hits_aoi_title, hits_composite)])
        diff_ep_vs_comp = compute_paired_bootstrap_ci([e - c for e, c in zip(hits_e_prime, hits_composite)])
        diff_v2_vs_comp = compute_paired_bootstrap_ci([v - c for v, c in zip(hits_v2_lme, hits_composite)])

        # Bytes calculation: 1536 B passage + (1536 B title if alpha>0) + (bm25_bytes_const if gamma>0)
        bytes_passage = 1536
        bytes_title = 1536
        bytes_bm25 = bm25_bytes_const

        bytes_comp = bytes_passage + bytes_title + bytes_bm25
        bytes_notitle = bytes_passage + bytes_bm25
        bytes_nobm25 = bytes_passage + bytes_title
        bytes_g2e = bytes_passage + bytes_bm25
        bytes_ep = bytes_passage
        bytes_v2 = int(round(avg_m_d * 1536 + bytes_title + bytes_bm25))

        # Dataset dictionary
        ds_phase3 = {
            "corpus_size": N,
            "avg_vectors_per_passage": avg_m_d,
            "bm25_bytes_per_passage": bytes_bm25,
            "dev_grids": {
                "whitening": {
                    "num_configs": len(dev_grid_whitening),
                    "grid_scores": dev_grid_whitening,
                    "selected": selected_whitening,
                    "is_dev_none": is_dev_none
                },
                "single_vector_hybrid": {
                    "num_configs": len(dev_grid_hybrid),
                    "grid_scores": dev_grid_hybrid,
                    "selected": best_hybrid_cfg,
                    "opt_gamma": opt_g,
                    "opt_alpha": opt_a,
                    "landscape_flat": dev_landscape_flat
                },
                "multi_vector_lme": {
                    "num_configs": len(dev_grid_lme),
                    "grid_scores": dev_grid_lme,
                    "selected": best_beta_k,
                    "opt_beta": opt_beta
                }
            },
            "baselines": {
                "Baseline G2->E": {
                    "test_all10": float(np.mean(hits_g2_to_e)),
                    "order_free_prec": of_g2e,
                    "bytes_per_passage": bytes_g2e,
                    "retrieval_latency_ms": ret_lat_g2e,
                    "total_latency_ms": tot_lat_g2e
                },
                "Method E'": {
                    "test_all10": float(np.mean(hits_e_prime)),
                    "order_free_prec": of_ep,
                    "bytes_per_passage": bytes_ep,
                    "retrieval_latency_ms": ret_lat_ep,
                    "total_latency_ms": tot_lat_ep
                }
            },
            "pre_phase3_fix1": {
                "whitening": {
                    "selected": selected_whitening,
                    "is_dev_none": is_dev_none,
                    "test_all10": float(np.mean(hits_whitened_to_e)),
                    "order_free_prec": of_w,
                    "bytes_per_passage": bytes_passage,
                    "retrieval_latency_ms": ret_lat_w,
                    "total_latency_ms": tot_lat_w,
                    "paired_diff_vs_e_prime": {"mean": m_w_vs_ep, "ci_low": l_w_ep, "ci_high": h_w_ep},
                    "paired_diff_vs_g2e": {"mean": m_w_vs_g2e, "ci_low": l_w_g2e, "ci_high": h_w_g2e}
                },
                "single_vector_hybrid": {
                    "selected": best_hybrid_cfg,
                    "test_all10": float(np.mean(hits_composite)),
                    "order_free_prec": of_comp,
                    "bytes_per_passage": bytes_comp,
                    "retrieval_latency_ms": ret_lat_comp,
                    "total_latency_ms": tot_lat_comp,
                    "paired_diff_vs_g2e": {"mean": diff_comp_vs_g2e[0], "ci_low": diff_comp_vs_g2e[1], "ci_high": diff_comp_vs_g2e[2]},
                    "title_ablation_diff": {"mean": diff_notitle_vs_comp[0], "ci_low": diff_notitle_vs_comp[1], "ci_high": diff_notitle_vs_comp[2]},
                    "bm25_ablation_diff": {"mean": diff_nobm25_vs_comp[0], "ci_low": diff_nobm25_vs_comp[1], "ci_high": diff_nobm25_vs_comp[2]}
                }
            },
            "phase3_composite_and_loo": {
                "Composite (Cosine+BM25+Title -> Iter Text RRF)": {
                    "test_all10": float(np.mean(hits_composite)),
                    "order_free_prec": of_comp,
                    "bytes_per_passage": bytes_comp,
                    "retrieval_latency_ms": ret_lat_comp,
                    "total_latency_ms": tot_lat_comp,
                    "diff_vs_g2e": {"mean": diff_comp_vs_g2e[0], "ci_low": diff_comp_vs_g2e[1], "ci_high": diff_comp_vs_g2e[2]},
                    "diff_vs_comp": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
                },
                "LOO: Remove Title": {
                    "test_all10": float(np.mean(hits_no_title)),
                    "order_free_prec": of_notitle,
                    "bytes_per_passage": bytes_notitle,
                    "retrieval_latency_ms": ret_lat_notitle,
                    "total_latency_ms": tot_lat_notitle,
                    "diff_vs_g2e": {"mean": diff_notitle_vs_g2e[0], "ci_low": diff_notitle_vs_g2e[1], "ci_high": diff_notitle_vs_g2e[2]},
                    "diff_vs_comp": {"mean": diff_notitle_vs_comp[0], "ci_low": diff_notitle_vs_comp[1], "ci_high": diff_notitle_vs_comp[2]}
                },
                "LOO: Remove BM25": {
                    "test_all10": float(np.mean(hits_no_bm25)),
                    "order_free_prec": of_nobm25,
                    "bytes_per_passage": bytes_nobm25,
                    "retrieval_latency_ms": ret_lat_nobm25,
                    "total_latency_ms": tot_lat_nobm25,
                    "diff_vs_g2e": {"mean": diff_nobm25_vs_g2e[0], "ci_low": diff_nobm25_vs_g2e[1], "ci_high": diff_nobm25_vs_g2e[2]},
                    "diff_vs_comp": {"mean": diff_nobm25_vs_comp[0], "ci_low": diff_nobm25_vs_comp[1], "ci_high": diff_nobm25_vs_comp[2]}
                },
                "LOO: Replace RRF by Max Fusion": {
                    "test_all10": float(np.mean(hits_max_fusion)),
                    "order_free_prec": of_comp,
                    "bytes_per_passage": bytes_comp,
                    "retrieval_latency_ms": ret_lat_maxf,
                    "total_latency_ms": tot_lat_maxf,
                    "diff_vs_g2e": {"mean": diff_maxf_vs_g2e[0], "ci_low": diff_maxf_vs_g2e[1], "ci_high": diff_maxf_vs_g2e[2]},
                    "diff_vs_comp": {"mean": diff_maxf_vs_comp[0], "ci_low": diff_maxf_vs_comp[1], "ci_high": diff_maxf_vs_comp[2]}
                },
                "LOO: Replace Iterative Text by Single-Shot": {
                    "test_all10": float(np.mean(hits_single_shot)),
                    "order_free_prec": of_comp,
                    "bytes_per_passage": bytes_comp,
                    "retrieval_latency_ms": t_sh_s1_ret,
                    "total_latency_ms": t_sh_s1_ret,
                    "diff_vs_g2e": {"mean": diff_ss_vs_g2e[0], "ci_low": diff_ss_vs_g2e[1], "ci_high": diff_ss_vs_g2e[2]},
                    "diff_vs_comp": {"mean": diff_ss_vs_comp[0], "ci_low": diff_ss_vs_comp[1], "ci_high": diff_ss_vs_comp[2]}
                },
                "Add-One-In: +BM25 (G2 Single-Shot)": {
                    "test_all10": float(np.mean(hits_aoi_bm25)),
                    "order_free_prec": of_g2e,
                    "bytes_per_passage": bytes_g2e,
                    "retrieval_latency_ms": t_g2_s1_ret,
                    "total_latency_ms": t_g2_s1_ret,
                    "diff_vs_g2e": {"mean": diff_aoi_bm25_vs_g2e[0], "ci_low": diff_aoi_bm25_vs_g2e[1], "ci_high": diff_aoi_bm25_vs_g2e[2]},
                    "diff_vs_comp": {"mean": diff_aoi_bm25_vs_comp[0], "ci_low": diff_aoi_bm25_vs_comp[1], "ci_high": diff_aoi_bm25_vs_comp[2]}
                },
                "Add-One-In: +Title (Single-Shot)": {
                    "test_all10": float(np.mean(hits_aoi_title)),
                    "order_free_prec": of_nobm25,
                    "bytes_per_passage": bytes_nobm25,
                    "retrieval_latency_ms": ret_lat_nobm25,
                    "total_latency_ms": ret_lat_nobm25,
                    "diff_vs_g2e": {"mean": diff_aoi_title_vs_g2e[0], "ci_low": diff_aoi_title_vs_g2e[1], "ci_high": diff_aoi_title_vs_g2e[2]},
                    "diff_vs_comp": {"mean": diff_aoi_title_vs_comp[0], "ci_low": diff_aoi_title_vs_comp[1], "ci_high": diff_aoi_title_vs_comp[2]}
                },
                "Add-One-In: +Iteration (Method E')": {
                    "test_all10": float(np.mean(hits_e_prime)),
                    "order_free_prec": of_ep,
                    "bytes_per_passage": bytes_ep,
                    "retrieval_latency_ms": ret_lat_ep,
                    "total_latency_ms": tot_lat_ep,
                    "diff_vs_g2e": {"mean": diff_ep_vs_g2e[0], "ci_low": diff_ep_vs_g2e[1], "ci_high": diff_ep_vs_g2e[2]},
                    "diff_vs_comp": {"mean": diff_ep_vs_comp[0], "ci_low": diff_ep_vs_comp[1], "ci_high": diff_ep_vs_comp[2]}
                },
                "Add-One-In: +Both (Single-Shot Hybrid)": {
                    "test_all10": float(np.mean(hits_single_shot)),
                    "order_free_prec": of_comp,
                    "bytes_per_passage": bytes_comp,
                    "retrieval_latency_ms": t_sh_s1_ret,
                    "total_latency_ms": t_sh_s1_ret,
                    "diff_vs_g2e": {"mean": diff_ss_vs_g2e[0], "ci_low": diff_ss_vs_g2e[1], "ci_high": diff_ss_vs_g2e[2]},
                    "diff_vs_comp": {"mean": diff_ss_vs_comp[0], "ci_low": diff_ss_vs_comp[1], "ci_high": diff_ss_vs_comp[2]}
                },
                "Optional: Multi-Vector V2 LME": {
                    "test_all10": float(np.mean(hits_v2_lme)),
                    "order_free_prec": of_v2,
                    "bytes_per_passage": bytes_v2,
                    "retrieval_latency_ms": ret_lat_v2,
                    "total_latency_ms": tot_lat_v2,
                    "diff_vs_g2e": {"mean": diff_v2_vs_g2e[0], "ci_low": diff_v2_vs_g2e[1], "ci_high": diff_v2_vs_g2e[2]},
                    "diff_vs_comp": {"mean": diff_v2_vs_comp[0], "ci_low": diff_v2_vs_comp[1], "ci_high": diff_v2_vs_comp[2]}
                }
            }
        }

        all_phase3_results["datasets"][ds_name] = ds_phase3

        # Add tests to full confirmatory family
        # (Exclude whitening on HotpotQA since dev chose 'none')
        if not is_dev_none:
            full_confirmatory_tests.append((ds_name, f"Whitened First Stage ({selected_whitening})", ds_phase3["pre_phase3_fix1"]["whitening"]["paired_diff_vs_g2e"]))
        full_confirmatory_tests.append((ds_name, "Composite Single-Vector Hybrid", ds_phase3["phase3_composite_and_loo"]["Composite (Cosine+BM25+Title -> Iter Text RRF)"]["diff_vs_g2e"]))
        full_confirmatory_tests.append((ds_name, "Multi-Vector V2 LME", ds_phase3["phase3_composite_and_loo"]["Optional: Multi-Vector V2 LME"]["diff_vs_g2e"]))

    # Confirmatory family Holm adjustment
    conf_p_vals = []
    for ds_name, cand_name, diff_dict in full_confirmatory_tests:
        m_val = diff_dict["mean"]
        ci_l = diff_dict["ci_low"]
        ci_h = diff_dict["ci_high"]
        se = max(1e-6, (ci_h - ci_l) / 3.92)
        z = abs(m_val) / se
        p = float(2 * (1 - norm.cdf(z)))
        conf_p_vals.append(p)

    holm_p, bonf_p, sig_indicators = holm_bonferroni(conf_p_vals, alpha=0.05)

    family_records = []
    for idx, (ds_name, cand_name, diff_dict) in enumerate(full_confirmatory_tests):
        m_val = diff_dict["mean"]
        ci_l = diff_dict["ci_low"]
        ci_h = diff_dict["ci_high"]
        p_u = conf_p_vals[idx]
        p_h = holm_p[idx]
        p_b = bonf_p[idx]

        is_borderline = (ci_l == 0.0 or ci_h == 0.0 or (0.04 <= p_u <= 0.06))
        excludes_zero = (ci_l > 0) or (ci_h < 0)

        if is_borderline:
            verdict = "INCONCLUSIVE (CI bound touches 0.00 or p ~ 0.05)"
        elif sig_indicators[idx] and m_val > 0:
            verdict = "WIN (Holm-adjusted p < 0.05, mean > 0)"
        elif sig_indicators[idx] and m_val < 0:
            verdict = "SIGNIFICANT INFERIORITY (Holm-adjusted p < 0.05, mean < 0)"
        elif excludes_zero:
            verdict = "NOMINAL (Unadjusted CI excludes 0, not Holm-sig)"
        else:
            verdict = "NOT SIGNIFICANT (CI spans 0)"

        family_records.append({
            "dataset": ds_name,
            "candidate": cand_name,
            "mean_diff": m_val,
            "ci_low": ci_l,
            "ci_high": ci_h,
            "unadjusted_p": p_u,
            "holm_p": p_h,
            "bonferroni_p": p_b,
            "verdict": verdict
        })

    all_phase3_results["confirmatory_family"] = {
        "family_size": len(full_confirmatory_tests),
        "records": family_records
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_phase3_results, f, indent=2)

    print(f"\n[DONE] Saved Phase 3 benchmark results to {OUT_JSON}")


if __name__ == "__main__":
    main()
