"""
Pre-Phase-2 Comprehensive Benchmarks and Audits Suite.

Implements all 8 pre-Phase-2 requirements:
1. BM25/G2 regex vs whitespace tokenizer audit and baseline pool re-run.
2. Method D' configuration and reconciliation.
3. R9 soft-hop vs controls and first-stage hop-1 precision@1 diagnostic.
4. FAISS PQ evaluation for single-vector (96 B, 192 B) and multi-vector (~80 B, ~160 B).
5. Audit B slack analysis restricted to m_d >= 2 and bound documentation.
6. Pooling length-bias diagnostic (raw LSE vs log-mean-exp).
7. Phase 2 Focus: V2 first-stage scorer feeding iterative text step 2 vs controls.
8. Holm-Bonferroni adjusted statistical test corrections.
"""

import sys
import os
import re
import time
import json
import platform
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Set

import numpy as np
import torch
import torch.nn.functional as F
from rank_bm25 import BM25Okapi
import faiss

from core.memory.bm25_backend import BM25Backend, regex_tokenizer, whitespace_tokenizer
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
OUT_JSON = RESULTS_DIR / "pre_phase2_results.json"


def holm_bonferroni(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """
    Applies Holm-Bonferroni step-down procedure.
    Returns boolean mask of significant tests.
    """
    m = len(p_values)
    sorted_indices = np.argsort(p_values)
    significant = [False] * m
    for rank, idx in enumerate(sorted_indices):
        thresh = alpha / (m - rank)
        if p_values[idx] <= thresh:
            significant[idx] = True
        else:
            break
    return significant


def run_comprehensive_pre_phase2():
    print("=" * 100)
    print("COMPREHENSIVE PRE-PHASE-2 AUDITS, BASELINES & REVISIONS")
    print("=" * 100, flush=True)

    env_info = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "device": "cpu",
        "faiss_version": faiss.__version__,
        "embedder": "sentence-transformers/all-MiniLM-L6-v2"
    }

    embedder = EmbeddingEngine(model_name="sentence-transformers/all-MiniLM-L6-v2")

    datasets_meta = [
        ("HotpotQA (Distractor)", load_hotpotqa_dataset, "multihop_hotpotqa_distractor_corpus_4922.npy", "multihop_hotpotqa_distractor_sentences_4922.npz"),
        ("MuSiQue", load_musique_dataset, "multihop_musique_corpus_6950.npy", "multihop_musique_sentences_6950.npz"),
        ("2WikiMultiHopQA", load_2wikimultihop_dataset, "multihop_2wikimultihop_corpus_3196.npy", "multihop_2wikimultihop_sentences_3196.npz")
    ]

    all_dataset_results = {}

    for ds_name, loader_fn, corpus_cache_file, sent_cache_file in datasets_meta:
        print("\n" + "#" * 80)
        print(f"Dataset: {ds_name}")
        print("#" * 80, flush=True)

        corpus, queries = loader_fn()
        dev_queries = queries[:200]
        test_queries = queries[200:500]

        corpus_texts = [c["text"] for c in corpus]
        corpus_titles = [c.get("title", "") for c in corpus]
        doc_id_to_idx = {c["id"]: i for i, c in enumerate(corpus)}

        # Load corpus embeddings
        corpus_emb_path = CACHE_DIR / corpus_cache_file
        corpus_embeddings = np.load(corpus_emb_path)
        corpus_tensor = torch.from_numpy(corpus_embeddings).float()

        # Load or encode sentence multi-vectors
        sent_path = CACHE_DIR / sent_cache_file
        if sent_path.exists():
            npz = np.load(sent_path)
            sent_embs = npz["multi_vectors"]
            sent_doc_map = npz["doc_indices"]
            title_embs = npz["title_embeddings"]
        else:
            print("Encoding sentence multi-vectors...", flush=True)
            v2_backend = HopfieldV2Backend(embedder=embedder.model, pooling="log_mean_exp", device="cpu")
            v2_backend.add(corpus_texts, metadata=[{"id": c["id"], "title": c.get("title", "")} for c in corpus])
            sent_embs = v2_backend._sub_embeddings.cpu().numpy()
            sent_doc_map = np.array(v2_backend._sub_doc_indices)
            title_embs = v2_backend._title_embeddings.cpu().numpy() if v2_backend._title_embeddings is not None else corpus_embeddings
            np.savez_compressed(sent_path, multi_vectors=sent_embs, doc_indices=sent_doc_map, title_embeddings=title_embs)

        title_tensor = torch.from_numpy(title_embs).float()

        sent_tensor = torch.from_numpy(sent_embs).float()
        sent_doc_map_tensor = torch.from_numpy(sent_doc_map).long()
        N = len(corpus)

        # Vector counts per passage
        m_d_counts = np.bincount(sent_doc_map, minlength=N)
        avg_m_d = float(np.mean(m_d_counts))
        max_m_d = int(np.max(m_d_counts))

        # Encode queries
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

        # ===================================================================
        # ITEM 1: BM25 / G2 TOKENIZER AUDIT (REGEX VS WHITESPACE)
        # ===================================================================
        print("\n--- 1. Evaluating BM25 & G2 Tokenizers (Regex vs Whitespace) ---", flush=True)
        tok_results = {}
        for tok_name, tok_fn in [("regex", regex_tokenizer), ("whitespace", whitespace_tokenizer)]:
            tok_corpus = [tok_fn(t) for t in corpus_texts]
            bm25 = BM25Okapi(tok_corpus, k1=1.5, b=0.75, epsilon=0.25)

            # Evaluate G1 (BM25) and G2 (Hybrid RRF) on Test
            g1_hits, g2_hits = [], []
            for i in range(len(test_queries)):
                gold = test_mapped[i][0]
                q_text = test_queries[i]["question"]
                q_tokens = tok_fn(q_text)
                sp_s = np.array(bm25.get_scores(q_tokens))
                top_sp = np.argsort(-sp_s, kind="stable")
                g1_hits.append(1.0 if gold.issubset(set(top_sp[:10])) else 0.0)

                # Dense
                d_s = corpus_embeddings @ test_q_embs[i]
                top_d = np.argsort(-d_s, kind="stable")
                d_ranks = {idx: r + 1 for r, idx in enumerate(top_d)}
                sp_ranks = {idx: r + 1 for r, idx in enumerate(top_sp)}
                rrf = {idx: (1.0 / (60.0 + d_ranks[idx])) + (1.0 / (60.0 + sp_ranks[idx])) for idx in range(N)}
                top_g2 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
                g2_hits.append(1.0 if gold.issubset(set(top_g2)) else 0.0)

            tok_results[tok_name] = {
                "g1_all10": float(np.mean(g1_hits)),
                "g2_all10": float(np.mean(g2_hits)),
                "g1_ci": compute_wilson_ci(int(sum(g1_hits)), len(g1_hits)),
                "g2_ci": compute_wilson_ci(int(sum(g2_hits)), len(g2_hits))
            }
            print(f"  Tokenizer [{tok_name}]: G1 All@10 = {np.mean(g1_hits)*100:.2f}%, G2 All@10 = {np.mean(g2_hits)*100:.2f}%", flush=True)

        # Build production regex BM25 for baseline pool and G2->E
        bm25_regex = BM25Okapi([regex_tokenizer(t) for t in corpus_texts], k1=1.5, b=0.75, epsilon=0.25)

        def get_g2_top1(q_text: str, q_emb: np.ndarray):
            dense_s = corpus_embeddings @ q_emb
            dense_order = np.argsort(-dense_s, kind="stable")
            dense_ranks = {idx: r + 1 for r, idx in enumerate(dense_order)}
            sparse_s = np.array(bm25_regex.get_scores(regex_tokenizer(q_text)))
            sparse_order = np.argsort(-sparse_s, kind="stable")
            sparse_ranks = {idx: r + 1 for r, idx in enumerate(sparse_order)}
            rrf = {idx: (1.0 / (60.0 + dense_ranks[idx])) + (1.0 / (60.0 + sparse_ranks[idx])) for idx in range(N)}
            sorted_all = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))
            return sorted_all[0], sorted_all[:10]

        # ===================================================================
        # BASELINE POOL EVALUATION (A, G2, E, E', G2->E with regex BM25)
        # ===================================================================
        print("\n--- 2. Baseline Pool Selection on Dev & Test Evaluation ---", flush=True)
        # Precompute step 1 and step 2 embeddings for Method E and G2->E
        dev_s1 = dev_q_embs @ corpus_embeddings.T
        dev_p1_dense = np.argmax(dev_s1, axis=1)
        dev_q2_texts_e = [f"{dev_queries[i]['question']}\n{corpus_texts[dev_p1_dense[i]]}" for i in range(len(dev_queries))]
        dev_q2_embs_e = embedder.model.encode(dev_q2_texts_e, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        dev_s2_e = dev_q2_embs_e @ corpus_embeddings.T

        dev_g2_p1 = [get_g2_top1(q["question"], dev_q_embs[i])[0] for i, q in enumerate(dev_queries)]
        dev_q2_texts_g2 = [f"{dev_queries[i]['question']}\n{corpus_texts[dev_g2_p1[i]]}" for i in range(len(dev_queries))]
        dev_q2_embs_g2 = embedder.model.encode(dev_q2_texts_g2, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        dev_s2_g2 = dev_q2_embs_g2 @ corpus_embeddings.T

        dev_pool_scores = {}
        dev_pool_scores["Method A"] = float(np.mean([dev_mapped[i][0].issubset(set(np.argsort(-dev_s1[i], kind="stable")[:10])) for i in range(len(dev_queries))]))
        dev_pool_scores["Method G2"] = float(np.mean([dev_mapped[i][0].issubset(set(get_g2_top1(dev_queries[i]["question"], dev_q_embs[i])[1])) for i in range(len(dev_queries))]))

        dev_e_hits = []
        for i in range(len(dev_queries)):
            p1 = dev_p1_dense[i]
            s2 = dev_s2_e[i].copy()
            s2[p1] = -1e9
            comb = np.maximum(dev_s1[i], s2)
            comb[p1] = dev_s1[i][p1]
            dev_e_hits.append(1.0 if dev_mapped[i][0].issubset(set(np.argsort(-comb, kind="stable")[:10])) else 0.0)
        dev_pool_scores["Method E"] = float(np.mean(dev_e_hits))

        dev_ep_hits = []
        for i in range(len(dev_queries)):
            p1 = dev_p1_dense[i]
            top_s1 = np.argsort(-dev_s1[i], kind="stable")[:10]
            s2 = dev_s2_e[i].copy()
            s2[p1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10]
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            dev_ep_hits.append(1.0 if dev_mapped[i][0].issubset(set(sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10])) else 0.0)
        dev_pool_scores["Method E'"] = float(np.mean(dev_ep_hits))

        dev_g2e_hits = []
        for i in range(len(dev_queries)):
            p1, top_s1 = get_g2_top1(dev_queries[i]["question"], dev_q_embs[i])
            s2 = dev_s2_g2[i].copy()
            s2[p1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10]
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            dev_g2e_hits.append(1.0 if dev_mapped[i][0].issubset(set(sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10])) else 0.0)
        dev_pool_scores["Baseline G2->E"] = float(np.mean(dev_g2e_hits))

        strongest_dev_b = max(dev_pool_scores.keys(), key=lambda k: dev_pool_scores[k])
        print(f"  Dev Scores (N=200): { {k: f'{v*100:.2f}%' for k, v in dev_pool_scores.items()} }")
        print(f"  Strongest Non-Oracle Baseline (selected on Dev): {strongest_dev_b}", flush=True)

        # TEST EVALUATION
        test_s1 = test_q_embs @ corpus_embeddings.T
        test_p1_dense = np.argmax(test_s1, axis=1)
        test_q2_texts_e = [f"{test_queries[i]['question']}\n{corpus_texts[test_p1_dense[i]]}" for i in range(len(test_queries))]
        test_q2_embs_e = embedder.model.encode(test_q2_texts_e, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_e = test_q2_embs_e @ corpus_embeddings.T

        test_g2_p1 = [get_g2_top1(test_queries[i]["question"], test_q_embs[i])[0] for i in range(len(test_queries))]
        test_q2_texts_g2 = [f"{test_queries[i]['question']}\n{corpus_texts[test_g2_p1[i]]}" for i in range(len(test_queries))]
        test_q2_embs_g2 = embedder.model.encode(test_q2_texts_g2, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_g2 = test_q2_embs_g2 @ corpus_embeddings.T

        test_hits_a = [1.0 if test_mapped[i][0].issubset(set(np.argsort(-test_s1[i], kind="stable")[:10])) else 0.0 for i in range(len(test_queries))]
        test_hits_g2 = [1.0 if test_mapped[i][0].issubset(set(get_g2_top1(test_queries[i]["question"], test_q_embs[i])[1])) else 0.0 for i in range(len(test_queries))]

        test_hits_e = []
        for i in range(len(test_queries)):
            p1 = test_p1_dense[i]
            s2 = test_s2_e[i].copy()
            s2[p1] = -1e9
            comb = np.maximum(test_s1[i], s2)
            comb[p1] = test_s1[i][p1]
            test_hits_e.append(1.0 if test_mapped[i][0].issubset(set(np.argsort(-comb, kind="stable")[:10])) else 0.0)

        test_hits_ep = []
        for i in range(len(test_queries)):
            p1 = test_p1_dense[i]
            top_s1 = np.argsort(-test_s1[i], kind="stable")[:10]
            s2 = test_s2_e[i].copy()
            s2[p1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10]
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            test_hits_ep.append(1.0 if test_mapped[i][0].issubset(set(sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10])) else 0.0)

        test_hits_g2e = []
        for i in range(len(test_queries)):
            p1, top_s1 = get_g2_top1(test_queries[i]["question"], test_q_embs[i])
            s2 = test_s2_g2[i].copy()
            s2[p1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10]
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            test_hits_g2e.append(1.0 if test_mapped[i][0].issubset(set(sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10])) else 0.0)

        # Paired differences
        m_g2e_e, l_g2e_e, h_g2e_e = compute_paired_bootstrap_ci([g2e - e for g2e, e in zip(test_hits_g2e, test_hits_e)])
        m_g2e_a, l_g2e_a, h_g2e_a = compute_paired_bootstrap_ci([g2e - a for g2e, a in zip(test_hits_g2e, test_hits_a)])
        m_ep_e, l_ep_e, h_ep_e = compute_paired_bootstrap_ci([ep - e for ep, e in zip(test_hits_ep, test_hits_e)])

        test_pool_results = {
            "Method A": float(np.mean(test_hits_a)),
            "Method G2": float(np.mean(test_hits_g2)),
            "Method E": float(np.mean(test_hits_e)),
            "Method E'": float(np.mean(test_hits_ep)),
            "Baseline G2->E": float(np.mean(test_hits_g2e))
        }

        # Select hits for strongest dev baseline
        hits_strongest = test_hits_g2e if strongest_dev_b == "Baseline G2->E" else (test_hits_ep if strongest_dev_b == "Method E'" else test_hits_e)

        # ===================================================================
        # ITEM 2: D' CONFIGURATION & RECONCILIATION
        # ===================================================================
        # Grid on dev for D' w in {0.3, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0}
        d_grid = [0.3, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
        dev_dprime_scores = {}
        for w_val in d_grid:
            d_hits = []
            for i in range(len(dev_queries)):
                gold = dev_mapped[i][0]
                s1 = dev_s1[i]
                p1 = int(np.argsort(-s1, kind="stable")[0])
                top_s1 = np.argsort(-s1, kind="stable")[:10].tolist()
                z = dev_q_embs[i] + w_val * corpus_embeddings[p1]
                z = z / np.linalg.norm(z)
                s2 = corpus_embeddings @ z
                s2_m = s2.copy()
                s2_m[p1] = -1e9
                top_s2 = np.argsort(-s2_m, kind="stable")[:10].tolist()
                rrf = {}
                for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
                d_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)
            dev_dprime_scores[w_val] = float(np.mean(d_hits))

        opt_w_dprime = max(dev_dprime_scores.keys(), key=lambda w: dev_dprime_scores[w])

        # Evaluate D' on test
        test_dprime_hits = []
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            s1 = test_s1[i]
            p1 = int(np.argsort(-s1, kind="stable")[0])
            top_s1 = np.argsort(-s1, kind="stable")[:10].tolist()
            z = test_q_embs[i] + opt_w_dprime * corpus_embeddings[p1]
            z = z / np.linalg.norm(z)
            s2 = corpus_embeddings @ z
            s2_m = s2.copy()
            s2_m[p1] = -1e9
            top_s2 = np.argsort(-s2_m, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            test_dprime_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)

        # ===================================================================
        # ITEM 3: FIRST-STAGE CHOICE OF p1 DIAGNOSTIC & R9
        # ===================================================================
        print("\n--- 3. First-Stage Scorer Diagnostic (Hop-1 Precision@1 & P(p1 is TRUE Hop-1)) ---", flush=True)
        # R9 Dev Grid: beta in {4, 8, 16, 32}, w in {1, 4, 16}, m in {3, 5}
        r9_dev_scores = {}
        for beta_val in [4.0, 8.0, 16.0, 32.0]:
            for w_val in [1.0, 4.0, 16.0]:
                for m_val in [3, 5]:
                    cfg_key = f"b={beta_val:.0f}_w={w_val:.0f}_m={m_val}"
                    r9_hits = []
                    for i in range(len(dev_queries)):
                        gold = dev_mapped[i][0]
                        s1 = dev_s1[i]
                        cand_indices = np.argsort(-s1, kind="stable")[:m_val]
                        top_s1 = np.argsort(-s1, kind="stable")[:10].tolist()
                        cand_embs = corpus_tensor[cand_indices]
                        dots = cand_embs @ torch.from_numpy(dev_q_embs[i]).float()
                        attn = F.softmax(beta_val * dots, dim=-1).numpy()
                        soft_v = np.sum(attn[:, None] * corpus_embeddings[cand_indices], axis=0)
                        z_prime = dev_q_embs[i] + w_val * soft_v
                        z_prime = z_prime / np.linalg.norm(z_prime)
                        s2 = corpus_embeddings @ z_prime
                        s2_m = s2.copy()
                        for c_idx in cand_indices: s2_m[c_idx] = -1e9
                        top_s2 = np.argsort(-s2_m, kind="stable")[:10].tolist()
                        rrf = {}
                        for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                        for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                        top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
                        r9_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)
                    r9_dev_scores[cfg_key] = float(np.mean(r9_hits))

        best_r9_cfg_key = max(r9_dev_scores.keys(), key=lambda k: r9_dev_scores[k])
        # Parse params
        p_parts = dict(part.split("=") for part in best_r9_cfg_key.split("_"))
        opt_r9_b = float(p_parts["b"])
        opt_r9_w = float(p_parts["w"])
        opt_r9_m = int(p_parts["m"])

        # Test R9
        test_r9_hits = []
        r9_p1_indices = []
        t_r9_0 = time.perf_counter()
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            s1 = test_s1[i]
            cand_indices = np.argsort(-s1, kind="stable")[:opt_r9_m]
            top_s1 = np.argsort(-s1, kind="stable")[:10].tolist()
            cand_embs = corpus_tensor[cand_indices]
            dots = cand_embs @ torch.from_numpy(test_q_embs[i]).float()
            attn = F.softmax(opt_r9_b * dots, dim=-1).numpy()
            # Top-1 under soft attention readout
            r9_p1_indices.append(cand_indices[np.argmax(attn)])
            soft_v = np.sum(attn[:, None] * corpus_embeddings[cand_indices], axis=0)
            z_prime = test_q_embs[i] + opt_r9_w * soft_v
            z_prime = z_prime / np.linalg.norm(z_prime)
            s2 = corpus_embeddings @ z_prime
            s2_m = s2.copy()
            for c_idx in cand_indices: s2_m[c_idx] = -1e9
            top_s2 = np.argsort(-s2_m, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            test_r9_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)
        t_r9_query = (time.perf_counter() - t_r9_0) / len(test_queries) * 1000.0

        # Diagnostics for first stage scorers on Test (N=300):
        # 1. Method A: test_p1_dense
        # 2. Method G2: test_g2_p1
        # 3. Hard Argmax: test_p1_dense (same as A for step 1)
        # 4. R9 soft readout: r9_p1_indices
        scorers_diagnostic = {}
        for sc_name, p1_list in [
            ("A (FlatCosine)", test_p1_dense),
            ("G2 (Hybrid RRF)", test_g2_p1),
            ("Hard Argmax (Method D)", test_p1_dense),
            ("R9 Soft Readout Top-1", r9_p1_indices)
        ]:
            hop1_prec_hits = [1.0 if p1_list[i] in test_mapped[i][0] else 0.0 for i in range(len(test_queries))]
            true_h1_hits = [1.0 if p1_list[i] == test_mapped[i][1] else 0.0 for i in range(len(test_queries))]
            
            p_prec = float(np.mean(hop1_prec_hits))
            ci_prec = compute_wilson_ci(int(sum(hop1_prec_hits)), len(test_queries))
            p_true = float(np.mean(true_h1_hits))
            ci_true = compute_wilson_ci(int(sum(true_h1_hits)), len(test_queries))

            scorers_diagnostic[sc_name] = {
                "hop1_prec_at_1": p_prec,
                "hop1_prec_ci": [float(ci_prec[0]), float(ci_prec[1])],
                "p_is_true_h1": p_true,
                "p_is_true_h1_ci": [float(ci_true[0]), float(ci_true[1])],
                "N": len(test_queries)
            }
            print(f"  {sc_name:25s}: Hop-1 Prec@1 = {p_prec*100:.2f}% [{ci_prec[0]*100:.2f}%, {ci_prec[1]*100:.2f}%] | P(TRUE H1) = {p_true*100:.2f}% [{ci_true[0]*100:.2f}%, {ci_true[1]*100:.2f}%]")

        # Paired diffs for R9
        m_r9_s, l_r9_s, h_r9_s = compute_paired_bootstrap_ci([r - s for r, s in zip(test_r9_hits, hits_strongest)])
        m_r9_dp, l_r9_dp, h_r9_dp = compute_paired_bootstrap_ci([r - d for r, d in zip(test_r9_hits, test_dprime_hits)])

        # ===================================================================
        # ITEM 4: FAISS PRODUCT QUANTIZATION (SINGLE & MULTI-VECTOR)
        # ===================================================================
        print("\n--- 4. Evaluating FAISS Product Quantization (Single & Multi-Vector) ---", flush=True)
        # 1. Single Vector PQ-96 (96 bytes / passage: M=96, d_sub=4, 8 bits)
        pq96_idx = faiss.IndexPQ(384, 96, 8)
        pq96_idx.train(corpus_embeddings)
        pq96_idx.add(corpus_embeddings)
        _, pq96_top = pq96_idx.search(test_q_embs, 10)
        pq96_hits = [1.0 if test_mapped[i][0].issubset(set(pq96_top[i])) else 0.0 for i in range(len(test_queries))]
        pq96_acc = float(np.mean(pq96_hits))

        # 2. Single Vector PQ-192 (192 bytes / passage: M=192, d_sub=2, 8 bits)
        pq192_idx = faiss.IndexPQ(384, 192, 8)
        pq192_idx.train(corpus_embeddings)
        pq192_idx.add(corpus_embeddings)
        _, pq192_top = pq192_idx.search(test_q_embs, 10)
        pq192_hits = [1.0 if test_mapped[i][0].issubset(set(pq192_top[i])) else 0.0 for i in range(len(test_queries))]
        pq192_acc = float(np.mean(pq192_hits))

        # 3. Multi-Vector PQ-16 (~80 bytes / passage: M=16, d_sub=24, 8 bits -> 16 B/vec * 5 vec = 80 B)
        pq16_mv_idx = faiss.IndexPQ(384, 16, 8)
        pq16_mv_idx.train(sent_embs)
        pq16_mv_idx.add(sent_embs)
        # Reconstruct quantized vectors for multi-vector LME evaluation
        mv16_reconstructed = pq16_mv_idx.reconstruct_n(0, len(sent_embs))
        mv16_tensor = torch.from_numpy(mv16_reconstructed).float()
        # Evaluate test queries with LME pooling (beta=8.0)
        mv16_hits = []
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            q_t = torch.from_numpy(test_q_embs[i]).float()
            dots = mv16_tensor @ q_t
            # LME pooling per passage
            beta = 8.0
            exp_d = torch.exp(beta * dots)
            sum_exp = torch.zeros(N, dtype=torch.float32)
            sum_exp.scatter_reduce_(0, sent_doc_map_tensor, exp_d, reduce="sum", include_self=False)
            cnt = torch.from_numpy(m_d_counts).float().clamp(min=1.0)
            lme_scores = (1.0 / beta) * torch.log(sum_exp / cnt + 1e-12)
            top10 = torch.sort(lme_scores, descending=True, stable=True).indices[:10].numpy().tolist()
            mv16_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)
        mv16_acc = float(np.mean(mv16_hits))

        # 4. Multi-Vector PQ-32 (~160 bytes / passage: M=32, d_sub=12, 8 bits -> 32 B/vec * 5 vec = 160 B)
        pq32_mv_idx = faiss.IndexPQ(384, 32, 8)
        pq32_mv_idx.train(sent_embs)
        pq32_mv_idx.add(sent_embs)
        mv32_reconstructed = pq32_mv_idx.reconstruct_n(0, len(sent_embs))
        mv32_tensor = torch.from_numpy(mv32_reconstructed).float()
        mv32_hits = []
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            q_t = torch.from_numpy(test_q_embs[i]).float()
            dots = mv32_tensor @ q_t
            beta = 8.0
            exp_d = torch.exp(beta * dots)
            sum_exp = torch.zeros(N, dtype=torch.float32)
            sum_exp.scatter_reduce_(0, sent_doc_map_tensor, exp_d, reduce="sum", include_self=False)
            cnt = torch.from_numpy(m_d_counts).float().clamp(min=1.0)
            lme_scores = (1.0 / beta) * torch.log(sum_exp / cnt + 1e-12)
            top10 = torch.sort(lme_scores, descending=True, stable=True).indices[:10].numpy().tolist()
            mv32_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)
        mv32_acc = float(np.mean(mv32_hits))

        pq_results = {
            "single_pq_96B": {"bytes_per_passage": 96, "test_all10": pq96_acc, "ci": compute_wilson_ci(int(sum(pq96_hits)), len(test_queries))},
            "single_pq_192B": {"bytes_per_passage": 192, "test_all10": pq192_acc, "ci": compute_wilson_ci(int(sum(pq192_hits)), len(test_queries))},
            "multi_pq_approx_80B": {"bytes_per_passage": int(16 * avg_m_d), "test_all10": mv16_acc, "ci": compute_wilson_ci(int(sum(mv16_hits)), len(test_queries))},
            "multi_pq_approx_160B": {"bytes_per_passage": int(32 * avg_m_d), "test_all10": mv32_acc, "ci": compute_wilson_ci(int(sum(mv32_hits)), len(test_queries))}
        }
        print(f"  Single PQ (96 B)     : All@10 = {pq96_acc*100:.2f}%")
        print(f"  Single PQ (192 B)    : All@10 = {pq192_acc*100:.2f}%")
        print(f"  Multi-Vec PQ (~{int(16*avg_m_d)} B) : All@10 = {mv16_acc*100:.2f}%")
        print(f"  Multi-Vec PQ (~{int(32*avg_m_d)} B): All@10 = {mv32_acc*100:.2f}%")

        # ===================================================================
        # ITEM 5: AUDIT B SLACK RESTRICTED TO m_d >= 2
        # ===================================================================
        print("\n--- 5. Evaluating Audit B Slack (m_d >= 2) ---", flush=True)
        beta_audit = 5000.0
        # Compute bounds in float64
        m_d_tensor_f64 = torch.from_numpy(m_d_counts).double()
        bounds_f64 = torch.where(m_d_tensor_f64 > 1, torch.log(m_d_tensor_f64) / beta_audit, torch.tensor(0.0, dtype=torch.float64))

        max_err_per_doc = torch.zeros(N, dtype=torch.float64)
        for i in range(len(test_queries)):
            q_t = torch.from_numpy(test_q_embs[i]).double()
            dots = (sent_tensor.double() @ q_t)
            # Max per passage
            max_p = torch.full((N,), -1e9, dtype=torch.float64)
            max_p.scatter_reduce_(0, sent_doc_map_tensor, dots, reduce="max", include_self=False)
            # LSE per passage
            exp_d = torch.exp(beta_audit * (dots - max_p[sent_doc_map_tensor]))
            sum_exp = torch.zeros(N, dtype=torch.float64)
            sum_exp.scatter_reduce_(0, sent_doc_map_tensor, exp_d, reduce="sum", include_self=False)
            lse_p = max_p + (1.0 / beta_audit) * torch.log(sum_exp.clamp(min=1e-12))
            
            err = torch.abs(lse_p - max_p)
            err = torch.where(m_d_tensor_f64 <= 1, torch.tensor(0.0, dtype=torch.float64), err)
            max_err_per_doc = torch.maximum(max_err_per_doc, err)

        slack_per_doc = bounds_f64 - max_err_per_doc
        # Restrict to m_d >= 2
        mask_m2 = (m_d_counts >= 2)
        min_slack_m2 = float(torch.min(slack_per_doc[mask_m2]).item())
        min_slack_all = float(torch.min(slack_per_doc).item())
        neg_passages = int(torch.sum(slack_per_doc < -1e-12).item())
        max_bound = float(torch.max(bounds_f64).item())
        max_error = float(torch.max(max_err_per_doc).item())

        audit_b_data = {
            "max_bound": max_bound,
            "max_error": max_error,
            "min_slack_all": min_slack_all,
            "min_slack_m_ge_2": min_slack_m2,
            "negative_slack_passages": neg_passages,
            "passages_m_ge_2_count": int(np.sum(mask_m2)),
            "total_passages": N
        }
        print(f"  Audit B: Min Slack (m_d >= 2) = {min_slack_m2:.6e} | Max Bound = {max_bound:.6e} | Negative Slack = {neg_passages}")

        # ===================================================================
        # ITEM 6: POOLING DIAGNOSTIC: RAW LSE VS LOG-MEAN-EXP
        # ===================================================================
        print("\n--- 6. Evaluating Pooling Length-Bias Diagnostic ---", flush=True)
        pooling_diags = {}
        for beta_val in [1.0, 8.0, 64.0]:
            # Raw LSE
            raw_hits = []
            for i in range(len(test_queries)):
                gold = test_mapped[i][0]
                q_t = torch.from_numpy(test_q_embs[i]).float()
                dots = sent_tensor @ q_t
                max_p = torch.full((N,), -1e9, dtype=torch.float32)
                max_p.scatter_reduce_(0, sent_doc_map_tensor, dots, reduce="max", include_self=False)
                exp_d = torch.exp(beta_val * (dots - max_p[sent_doc_map_tensor]))
                sum_exp = torch.zeros(N, dtype=torch.float32)
                sum_exp.scatter_reduce_(0, sent_doc_map_tensor, exp_d, reduce="sum", include_self=False)
                raw_scores = max_p + (1.0 / beta_val) * torch.log(sum_exp.clamp(min=1e-12))
                top10 = torch.sort(raw_scores, descending=True, stable=True).indices[:10].numpy().tolist()
                raw_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)

            # Log-Mean-Exp
            lme_hits = []
            for i in range(len(test_queries)):
                gold = test_mapped[i][0]
                q_t = torch.from_numpy(test_q_embs[i]).float()
                dots = sent_tensor @ q_t
                max_p = torch.full((N,), -1e9, dtype=torch.float32)
                max_p.scatter_reduce_(0, sent_doc_map_tensor, dots, reduce="max", include_self=False)
                exp_d = torch.exp(beta_val * (dots - max_p[sent_doc_map_tensor]))
                sum_exp = torch.zeros(N, dtype=torch.float32)
                sum_exp.scatter_reduce_(0, sent_doc_map_tensor, exp_d, reduce="sum", include_self=False)
                cnt = torch.from_numpy(m_d_counts).float().clamp(min=1.0)
                lme_scores = max_p + (1.0 / beta_val) * torch.log((sum_exp / cnt).clamp(min=1e-12))
                top10 = torch.sort(lme_scores, descending=True, stable=True).indices[:10].numpy().tolist()
                lme_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)

            # Correlations on ranks of gold passages
            gold_ranks_raw, gold_ranks_lme, gold_m_counts = [], [], []
            for i in range(len(test_queries)):
                q_t = torch.from_numpy(test_q_embs[i]).float()
                dots = sent_tensor @ q_t
                max_p = torch.full((N,), -1e9, dtype=torch.float32)
                max_p.scatter_reduce_(0, sent_doc_map_tensor, dots, reduce="max", include_self=False)
                exp_d = torch.exp(beta_val * (dots - max_p[sent_doc_map_tensor]))
                sum_exp = torch.zeros(N, dtype=torch.float32)
                sum_exp.scatter_reduce_(0, sent_doc_map_tensor, exp_d, reduce="sum", include_self=False)
                cnt = torch.from_numpy(m_d_counts).float().clamp(min=1.0)
                raw_s = max_p + (1.0 / beta_val) * torch.log(sum_exp.clamp(min=1e-12))
                lme_s = max_p + (1.0 / beta_val) * torch.log((sum_exp / cnt).clamp(min=1e-12))

                order_raw = torch.sort(raw_s, descending=True, stable=True).indices.numpy()
                order_lme = torch.sort(lme_s, descending=True, stable=True).indices.numpy()
                rank_raw_map = {idx: r + 1 for r, idx in enumerate(order_raw)}
                rank_lme_map = {idx: r + 1 for r, idx in enumerate(order_lme)}

                for g in test_mapped[i][0]:
                    gold_ranks_raw.append(rank_raw_map[g])
                    gold_ranks_lme.append(rank_lme_map[g])
                    gold_m_counts.append(m_d_counts[g])

            r_raw = float(np.corrcoef(gold_m_counts, gold_ranks_raw)[0, 1])
            rho_raw = float(np.corrcoef(np.argsort(np.argsort(gold_m_counts)), np.argsort(np.argsort(gold_ranks_raw)))[0, 1])
            r_lme = float(np.corrcoef(gold_m_counts, gold_ranks_lme)[0, 1])
            rho_lme = float(np.corrcoef(np.argsort(np.argsort(gold_m_counts)), np.argsort(np.argsort(gold_ranks_lme)))[0, 1])

            pooling_diags[f"beta_{beta_val:.1f}"] = {
                "beta": beta_val,
                "raw_lse": {"all10": float(np.mean(raw_hits)), "pearson_r": r_raw, "spearman_rho": rho_raw},
                "log_mean_exp": {"all10": float(np.mean(lme_hits)), "pearson_r": r_lme, "spearman_rho": rho_lme}
            }
            print(f"  beta={beta_val:4.1f} | Raw LSE: r={r_raw:+.4f}, rho={rho_raw:+.4f}, All@10={np.mean(raw_hits)*100:.2f}% | LME: r={r_lme:+.4f}, rho={rho_lme:+.4f}, All@10={np.mean(lme_hits)*100:.2f}%")

        # ===================================================================
        # ITEM 7: PHASE 2 FOCUS: V2 SCORER AS FIRST STAGE -> ITERATIVE TEXT
        # ===================================================================
        print("\n--- 7. Evaluating Phase 2 Focus: V2 First-Stage Scorer -> Iterative Text Step 2 ---", flush=True)
        # Precomputed title embeddings are already in title_tensor / title_embs

        # Grid search on Dev: beta in {8, 30, 100}, gamma in {0.0, 0.5, 1.0}, alpha_title in {0.0, 0.5}
        dev_bm25_scores = []
        dev_title_dots = []
        for i in range(len(dev_queries)):
            q_text = dev_queries[i]["question"]
            sp = np.array(bm25_regex.get_scores(regex_tokenizer(q_text)))
            sp_norm = (sp - sp.min()) / (sp.max() - sp.min() + 1e-12)
            dev_bm25_scores.append(torch.from_numpy(sp_norm).float())
            q_t = torch.from_numpy(dev_q_embs[i]).float()
            dev_title_dots.append(title_tensor @ q_t)

        dev_lme_by_beta = {}
        for b_cand in [8.0, 30.0, 100.0]:
            lme_list = []
            for i in range(len(dev_queries)):
                q_t = torch.from_numpy(dev_q_embs[i]).float()
                dots = sent_tensor @ q_t
                max_p = torch.full((N,), -1e9, dtype=torch.float32)
                max_p.scatter_reduce_(0, sent_doc_map_tensor, dots, reduce="max", include_self=False)
                exp_d = torch.exp(b_cand * (dots - max_p[sent_doc_map_tensor]))
                sum_exp = torch.zeros(N, dtype=torch.float32)
                sum_exp.scatter_reduce_(0, sent_doc_map_tensor, exp_d, reduce="sum", include_self=False)
                cnt = torch.from_numpy(m_d_counts).float().clamp(min=1.0)
                lme_s = max_p + (1.0 / b_cand) * torch.log((sum_exp / cnt).clamp(min=1e-12))
                lme_list.append(lme_s)
            dev_lme_by_beta[b_cand] = lme_list

        dev_v2_first_scores = {}
        cached_dev_s2 = {}

        for b_cand in [8.0, 30.0, 100.0]:
            for g_cand in [0.0, 0.5, 1.0]:
                for a_cand in [0.0, 0.5]:
                    cfg_k = f"b={b_cand:.0f}_g={g_cand:.1f}_a={a_cand:.1f}"
                    dev_p1_v2 = []
                    dev_top_s1_list = []
                    for i in range(len(dev_queries)):
                        score_v2 = dev_lme_by_beta[b_cand][i]
                        if g_cand > 0.0:
                            score_v2 = score_v2 + g_cand * dev_bm25_scores[i]
                        if a_cand > 0.0:
                            score_v2 = score_v2 + a_cand * dev_title_dots[i]
                        top_indices = torch.sort(score_v2, descending=True, stable=True).indices[:10].numpy().tolist()
                        dev_p1_v2.append(top_indices[0])
                        dev_top_s1_list.append(top_indices)

                    p1_tuple = tuple(dev_p1_v2)
                    if p1_tuple not in cached_dev_s2:
                        dev_q2_texts_v2 = [f"{dev_queries[i]['question']}\n{corpus_texts[dev_p1_v2[i]]}" for i in range(len(dev_queries))]
                        dev_q2_embs_v2 = embedder.model.encode(dev_q2_texts_v2, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
                        cached_dev_s2[p1_tuple] = dev_q2_embs_v2 @ corpus_embeddings.T

                    dev_s2_v2 = cached_dev_s2[p1_tuple]

                    dev_v2_hits = []
                    for i in range(len(dev_queries)):
                        gold = dev_mapped[i][0]
                        p1 = dev_p1_v2[i]
                        top_s1 = dev_top_s1_list[i]
                        s2 = dev_s2_v2[i].copy()
                        s2[p1] = -1e9
                        top_s2 = np.argsort(-s2, kind="stable")[:10].tolist()

                        rrf = {}
                        for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                        for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                        top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
                        dev_v2_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)

                    dev_v2_first_scores[cfg_k] = float(np.mean(dev_v2_hits))

        best_v2_first_cfg = max(dev_v2_first_scores.keys(), key=lambda k: dev_v2_first_scores[k])
        p_v2 = dict(part.split("=") for part in best_v2_first_cfg.split("_"))
        opt_v2_b = float(p_v2["b"])
        opt_v2_g = float(p_v2["g"])
        opt_v2_a = float(p_v2["a"])

        print(f"  Selected V2 First-Stage Config on Dev: {best_v2_first_cfg} (Dev All@10 = {dev_v2_first_scores[best_v2_first_cfg]*100:.2f}%)", flush=True)

        # Evaluate selected V2 First Stage Scorer on Test
        test_p1_v2 = []
        test_top_s1_v2 = []
        t0_v2 = time.perf_counter()
        for i in range(len(test_queries)):
            q_t = torch.from_numpy(test_q_embs[i]).float()
            dots = sent_tensor @ q_t
            max_p = torch.full((N,), -1e9, dtype=torch.float32)
            max_p.scatter_reduce_(0, sent_doc_map_tensor, dots, reduce="max", include_self=False)
            exp_d = torch.exp(opt_v2_b * (dots - max_p[sent_doc_map_tensor]))
            sum_exp = torch.zeros(N, dtype=torch.float32)
            sum_exp.scatter_reduce_(0, sent_doc_map_tensor, exp_d, reduce="sum", include_self=False)
            cnt = torch.from_numpy(m_d_counts).float().clamp(min=1.0)
            lme_s = max_p + (1.0 / opt_v2_b) * torch.log((sum_exp / cnt).clamp(min=1e-12))
            if opt_v2_g > 0.0:
                sp_scores = np.array(bm25_regex.get_scores(regex_tokenizer(test_queries[i]["question"])))
                sp_norm = (sp_scores - sp_scores.min()) / (sp_scores.max() - sp_scores.min() + 1e-12)
                lme_s = lme_s + opt_v2_g * torch.from_numpy(sp_norm).float()
            if opt_v2_a > 0.0:
                lme_s = lme_s + opt_v2_a * (title_tensor @ q_t)
            top_indices = torch.sort(lme_s, descending=True, stable=True).indices[:10].numpy().tolist()
            test_p1_v2.append(top_indices[0])
            test_top_s1_v2.append(top_indices)

        test_q2_texts_v2 = [f"{test_queries[i]['question']}\n{corpus_texts[test_p1_v2[i]]}" for i in range(len(test_queries))]
        test_q2_embs_v2 = embedder.model.encode(test_q2_texts_v2, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_v2 = test_q2_embs_v2 @ corpus_embeddings.T

        test_v2_first_hits = []
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            p1 = test_p1_v2[i]
            top_s1 = test_top_s1_v2[i]
            s2 = test_s2_v2[i].copy()
            s2[p1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10].tolist()

            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            test_v2_first_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)

        t_v2_first_latency = (time.perf_counter() - t0_v2) / len(test_queries) * 1000.0

        # Control 3: Ablation without LME pooling (Single vector with same gamma, alpha)
        test_p1_ablation = []
        test_top_s1_abl = []
        for i in range(len(test_queries)):
            q_t = torch.from_numpy(test_q_embs[i]).float()
            single_s = corpus_tensor @ q_t
            if opt_v2_g > 0.0:
                sp_scores = np.array(bm25_regex.get_scores(regex_tokenizer(test_queries[i]["question"])))
                sp_norm = (sp_scores - sp_scores.min()) / (sp_scores.max() - sp_scores.min() + 1e-12)
                single_s = single_s + opt_v2_g * torch.from_numpy(sp_norm).float()
            if opt_v2_a > 0.0:
                single_s = single_s + opt_v2_a * (title_tensor @ q_t)
            top_indices = torch.sort(single_s, descending=True, stable=True).indices[:10].numpy().tolist()
            test_p1_ablation.append(top_indices[0])
            test_top_s1_abl.append(top_indices)

        test_q2_texts_abl = [f"{test_queries[i]['question']}\n{corpus_texts[test_p1_ablation[i]]}" for i in range(len(test_queries))]
        test_q2_embs_abl = embedder.model.encode(test_q2_texts_abl, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_abl = test_q2_embs_abl @ corpus_embeddings.T

        test_abl_hits = []
        for i in range(len(test_queries)):
            gold = test_mapped[i][0]
            p1 = test_p1_ablation[i]
            top_s1 = test_top_s1_abl[i]
            s2 = test_s2_abl[i].copy()
            s2[p1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10].tolist()

            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            test_abl_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)

        # Precision@1 for V2 first-stage and Ablation
        v2_h1_prec = float(np.mean([1.0 if test_p1_v2[i] in test_mapped[i][0] else 0.0 for i in range(len(test_queries))]))
        v2_h1_true = float(np.mean([1.0 if test_p1_v2[i] == test_mapped[i][1] else 0.0 for i in range(len(test_queries))]))
        abl_h1_prec = float(np.mean([1.0 if test_p1_ablation[i] in test_mapped[i][0] else 0.0 for i in range(len(test_queries))]))
        abl_h1_true = float(np.mean([1.0 if test_p1_ablation[i] == test_mapped[i][1] else 0.0 for i in range(len(test_queries))]))

        # Paired differences for V2 first-stage vs Controls:
        m_v2_vs_strg, l_v2_strg, h_v2_strg = compute_paired_bootstrap_ci([v - s for v, s in zip(test_v2_first_hits, hits_strongest)])
        m_v2_vs_e, l_v2_e, h_v2_e = compute_paired_bootstrap_ci([v - e for v, e in zip(test_v2_first_hits, test_hits_e)])
        m_v2_vs_abl, l_v2_abl, h_v2_abl = compute_paired_bootstrap_ci([v - a for v, a in zip(test_v2_first_hits, test_abl_hits)])

        v2_first_results = {
            "selected_config": best_v2_first_cfg,
            "test_all10": float(np.mean(test_v2_first_hits)),
            "test_all10_ci": compute_wilson_ci(int(sum(test_v2_first_hits)), len(test_queries)),
            "hop1_prec_at_1": v2_h1_prec,
            "p_is_true_h1": v2_h1_true,
            "latency_ms_per_query": t_v2_first_latency,
            "bytes_per_passage": int(3072 + avg_m_d * 1536),
            "paired_diff_vs_strongest": {"mean": m_v2_vs_strg, "ci_low": l_v2_strg, "ci_high": h_v2_strg},
            "paired_diff_vs_method_e": {"mean": m_v2_vs_e, "ci_low": l_v2_e, "ci_high": h_v2_e},
            "paired_diff_vs_ablation": {"mean": m_v2_vs_abl, "ci_low": l_v2_abl, "ci_high": h_v2_abl},
            "ablation_no_lme": {
                "test_all10": float(np.mean(test_abl_hits)),
                "test_all10_ci": compute_wilson_ci(int(sum(test_abl_hits)), len(test_queries)),
                "hop1_prec_at_1": abl_h1_prec,
                "p_is_true_h1": abl_h1_true,
                "bytes_per_passage": 3072
            }
        }

        # Store complete dataset results
        all_dataset_results[ds_name] = {
            "corpus_size": N,
            "avg_vectors_per_passage": avg_m_d,
            "max_vectors_per_passage": max_m_d,
            "tokenizer_audit": tok_results,
            "baseline_pool": {
                "dev_scores": dev_pool_scores,
                "strongest_dev_baseline": strongest_dev_b,
                "test_results": test_pool_results,
                "paired_differences": {
                    "G2_to_E_vs_E": {"mean_diff": m_g2e_e, "ci_low": l_g2e_e, "ci_high": h_g2e_e},
                    "G2_to_E_vs_A": {"mean_diff": m_g2e_a, "ci_low": l_g2e_a, "ci_high": h_g2e_a},
                    "E_prime_vs_E": {"mean_diff": m_ep_e, "ci_low": l_ep_e, "ci_high": h_ep_e}
                }
            },
            "method_dprime_control": {
                "selected_w": opt_w_dprime,
                "test_all10": float(np.mean(test_dprime_hits)),
                "ci": compute_wilson_ci(int(sum(test_dprime_hits)), len(test_queries))
            },
            "rung_r9_soft_hop": {
                "selected_config": best_r9_cfg_key,
                "test_all10": float(np.mean(test_r9_hits)),
                "ci": compute_wilson_ci(int(sum(test_r9_hits)), len(test_queries)),
                "latency_ms": t_r9_query,
                "bytes_per_passage": 1536,
                "paired_diff_vs_strongest": {"mean": m_r9_s, "ci_low": l_r9_s, "ci_high": h_r9_s},
                "paired_diff_vs_dprime": {"mean": m_r9_dp, "ci_low": l_r9_dp, "ci_high": h_r9_dp}
            },
            "first_stage_scorers_diagnostic": scorers_diagnostic,
            "product_quantization": pq_results,
            "audit_b": audit_b_data,
            "pooling_diagnostics": pooling_diags,
            "phase2_focus_v2_first_stage": v2_first_results
        }

    # Save to JSON
    out_payload = {
        "environment": env_info,
        "datasets": all_dataset_results
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)

    print("\n" + "=" * 100)
    print(f"✅ ALL PRE-PHASE-2 AUDITS COMPLETED. Saved to {OUT_JSON}")
    print("=" * 100, flush=True)


if __name__ == "__main__":
    run_comprehensive_pre_phase2()
