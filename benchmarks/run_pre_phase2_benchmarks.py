"""
Pre-Phase-2 Comprehensive Benchmarking & Audits Runner.
Computes:
1. Audit B Minimum Slack and Passages with Negative Slack (per-passage m_d bound).
2. Baseline Pool (A, G2, E, E', G2->E) Test All@10 & Paired Diffs (95% CI, B=20,000).
3. Baseline E-beam (Iterative text top-k beam, k in {2, 3}) Dev Selection & Test Evaluation.
4. Rung R9 Soft-Hop Hopfield (beta in {4,8,16,32}, w in {1,4,16}, m in {3,5}) Dev Grid & Test.
5. Index Memory Footprint (Single, Single+Title, Multi-vec float32/float16/int8, PQ-48, PQ-96).
6. Pooling Length-Bias Diagnostic (Pearson r, Spearman rho between m_d and gold rank for beta in {1, 8, 64}).

Saves all reproducible numbers to results/pre_phase2_results.json.
"""

import sys
import os
import json
import time
import math
import hashlib
import platform
from pathlib import Path
from typing import Dict, List, Any, Tuple

import numpy as np
import scipy.stats as stats
import torch
import torch.nn.functional as F
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from core.memory.hopfield_v2 import HopfieldV2Backend
from benchmarks.run_phase0_replication import (
    load_hotpotqa_dataset,
    load_musique_dataset,
    load_2wikimultihop_dataset,
    compute_wilson_ci,
    compute_paired_bootstrap_ci
)

sys.stdout.reconfigure(encoding="utf-8")
CACHE_DIR = Path("data/embedding_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = Path("results/pre_phase2_results.json")
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)


def run_pre_phase2():
    print("=" * 80, flush=True)
    print("PRE-PHASE-2 AUDITS, BASELINES, E-BEAM, RUNG R9 & POOLING DIAGNOSTICS", flush=True)
    print("=" * 80, flush=True)

    device_str = "cpu"
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device_str)

    datasets_to_run = [
        ("HotpotQA (Distractor)", load_hotpotqa_dataset, "hotpotqa_distractor"),
        ("MuSiQue", load_musique_dataset, "musique"),
        ("2WikiMultiHopQA", load_2wikimultihop_dataset, "2wikimultihop")
    ]

    out_data: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "device": device_str,
            "embedder": "sentence-transformers/all-MiniLM-L6-v2"
        },
        "datasets": {}
    }

    for ds_name, load_fn, cache_tag in datasets_to_run:
        print(f"\n###########################################################################", flush=True)
        print(f"Dataset: {ds_name}", flush=True)
        print(f"###########################################################################", flush=True)

        corpus, queries = load_fn(num_total=500, seed=42)
        dev_queries = queries[:200]
        test_queries = queries[200:500]

        corpus_texts = [c["text"] for c in corpus]
        corpus_ids = [c["id"] for c in corpus]
        doc_id_to_idx = {c["id"]: i for i, c in enumerate(corpus)}

        # Load or compute passage embeddings
        p_cache = CACHE_DIR / f"multihop_{cache_tag}_corpus_{len(corpus)}.npy"
        if p_cache.exists():
            print(f"Loading cached passage embeddings from {p_cache}...", flush=True)
            corpus_embeddings = np.load(p_cache)
        else:
            print(f"Computing passage embeddings for {cache_tag}...", flush=True)
            corpus_embeddings = embedder.encode(
                corpus_texts, batch_size=128, show_progress_bar=False, normalize_embeddings=True
            )
            np.save(p_cache, corpus_embeddings)

        # Build BM25
        print("Building BM25 index...", flush=True)
        tokenized_corpus = [doc.lower().split() for doc in corpus_texts]
        bm25 = BM25Okapi(tokenized_corpus)

        # Dev and Test query embeddings
        print("Encoding dev and test queries...", flush=True)
        dev_q_embs = embedder.encode([q["question"] for q in dev_queries], normalize_embeddings=True)
        test_q_embs = embedder.encode([q["question"] for q in test_queries], normalize_embeddings=True)

        def map_gold(q_list):
            out = []
            for q in q_list:
                gold_idxs = [doc_id_to_idx[did] for did in q["gold_doc_ids"] if did in doc_id_to_idx]
                h1_idx = doc_id_to_idx.get(q.get("hop1_id"))
                h2_idx = doc_id_to_idx.get(q.get("hop2_id"))
                out.append((gold_idxs, h1_idx, h2_idx))
            return out

        dev_mapped = map_gold(dev_queries)
        test_mapped = map_gold(test_queries)

        dev_s1 = dev_q_embs @ corpus_embeddings.T
        test_s1 = test_q_embs @ corpus_embeddings.T

        # -------------------------------------------------------------------
        # Build Multi-Vector HopfieldV2 Backend (Sentences)
        # -------------------------------------------------------------------
        print("Building HopfieldV2Backend with sentence multi-vectors...", flush=True)
        metadata = [{"id": d["id"], "title": d.get("title", ""), "text": d["text"], "sentences": d.get("sentences", [])} for d in corpus]
        
        # Check if sentence embeddings are cached
        sent_cache = CACHE_DIR / f"multihop_{cache_tag}_sentences_{len(corpus)}.npz"
        v2_backend = HopfieldV2Backend(beta=5000.0, pooling="lse", embedder=embedder)
        if sent_cache.exists():
            print(f"Loading cached multi-vectors from {sent_cache}...", flush=True)
            cached_mv = np.load(sent_cache)
            mv_arr = cached_mv["multi_vectors"]
            doc_idx_arr = cached_mv["doc_indices"]
            title_embs_arr = cached_mv["title_embeddings"]
            
            v2_backend._passage_embeddings = torch.tensor(corpus_embeddings, dtype=torch.float32)
            v2_backend._multi_vectors = torch.tensor(mv_arr, dtype=torch.float32)
            v2_backend._doc_indices = torch.tensor(doc_idx_arr, dtype=torch.long)
            v2_backend._title_embeddings = torch.tensor(title_embs_arr, dtype=torch.float32)
            v2_backend._has_titles = True
            v2_backend._ids = corpus_ids
            v2_backend._id_to_idx = doc_id_to_idx
            v2_backend._corpus_texts = corpus_texts
            v2_backend._metadata = metadata
            v2_backend._bm25 = bm25
            
            counts = torch.zeros(len(corpus), dtype=torch.float32)
            counts.scatter_reduce_(0, v2_backend._doc_indices, torch.ones_like(v2_backend._doc_indices, dtype=torch.float32), reduce='sum', include_self=False)
            v2_backend._doc_vector_counts = counts
        else:
            print("Encoding sentence multi-vectors...", flush=True)
            v2_backend.add(corpus_texts, metadata)
            # Save to cache
            np.savez(
                sent_cache,
                multi_vectors=v2_backend._multi_vectors.cpu().numpy(),
                doc_indices=v2_backend._doc_indices.cpu().numpy(),
                title_embeddings=v2_backend._title_embeddings.cpu().numpy()
            )

        doc_vector_counts = v2_backend._doc_vector_counts.cpu().numpy()  # (N,)
        avg_m = float(np.mean(doc_vector_counts))
        print(f"Multi-vector total vectors: {len(v2_backend._doc_indices):,}, Average vectors/passage: {avg_m:.2f}")

        # ===================================================================
        # 1. Audit B Slack (per-passage m_d bound)
        # ===================================================================
        print("\n--- 1. Evaluating Audit B Minimum Slack ---", flush=True)
        beta_b = 5000.0
        min_slack = float("inf")
        neg_slack_count = 0
        max_error = 0.0
        max_bound = float(np.max(np.log(np.maximum(1, doc_vector_counts)) / beta_b))

        # Vectorized evaluation over test queries
        mv_tensor = v2_backend._multi_vectors  # (M, d)
        doc_indices_t = v2_backend._doc_indices  # (M,)
        m_d_tensor = torch.tensor(doc_vector_counts, dtype=torch.float64)
        N_docs = len(corpus)

        bound_per_doc = torch.log(torch.clamp(m_d_tensor, min=1.0)) / beta_b
        bound_per_doc[m_d_tensor <= 1] = 0.0

        for q_idx in range(len(test_queries)):
            q_t = torch.tensor(test_q_embs[q_idx], dtype=torch.float32).unsqueeze(-1)
            sims = (mv_tensor @ q_t).squeeze(-1).double()  # (M,)

            max_per_doc = torch.full((N_docs,), -1e9, dtype=torch.float64)
            max_per_doc.scatter_reduce_(0, doc_indices_t, sims, reduce='max', include_self=False)

            exp_diff = torch.exp(beta_b * (sims - max_per_doc[doc_indices_t]))
            sum_exp = torch.zeros(N_docs, dtype=torch.float64)
            sum_exp.scatter_reduce_(0, doc_indices_t, exp_diff, reduce='sum', include_self=False)
            lse_per_doc = max_per_doc + (1.0 / beta_b) * torch.log(torch.clamp(sum_exp, min=1e-12))

            err_per_doc = torch.abs(lse_per_doc - max_per_doc)
            err_per_doc[m_d_tensor <= 1] = 0.0

            slack_per_doc = bound_per_doc - err_per_doc

            min_q_slack = torch.min(slack_per_doc).item()
            if min_q_slack < min_slack:
                min_slack = min_q_slack
            max_q_err = torch.max(err_per_doc).item()
            if max_q_err > max_error:
                max_error = max_q_err
            neg_slack_count += int((slack_per_doc < -1e-12).sum().item())

        print(f"  Audit B: Min Slack = {min_slack:.6e} | Negative Slack Passages = {neg_slack_count} | Max Bound = {max_bound:.6e} | Max Error = {max_error:.6e}", flush=True)

        # ===================================================================
        # 2. Baseline Pool & Paired Differences
        # ===================================================================
        print("\n--- 2. Evaluating Baseline Pool (A, G2, E, E', G2->E, flush=True) ---")
        # Load test results from phase0_replication_results.json
        with open("results/phase0_replication_results.json", "r") as f:
            p0_data = json.load(f)
        ds_p0 = p0_data["datasets"][ds_name]
        p0_tests = ds_p0["test_results"]
        
        baseline_names = {
            "A": "Method A: FlatCosine",
            "G2": "Method G2: HybridRRF",
            "E": "Method E: Iterative Text Baseline",
            "E'": "Method E': Iterative Text (RRF k=60)",
            "G2->E": "Baseline G2->E: Hybrid first stage then iterative text (RRF)"
        }

        # Step 1 top-1 for G2
        def get_g2_top1(q_text, q_emb):
            dense_s = corpus_embeddings @ q_emb
            dense_order = np.argsort(-dense_s, kind="stable")
            dense_ranks = {idx: r + 1 for r, idx in enumerate(dense_order)}
            sparse_s = np.array(bm25.get_scores(q_text.lower().split()))
            sparse_order = np.argsort(-sparse_s, kind="stable")
            sparse_ranks = {idx: r + 1 for r, idx in enumerate(sparse_order)}
            rrf = {idx: (1.0 / (60.0 + dense_ranks[idx])) + (1.0 / (60.0 + sparse_ranks[idx])) for idx in range(len(corpus))}
            return sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[0], sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]

        # Precompute per-query hits for test queries to compute paired differences
        # Method A
        hits_a = []
        for i in range(len(test_queries)):
            gold = set(test_mapped[i][0])
            top10 = np.argsort(-test_s1[i], kind="stable")[:10].tolist()
            hits_a.append(1.0 if gold.issubset(set(top10)) else 0.0)

        # Method G2
        hits_g2 = []
        for i in range(len(test_queries)):
            gold = set(test_mapped[i][0])
            _, top10 = get_g2_top1(test_queries[i]["question"], test_q_embs[i])
            hits_g2.append(1.0 if gold.issubset(set(top10)) else 0.0)

        # Method E
        test_p1_dense = np.argmax(test_s1, axis=1)
        test_q2_texts_e = [f"{test_queries[i]['question']}\n{corpus_texts[test_p1_dense[i]]}" for i in range(len(test_queries))]
        test_q2_embs_e = embedder.encode(test_q2_texts_e, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_e = test_q2_embs_e @ corpus_embeddings.T
        hits_e = []
        for i in range(len(test_queries)):
            gold = set(test_mapped[i][0])
            s1 = test_s1[i]
            p1 = test_p1_dense[i]
            p1_score = float(s1[p1])
            s2_masked = test_s2_e[i].copy()
            s2_masked[p1] = -1e9
            comb = np.maximum(s1, s2_masked)
            comb[p1] = p1_score
            top10 = np.argsort(-comb, kind="stable")[:10].tolist()
            hits_e.append(1.0 if gold.issubset(set(top10)) else 0.0)

        # Method E'
        hits_eprime = []
        for i in range(len(test_queries)):
            gold = set(test_mapped[i][0])
            s1 = test_s1[i]
            p1 = test_p1_dense[i]
            top_s1 = np.argsort(-s1, kind="stable")[:10].tolist()
            s2_masked = test_s2_e[i].copy()
            s2_masked[p1] = -1e9
            top_s2 = np.argsort(-s2_masked, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_eprime.append(1.0 if gold.issubset(set(top10)) else 0.0)

        # Method G2->E
        test_g2_p1 = [get_g2_top1(q["question"], test_q_embs[i])[0] for i, q in enumerate(test_queries)]
        test_g2_texts = [f"{test_queries[i]['question']}\n{corpus_texts[test_g2_p1[i]]}" for i in range(len(test_queries))]
        test_q2_g2_embs = embedder.encode(test_g2_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_g2 = test_q2_g2_embs @ corpus_embeddings.T
        hits_g2_to_e = []
        for i in range(len(test_queries)):
            gold = set(test_mapped[i][0])
            p1_g2, top_s1_g2 = get_g2_top1(test_queries[i]["question"], test_q_embs[i])
            s2_masked = test_s2_g2[i].copy()
            s2_masked[p1_g2] = -1e9
            top_s2 = np.argsort(-s2_masked, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1_g2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_g2_to_e.append(1.0 if gold.issubset(set(top10)) else 0.0)

        # Paired differences:
        # G2->E vs E
        diff_g2e_vs_e = [g2e - e for g2e, e in zip(hits_g2_to_e, hits_e)]
        mean_d_g2e_e, low_g2e_e, high_g2e_e = compute_paired_bootstrap_ci(diff_g2e_vs_e)

        # G2->E vs A
        diff_g2e_vs_a = [g2e - a for g2e, a in zip(hits_g2_to_e, hits_a)]
        mean_d_g2e_a, low_g2e_a, high_g2e_a = compute_paired_bootstrap_ci(diff_g2e_vs_a)

        # E' vs E
        diff_eprime_vs_e = [ep - e for ep, e in zip(hits_eprime, hits_e)]
        mean_d_ep_e, low_ep_e, high_ep_e = compute_paired_bootstrap_ci(diff_eprime_vs_e)

        strongest_dev_b = ds_p0["strongest_dev_baseline"]
        print(f"  Strongest Non-Oracle Baseline (chosen on Dev): {strongest_dev_b}")
        print(f"  Paired Diffs (95% CI, B=20,000, flush=True):")
        print(f"    G2->E vs E : {mean_d_g2e_e*100:+.2f} pts [{low_g2e_e*100:+.2f}%, {high_g2e_e*100:+.2f}%]", flush=True)
        print(f"    G2->E vs A : {mean_d_g2e_a*100:+.2f} pts [{low_g2e_a*100:+.2f}%, {high_g2e_a*100:+.2f}%]", flush=True)
        print(f"    E' vs E    : {mean_d_ep_e*100:+.2f} pts [{low_ep_e*100:+.2f}%, {high_ep_e*100:+.2f}%]", flush=True)

        # ===================================================================
        # 3. Baseline E-beam (Iterative text top-k beam, k in {2, 3})
        # ===================================================================
        print("\n--- 3. Evaluating Baseline E-beam (k in {2, 3}, flush=True) ---")
        # Grid on dev
        dev_scores_ebeam = {}
        for k_beam in [2, 3]:
            # For each dev query, top-k candidates from step 1
            dev_ebeam_hits = []
            for i in range(len(dev_queries)):
                gold = set(dev_mapped[i][0])
                s1 = dev_s1[i]
                cand_k = np.argsort(-s1, kind="stable")[:k_beam].tolist()
                top_s1 = np.argsort(-s1, kind="stable")[:10].tolist()
                
                # Re-encode for each candidate
                aug_texts = [f"{dev_queries[i]['question']}\n{corpus_texts[cand_idx]}" for cand_idx in cand_k]
                q2_embs_k = embedder.encode(aug_texts, show_progress_bar=False, normalize_embeddings=True)
                s2_all = q2_embs_k @ corpus_embeddings.T  # (k_beam, N)
                
                rrf: Dict[int, float] = {}
                for r, idx in enumerate(top_s1):
                    rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                for beam_idx, cand_idx in enumerate(cand_k):
                    s2_m = s2_all[beam_idx].copy()
                    s2_m[cand_idx] = -1e9
                    top_s2 = np.argsort(-s2_m, kind="stable")[:10].tolist()
                    for r, idx in enumerate(top_s2):
                        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                
                top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
                dev_ebeam_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)
            
            dev_all10 = float(np.mean(dev_ebeam_hits))
            dev_scores_ebeam[k_beam] = dev_all10
            print(f"  Dev E-beam (k={k_beam}): All@10 = {dev_all10*100:.2f}%")

        best_k_ebeam = max(dev_scores_ebeam.keys(), key=lambda k: dev_scores_ebeam[k])
        print(f"  Selected E-beam k on Dev: k={best_k_ebeam} (Dev All@10 = {dev_scores_ebeam[best_k_ebeam]*100:.2f}%)")

        # Evaluate selected k_beam on test
        test_ebeam_hits = []
        t0 = time.perf_counter()
        for i in range(len(test_queries)):
            gold = set(test_mapped[i][0])
            s1 = test_s1[i]
            cand_k = np.argsort(-s1, kind="stable")[:best_k_ebeam].tolist()
            top_s1 = np.argsort(-s1, kind="stable")[:10].tolist()
            
            aug_texts = [f"{test_queries[i]['question']}\n{corpus_texts[cand_idx]}" for cand_idx in cand_k]
            q2_embs_k = embedder.encode(aug_texts, show_progress_bar=False, normalize_embeddings=True)
            s2_all = q2_embs_k @ corpus_embeddings.T
            
            rrf: Dict[int, float] = {}
            for r, idx in enumerate(top_s1):
                rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for beam_idx, cand_idx in enumerate(cand_k):
                s2_m = s2_all[beam_idx].copy()
                s2_m[cand_idx] = -1e9
                top_s2 = np.argsort(-s2_m, kind="stable")[:10].tolist()
                for r, idx in enumerate(top_s2):
                    rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            test_ebeam_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)
        ebeam_latency_total_s = time.perf_counter() - t0
        ebeam_latency_per_q_ms = (ebeam_latency_total_s / len(test_queries)) * 1000.0

        test_ebeam_all10 = float(np.mean(test_ebeam_hits))
        ci_ebeam_low, ci_ebeam_high = compute_wilson_ci(int(np.sum(test_ebeam_hits)), len(test_queries))
        print(f"  Test E-beam (k={best_k_ebeam}): All@10 = {test_ebeam_all10*100:.2f}% [{ci_ebeam_low*100:.2f}%, {ci_ebeam_high*100:.2f}%] | Latency: {ebeam_latency_per_q_ms:.1f} ms/q (device: CPU)")

        # Paired diff vs strongest dev baseline
        # hits for strongest dev baseline:
        if "Baseline G2->E" in strongest_dev_b:
            hits_strongest = hits_g2_to_e
        elif "Method E'" in strongest_dev_b:
            hits_strongest = hits_eprime
        elif "Method E:" in strongest_dev_b:
            hits_strongest = hits_e
        else:
            hits_strongest = hits_a

        diff_ebeam_vs_strongest = [eb - strg for eb, strg in zip(test_ebeam_hits, hits_strongest)]
        mean_d_eb, low_d_eb, high_d_eb = compute_paired_bootstrap_ci(diff_ebeam_vs_strongest)
        print(f"  E-beam vs Strongest Baseline: {mean_d_eb*100:+.2f} pts [{low_d_eb*100:+.2f}%, {high_d_eb*100:+.2f}%]", flush=True)

        # ===================================================================
        # 4. Rung R9 Soft-Hop Hopfield (beta in {4,8,16,32}, w in {1,4,16}, m in {3,5})
        # ===================================================================
        print("\n--- 4. Evaluating Rung R9 Soft-Hop Hopfield ---", flush=True)
        beta_grid = [4.0, 8.0, 16.0, 32.0]
        w_grid = [1.0, 4.0, 16.0]
        m_grid = [3, 5]

        def eval_r9_query(q_emb, s1_scores, beta, w, m):
            # Step 1 top-m
            top_m_idxs = np.argsort(-s1_scores, kind="stable")[:m].tolist()
            top_s1 = np.argsort(-s1_scores, kind="stable")[:10].tolist()
            
            # Restricted attention
            sub_dots = s1_scores[top_m_idxs]
            max_dot = np.max(sub_dots)
            exp_dots = np.exp(beta * (sub_dots - max_dot))
            attn = exp_dots / np.sum(exp_dots)
            
            # Mixed state z' = normalize(q + w * sum a_i x_i)
            u = np.sum(attn[:, np.newaxis] * corpus_embeddings[top_m_idxs], axis=0)
            z = q_emb + w * u
            norm_z = np.linalg.norm(z)
            if norm_z > 1e-8:
                z = z / norm_z
            
            # Step 2 with top-m masked
            s2 = corpus_embeddings @ z
            s2_masked = s2.copy()
            for idx in top_m_idxs:
                s2_masked[idx] = -1e9
            top_s2 = np.argsort(-s2_masked, kind="stable")[:10].tolist()
            
            # RRF fusion
            rrf: Dict[int, float] = {}
            for r, idx in enumerate(top_s1):
                rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2):
                rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            return sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]

        # Dev grid search (24 configurations)
        r9_dev_results = {}
        for beta in beta_grid:
            for w in w_grid:
                for m in m_grid:
                    cfg_key = f"beta={beta}_w={w}_m={m}"
                    dev_hits = []
                    for i in range(len(dev_queries)):
                        gold = set(dev_mapped[i][0])
                        top10 = eval_r9_query(dev_q_embs[i], dev_s1[i], beta, w, m)
                        dev_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)
                    r9_dev_results[cfg_key] = float(np.mean(dev_hits))

        best_r9_cfg = max(r9_dev_results.keys(), key=lambda k: r9_dev_results[k])
        best_r9_dev_score = r9_dev_results[best_r9_cfg]
        parts = {p.split("=")[0]: float(p.split("=")[1]) for p in best_r9_cfg.split("_")}
        opt_beta, opt_w, opt_m = parts["beta"], parts["w"], int(parts["m"])
        print(f"  Selected Rung R9 on Dev: {best_r9_cfg} | Dev All@10 = {best_r9_dev_score*100:.2f}% (24 configs tried)")

        # Evaluate selected R9 on test
        t0 = time.perf_counter()
        test_r9_hits = []
        for i in range(len(test_queries)):
            gold = set(test_mapped[i][0])
            top10 = eval_r9_query(test_q_embs[i], test_s1[i], opt_beta, opt_w, opt_m)
            test_r9_hits.append(1.0 if gold.issubset(set(top10)) else 0.0)
        r9_latency_total_s = time.perf_counter() - t0
        r9_latency_per_q_ms = (r9_latency_total_s / len(test_queries)) * 1000.0

        test_r9_all10 = float(np.mean(test_r9_hits))
        ci_r9_low, ci_r9_high = compute_wilson_ci(int(np.sum(test_r9_hits)), len(test_queries))
        print(f"  Test Rung R9 ({best_r9_cfg}): All@10 = {test_r9_all10*100:.2f}% [{ci_r9_low*100:.2f}%, {ci_r9_high*100:.2f}%] | Latency: {r9_latency_per_q_ms:.2f} ms/q (device: CPU)")

        # Paired differences for R9:
        # vs Strongest Non-Oracle Baseline
        diff_r9_vs_strongest = [r - s for r, s in zip(test_r9_hits, hits_strongest)]
        mean_d_r9_s, low_d_r9_s, high_d_r9_s = compute_paired_bootstrap_ci(diff_r9_vs_strongest)

        # vs Control 1: Method D' (hard argmax, from phase0 test)
        # Recompute test hits for D' to get exact per-query diff
        dprime_key = next(k for k in ds_p0["test_results"].keys() if k.startswith("Method D': Designed Multi-Hop Hopfield (RRF k=60)"))
        opt_w_dprime = ds_p0["test_results"][dprime_key].get("selected_w", 4.0)
        test_dprime_hits = []
        for i in range(len(test_queries)):
            gold = set(test_mapped[i][0])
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

        diff_r9_vs_dprime = [r - d for r, d in zip(test_r9_hits, test_dprime_hits)]
        mean_d_r9_dp, low_d_r9_dp, high_d_r9_dp = compute_paired_bootstrap_ci(diff_r9_vs_dprime)

        # vs Control 2: Baseline E-beam
        diff_r9_vs_ebeam = [r - eb for r, eb in zip(test_r9_hits, test_ebeam_hits)]
        mean_d_r9_eb, low_d_r9_eb, high_d_r9_eb = compute_paired_bootstrap_ci(diff_r9_vs_ebeam)

        print(f"  Rung R9 vs Strongest Baseline ({strongest_dev_b}): {mean_d_r9_s*100:+.2f} pts [{low_d_r9_s*100:+.2f}%, {high_d_r9_s*100:+.2f}%]")
        print(f"  Rung R9 vs Control 1 (Method D'):                 {mean_d_r9_dp*100:+.2f} pts [{low_d_r9_dp*100:+.2f}%, {high_d_r9_dp*100:+.2f}%]")
        print(f"  Rung R9 vs Control 2 (Baseline E-beam):           {mean_d_r9_eb*100:+.2f} pts [{low_d_r9_eb*100:+.2f}%, {high_d_r9_eb*100:+.2f}%]")

        # ===================================================================
        # 5. Index Footprint Calculations
        # ===================================================================
        print("\n--- 5. Evaluating Index Memory Footprint ---", flush=True)
        dim = 384
        single_vec_bytes = dim * 4  # 1536 B
        single_title_bytes = 2 * dim * 4  # 3072 B
        multi_f32_bytes = 3072 + avg_m * (1536 + 8)
        multi_f16_bytes = 1536 + avg_m * (768 + 8)
        multi_int8_bytes = 768 + avg_m * (384 + 8)
        pq_48_bytes = 48 * 2 + avg_m * (48 + 8)
        pq_96_bytes = 96 * 2 + avg_m * (96 + 8)

        footprint_table = {
            "Single Vector (float32)": single_vec_bytes,
            "Single Vector + Title (float32)": single_title_bytes,
            "Multi-Vector (float32)": multi_f32_bytes,
            "Multi-Vector (float16)": multi_f16_bytes,
            "Multi-Vector (int8)": multi_int8_bytes,
            "Product Quantization (PQ-48)": pq_48_bytes,
            "Product Quantization (PQ-96)": pq_96_bytes
        }

        # ===================================================================
        # 6. Pooling Length-Bias Diagnostic
        # ===================================================================
        print("\n--- 6. Evaluating Pooling Length-Bias Diagnostic (beta in {1, 8, 64}, flush=True) ---")
        pooling_betas = [1.0, 8.0, 64.0]
        pooling_diagnostics = {}

        for p_beta in pooling_betas:
            # A. Raw LSE
            v2_raw = HopfieldV2Backend(beta=p_beta, pooling="lse", length_normalized=False)
            v2_raw._passage_embeddings = v2_backend._passage_embeddings
            v2_raw._multi_vectors = v2_backend._multi_vectors
            v2_raw._doc_indices = v2_backend._doc_indices
            v2_raw._doc_vector_counts = v2_backend._doc_vector_counts
            v2_raw._ids = v2_backend._ids
            v2_raw._id_to_idx = v2_backend._id_to_idx
            v2_raw._metadata = v2_backend._metadata
            v2_raw._corpus_texts = v2_backend._corpus_texts

            # B. Log-Mean-Exp
            v2_lme = HopfieldV2Backend(beta=p_beta, pooling="lse", length_normalized=True)
            v2_lme._passage_embeddings = v2_backend._passage_embeddings
            v2_lme._multi_vectors = v2_backend._multi_vectors
            v2_lme._doc_indices = v2_backend._doc_indices
            v2_lme._doc_vector_counts = v2_backend._doc_vector_counts
            v2_lme._ids = v2_backend._ids
            v2_lme._id_to_idx = v2_backend._id_to_idx
            v2_lme._metadata = v2_backend._metadata
            v2_lme._corpus_texts = v2_backend._corpus_texts

            raw_lengths, raw_ranks, raw_all10_hits = [], [], []
            lme_lengths, lme_ranks, lme_all10_hits = [], [], []

            for i in range(len(test_queries)):
                q_vec = test_q_embs[i]
                gold_idxs = test_mapped[i][0]
                gold_set = set(gold_idxs)

                # Raw LSE full scoring
                # Scores for all documents
                s_multi = v2_raw._multi_vectors @ torch.tensor(q_vec, dtype=torch.float32).unsqueeze(-1)
                s_multi = s_multi.squeeze(-1)
                
                # Raw LSE pooling per document
                beta_t = v2_raw.beta
                max_per_doc = torch.full((len(corpus),), -1e9, dtype=torch.float32)
                max_per_doc.scatter_reduce_(0, v2_raw._doc_indices, s_multi, reduce='max', include_self=False)
                max_per_vector = max_per_doc[v2_raw._doc_indices]
                exp_diff = torch.exp(beta_t * (s_multi - max_per_vector))
                sum_exp = torch.zeros(len(corpus), dtype=torch.float32)
                sum_exp.scatter_reduce_(0, v2_raw._doc_indices, exp_diff, reduce='sum', include_self=False)
                
                scores_raw = max_per_doc + (1.0 / beta_t) * torch.log(torch.clamp(sum_exp, min=1e-12))
                ranks_raw = torch.sort(scores_raw, descending=True, stable=True).indices.cpu().numpy().tolist()
                rank_map_raw = {doc_idx: r + 1 for r, doc_idx in enumerate(ranks_raw)}
                top10_raw = ranks_raw[:10]
                raw_all10_hits.append(1.0 if gold_set.issubset(set(top10_raw)) else 0.0)

                for g in gold_idxs:
                    raw_lengths.append(int(doc_vector_counts[g]))
                    raw_ranks.append(rank_map_raw[g])

                # Log-Mean-Exp pooling per document
                scores_lme = scores_raw - (1.0 / beta_t) * torch.log(torch.clamp(v2_raw._doc_vector_counts, min=1.0))
                ranks_lme = torch.sort(scores_lme, descending=True, stable=True).indices.cpu().numpy().tolist()
                rank_map_lme = {doc_idx: r + 1 for r, doc_idx in enumerate(ranks_lme)}
                top10_lme = ranks_lme[:10]
                lme_all10_hits.append(1.0 if gold_set.issubset(set(top10_lme)) else 0.0)

                for g in gold_idxs:
                    lme_lengths.append(int(doc_vector_counts[g]))
                    lme_ranks.append(rank_map_lme[g])

            r_raw, _ = stats.pearsonr(raw_lengths, raw_ranks)
            rho_raw, _ = stats.spearmanr(raw_lengths, raw_ranks)
            acc_raw = float(np.mean(raw_all10_hits))

            r_lme, _ = stats.pearsonr(lme_lengths, lme_ranks)
            rho_lme, _ = stats.spearmanr(lme_lengths, lme_ranks)
            acc_lme = float(np.mean(lme_all10_hits))

            pooling_diagnostics[f"beta_{p_beta}"] = {
                "beta": p_beta,
                "raw_lse": {
                    "pearson_r": float(r_raw),
                    "spearman_rho": float(rho_raw),
                    "test_all_in_10": acc_raw
                },
                "log_mean_exp": {
                    "pearson_r": float(r_lme),
                    "spearman_rho": float(rho_lme),
                    "test_all_in_10": acc_lme
                }
            }
            print(f"  beta={p_beta:4.1f} | Raw LSE: r={r_raw:+.4f}, rho={rho_raw:+.4f}, All@10={acc_raw*100:.2f}% | Log-Mean-Exp: r={r_lme:+.4f}, rho={rho_lme:+.4f}, All@10={acc_lme*100:.2f}%", flush=True)

        # Compile dataset output
        out_data["datasets"][ds_name] = {
            "corpus_size": len(corpus),
            "avg_vectors_per_passage": avg_m,
            "audit_b": {
                "beta": beta_b,
                "min_slack": min_slack,
                "negative_slack_passages": neg_slack_count,
                "max_bound": max_bound,
                "max_error": max_error
            },
            "baseline_pool": {
                "strongest_dev_baseline": strongest_dev_b,
                "test_results": {
                    "Method A": p0_tests["Method A: FlatCosine"]["all_in_10"],
                    "Method G2": p0_tests["Method G2: HybridRRF"]["all_in_10"],
                    "Method E": p0_tests["Method E: Iterative Text Baseline"]["all_in_10"],
                    "Method E'": p0_tests["Method E': Iterative Text (RRF k=60)"]["all_in_10"],
                    "Baseline G2->E": p0_tests["Baseline G2->E: Hybrid first stage then iterative text (RRF)"]["all_in_10"]
                },
                "paired_differences": {
                    "G2_to_E_vs_E": {
                        "mean_diff": mean_d_g2e_e,
                        "ci_low": low_g2e_e,
                        "ci_high": high_g2e_e
                    },
                    "G2_to_E_vs_A": {
                        "mean_diff": mean_d_g2e_a,
                        "ci_low": low_g2e_a,
                        "ci_high": high_g2e_a
                    },
                    "E_prime_vs_E": {
                        "mean_diff": mean_d_ep_e,
                        "ci_low": low_ep_e,
                        "ci_high": high_ep_e
                    }
                }
            },
            "baseline_ebeam": {
                "dev_grid_scores": dev_scores_ebeam,
                "selected_k": best_k_ebeam,
                "test_all_in_10": test_ebeam_all10,
                "ci_low": ci_ebeam_low,
                "ci_high": ci_ebeam_high,
                "latency_per_query_ms": ebeam_latency_per_q_ms,
                "device": "CPU",
                "bytes_per_passage": 1536,
                "paired_diff_vs_strongest": {
                    "mean_diff": mean_d_eb,
                    "ci_low": low_d_eb,
                    "ci_high": high_d_eb
                }
            },
            "rung_r9_soft_hop": {
                "dev_grid_scores": r9_dev_results,
                "selected_config": best_r9_cfg,
                "selected_beta": opt_beta,
                "selected_w": opt_w,
                "selected_m": opt_m,
                "test_all_in_10": test_r9_all10,
                "ci_low": ci_r9_low,
                "ci_high": ci_r9_high,
                "latency_per_query_ms": r9_latency_per_q_ms,
                "device": "CPU",
                "bytes_per_passage": 1536,
                "paired_diff_vs_strongest": {
                    "mean_diff": mean_d_r9_s,
                    "ci_low": low_d_r9_s,
                    "ci_high": high_d_r9_s
                },
                "paired_diff_vs_dprime_control": {
                    "mean_diff": mean_d_r9_dp,
                    "ci_low": low_d_r9_dp,
                    "ci_high": high_d_r9_dp
                },
                "paired_diff_vs_ebeam_control": {
                    "mean_diff": mean_d_r9_eb,
                    "ci_low": low_d_r9_eb,
                    "ci_high": high_d_r9_eb
                }
            },
            "memory_footprint": footprint_table,
            "pooling_diagnostics": pooling_diagnostics
        }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)

    print("\n" + "=" * 80, flush=True)
    print(f"Pre-Phase-2 Benchmarks & Audits Completed. Saved to: {RESULTS_PATH}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    run_pre_phase2()
