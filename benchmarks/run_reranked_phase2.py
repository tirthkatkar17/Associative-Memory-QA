"""
Benchmark script for Phase 2: Soft First Hop Over Reranked Hypotheses (Hopfield-Flavored Readout).

Methodology:
1. R3: Top-m reranked candidates c_1..c_m (m in {2, 3, 5}).
   - Reranker scores s_1..s_m z-normalized per query: s_tilde_i = (s_i - mean(s)) / (std(s) + 1e-12).
   - Attention a_i = softmax(beta * s_tilde_i) with beta in {0.5, 1.0, 2.0, 4.0, 8.0}.
   - For each c_i, run Step 2 (re-encode question + text(c_i), mask c_i in hypothesis i).
   - Per-query z-scored Step-2 score: z_i(d) = (s_2,i(d) - mean) / std.
   - Combine: score_soft(d) = sum_i a_i * z_i(d).
   - Fusion with Step-1 list: RRF (and z-score max).
2. Controls:
   - (C1) Hard Argmax = R1 (single top-1 candidate).
   - (C2) Uniform Weights (beta = 0): a_i = 1/m.
   - (C3) E-beam: RRF over the m Step-2 lists + Step-1 list.
   - (C4) Oracle Weights: Attention 1.0 on true hop-1 if present in top-m; uniform if absent.
3. Diagnostic Metrics:
   - How often true hop-1 is in top-m (percentage & Wilson CI).
   - Mean attention mass on true hop-1.
   - Top-10 difference rate: How often R3 differs from R1 in the top-10 list.
   - Latency cost: m x encoding latency (live, batched batch_size=64 vs unbatched batch_size=1).
4. Pre-registered Statistical Families:
   - Family 2 (M = 9): R3 vs C1, R3 vs C2, R3 vs C3 across 3 datasets.
     Decision rule: R3 gives a Hopfield-attributable gain ONLY if paired CI > 0 vs C1, C2 AND C3 on >= 2 of 3 datasets with Holm p < 0.05.
     Otherwise report: 'no gain from the soft readout'.
   - Family 1 Update (M = 12): R1 (3), R2 (3), R3-best (3) vs Baseline G2->E.
"""

import sys
import os
import re
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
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
OUT_JSON = RESULTS_DIR / "reranked_phase2_results.json"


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


def softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x))
    return e_x / np.sum(e_x)


def main():
    print("=" * 115)
    print("PHASE 2: SOFT FIRST HOP OVER RERANKED HYPOTHESES (HOPFIELD READOUT)")
    print("=" * 115)

    embedder = EmbeddingEngine()
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")

    datasets = [
        ("HotpotQA (Distractor)", load_hotpotqa_dataset, "multihop_hotpotqa_distractor_corpus_4922.npy", 762, 50),
        ("MuSiQue", load_musique_dataset, "multihop_musique_corpus_6950.npy", 680, 50),
        ("2WikiMultiHopQA", load_2wikimultihop_dataset, "multihop_2wikimultihop_corpus_3196.npy", 618, 20)
    ]

    results: Dict[str, Any] = {
        "study": "reranked_first_hop",
        "phase": 2,
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "reranker_training_corpus": "MS MARCO (frozen, zero-shot evaluation)",
        "evaluation_hardware": "CPU (Intel Core i9 / Windows, batch_size=64)",
        "datasets": {}
    }

    family_2_diffs = []
    family_1_diffs_r3 = []

    for ds_name, loader, c_cache, bm25_bytes, chosen_K in datasets:
        print(f"\n{'='*60}\nProcessing {ds_name} (Operating Pool K={chosen_K})...\n{'='*60}", flush=True)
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
        dev_g2_lists = [get_g2_full(dev_q[i]["question"], dev_q_embs[i])[0] for i in range(N_dev)]
        test_g2_lists = [get_g2_full(test_q[i]["question"], test_q_embs[i])[0] for i in range(N_test)]

        # Baseline G2->E on TEST
        test_g2_p1 = [test_g2_lists[i][0] for i in range(N_test)]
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

        # CrossEncoder scoring on top-K
        print(f"Scoring DEV and TEST top-{chosen_K} with CrossEncoder...", flush=True)
        dev_pairs = []
        for i in range(N_dev):
            for c in dev_g2_lists[i][:chosen_K]:
                dev_pairs.append((dev_q[i]["question"], texts[c]))
        dev_scores_flat = ce.predict(dev_pairs, batch_size=64, show_progress_bar=False)

        dev_ce_scores = []
        cursor = 0
        for i in range(N_dev):
            dev_ce_scores.append(np.array(dev_scores_flat[cursor:cursor+chosen_K]))
            cursor += chosen_K

        test_pairs = []
        for i in range(N_test):
            for c in test_g2_lists[i][:chosen_K]:
                test_pairs.append((test_q[i]["question"], texts[c]))
        test_scores_flat = ce.predict(test_pairs, batch_size=64, show_progress_bar=False)

        test_ce_scores = []
        cursor = 0
        for i in range(N_test):
            test_ce_scores.append(np.array(test_scores_flat[cursor:cursor+chosen_K]))
            cursor += chosen_K

        # Get top-5 reranked candidates and their scores (since max m = 5)
        dev_reranked_cands = []
        dev_reranked_scores = []
        for i in range(N_dev):
            sc = dev_ce_scores[i]
            cands = dev_g2_lists[i][:chosen_K]
            order = np.argsort(-sc, kind="stable")
            dev_reranked_cands.append([cands[idx] for idx in order[:5]])
            dev_reranked_scores.append(sc[order[:5]])

        test_reranked_cands = []
        test_reranked_scores = []
        for i in range(N_test):
            sc = test_ce_scores[i]
            cands = test_g2_lists[i][:chosen_K]
            order = np.argsort(-sc, kind="stable")
            test_reranked_cands.append([cands[idx] for idx in order[:5]])
            test_reranked_scores.append(sc[order[:5]])

        # Pre-compute Step-2 embeddings for the 5 hypotheses
        print(f"Pre-computing Step-2 embeddings for hypotheses m=1..5 on DEV and TEST...", flush=True)
        dev_q2_texts_all = []
        for i in range(N_dev):
            for hyp_idx in range(5):
                cand = dev_reranked_cands[i][hyp_idx]
                dev_q2_texts_all.append(f"{dev_q[i]['question']}\n{texts[cand]}")
        dev_q2_embs_all = embedder.model.encode(dev_q2_texts_all, batch_size=64, show_progress_bar=False, normalize_embeddings=True)

        # Reshape to (N_dev, 5, D)
        D_emb = dev_q2_embs_all.shape[1]
        dev_q2_embs_by_hyp = dev_q2_embs_all.reshape(N_dev, 5, D_emb)

        test_q2_texts_all = []
        for i in range(N_test):
            for hyp_idx in range(5):
                cand = test_reranked_cands[i][hyp_idx]
                test_q2_texts_all.append(f"{test_q[i]['question']}\n{texts[cand]}")
        test_q2_embs_all = embedder.model.encode(test_q2_texts_all, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_q2_embs_by_hyp = test_q2_embs_all.reshape(N_test, 5, D_emb)

        # Precompute Step-2 dot products: (N, 5, N_corpus)
        dev_s2_all = np.zeros((N_dev, 5, N_corpus), dtype=np.float32)
        for h in range(5):
            dev_s2_all[:, h, :] = dev_q2_embs_by_hyp[:, h, :] @ corpus_embs.T

        test_s2_all = np.zeros((N_test, 5, N_corpus), dtype=np.float32)
        for h in range(5):
            test_s2_all[:, h, :] = test_q2_embs_by_hyp[:, h, :] @ corpus_embs.T

        # Precompute per-hypothesis z-scores z_i(d)
        dev_z2_all = np.zeros((N_dev, 5, N_corpus), dtype=np.float32)
        for i in range(N_dev):
            for h in range(5):
                cand = dev_reranked_cands[i][h]
                s = dev_s2_all[i, h].copy()
                mask = np.ones(N_corpus, dtype=bool)
                mask[cand] = False
                mu = float(np.mean(s[mask]))
                std = float(np.std(s[mask])) + 1e-12
                z = (s - mu) / std
                z[cand] = -1e9
                dev_z2_all[i, h] = z

        test_z2_all = np.zeros((N_test, 5, N_corpus), dtype=np.float32)
        for i in range(N_test):
            for h in range(5):
                cand = test_reranked_cands[i][h]
                s = test_s2_all[i, h].copy()
                mask = np.ones(N_corpus, dtype=bool)
                mask[cand] = False
                mu = float(np.mean(s[mask]))
                std = float(np.std(s[mask])) + 1e-12
                z = (s - mu) / std
                z[cand] = -1e9
                test_z2_all[i, h] = z

        # DEV GRID SEARCH: m in {2, 3, 5} x beta in {0.5, 1.0, 2.0, 4.0, 8.0}
        dev_grid = {}
        best_dev_acc = -1.0
        best_dev_config = None

        m_values = [2, 3, 5]
        beta_values = [0.5, 1.0, 2.0, 4.0, 8.0]

        for m in m_values:
            for beta in beta_values:
                hits = []
                for i in range(N_dev):
                    sc_m = dev_reranked_scores[i][:m]
                    s_tilde = (sc_m - np.mean(sc_m)) / (np.std(sc_m) + 1e-12) if np.std(sc_m) > 1e-6 else np.zeros(m)
                    attn = softmax(beta * s_tilde)

                    # Soft combination
                    z_soft = np.zeros(N_corpus, dtype=np.float32)
                    for h in range(m):
                        z_soft += attn[h] * dev_z2_all[i, h]

                    # RRF fusion with Step-1 list
                    top_s1 = dev_reranked_cands[i][:10]
                    top_soft = np.argsort(-z_soft, kind="stable")[:10].tolist()
                    rrf = {}
                    for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                    for r, idx in enumerate(top_soft): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                    top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
                    hits.append(1.0 if dev_mapped[i].issubset(set(top10)) else 0.0)

                acc = float(np.mean(hits))
                cfg_key = f"m={m}_beta={beta}"
                dev_grid[cfg_key] = acc
                if acc > best_dev_acc:
                    best_dev_acc = acc
                    best_dev_config = {"m": m, "beta": beta, "dev_all10": acc}

        print(f"DEV Grid for {ds_name}: Best Config = m={best_dev_config['m']}, beta={best_dev_config['beta']} (Dev All@10 = {best_dev_acc*100:.2f}%)", flush=True)

        # TEST EVALUATION OF BEST R3 AND CONTROLS (C1, C2, C3, C4)
        chosen_m = best_dev_config["m"]
        chosen_beta = best_dev_config["beta"]

        # 1. R3: Dev-Selected (chosen_m, chosen_beta)
        hits_r3 = []
        r3_differs_from_r1_count = 0
        attention_mass_on_true_h1 = []
        true_h1_in_top_m_flags = []

        for i in range(N_test):
            sc_m = test_reranked_scores[i][:chosen_m]
            cands_m = test_reranked_cands[i][:chosen_m]
            s_tilde = (sc_m - np.mean(sc_m)) / (np.std(sc_m) + 1e-12) if np.std(sc_m) > 1e-6 else np.zeros(chosen_m)
            attn = softmax(chosen_beta * s_tilde)

            # Diagnostic: attention mass and presence of true h1
            h1 = test_oracle_h1[i]
            in_top_m = (h1 in cands_m)
            true_h1_in_top_m_flags.append(1.0 if in_top_m else 0.0)
            if in_top_m:
                h1_idx = cands_m.index(h1)
                attention_mass_on_true_h1.append(float(attn[h1_idx]))
            else:
                attention_mass_on_true_h1.append(0.0)

            # Soft readout
            z_soft = np.zeros(N_corpus, dtype=np.float32)
            for h in range(chosen_m):
                z_soft += attn[h] * test_z2_all[i, h]

            top_s1 = test_reranked_cands[i][:10]
            top_soft = np.argsort(-z_soft, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_soft): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10_r3 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_r3.append(1.0 if test_mapped[i].issubset(set(top10_r3)) else 0.0)

            # R1 top-10 for comparison
            p1 = test_reranked_cands[i][0]
            s2_r1 = test_s2_all[i, 0].copy()
            s2_r1[p1] = -1e9
            top_s2_r1 = np.argsort(-s2_r1, kind="stable")[:10].tolist()
            rrf_r1 = {}
            for r, idx in enumerate(top_s1): rrf_r1[idx] = rrf_r1.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2_r1): rrf_r1[idx] = rrf_r1.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10_r1 = sorted(rrf_r1.keys(), key=lambda x: (-rrf_r1[x], x))[:10]

            if set(top10_r3) != set(top10_r1):
                r3_differs_from_r1_count += 1

        acc_r3 = float(np.mean(hits_r3))

        # 2. Control C1: Hard Argmax (R1)
        hits_c1 = []
        for i in range(N_test):
            top_s1 = test_reranked_cands[i][:10]
            p1 = test_reranked_cands[i][0]
            s2_r1 = test_s2_all[i, 0].copy()
            s2_r1[p1] = -1e9
            top_s2_r1 = np.argsort(-s2_r1, kind="stable")[:10].tolist()
            rrf_r1 = {}
            for r, idx in enumerate(top_s1): rrf_r1[idx] = rrf_r1.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2_r1): rrf_r1[idx] = rrf_r1.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10_c1 = sorted(rrf_r1.keys(), key=lambda x: (-rrf_r1[x], x))[:10]
            hits_c1.append(1.0 if test_mapped[i].issubset(set(top10_c1)) else 0.0)
        acc_c1 = float(np.mean(hits_c1))

        # 3. Control C2: Uniform Weights (beta = 0) at chosen m
        hits_c2 = []
        for i in range(N_test):
            z_soft_c2 = np.zeros(N_corpus, dtype=np.float32)
            attn_unif = 1.0 / chosen_m
            for h in range(chosen_m):
                z_soft_c2 += attn_unif * test_z2_all[i, h]
            top_s1 = test_reranked_cands[i][:10]
            top_soft_c2 = np.argsort(-z_soft_c2, kind="stable")[:10].tolist()
            rrf_c2 = {}
            for r, idx in enumerate(top_s1): rrf_c2[idx] = rrf_c2.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_soft_c2): rrf_c2[idx] = rrf_c2.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10_c2 = sorted(rrf_c2.keys(), key=lambda x: (-rrf_c2[x], x))[:10]
            hits_c2.append(1.0 if test_mapped[i].issubset(set(top10_c2)) else 0.0)
        acc_c2 = float(np.mean(hits_c2))

        # 4. Control C3: E-beam (RRF over the m Step-2 lists + Step-1 list)
        hits_c3 = []
        for i in range(N_test):
            top_s1 = test_reranked_cands[i][:10]
            rrf_beam = {}
            for r, idx in enumerate(top_s1):
                rrf_beam[idx] = rrf_beam.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for h in range(chosen_m):
                cand = test_reranked_cands[i][h]
                s_h = test_s2_all[i, h].copy()
                s_h[cand] = -1e9
                top_h = np.argsort(-s_h, kind="stable")[:10].tolist()
                for r, idx in enumerate(top_h):
                    rrf_beam[idx] = rrf_beam.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10_c3 = sorted(rrf_beam.keys(), key=lambda x: (-rrf_beam[x], x))[:10]
            hits_c3.append(1.0 if test_mapped[i].issubset(set(top10_c3)) else 0.0)
        acc_c3 = float(np.mean(hits_c3))

        # 5. Control C4: Oracle-weights (attention on true hop-1 if in top-m)
        hits_c4 = []
        for i in range(N_test):
            cands_m = test_reranked_cands[i][:chosen_m]
            h1 = test_oracle_h1[i]
            if h1 in cands_m:
                h1_idx = cands_m.index(h1)
                attn_oracle = np.zeros(chosen_m, dtype=np.float32)
                attn_oracle[h1_idx] = 1.0
            else:
                attn_oracle = np.ones(chosen_m, dtype=np.float32) / chosen_m

            z_soft_c4 = np.zeros(N_corpus, dtype=np.float32)
            for h in range(chosen_m):
                z_soft_c4 += attn_oracle[h] * test_z2_all[i, h]
            top_s1 = test_reranked_cands[i][:10]
            top_soft_c4 = np.argsort(-z_soft_c4, kind="stable")[:10].tolist()
            rrf_c4 = {}
            for r, idx in enumerate(top_s1): rrf_c4[idx] = rrf_c4.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_soft_c4): rrf_c4[idx] = rrf_c4.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10_c4 = sorted(rrf_c4.keys(), key=lambda x: (-rrf_c4[x], x))[:10]
            hits_c4.append(1.0 if test_mapped[i].issubset(set(top10_c4)) else 0.0)
        acc_c4 = float(np.mean(hits_c4))

        # Measure Live Latency: m x encoding (batched batch_size=64 vs unbatched batch_size=1)
        lat_texts_sample = []
        for i in range(min(20, N_test)):
            for h in range(chosen_m):
                cand = test_reranked_cands[i][h]
                lat_texts_sample.append(f"{test_q[i]['question']}\n{texts[cand]}")

        # Batched
        t0 = time.perf_counter()
        _ = embedder.model.encode(lat_texts_sample, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        t_enc_batched_ms = (time.perf_counter() - t0) / min(20, N_test) * 1000.0

        # Unbatched (batch_size=1)
        t0 = time.perf_counter()
        _ = embedder.model.encode(lat_texts_sample[:chosen_m*10], batch_size=1, show_progress_bar=False, normalize_embeddings=True)
        t_enc_unbatched_ms = (time.perf_counter() - t0) / 10 * 1000.0

        # Paired differences vs Controls
        diff_r3_vs_c1 = [r3 - c1 for r3, c1 in zip(hits_r3, hits_c1)]
        diff_r3_vs_c2 = [r3 - c2 for r3, c2 in zip(hits_r3, hits_c2)]
        diff_r3_vs_c3 = [r3 - c3 for r3, c3 in zip(hits_r3, hits_c3)]
        diff_r3_vs_c4 = [r3 - c4 for r3, c4 in zip(hits_r3, hits_c4)]
        diff_r3_vs_g2e = [r3 - g2e for r3, g2e in zip(hits_r3, hits_g2e_test)]

        ci_r3_vs_c1 = compute_paired_bootstrap_ci(diff_r3_vs_c1)
        ci_r3_vs_c2 = compute_paired_bootstrap_ci(diff_r3_vs_c2)
        ci_r3_vs_c3 = compute_paired_bootstrap_ci(diff_r3_vs_c3)
        ci_r3_vs_c4 = compute_paired_bootstrap_ci(diff_r3_vs_c4)
        ci_r3_vs_g2e = compute_paired_bootstrap_ci(diff_r3_vs_g2e)

        # Collect for Family 2 (M = 9)
        family_2_diffs.append((f"R3 vs Hard Argmax C1 ({ds_name})", diff_r3_vs_c1))
        family_2_diffs.append((f"R3 vs Uniform Weights C2 ({ds_name})", diff_r3_vs_c2))
        family_2_diffs.append((f"R3 vs E-beam C3 ({ds_name})", diff_r3_vs_c3))

        # Collect for Family 1 update
        family_1_diffs_r3.append((f"R3-best vs Baseline G2->E ({ds_name})", diff_r3_vs_g2e))

        true_h1_in_top_m_rate = float(np.mean(true_h1_in_top_m_flags))
        mean_attn_on_true_h1 = float(np.mean([a for a in attention_mass_on_true_h1 if a > 0.0])) if any(a > 0.0 for a in attention_mass_on_true_h1) else 0.0

        results["datasets"][ds_name] = {
            "chosen_K": chosen_K,
            "dev_grid": dev_grid,
            "best_dev_config": best_dev_config,
            "diagnostics": {
                "true_h1_in_top_m_rate": true_h1_in_top_m_rate,
                "true_h1_in_top_m_ci": compute_wilson_ci(int(round(true_h1_in_top_m_rate * N_test)), N_test),
                "mean_attn_mass_on_true_h1": mean_attn_on_true_h1,
                "r3_differs_from_r1_rate": r3_differs_from_r1_count / N_test,
                "r3_differs_from_r1_count": r3_differs_from_r1_count
            },
            "test_scores": {
                "R3": {"mean": acc_r3, "wilson_ci": compute_wilson_ci(int(round(acc_r3 * N_test)), N_test)},
                "C1_hard_argmax": {"mean": acc_c1, "wilson_ci": compute_wilson_ci(int(round(acc_c1 * N_test)), N_test)},
                "C2_uniform": {"mean": acc_c2, "wilson_ci": compute_wilson_ci(int(round(acc_c2 * N_test)), N_test)},
                "C3_e_beam": {"mean": acc_c3, "wilson_ci": compute_wilson_ci(int(round(acc_c3 * N_test)), N_test)},
                "C4_oracle_weights": {"mean": acc_c4, "wilson_ci": compute_wilson_ci(int(round(acc_c4 * N_test)), N_test)},
                "Baseline_g2e": {"mean": acc_g2e_test, "wilson_ci": compute_wilson_ci(int(round(acc_g2e_test * N_test)), N_test)}
            },
            "paired_differences": {
                "diff_r3_vs_c1": ci_r3_vs_c1,
                "diff_r3_vs_c2": ci_r3_vs_c2,
                "diff_r3_vs_c3": ci_r3_vs_c3,
                "diff_r3_vs_c4": ci_r3_vs_c4,
                "diff_r3_vs_g2e": ci_r3_vs_g2e
            },
            "latency": {
                "m": chosen_m,
                "enc_batched_ms": t_enc_batched_ms,
                "enc_unbatched_ms": t_enc_unbatched_ms
            }
        }

    # -----------------------------------------------------------------
    # MULTIPLICITY ADJUSTMENT FOR FAMILY 2 (M = 9)
    # -----------------------------------------------------------------
    M_family_2 = 9
    p_vals_f2 = []
    test_names_f2 = []
    diff_stats_f2 = []

    for name, diff_list in family_2_diffs:
        p_val = compute_p_value_from_bootstrap(diff_list)
        p_vals_f2.append(p_val)
        test_names_f2.append(name)
        mean_d, ci_l, ci_h = compute_paired_bootstrap_ci(diff_list)
        diff_stats_f2.append((mean_d, ci_l, ci_h))

    sorted_indices_f2 = sorted(range(len(p_vals_f2)), key=lambda i: p_vals_f2[i])
    holm_p_f2 = [0.0] * len(p_vals_f2)
    bonf_p_f2 = [min(1.0, M_family_2 * p) for p in p_vals_f2]

    running_max = 0.0
    for rank, orig_idx in enumerate(sorted_indices_f2):
        step_p = (M_family_2 - rank) * p_vals_f2[orig_idx]
        running_max = max(running_max, step_p)
        holm_p_f2[orig_idx] = min(1.0, running_max)

    confirmatory_summary_f2 = []
    f2_wins = 0
    for i in range(len(test_names_f2)):
        name = test_names_f2[i]
        raw_p = p_vals_f2[i]
        h_p = holm_p_f2[i]
        b_p = bonf_p_f2[i]
        mean_d, ci_l, ci_h = diff_stats_f2[i]
        is_inconclusive = (abs(ci_l) < 1e-4 or abs(ci_h) < 1e-4 or (0.04 <= raw_p <= 0.06))
        is_sig = (h_p < 0.05 and ci_l > 0.0)
        if is_inconclusive:
            verdict = "INCONCLUSIVE"
        elif is_sig:
            verdict = "SIGNIFICANT GAIN (p<0.05)"
            f2_wins += 1
        else:
            verdict = "NO SIGNIFICANT GAIN"

        confirmatory_summary_f2.append({
            "test_name": name,
            "mean_diff_pt": mean_d * 100,
            "ci_low_pt": ci_l * 100,
            "ci_high_pt": ci_h * 100,
            "raw_p": raw_p,
            "holm_p": h_p,
            "bonferroni_p": b_p,
            "verdict": verdict
        })

    results["family_2_confirmatory_results"] = {
        "family_size_M": M_family_2,
        "completed_count": len(test_names_f2),
        "rule": "R3 gives a Hopfield-attributable gain ONLY if paired CI > 0 vs C1, C2 AND C3 on >= 2 of 3 datasets with Holm p < 0.05. Otherwise report 'no gain from the soft readout'.",
        "wins_count": f2_wins,
        "global_verdict": "SUPPORTED" if f2_wins >= 6 else "NO GAIN FROM THE SOFT READOUT",
        "completed_tests": confirmatory_summary_f2
    }

    # Store R3 vs G2->E for Family 1 update
    results["family_1_r3_tests"] = []
    for name, diff_list in family_1_diffs_r3:
        p_val = compute_p_value_from_bootstrap(diff_list)
        mean_d, ci_l, ci_h = compute_paired_bootstrap_ci(diff_list)
        results["family_1_r3_tests"].append({
            "test_name": name,
            "mean_diff_pt": mean_d * 100,
            "ci_low_pt": ci_l * 100,
            "ci_high_pt": ci_h * 100,
            "raw_p": p_val
        })

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Successfully saved Phase 2 results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
