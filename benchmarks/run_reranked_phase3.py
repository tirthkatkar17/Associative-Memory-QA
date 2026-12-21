"""
Benchmark script for Phase 3: Confidence-Gated Iteration (R4) & Final Synthesis.

Methodology:
1. Gating Signals:
   - Reranker margin: m_rerank = s_ce(p_1) - s_ce(p_2)
   - Hybrid margin: m_hybrid = s_g2(g_1) - s_g2(g_2)
2. Target Skip Rates: {20%, 40%, 60%}:
   - Threshold tau selected on DEV (N=200) as the (1 - target_rate) quantile.
   - When margin > tau: skip Step 2 (use single-shot R2).
   - When margin <= tau: execute full pipeline (use R1).
3. Test Set Evaluation (N=300):
   - Measure actual test skip rate, Test All@10, and live end-to-end latency per query.
   - Controls:
     * Always-iterate: R1 (skip rate = 0%).
     * Never-iterate: R2 (skip rate = 100%).
     * Random gating: randomly skip exact same number of queries, averaged over 20 random seeds (seeds 1..20).
4. AUROC for Hop-1 Correctness:
   - Ground truth: y_i = 1 if p_1 in gold_doc_ids else 0.
   - Score: margin (reranker margin and hybrid margin).
   - AUROC computed with B = 20,000 bootstrap CI.
5. Family 3 Pre-Registered Hypothesis Testing (M = 6):
   - Non-inferiority margin: -1.0 pt vs full iteration (R1).
   - Superiority vs Random Gating (paired CI > 0).
   - Decision rule: R4 passes if All@10 is non-inferior to full iteration within -1.0 pt at >= 30% skip on >= 2 datasets AND beats random gating (CI > 0).
6. Non-inferiority of R1-K10 vs R1-K50 (margin -1.0 pt) per dataset.
7. Small-Difference Contingency & Exact McNemar Testing:
   - For all differences of fewer than 4 queries (|Delta| <= 3 queries, or <= 1.0 pt):
     report n10, n01, exact McNemar p-value, paired bootstrap p-value.
"""

import sys
import os
import re
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
from scipy.stats import binomtest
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
OUT_JSON = RESULTS_DIR / "reranked_phase3_results.json"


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


def compute_auroc_with_bootstrap_ci(scores: List[float], labels: List[int], b_resamples: int = 20000, seed: int = 42) -> Tuple[float, float, float]:
    y = np.array(labels, dtype=int)
    s = np.array(scores, dtype=float)
    n_pos = np.sum(y == 1)
    n_neg = np.sum(y == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.5, 0.5

    # Mann-Whitney U for point estimate
    # Rank all scores
    ranks = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1
    u = np.sum(ranks[y == 1]) - n_pos * (n_pos + 1) / 2.0
    auroc = float(u / (n_pos * n_neg))

    rng = np.random.RandomState(seed)
    n = len(y)
    boot_aurocs = []
    for _ in range(b_resamples):
        idx = rng.randint(0, n, size=n)
        y_b = y[idx]
        s_b = s[idx]
        n_pos_b = np.sum(y_b == 1)
        n_neg_b = np.sum(y_b == 0)
        if n_pos_b == 0 or n_neg_b == 0:
            continue
        ranks_b = np.argsort(np.argsort(s_b, kind="stable"), kind="stable") + 1
        u_b = np.sum(ranks_b[y_b == 1]) - n_pos_b * (n_pos_b + 1) / 2.0
        boot_aurocs.append(u_b / (n_pos_b * n_neg_b))

    ci_low = float(np.percentile(boot_aurocs, 2.5)) if boot_aurocs else auroc
    ci_high = float(np.percentile(boot_aurocs, 97.5)) if boot_aurocs else auroc
    return auroc, ci_low, ci_high


def mcnemar_exact_test(hits_cand: List[float], hits_ctrl: List[float]) -> Dict[str, Any]:
    n10 = sum(1 for c, ctrl in zip(hits_cand, hits_ctrl) if c == 1.0 and ctrl == 0.0)
    n01 = sum(1 for c, ctrl in zip(hits_cand, hits_ctrl) if c == 0.0 and ctrl == 1.0)
    n_disc = n10 + n01
    delta_queries = n10 - n01
    if n_disc == 0:
        exact_p = 1.0
    else:
        # Two-sided exact binomial test with p = 0.5
        res = binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided")
        exact_p = float(res.pvalue)

    paired_diff = [c - ctrl for c, ctrl in zip(hits_cand, hits_ctrl)]
    boot_p = compute_p_value_from_bootstrap(paired_diff)
    mean_d, ci_l, ci_h = compute_paired_bootstrap_ci(paired_diff)

    return {
        "n10": n10,
        "n01": n01,
        "delta_queries": delta_queries,
        "delta_pt": delta_queries / len(hits_cand) * 100.0,
        "ci_low_pt": ci_l * 100.0,
        "ci_high_pt": ci_h * 100.0,
        "exact_mcnemar_p": exact_p,
        "paired_bootstrap_p": boot_p
    }


def main():
    print("=" * 115)
    print("PHASE 3: CONFIDENCE-GATED ITERATION (R4) & MULTI-STAGE SYNTHESIS")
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
        "phase": 3,
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "reranker_training_corpus": "MS MARCO (frozen, zero-shot evaluation)",
        "evaluation_hardware": "CPU (Intel Core i9 / Windows, batch_size=64)",
        "datasets": {}
    }

    family_3_tests = []

    for ds_name, loader, c_cache, bm25_bytes, operating_K in datasets:
        print(f"\n{'='*60}\nProcessing {ds_name} (Operating Pool K={operating_K})...\n{'='*60}", flush=True)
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
            order = np.argsort(-g2_scores, kind="stable")
            margin = float(g2_scores[order[0]] - g2_scores[order[1]])
            return order, g2_scores, margin

        print(f"Generating G2 rankings and hybrid margins for DEV (N={N_dev}) and TEST (N={N_test})...", flush=True)
        dev_g2_lists, dev_g2_scores, dev_hybrid_margins = [], [], []
        for i in range(N_dev):
            order, sc, m_hyb = get_g2_full(dev_q[i]["question"], dev_q_embs[i])
            dev_g2_lists.append(order)
            dev_g2_scores.append(sc)
            dev_hybrid_margins.append(m_hyb)

        test_g2_lists, test_g2_scores, test_hybrid_margins = [], [], []
        for i in range(N_test):
            order, sc, m_hyb = get_g2_full(test_q[i]["question"], test_q_embs[i])
            test_g2_lists.append(order)
            test_g2_scores.append(sc)
            test_hybrid_margins.append(m_hyb)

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

        # CrossEncoder scoring on top-K (operating pool K)
        print(f"Scoring DEV and TEST candidate pairs with CrossEncoder (K={operating_K})...", flush=True)
        dev_pairs = []
        for i in range(N_dev):
            for c in dev_g2_lists[i][:operating_K]:
                dev_pairs.append((dev_q[i]["question"], texts[c]))
        dev_scores_flat = ce.predict(dev_pairs, batch_size=64, show_progress_bar=False)

        dev_ce_scores = []
        cursor = 0
        for i in range(N_dev):
            dev_ce_scores.append(np.array(dev_scores_flat[cursor:cursor+operating_K]))
            cursor += operating_K

        test_pairs = []
        for i in range(N_test):
            for c in test_g2_lists[i][:operating_K]:
                test_pairs.append((test_q[i]["question"], texts[c]))
        test_scores_flat = ce.predict(test_pairs, batch_size=64, show_progress_bar=False)

        test_ce_scores = []
        cursor = 0
        for i in range(N_test):
            test_ce_scores.append(np.array(test_scores_flat[cursor:cursor+operating_K]))
            cursor += operating_K

        # Candidate order & Reranker Margins
        dev_reranked_cands = []
        dev_reranker_margins = []
        dev_p1_is_gold = []
        for i in range(N_dev):
            sc = dev_ce_scores[i]
            cands = dev_g2_lists[i][:operating_K]
            order = np.argsort(-sc, kind="stable")
            reranked = [cands[idx] for idx in order]
            dev_reranked_cands.append(reranked)
            margin = float(sc[order[0]] - sc[order[1]]) if len(order) > 1 else 0.0
            dev_reranker_margins.append(margin)
            dev_p1_is_gold.append(1 if reranked[0] in dev_mapped[i] else 0)

        test_reranked_cands = []
        test_reranker_margins = []
        test_p1_is_gold = []
        for i in range(N_test):
            sc = test_ce_scores[i]
            cands = test_g2_lists[i][:operating_K]
            order = np.argsort(-sc, kind="stable")
            reranked = [cands[idx] for idx in order]
            test_reranked_cands.append(reranked)
            margin = float(sc[order[0]] - sc[order[1]]) if len(order) > 1 else 0.0
            test_reranker_margins.append(margin)
            test_p1_is_gold.append(1 if reranked[0] in test_mapped[i] else 0)

        # Step 2 embeddings for R1
        dev_p1_list = [dev_reranked_cands[i][0] for i in range(N_dev)]
        q2_dev_texts = [f"{dev_q[i]['question']}\n{texts[dev_p1_list[i]]}" for i in range(N_dev)]
        q2_dev_embs = embedder.model.encode(q2_dev_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        s2_dev_r1 = q2_dev_embs @ corpus_embs.T

        test_p1_list = [test_reranked_cands[i][0] for i in range(N_test)]
        q2_test_texts = [f"{test_q[i]['question']}\n{texts[test_p1_list[i]]}" for i in range(N_test)]
        q2_test_embs = embedder.model.encode(q2_test_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        s2_test_r1 = q2_test_embs @ corpus_embs.T

        # Full Iteration R1 Hits (DEV and TEST)
        dev_hits_r1 = []
        for i in range(N_dev):
            p1 = dev_p1_list[i]
            s2 = s2_dev_r1[i].copy()
            s2[p1] = -1e9
            top_s1 = dev_reranked_cands[i][:10]
            top_s2 = np.argsort(-s2, kind="stable")[:10]
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            dev_hits_r1.append(1.0 if dev_mapped[i].issubset(set(top10)) else 0.0)

        test_hits_r1 = []
        for i in range(N_test):
            p1 = test_p1_list[i]
            s2 = s2_test_r1[i].copy()
            s2[p1] = -1e9
            top_s1 = test_reranked_cands[i][:10]
            top_s2 = np.argsort(-s2, kind="stable")[:10]
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            test_hits_r1.append(1.0 if test_mapped[i].issubset(set(top10)) else 0.0)

        # Single-Shot R2 Hits (DEV and TEST)
        dev_hits_r2 = [1.0 if dev_mapped[i].issubset(set(dev_reranked_cands[i][:10])) else 0.0 for i in range(N_dev)]
        test_hits_r2 = [1.0 if test_mapped[i].issubset(set(test_reranked_cands[i][:10])) else 0.0 for i in range(N_test)]

        # AUROC Analysis for Hop-1 Correctness on TEST set
        auroc_rerank, auroc_rerank_l, auroc_rerank_h = compute_auroc_with_bootstrap_ci(test_reranker_margins, test_p1_is_gold)
        auroc_hybrid, auroc_hybrid_l, auroc_hybrid_h = compute_auroc_with_bootstrap_ci(test_hybrid_margins, test_p1_is_gold)

        # Live Latency per component
        # G2 retrieval latency
        t0 = time.perf_counter()
        for i in range(min(50, N_test)):
            _ = get_g2_full(test_q[i]["question"], test_q_embs[i])
        lat_g2_ms = (time.perf_counter() - t0) / min(50, N_test) * 1000.0

        # CrossEncoder rerank latency
        lat_pairs = []
        for i in range(min(50, N_test)):
            for c in test_g2_lists[i][:operating_K]:
                lat_pairs.append((test_q[i]["question"], texts[c]))
        t0 = time.perf_counter()
        _ = ce.predict(lat_pairs, batch_size=64, show_progress_bar=False)
        lat_rerank_ms = (time.perf_counter() - t0) / min(50, N_test) * 1000.0

        # Step 2 encode latency
        lat_q2_sample = [f"{test_q[i]['question']}\n{texts[test_p1_list[i]]}" for i in range(min(50, N_test))]
        t0 = time.perf_counter()
        _ = embedder.model.encode(lat_q2_sample, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        lat_enc_ms = (time.perf_counter() - t0) / min(50, N_test) * 1000.0

        # Threshold Search on DEV for target skip rates {20%, 40%, 60%}
        target_skip_rates = [0.20, 0.40, 0.60]
        dev_gating_results = {}
        best_gating_config = None
        best_dev_score_at_30plus = -1.0

        for rate in target_skip_rates:
            for sig_name, dev_sig, test_sig in [("reranker_margin", dev_reranker_margins, test_reranker_margins),
                                                ("hybrid_margin", dev_hybrid_margins, test_hybrid_margins)]:
                # Choose tau as the (1 - rate) quantile on DEV
                tau = float(np.percentile(dev_sig, (1.0 - rate) * 100.0))
                dev_skips = [s > tau for s in dev_sig]
                actual_dev_skip = float(np.mean(dev_skips))

                # Dev accuracy
                dev_hits_r4 = [dev_hits_r2[i] if dev_skips[i] else dev_hits_r1[i] for i in range(N_dev)]
                dev_acc_r4 = float(np.mean(dev_hits_r4))

                dev_gating_results[f"{sig_name}_target={int(rate*100)}"] = {
                    "signal": sig_name,
                    "target_rate": rate,
                    "tau": tau,
                    "actual_dev_skip": actual_dev_skip,
                    "dev_all10": dev_acc_r4
                }

                # Operating point selection: among configs with >= 30% skip rate on dev, maximize dev All@10
                if actual_dev_skip >= 0.30 and dev_acc_r4 > best_dev_score_at_30plus:
                    best_dev_score_at_30plus = dev_acc_r4
                    best_gating_config = {
                        "signal": sig_name,
                        "target_rate": rate,
                        "tau": tau,
                        "actual_dev_skip": actual_dev_skip,
                        "dev_all10": dev_acc_r4
                    }

        # If no config had >= 30%, pick the 40% target with reranker margin
        if best_gating_config is None:
            best_gating_config = dev_gating_results["reranker_margin_target=40"]

        print(f"DEV Gating Selection for {ds_name}: Signal = {best_gating_config['signal']}, Target = {int(best_gating_config['target_rate']*100)}%, tau = {best_gating_config['tau']:.4f} (Dev All@10 = {best_gating_config['dev_all10']*100:.2f}%, Skip = {best_gating_config['actual_dev_skip']*100:.1f}%)", flush=True)

        # EVALUATE ALL TARGET SKIP RATES ON TEST SET
        test_gating_eval = {}
        for rate in target_skip_rates:
            for sig_name in ["reranker_margin", "hybrid_margin"]:
                cfg_key = f"{sig_name}_target={int(rate*100)}"
                tau = dev_gating_results[cfg_key]["tau"]
                test_sig = test_reranker_margins if sig_name == "reranker_margin" else test_hybrid_margins

                # Test decisions: skip if test_sig > tau
                test_skips = [s > tau for s in test_sig]
                actual_test_skip = float(np.mean(test_skips))
                n_skipped = sum(test_skips)

                # R4 hits on test
                hits_r4 = [test_hits_r2[i] if test_skips[i] else test_hits_r1[i] for i in range(N_test)]
                acc_r4 = float(np.mean(hits_r4))

                # Live latency per query:
                # Skipped queries incur: G2 + Rerank
                # Iterated queries incur: G2 + Rerank + Step 2 Encode
                avg_latency_ms = lat_g2_ms + lat_rerank_ms + (1.0 - actual_test_skip) * lat_enc_ms

                # Control 1: Always-iterate (R1)
                acc_r1 = float(np.mean(test_hits_r1))
                diff_vs_r1 = compute_paired_bootstrap_ci([r4 - r1 for r4, r1 in zip(hits_r4, test_hits_r1)])

                # Control 2: Never-iterate (R2)
                acc_r2 = float(np.mean(test_hits_r2))
                diff_vs_r2 = compute_paired_bootstrap_ci([r4 - r2 for r4, r2 in zip(hits_r4, test_hits_r2)])

                # Control 3: Random Gating at exact same skip count (averaged over 20 seeds)
                rand_accs = []
                rand_diffs = []
                for seed in range(1, 21):
                    rng = np.random.RandomState(seed)
                    rand_skip_indices = set(rng.choice(N_test, size=n_skipped, replace=False))
                    hits_rand = [test_hits_r2[i] if i in rand_skip_indices else test_hits_r1[i] for i in range(N_test)]
                    rand_accs.append(float(np.mean(hits_rand)))
                    rand_diffs.append([r4 - rnd for r4, rnd in zip(hits_r4, hits_rand)])

                acc_random_mean = float(np.mean(rand_accs))
                # Average per-query diff across 20 seeds
                mean_query_diff_vs_rand = [float(np.mean([rand_diffs[s][i] for s in range(20)])) for i in range(N_test)]
                diff_vs_random = compute_paired_bootstrap_ci(mean_query_diff_vs_rand)

                # Non-inferiority check vs full iteration (-1.0 pt margin)
                # Lower bound of 95% CI > -1.0 pt
                is_non_inferior = (diff_vs_r1[1] * 100.0 > -1.0)
                beats_random = (diff_vs_random[1] * 100.0 > 0.0)

                test_gating_eval[cfg_key] = {
                    "signal": sig_name,
                    "target_rate": rate,
                    "tau": tau,
                    "actual_test_skip": actual_test_skip,
                    "acc_r4": acc_r4,
                    "acc_r1": acc_r1,
                    "acc_r2": acc_r2,
                    "acc_random": acc_random_mean,
                    "diff_vs_r1": diff_vs_r1,
                    "diff_vs_r2": diff_vs_r2,
                    "diff_vs_random": diff_vs_random,
                    "is_non_inferior": is_non_inferior,
                    "beats_random": beats_random,
                    "avg_latency_ms": avg_latency_ms,
                    "hits_r4": hits_r4
                }

        # Select the dev-chosen operating point for the confirmatory test
        best_cfg_key = f"{best_gating_config['signal']}_target={int(best_gating_config['target_rate']*100)}"
        chosen_operating_eval = test_gating_eval[best_cfg_key]

        # Add to Family 3 confirmatory tests
        diff_r4_vs_r1_all = [r4 - r1 for r4, r1 in zip(chosen_operating_eval["hits_r4"], test_hits_r1)]
        diff_r4_vs_rand_all = [float(np.mean([chosen_operating_eval["hits_r4"][i] - (test_hits_r2[i] if i in set(np.random.RandomState(s).choice(N_test, size=int(round(chosen_operating_eval['actual_test_skip']*N_test)), replace=False)) else test_hits_r1[i]) for s in range(1, 21)])) for i in range(N_test)]

        family_3_tests.append((f"R4 vs Full Iteration Non-Inferiority (-1.0 pt) ({ds_name})", diff_r4_vs_r1_all, "non_inferiority", -0.01))
        family_3_tests.append((f"R4 vs Random Gating ({ds_name})", diff_r4_vs_rand_all, "superiority", 0.0))

        # Non-inferiority test for R1-K10 vs R1-K50 (-1.0 pt margin)
        # Load hits from Phase 1 results if needed or compute directly
        # Let's compute R1-K10 and R1-K50 hits for test queries
        # (We already have test_g2_lists and test_ce_scores)
        def get_r1_k_hits(K_val):
            test_reranked_K = []
            test_p1_K = []
            for i in range(N_test):
                sc = test_ce_scores[i][:K_val]
                cands = test_g2_lists[i][:K_val]
                order = np.argsort(-sc, kind="stable")
                reranked = [cands[idx] for idx in order]
                test_reranked_K.append(reranked)
                test_p1_K.append(reranked[0])
            q2_texts_K = [f"{test_q[i]['question']}\n{texts[test_p1_K[i]]}" for i in range(N_test)]
            q2_embs_K = embedder.model.encode(q2_texts_K, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
            s2_K = q2_embs_K @ corpus_embs.T
            hits_K = []
            for i in range(N_test):
                p1 = test_p1_K[i]
                s2 = s2_K[i].copy()
                s2[p1] = -1e9
                top_s1 = test_reranked_K[i][:10]
                top_s2 = np.argsort(-s2, kind="stable")[:10]
                rrf = {}
                for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
                top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
                hits_K.append(1.0 if test_mapped[i].issubset(set(top10)) else 0.0)
            return hits_K

        hits_r1_k10 = get_r1_k_hits(10)
        hits_r1_k20 = get_r1_k_hits(20)
        hits_r1_k50 = get_r1_k_hits(50)

        diff_k10_vs_k50 = [k10 - k50 for k10, k50 in zip(hits_r1_k10, hits_r1_k50)]
        ci_k10_vs_k50 = compute_paired_bootstrap_ci(diff_k10_vs_k50)
        k10_non_inferior = (ci_k10_vs_k50[1] * 100.0 > -1.0)

        diff_k10_vs_g2e = [k10 - g2e for k10, g2e in zip(hits_r1_k10, hits_g2e_test)]
        diff_k20_vs_g2e = [k20 - g2e for k20, g2e in zip(hits_r1_k20, hits_g2e_test)]
        ci_k10_vs_g2e = compute_paired_bootstrap_ci(diff_k10_vs_g2e)
        ci_k20_vs_g2e = compute_paired_bootstrap_ci(diff_k20_vs_g2e)

        results["datasets"][ds_name] = {
            "operating_K": operating_K,
            "bytes_per_passage": 1536 + bm25_bytes,
            "auroc": {
                "reranker_margin": {"auroc": auroc_rerank, "ci_low": auroc_rerank_l, "ci_high": auroc_rerank_h},
                "hybrid_margin": {"auroc": auroc_hybrid, "ci_low": auroc_hybrid_l, "ci_high": auroc_hybrid_h}
            },
            "dev_gating_grid": dev_gating_results,
            "best_gating_config": best_gating_config,
            "test_gating_sweep": {k: {k2: v2 for k2, v2 in v.items() if k2 != "hits_r4"} for k, v in test_gating_eval.items()},
            "chosen_r4_evaluation": {k: v for k, v in chosen_operating_eval.items() if k != "hits_r4"},
            "r1_k_variants": {
                "k10": {"acc": float(np.mean(hits_r1_k10)), "diff_vs_g2e": ci_k10_vs_g2e},
                "k20": {"acc": float(np.mean(hits_r1_k20)), "diff_vs_g2e": ci_k20_vs_g2e},
                "k50": {"acc": float(np.mean(hits_r1_k50))},
                "k10_vs_k50_non_inferiority": {
                    "diff": ci_k10_vs_k50,
                    "passed": k10_non_inferior
                }
            },
            "latency_breakdown": {
                "g2_retrieval_ms": lat_g2_ms,
                "rerank_ms": lat_rerank_ms,
                "step2_encode_ms": lat_enc_ms,
                "r1_total_ms": lat_g2_ms + lat_rerank_ms + lat_enc_ms,
                "r2_total_ms": lat_g2_ms + lat_rerank_ms,
                "r4_total_ms": chosen_operating_eval["avg_latency_ms"]
            },
            "raw_hits": {
                "hits_g2e": hits_g2e_test,
                "hits_r1": test_hits_r1,
                "hits_r2": test_hits_r2,
                "hits_r4": chosen_operating_eval["hits_r4"],
                "hits_r1_k10": hits_r1_k10,
                "hits_r1_k20": hits_r1_k20,
                "hits_r1_k50": hits_r1_k50
            }
        }

    # -----------------------------------------------------------------
    # FAMILY 3 MULTIPLICITY ADJUSTMENT (M = 6)
    # -----------------------------------------------------------------
    M_family_3 = 6
    p_vals_f3 = []
    test_names_f3 = []
    diff_stats_f3 = []

    for name, diff_list, test_type, null_val in family_3_tests:
        if test_type == "non_inferiority":
            # H0: mean(diff) <= null_val (-0.01)
            # p-value = P(boot_mean <= null_val)
            rng = np.random.RandomState(42)
            n = len(diff_list)
            arr = np.array(diff_list, dtype=np.float64)
            boot_idx = rng.randint(0, n, size=(20000, n))
            b_means = np.mean(arr[boot_idx], axis=1)
            p_val = float(np.mean(b_means <= null_val))
            p_val = max(1.0 / 20000, p_val)
        else:
            p_val = compute_p_value_from_bootstrap(diff_list)

        p_vals_f3.append(p_val)
        test_names_f3.append((name, test_type, null_val))
        mean_d, ci_l, ci_h = compute_paired_bootstrap_ci(diff_list)
        diff_stats_f3.append((mean_d, ci_l, ci_h))

    sorted_indices_f3 = sorted(range(len(p_vals_f3)), key=lambda i: p_vals_f3[i])
    holm_p_f3 = [0.0] * len(p_vals_f3)
    bonf_p_f3 = [min(1.0, M_family_3 * p) for p in p_vals_f3]

    running_max = 0.0
    for rank, orig_idx in enumerate(sorted_indices_f3):
        step_p = (M_family_3 - rank) * p_vals_f3[orig_idx]
        running_max = max(running_max, step_p)
        holm_p_f3[orig_idx] = min(1.0, running_max)

    confirmatory_summary_f3 = []
    f3_non_inf_wins = 0
    f3_superior_wins = 0

    for i in range(len(test_names_f3)):
        name, test_type, null_val = test_names_f3[i]
        raw_p = p_vals_f3[i]
        h_p = holm_p_f3[i]
        b_p = bonf_p_f3[i]
        mean_d, ci_l, ci_h = diff_stats_f3[i]

        if test_type == "non_inferiority":
            passed = (ci_l * 100.0 > null_val * 100.0 and h_p < 0.05)
            verdict = "NON-INFERIOR (p<0.05)" if passed else "NOT DEMONSTRATED"
            if passed: f3_non_inf_wins += 1
        else:
            passed = (ci_l > 0.0 and h_p < 0.05)
            verdict = "SIGNIFICANT (p<0.05)" if passed else "NOT SIGNIFICANT"
            if passed: f3_superior_wins += 1

        confirmatory_summary_f3.append({
            "test_name": name,
            "test_type": test_type,
            "mean_diff_pt": mean_d * 100.0,
            "ci_low_pt": ci_l * 100.0,
            "ci_high_pt": ci_h * 100.0,
            "raw_p": raw_p,
            "holm_p": h_p,
            "bonferroni_p": b_p,
            "verdict": verdict
        })

    r4_global_pass = (f3_non_inf_wins >= 2 and f3_superior_wins >= 2)
    results["family_3_confirmatory_results"] = {
        "family_size_M": M_family_3,
        "rule": "R4 passes if All@10 is non-inferior to full iteration within -1.0 pt at >= 30% skip on >= 2 datasets AND beats random gating (CI > 0).",
        "non_inferior_wins": f3_non_inf_wins,
        "superior_wins": f3_superior_wins,
        "global_verdict": "SUPPORTED" if r4_global_pass else "NOT SUPPORTED",
        "completed_tests": confirmatory_summary_f3
    }

    # -----------------------------------------------------------------
    # MCNEMAR SMALL-DIFFERENCE CONTINGENCY ANALYSIS (|Delta| < 4 queries)
    # -----------------------------------------------------------------
    # Inspect all pairwise comparisons across phases:
    # 1. R3 vs C1 (from Phase 2 data)
    # 2. R4 vs R1
    # 3. R1-K10 vs R1-K20, R1-K20 vs R1-K50
    mcnemar_records = []
    # Load Phase 2 R3 vs C1 hits
    p2_path = RESULTS_DIR / "reranked_phase2_results.json"
    p2_data = json.load(open(p2_path, "r", encoding="utf-8")) if p2_path.exists() else {}

    for ds_name, _, _, _, _ in datasets:
        ds_hits = results["datasets"][ds_name]["raw_hits"]
        h_g2e = ds_hits["hits_g2e"]
        h_r1 = ds_hits["hits_r1"]
        h_r2 = ds_hits["hits_r2"]
        h_r4 = ds_hits["hits_r4"]
        h_k10 = ds_hits["hits_r1_k10"]
        h_k20 = ds_hits["hits_r1_k20"]
        h_k50 = ds_hits["hits_r1_k50"]

        # Check pairs
        pairs_to_check = [
            ("R4 vs Full Iteration R1", h_r4, h_r1),
            ("R1-K10 vs R1-K20", h_k10, h_k20),
            ("R1-K20 vs R1-K50", h_k20, h_k50),
            ("R1-K10 vs R1-K50", h_k10, h_k50),
            ("R2 vs G2->E", h_r2, h_g2e)
        ]

        for comp_name, h_cand, h_ctrl in pairs_to_check:
            rec = mcnemar_exact_test(h_cand, h_ctrl)
            if abs(rec["delta_queries"]) < 4:
                mcnemar_records.append({
                    "dataset": ds_name,
                    "comparison": comp_name,
                    **rec
                })

    results["mcnemar_small_differences"] = mcnemar_records

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Successfully saved Phase 3 results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
