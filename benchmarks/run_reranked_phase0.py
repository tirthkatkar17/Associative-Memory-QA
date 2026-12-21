"""
Phase 0: Replication and Headroom Controls for Reranked First Hop Study.

Computes and saves:
1. Baseline replication (Method A, Method G2, Method E, Method E', Baseline G2->E)
2. Headroom controls (H1, H2, H3 E-oracle Max & RRF, Order-free Prec@1, First-Hop and Second-Hop Headroom gaps)
3. Candidate recall of G2 for K in {1, 3, 5, 10, 20, 50} for true hop-1 and both gold passages
4. Formal definitions and pre-registration of Family 1, Family 2, and Family 3.

Saves results to results/reranked_phase0_results.json.
"""

import sys
import re
import json
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
from rank_bm25 import BM25Okapi

from benchmarks.run_phase0_replication import (
    load_hotpotqa_dataset,
    load_musique_dataset,
    load_2wikimultihop_dataset,
    EmbeddingEngine,
    compute_wilson_ci
)

sys.stdout.reconfigure(encoding="utf-8")
CACHE_DIR = Path("data/embedding_cache")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "reranked_phase0_results.json"


def main():
    print("=" * 115)
    print("PHASE 0: REPLICATION AND HEADROOM CONTROLS")
    print("=" * 115)

    embedder = EmbeddingEngine()

    datasets = [
        ("HotpotQA (Distractor)", load_hotpotqa_dataset, "multihop_hotpotqa_distractor_corpus_4922.npy"),
        ("MuSiQue", load_musique_dataset, "multihop_musique_corpus_6950.npy"),
        ("2WikiMultiHopQA", load_2wikimultihop_dataset, "multihop_2wikimultihop_corpus_3196.npy")
    ]

    expected_replication = {
        "HotpotQA (Distractor)": {"Method A": 0.6933, "Method E": 0.7400, "Method E'": 0.7467, "Baseline G2->E": 0.7967},
        "MuSiQue": {"Method A": 0.2367, "Method E": 0.2733, "Method E'": 0.2833, "Baseline G2->E": 0.3033},
        "2WikiMultiHopQA": {"Method A": 0.4267, "Method E": 0.5500, "Method E'": 0.5500, "Baseline G2->E": 0.6067}
    }

    results: Dict[str, Any] = {
        "study": "reranked_first_hop",
        "phase": 0,
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "reranker_training_corpus": "MS MARCO (frozen, zero-shot evaluation on multi-hop benchmarks)",
        "datasets": {},
        "pre_registered_families": {
            "family_1": {
                "name": "Family 1 (vs Strongest Baseline)",
                "family_size": 9,
                "description": "R1, R3-best, R4 at the dev-chosen operating point vs Baseline G2->E across 3 datasets.",
                "tests": [
                    "R1 vs Baseline G2->E (HotpotQA)", "R3-best vs Baseline G2->E (HotpotQA)", "R4 vs Baseline G2->E (HotpotQA)",
                    "R1 vs Baseline G2->E (MuSiQue)", "R3-best vs Baseline G2->E (MuSiQue)", "R4 vs Baseline G2->E (MuSiQue)",
                    "R1 vs Baseline G2->E (2WikiMultiHopQA)", "R3-best vs Baseline G2->E (2WikiMultiHopQA)", "R4 vs Baseline G2->E (2WikiMultiHopQA)"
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
        }
    }

    replication_passed = True

    for ds_name, loader_func, corpus_cache in datasets:
        print(f"\nProcessing {ds_name}...")
        corpus, queries = loader_func()
        test_q = queries[200:500]
        N_test = len(test_q)
        assert N_test == 300, f"Expected 300 test queries, got {N_test}"

        doc_id_to_idx = {c["id"]: i for i, c in enumerate(corpus)}
        texts = [c["text"] for c in corpus]
        N_corpus = len(corpus)

        corpus_embs = np.load(CACHE_DIR / corpus_cache)
        test_q_embs = embedder.model.encode([q["question"] for q in test_q], normalize_embeddings=True)
        test_mapped = [set(doc_id_to_idx[d] for d in q["gold_doc_ids"] if d in doc_id_to_idx) for q in test_q]
        test_h1 = [doc_id_to_idx.get(q["hop1_id"]) for q in test_q]
        oracle_h1 = [test_h1[i] if test_h1[i] is not None else 0 for i in range(N_test)]

        # BM25 with regex \w+ tokenizer
        tok_corpus = [re.findall(r'\w+', t.lower()) for t in texts]
        bm = BM25Okapi(tok_corpus)

        def get_g2_full(q_text, q_emb):
            dense_s = corpus_embs @ q_emb
            dense_order = np.argsort(-dense_s, kind="stable")
            dense_ranks = {idx: r + 1 for r, idx in enumerate(dense_order)}
            sparse_s = np.array(bm.get_scores(re.findall(r'\w+', q_text.lower())))
            sparse_order = np.argsort(-sparse_s, kind="stable")
            sparse_ranks = {idx: r + 1 for r, idx in enumerate(sparse_order)}
            rrf = {idx: (1.0 / (60.0 + dense_ranks[idx])) + (1.0 / (60.0 + sparse_ranks[idx])) for idx in range(N_corpus)}
            top_list = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))
            return top_list

        # Step 1 scores
        test_s1 = test_q_embs @ corpus_embs.T
        test_p1_dense = np.argmax(test_s1, axis=1)

        # Step 2 re-encoding for E and E'
        test_q2_texts_e = [f"{test_q[i]['question']}\n{texts[test_p1_dense[i]]}" for i in range(N_test)]
        test_q2_embs_e = embedder.model.encode(test_q2_texts_e, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_e = test_q2_embs_e @ corpus_embs.T

        # G2 step 1
        g2_lists = [get_g2_full(test_q[i]["question"], test_q_embs[i]) for i in range(N_test)]
        test_g2_p1 = [g2_lists[i][0] for i in range(N_test)]
        test_q2_texts_g2 = [f"{test_q[i]['question']}\n{texts[test_g2_p1[i]]}" for i in range(N_test)]
        test_q2_embs_g2 = embedder.model.encode(test_q2_texts_g2, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_g2 = test_q2_embs_g2 @ corpus_embs.T

        # E-oracle step 2
        test_q2_texts_oracle = [f"{test_q[i]['question']}\n{texts[oracle_h1[i]]}" for i in range(N_test)]
        test_q2_embs_oracle = embedder.model.encode(test_q2_texts_oracle, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        test_s2_oracle = test_q2_embs_oracle @ corpus_embs.T

        # -------------------------------------------------------------
        # 1. REPLICATION CHECK
        # -------------------------------------------------------------
        hits_a = [1.0 if test_mapped[i].issubset(set(np.argsort(-test_s1[i], kind="stable")[:10])) else 0.0 for i in range(N_test)]
        hits_g2 = [1.0 if test_mapped[i].issubset(set(g2_lists[i][:10])) else 0.0 for i in range(N_test)]

        hits_e = []
        for i in range(N_test):
            p1 = test_p1_dense[i]
            s2 = test_s2_e[i].copy()
            s2[p1] = -1e9
            comb = np.maximum(test_s1[i], s2)
            comb[p1] = test_s1[i][p1]
            hits_e.append(1.0 if test_mapped[i].issubset(set(np.argsort(-comb, kind="stable")[:10])) else 0.0)

        hits_ep = []
        for i in range(N_test):
            p1 = test_p1_dense[i]
            top_s1 = np.argsort(-test_s1[i], kind="stable")[:10]
            s2 = test_s2_e[i].copy()
            s2[p1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10]
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            hits_ep.append(1.0 if test_mapped[i].issubset(set(sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10])) else 0.0)

        hits_g2e = []
        for i in range(N_test):
            p1 = test_g2_p1[i]
            top_s1 = g2_lists[i][:10]
            s2 = test_s2_g2[i].copy()
            s2[p1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10]
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            hits_g2e.append(1.0 if test_mapped[i].issubset(set(sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10])) else 0.0)

        acc_a = float(np.mean(hits_a))
        acc_g2 = float(np.mean(hits_g2))
        acc_e = float(np.mean(hits_e))
        acc_ep = float(np.mean(hits_ep))
        acc_g2e = float(np.mean(hits_g2e))

        exp_d = expected_replication[ds_name]
        for m_name, acc_val, exp_val in [
            ("Method A", acc_a, exp_d["Method A"]),
            ("Method E", acc_e, exp_d["Method E"]),
            ("Method E'", acc_ep, exp_d["Method E'"]),
            ("Baseline G2->E", acc_g2e, exp_d["Baseline G2->E"])
        ]:
            diff_pt = abs(acc_val - exp_val) * 100
            if diff_pt > 0.5:
                print(f"[REPLICATION FAILURE] {ds_name} {m_name}: got {acc_val*100:.2f}%, expected {exp_val*100:.2f}% (diff {diff_pt:.2f} > 0.5 pt)")
                replication_passed = False
            else:
                print(f"  [PASS] {m_name}: {acc_val*100:.2f}% vs expected {exp_val*100:.2f}% (delta {diff_pt:.2f} pt)")

        # -------------------------------------------------------------
        # 2. HEADROOM CONTROLS: H1, H2, H3 (E-oracle max, E-oracle rrf)
        # -------------------------------------------------------------
        hits_h1 = []
        for i in range(N_test):
            h1 = oracle_h1[i]
            order = [idx for idx in np.argsort(-test_s1[i], kind="stable") if idx != h1]
            top10_h1 = [h1] + order[:9]
            hits_h1.append(1.0 if test_mapped[i].issubset(set(top10_h1)) else 0.0)

        hits_h2 = []
        for i in range(N_test):
            h1 = oracle_h1[i]
            order = [idx for idx in g2_lists[i] if idx != h1]
            top10_h2 = [h1] + order[:9]
            hits_h2.append(1.0 if test_mapped[i].issubset(set(top10_h2)) else 0.0)

        hits_e_oracle_max = []
        for i in range(N_test):
            h1 = oracle_h1[i]
            s2 = test_s2_oracle[i].copy()
            s2[h1] = -1e9
            step2_order = [idx for idx in np.argsort(-s2, kind="stable") if idx != h1]
            top10 = [h1] + step2_order[:9]
            hits_e_oracle_max.append(1.0 if test_mapped[i].issubset(set(top10)) else 0.0)

        hits_e_oracle_rrf = []
        for i in range(N_test):
            h1 = oracle_h1[i]
            order1 = [idx for idx in np.argsort(-test_s1[i], kind="stable") if idx != h1]
            top_s1 = [h1] + order1[:9]
            s2 = test_s2_oracle[i].copy()
            s2[h1] = -1e9
            top_s2 = np.argsort(-s2, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            top10 = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]
            hits_e_oracle_rrf.append(1.0 if test_mapped[i].issubset(set(top10)) else 0.0)

        acc_h1 = float(np.mean(hits_h1))
        acc_h2 = float(np.mean(hits_h2))
        acc_e_oracle_max = float(np.mean(hits_e_oracle_max))
        acc_e_oracle_rrf = float(np.mean(hits_e_oracle_rrf))

        # Precision@1 (Order-free and ordered)
        prec_a_order_free = float(np.mean([1.0 if test_p1_dense[i] in test_mapped[i] else 0.0 for i in range(N_test)]))
        prec_g2_order_free = float(np.mean([1.0 if test_g2_p1[i] in test_mapped[i] else 0.0 for i in range(N_test)]))
        prec_a_ordered = float(np.mean([1.0 if test_p1_dense[i] == oracle_h1[i] else 0.0 for i in range(N_test)]))
        prec_g2_ordered = float(np.mean([1.0 if test_g2_p1[i] == oracle_h1[i] else 0.0 for i in range(N_test)]))

        # Headroom Gaps
        gap_first_hop_a = acc_h1 - acc_a
        gap_first_hop_g2 = acc_h2 - acc_g2
        gap_second_hop_a = acc_e_oracle_rrf - acc_h1
        gap_second_hop_g2 = acc_e_oracle_rrf - acc_h2

        # -------------------------------------------------------------
        # 3. CANDIDATE RECALL OF G2 FOR K IN {1, 3, 5, 10, 20, 50}
        # -------------------------------------------------------------
        candidate_recall = {}
        for K in [1, 3, 5, 10, 20, 50]:
            h1_rec = float(np.mean([1.0 if oracle_h1[i] in g2_lists[i][:K] else 0.0 for i in range(N_test)]))
            both_rec = float(np.mean([1.0 if test_mapped[i].issubset(set(g2_lists[i][:K])) else 0.0 for i in range(N_test)]))
            candidate_recall[str(K)] = {
                "h1_recall": h1_rec,
                "h1_recall_count": int(round(h1_rec * N_test)),
                "both_gold_recall": both_rec,
                "both_gold_recall_count": int(round(both_rec * N_test)),
                "wilson_ci_h1": compute_wilson_ci(int(round(h1_rec * N_test)), N_test),
                "wilson_ci_both": compute_wilson_ci(int(round(both_rec * N_test)), N_test)
            }

        results["datasets"][ds_name] = {
            "corpus_size": N_corpus,
            "test_queries_count": N_test,
            "replication": {
                "Method A": {"test_all10": acc_a, "expected": exp_d["Method A"], "delta_pt": (acc_a - exp_d["Method A"]) * 100, "wilson_ci": compute_wilson_ci(int(round(acc_a * N_test)), N_test)},
                "Method G2": {"test_all10": acc_g2, "wilson_ci": compute_wilson_ci(int(round(acc_g2 * N_test)), N_test)},
                "Method E": {"test_all10": acc_e, "expected": exp_d["Method E"], "delta_pt": (acc_e - exp_d["Method E"]) * 100, "wilson_ci": compute_wilson_ci(int(round(acc_e * N_test)), N_test)},
                "Method E'": {"test_all10": acc_ep, "expected": exp_d["Method E'"], "delta_pt": (acc_ep - exp_d["Method E'"]) * 100, "wilson_ci": compute_wilson_ci(int(round(acc_ep * N_test)), N_test)},
                "Baseline G2->E": {"test_all10": acc_g2e, "expected": exp_d["Baseline G2->E"], "delta_pt": (acc_g2e - exp_d["Baseline G2->E"]) * 100, "wilson_ci": compute_wilson_ci(int(round(acc_g2e * N_test)), N_test)}
            },
            "headroom_controls": {
                "H1_cosine_plus_true_h1": {"test_all10": acc_h1, "wilson_ci": compute_wilson_ci(int(round(acc_h1 * N_test)), N_test)},
                "H2_g2_plus_true_h1": {"test_all10": acc_h2, "wilson_ci": compute_wilson_ci(int(round(acc_h2 * N_test)), N_test)},
                "H3_e_oracle_max": {"test_all10": acc_e_oracle_max, "wilson_ci": compute_wilson_ci(int(round(acc_e_oracle_max * N_test)), N_test)},
                "H3_e_oracle_rrf": {"test_all10": acc_e_oracle_rrf, "wilson_ci": compute_wilson_ci(int(round(acc_e_oracle_rrf * N_test)), N_test)},
                "precision_at_1": {
                    "Method A": {"order_free": prec_a_order_free, "ordered": prec_a_ordered, "wilson_ci_order_free": compute_wilson_ci(int(round(prec_a_order_free * N_test)), N_test)},
                    "Method G2": {"order_free": prec_g2_order_free, "ordered": prec_g2_ordered, "wilson_ci_order_free": compute_wilson_ci(int(round(prec_g2_order_free * N_test)), N_test)}
                },
                "headroom_gaps": {
                    "plain_cosine_path": {
                        "first_hop_headroom_pts": gap_first_hop_a * 100,
                        "second_hop_headroom_pts": gap_second_hop_a * 100,
                        "baseline_all10": acc_a * 100,
                        "h1_all10": acc_h1 * 100,
                        "e_oracle_all10": acc_e_oracle_rrf * 100
                    },
                    "g2_hybrid_path": {
                        "first_hop_headroom_pts": gap_first_hop_g2 * 100,
                        "second_hop_headroom_pts": gap_second_hop_g2 * 100,
                        "baseline_all10": acc_g2 * 100,
                        "h2_all10": acc_h2 * 100,
                        "e_oracle_all10": acc_e_oracle_rrf * 100
                    }
                }
            },
            "candidate_recall_g2": candidate_recall
        }

    if not replication_passed:
        print("\n[STOP] Replication gate failed! Exiting without saving.")
        sys.exit(1)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[DONE] Successfully saved Phase 0 results to {OUT_JSON}")


if __name__ == "__main__":
    main()
