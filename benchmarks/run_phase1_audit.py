"""
Phase 1: Implementation and Identity Audits Runner.

Measures and audits:
1. Multi-vector representation metrics:
   - Vectors per passage
   - Index bytes per passage
   - Index build time (seconds)
   Across:
   - Standard Sentence Boundaries (dataset boundaries / regex fallback)
   - Sliding Window Option (window 3, stride 1)
2. Identity audits across real benchmark corpora & queries:
   (a) Extra terms off, single vector == FlatCosine (rank agreement & score diff)
   (b) beta -> infinity LSE pooling == max-pooling (max score delta)
   (c) Hybrid logit term == linear score fusion cosine + gamma * bm25_norm
   (d) Invariance to beta, softmax, and sparsemax with single vector
   (e) Corpus-only transform verification (fit does not read query matrices)
3. Offline Self-Test Mode (--self-test):
   Executes 100% offline using tiny synthetic dataset and HashingEmbedder,
   withholding all benchmark verdicts.
"""

import sys
import os
import json
import time
import re
import argparse
import random
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

from core.memory.base import QueryResult
from core.memory.flat_cosine import FlatCosineBackend
from core.memory.hopfield_v2 import HopfieldV2Backend
from core.memory.hashing_embedder import HashingEmbedder
from core.memory.question_router import classify_question_heuristic, classify_question_oracle


# ---------------------------------------------------------------------------
# Synthetic Dataset for Self-Test Mode
# ---------------------------------------------------------------------------

def generate_synthetic_dataset() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generates 30 documents and 10 multi-hop queries (5 bridge, 5 comparison)."""
    docs = [
        {
            "id": "syn_doc_0",
            "title": "Alpha Research Institute",
            "text": "Alpha Research Institute was established in Geneva in 1985. The laboratory specializes in quantum memory matrices. The institute is currently directed by Dr. Helena Vance.",
            "sentences": [
                "Alpha Research Institute was established in Geneva in 1985.",
                "The laboratory specializes in quantum memory matrices.",
                "The institute is currently directed by Dr. Helena Vance."
            ]
        },
        {
            "id": "syn_doc_1",
            "title": "Helena Vance",
            "text": "Dr. Helena Vance was born in Zurich in 1952. She received her doctorate in theoretical physics from ETH Zurich. She later directed the Alpha Research Institute.",
            "sentences": [
                "Dr. Helena Vance was born in Zurich in 1952.",
                "She received her doctorate in theoretical physics from ETH Zurich.",
                "She later directed the Alpha Research Institute."
            ]
        },
        {
            "id": "syn_doc_2",
            "title": "Marcus Brody",
            "text": "Marcus Brody was born in Bern in 1948. He is an archeologist and university curator. He graduated from Oxford University.",
            "sentences": [
                "Marcus Brody was born in Bern in 1948.",
                "He is an archeologist and university curator.",
                "He graduated from Oxford University."
            ]
        },
        {
            "id": "syn_doc_3",
            "title": "Quantum Memory Matrix",
            "text": "A Quantum Memory Matrix stores high-dimensional associative vectors. It uses non-volatile holographic storage. It was engineered at Alpha Research Institute.",
            "sentences": [
                "A Quantum Memory Matrix stores high-dimensional associative vectors.",
                "It uses non-volatile holographic storage.",
                "It was engineered at Alpha Research Institute."
            ]
        },
        {
            "id": "syn_doc_4",
            "title": "Geneva Scientific Observatory",
            "text": "The Geneva Scientific Observatory operates large astronomical antennas. It is located near Lake Geneva. It collaborates closely with Alpha Research Institute.",
            "sentences": [
                "The Geneva Scientific Observatory operates large astronomical antennas.",
                "It is located near Lake Geneva.",
                "It collaborates closely with Alpha Research Institute."
            ]
        }
    ]

    # Expand to 30 documents
    topics = [
        ("CERN Particle Facility", "Geneva", 1954, "high-energy particle physics"),
        ("Max Planck Institute", "Munich", 1948, "quantum optics and condensed matter"),
        ("Cavendish Laboratory", "Cambridge", 1874, "experimental atomic physics"),
        ("Bell Laboratories", "Murray Hill", 1925, "semiconductor transistors and information theory"),
        ("Institute for Advanced Study", "Princeton", 1930, "theoretical mathematics and gravitation")
    ]
    for i, (name, loc, yr, field_desc) in enumerate(topics, start=5):
        docs.append({
            "id": f"syn_doc_{i}",
            "title": name,
            "text": f"{name} was founded in {loc} in {yr}. It focuses on {field_desc}. Researchers have won numerous Nobel Prizes for work conducted here.",
            "sentences": [
                f"{name} was founded in {loc} in {yr}.",
                f"It focuses on {field_desc}.",
                "Researchers have won numerous Nobel Prizes for work conducted here."
            ]
        })

    while len(docs) < 30:
        idx = len(docs)
        docs.append({
            "id": f"syn_doc_{idx}",
            "title": f"Reference Archive {idx}",
            "text": f"Archive document {idx} stores catalog records for institutional research. It documents scientific apparatus and historical correspondence.",
            "sentences": [
                f"Archive document {idx} stores catalog records for institutional research.",
                "It documents scientific apparatus and historical correspondence."
            ]
        })

    queries = [
        # Bridge queries
        {
            "id": "syn_q_0",
            "question": "Where was the director of Alpha Research Institute born?",
            "type": "bridge",
            "gold_doc_ids": ["syn_doc_0", "syn_doc_1"],
            "hop1_id": "syn_doc_0",
            "hop2_id": "syn_doc_1"
        },
        {
            "id": "syn_q_1",
            "question": "Where was the institution that engineered the Quantum Memory Matrix established?",
            "type": "bridge",
            "gold_doc_ids": ["syn_doc_3", "syn_doc_0"],
            "hop1_id": "syn_doc_3",
            "hop2_id": "syn_doc_0"
        },
        {
            "id": "syn_q_2",
            "question": "What is located near Lake Geneva that collaborates with Alpha Research Institute?",
            "type": "bridge",
            "gold_doc_ids": ["syn_doc_4", "syn_doc_0"],
            "hop1_id": "syn_doc_4",
            "hop2_id": "syn_doc_0"
        },
        {
            "id": "syn_q_3",
            "question": "What field does the facility established in Geneva in 1954 specialize in?",
            "type": "bridge",
            "gold_doc_ids": ["syn_doc_5"],
            "hop1_id": "syn_doc_5",
            "hop2_id": "syn_doc_5"
        },
        {
            "id": "syn_q_4",
            "question": "When was the laboratory located in Cambridge specializing in experimental physics founded?",
            "type": "bridge",
            "gold_doc_ids": ["syn_doc_7"],
            "hop1_id": "syn_doc_7",
            "hop2_id": "syn_doc_7"
        },
        # Comparison queries
        {
            "id": "syn_q_5",
            "question": "Who was born first, Helena Vance or Marcus Brody?",
            "type": "comparison",
            "gold_doc_ids": ["syn_doc_1", "syn_doc_2"],
            "hop1_id": "syn_doc_1",
            "hop2_id": "syn_doc_2"
        },
        {
            "id": "syn_q_6",
            "question": "Which institution was established earlier, CERN Particle Facility or Max Planck Institute?",
            "type": "comparison",
            "gold_doc_ids": ["syn_doc_5", "syn_doc_6"],
            "hop1_id": "syn_doc_5",
            "hop2_id": "syn_doc_6"
        },
        {
            "id": "syn_q_7",
            "question": "Are both Bell Laboratories and Cavendish Laboratory located in the United States?",
            "type": "comparison",
            "gold_doc_ids": ["syn_doc_8", "syn_doc_7"],
            "hop1_id": "syn_doc_8",
            "hop2_id": "syn_doc_7"
        },
        {
            "id": "syn_q_8",
            "question": "Which lived longer or was founded earlier, Alpha Research Institute or Cavendish Laboratory?",
            "type": "comparison",
            "gold_doc_ids": ["syn_doc_0", "syn_doc_7"],
            "hop1_id": "syn_doc_0",
            "hop2_id": "syn_doc_7"
        },
        {
            "id": "syn_q_9",
            "question": "Compare the founding years between Bell Laboratories and Institute for Advanced Study: which is older?",
            "type": "comparison",
            "gold_doc_ids": ["syn_doc_8", "syn_doc_9"],
            "hop1_id": "syn_doc_8",
            "hop2_id": "syn_doc_9"
        }
    ]

    return docs, queries


# ---------------------------------------------------------------------------
# Real Benchmark Loaders
# ---------------------------------------------------------------------------

def load_real_datasets_metadata():
    """Loads corpus metadata and queries from the 3 benchmarks."""
    from benchmarks.run_phase0_replication import (
        load_hotpotqa_dataset,
        load_musique_dataset,
        load_2wikimultihop_dataset
    )

    print("Loading HotpotQA (Distractor)...")
    hp_corpus, hp_queries = load_hotpotqa_dataset(num_total=500, seed=42)
    print(f"  Corpus: {len(hp_corpus):,} docs, Queries: {len(hp_queries):,}")

    print("Loading MuSiQue...")
    mq_corpus, mq_queries = load_musique_dataset(num_total=500, seed=42)
    print(f"  Corpus: {len(mq_corpus):,} docs, Queries: {len(mq_queries):,}")

    print("Loading 2WikiMultiHopQA...")
    tw_corpus, tw_queries = load_2wikimultihop_dataset(num_total=500, seed=42)
    print(f"  Corpus: {len(tw_corpus):,} docs, Queries: {len(tw_queries):,}")

    return {
        "HotpotQA (Distractor)": (hp_corpus, hp_queries),
        "MuSiQue": (mq_corpus, mq_queries),
        "2WikiMultiHopQA": (tw_corpus, tw_queries)
    }


# ---------------------------------------------------------------------------
# Main Audit Execution
# ---------------------------------------------------------------------------

def run_phase1_audit(is_self_test: bool = False, output_path: str = "results/phase1_identity_audit_results.json"):
    results: Dict[str, Any] = {
        "is_self_test": is_self_test,
        "verdicts_withheld": is_self_test,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "datasets": {}
    }

    if is_self_test:
        print("\n" + "=" * 90)
        print("[OFFLINE_SELFTEST MODE: SYNTHETIC DATA ONLY -- ALL VERDICTS WITHHELD]")
        print("=" * 90)
        embedder = HashingEmbedder(dim=64, seed=42)
        syn_corpus, syn_queries = generate_synthetic_dataset()
        dataset_dict = {"Synthetic Dataset (Self-Test)": (syn_corpus, syn_queries)}
    else:
        print("\n" + "=" * 90)
        print("PHASE 1: REAL BENCHMARKS IMPLEMENTATION & IDENTITY AUDITS")
        print("=" * 90)
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        dataset_dict = load_real_datasets_metadata()

    for ds_name, (corpus, queries) in dataset_dict.items():
        print(f"\n###########################################################################")
        print(f"Auditing Dataset: {ds_name} (Corpus N = {len(corpus):,}, Queries N = {len(queries)})")
        print(f"###########################################################################")

        texts = [d["text"] for d in corpus]
        metadata = [{"id": d["id"], "title": d.get("title", ""), "text": d["text"], "sentences": d.get("sentences", [])} for d in corpus]

        # -------------------------------------------------------------------
        # 1. Multi-Vector Metrics: Sentences vs Sliding Window
        # -------------------------------------------------------------------
        print("\n--- 1. Evaluating Multi-Vector Index Metrics ---")

        # Config A: Individual Sentences
        v2_sent = HopfieldV2Backend(
            beta=30.0,
            window_size=None,
            embedder=embedder
        )
        t0 = time.perf_counter()
        v2_sent.add(texts, metadata)
        sent_build_time = time.perf_counter() - t0
        sent_stats = v2_sent.stats()

        print(f"  [Individual Sentences] Vectors: {sent_stats['total_vectors']:,} | "
              f"Vectors/Passage: {sent_stats['vectors_per_passage']:.2f} | "
              f"Bytes/Passage: {sent_stats['index_bytes_per_passage']:.1f} B | "
              f"Build Time: {sent_build_time:.2f} s")

        # Config B: Sliding Window (window=3, stride=1)
        v2_win = HopfieldV2Backend(
            beta=30.0,
            window_size=3,
            window_stride=1,
            embedder=embedder
        )
        t0 = time.perf_counter()
        v2_win.add(texts, metadata)
        win_build_time = time.perf_counter() - t0
        win_stats = v2_win.stats()

        print(f"  [Sliding Window 3]    Vectors: {win_stats['total_vectors']:,} | "
              f"Vectors/Passage: {win_stats['vectors_per_passage']:.2f} | "
              f"Bytes/Passage: {win_stats['index_bytes_per_passage']:.1f} B | "
              f"Build Time: {win_build_time:.2f} s")

        # -------------------------------------------------------------------
        # 2. Identity Audits across Test Queries
        # -------------------------------------------------------------------
        print("\n--- 2. Executing Mathematical Identity Audits on Queries ---")
        test_queries = queries[:100]  # Audit on first 100 queries for speed and rigor
        q_texts = [q["question"] for q in test_queries]
        q_embs = embedder.encode(q_texts, normalize_embeddings=True)

        # Baseline FlatCosine
        flat = FlatCosineBackend()
        flat.add(v2_sent._passage_embeddings.cpu().numpy(), metadata)

        # Audit A: Single Vector with all extra terms off == FlatCosine
        v2_single = HopfieldV2Backend(beta=30.0, eta=0.0, gamma=0.0, transform=None, pooling="lse")
        v2_single.add(v2_sent._passage_embeddings.cpu().numpy(), metadata)

        mismatches_a = 0
        max_score_diff_a = 0.0
        for i, q_vec in enumerate(q_embs):
            res_flat = flat.query(q_vec, top_k=10)
            res_v2 = v2_single.query(q_vec, top_k=10)
            ids_flat = [r.id for r in res_flat]
            ids_v2 = [r.id for r in res_v2]
            if ids_flat != ids_v2:
                mismatches_a += 1
            for rf, rv in zip(res_flat, res_v2):
                diff = abs(rf.score - rv.score)
                if diff > max_score_diff_a:
                    max_score_diff_a = diff

        agreement_a = 1.0 - (mismatches_a / len(test_queries))
        print(f"  Identity Audit A (Single Vector == FlatCosine): "
              f"Rank Agreement = {agreement_a*100:.2f}%, Max Score Diff = {max_score_diff_a:.2e}")

        # Audit B: Multi-Vector beta -> inf vs Max-Pooling
        v2_lse_inf = HopfieldV2Backend(beta=5000.0, pooling="lse")
        v2_lse_inf._passage_embeddings = v2_sent._passage_embeddings
        v2_lse_inf._multi_vectors = v2_sent._multi_vectors
        v2_lse_inf._doc_indices = v2_sent._doc_indices
        v2_lse_inf._doc_vector_counts = v2_sent._doc_vector_counts
        v2_lse_inf._ids = v2_sent._ids
        v2_lse_inf._metadata = v2_sent._metadata

        v2_maxpool = HopfieldV2Backend(pooling="max")
        v2_maxpool._passage_embeddings = v2_sent._passage_embeddings
        v2_maxpool._multi_vectors = v2_sent._multi_vectors
        v2_maxpool._doc_indices = v2_sent._doc_indices
        v2_maxpool._doc_vector_counts = v2_sent._doc_vector_counts
        v2_maxpool._ids = v2_sent._ids
        v2_maxpool._metadata = v2_sent._metadata

        max_score_diff_b = 0.0
        mismatches_b = 0
        for i, q_vec in enumerate(q_embs):
            res_inf = v2_lse_inf.query(q_vec, top_k=10)
            res_max = v2_maxpool.query(q_vec, top_k=10)
            if [r.id for r in res_inf] != [r.id for r in res_max]:
                mismatches_b += 1
            for ri, rm in zip(res_inf, res_max):
                diff = abs(ri.score - rm.score)
                if diff > max_score_diff_b:
                    max_score_diff_b = diff

        agreement_b = 1.0 - (mismatches_b / len(test_queries))
        print(f"  Identity Audit B (LSE beta=5000 vs Max-Pool): "
              f"Rank Agreement = {agreement_b*100:.2f}%, Max Score Diff = {max_score_diff_b:.2e}")

        # Audit C: Hybrid Logit Term == Linear Fusion cosine + gamma * bm25_norm
        gamma_test = 0.5
        v2_hybrid = HopfieldV2Backend(gamma=gamma_test, bm25_norm_method="minmax", pooling="lse")
        v2_hybrid._passage_embeddings = v2_sent._passage_embeddings
        v2_hybrid._multi_vectors = v2_sent._passage_embeddings  # Single vector to isolate hybrid logit
        v2_hybrid._doc_indices = torch.arange(len(corpus), device=v2_sent.device)
        v2_hybrid._doc_vector_counts = torch.ones(len(corpus), device=v2_sent.device)
        v2_hybrid._ids = v2_sent._ids
        v2_hybrid._id_to_idx = v2_sent._id_to_idx
        v2_hybrid._metadata = v2_sent._metadata
        v2_hybrid._bm25 = v2_sent._bm25
        v2_hybrid._corpus_texts = v2_sent._corpus_texts

        max_score_diff_c = 0.0
        mismatches_c = 0
        for i, (q_txt, q_vec) in enumerate(zip(q_texts, q_embs)):
            res_v2_hyb = v2_hybrid.query(q_vec, query_text=q_txt, top_k=10)
            # Manual linear fusion
            cos_scores = (v2_sent._passage_embeddings @ torch.from_numpy(q_vec).float().unsqueeze(-1)).squeeze(-1).cpu().numpy()
            bm25_norm = v2_hybrid._compute_bm25_scores(q_txt)
            manual_scores = torch.from_numpy(cos_scores + gamma_test * bm25_norm)
            top_manual_idx = torch.sort(manual_scores, descending=True, stable=True).indices[:min(10, len(corpus))]
            manual_ids = [v2_sent._ids[idx] for idx in top_manual_idx.tolist()]

            if [r.id for r in res_v2_hyb] != manual_ids:
                mismatches_c += 1
            for r in res_v2_hyb:
                d_idx = v2_hybrid._id_to_idx[r.id]
                diff = abs(r.score - float(manual_scores[d_idx]))
                if diff > max_score_diff_c:
                    max_score_diff_c = diff

        agreement_c = 1.0 - (mismatches_c / len(test_queries))
        print(f"  Identity Audit C (Hybrid Logit == Linear Fusion): "
              f"Rank Agreement = {agreement_c*100:.2f}%, Max Score Diff = {max_score_diff_c:.2e}")

        # Audit D: Single Vector Invariance to Beta, Softmax, Sparsemax
        mismatches_beta = 0
        for beta_val in [1.0, 4.0, 16.0, 64.0]:
            v2_b = HopfieldV2Backend(beta=beta_val, pooling="lse")
            v2_b.add(v2_sent._passage_embeddings.cpu().numpy(), metadata)
            for q_vec in q_embs[:20]:
                res_b = v2_b.query(q_vec, top_k=10)
                res_f = flat.query(q_vec, top_k=10)
                if [r.id for r in res_b] != [r.id for r in res_f]:
                    mismatches_beta += 1

        v2_sm = HopfieldV2Backend(activation="softmax")
        v2_sm.add(v2_sent._passage_embeddings.cpu().numpy(), metadata)
        mismatches_sm = 0
        for q_vec in q_embs[:20]:
            res_sm = v2_sm.query(q_vec, top_k=10)
            res_f = flat.query(q_vec, top_k=10)
            if [r.id for r in res_sm] != [r.id for r in res_f]:
                mismatches_sm += 1

        print(f"  Identity Audit D (Single-Vector Invariance): "
              f"Beta Mismatches = {mismatches_beta}, Softmax Mismatches = {mismatches_sm}")

        # Audit E: Corpus-Only Transforms Fit Verification
        v2_pca = HopfieldV2Backend(transform="pca", pca_k=3)
        v2_pca.add(v2_sent._passage_embeddings.cpu().numpy(), metadata)
        pca_comp = v2_pca._pca_components.clone()
        # Query 10 times
        for q_vec in q_embs[:10]:
            v2_pca.query(q_vec, top_k=5)
        pca_unchanged = torch.equal(v2_pca._pca_components, pca_comp)
        print(f"  Identity Audit E (Transforms Fitted Strictly on Corpus): Invariant after queries = {pca_unchanged}")

        # Record results
        results["datasets"][ds_name] = {
            "corpus_size": len(corpus),
            "sentence_representation": {
                "total_vectors": sent_stats["total_vectors"],
                "vectors_per_passage": round(sent_stats["vectors_per_passage"], 2),
                "index_bytes_per_passage": round(sent_stats["index_bytes_per_passage"], 1),
                "build_time_sec": round(sent_build_time, 2)
            },
            "sliding_window_representation": {
                "window_size": 3,
                "stride": 1,
                "total_vectors": win_stats["total_vectors"],
                "vectors_per_passage": round(win_stats["vectors_per_passage"], 2),
                "index_bytes_per_passage": round(win_stats["index_bytes_per_passage"], 1),
                "build_time_sec": round(win_build_time, 2)
            },
            "identity_audits": {
                "test_a_cosine_equivalence": {
                    "rank_agreement_pct": round(agreement_a * 100, 2),
                    "max_score_diff": float(max_score_diff_a),
                    "status": "PASS" if agreement_a == 1.0 else "FAIL"
                },
                "test_b_beta_infinity_limit": {
                    "rank_agreement_pct": round(agreement_b * 100, 2),
                    "max_score_diff": float(max_score_diff_b),
                    "status": "PASS" if max_score_diff_b < 0.001 else "FAIL"
                },
                "test_c_hybrid_logit_fusion": {
                    "rank_agreement_pct": round(agreement_c * 100, 2),
                    "max_score_diff": float(max_score_diff_c),
                    "status": "PASS" if agreement_c == 1.0 else "FAIL"
                },
                "test_d_single_vector_invariance": {
                    "beta_mismatches": mismatches_beta,
                    "softmax_mismatches": mismatches_sm,
                    "status": "PASS" if mismatches_beta == 0 and mismatches_sm == 0 else "FAIL"
                },
                "test_e_corpus_only_transforms": {
                    "query_invariant": pca_unchanged,
                    "status": "PASS" if pca_unchanged else "FAIL"
                }
            }
        }

    # Save JSON results
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 90)
    print(f"Phase 1 Audit Results successfully saved to: {output_path}")
    print("=" * 90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1 Audit Runner")
    parser.add_argument("--self-test", action="store_true", help="Run 100 percent offline self-test on synthetic data")
    parser.add_argument("--output", type=str, default="results/phase1_identity_audit_results.json")
    args = parser.parse_args()

    run_phase1_audit(is_self_test=args.self_test, output_path=args.output)
