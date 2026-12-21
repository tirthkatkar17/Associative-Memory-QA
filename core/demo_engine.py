"""
core/demo_engine.py
Interactive live multi-hop retrieval engine over a pooled benchmark corpus.
Supports:
- cosine (single-hop baseline)
- hybrid (single-hop RRF: cosine + BM25)
- g2e (two-hop greedy: hybrid p1 -> text expansion -> masked cosine -> RRF fusion)
- r1_k10 / r1_k20 / r1_k50 (cross-encoder reranked p1 -> text expansion -> masked cosine -> RRF fusion)

Features:
- Lazy model loading
- Corpus embeddings caching
- Deterministic fallback if PyTorch / SentenceTransformers is unavailable
- Latency breakdown per stage (encoding, retrieval, rerank, total)
"""

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
from collections import Counter
import numpy as np

DATA_DIR = Path("data")
CORPUS_PATH = DATA_DIR / "demo_corpus.json"
QUESTIONS_PATH = DATA_DIR / "demo_questions.json"
EMBS_CACHE_PATH = DATA_DIR / "demo_corpus_embs.npy"


class SimpleBM25:
    """Okapi BM25 implementation with regex tokenization matching project conventions."""

    def __init__(self, corpus_texts: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [re.findall(r"\w+", text.lower()) for text in corpus_texts]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 1.0
        self.N = len(self.doc_tokens)
        self.df = Counter()
        for toks in self.doc_tokens:
            for term in set(toks):
                self.df[term] += 1
        self.idf = {
            t: math.log((self.N - freq + 0.5) / (freq + 0.5) + 1.0)
            for t, freq in self.df.items()
        }

    def score(self, query: str) -> np.ndarray:
        q_tokens = re.findall(r"\w+", query.lower())
        scores = np.zeros(self.N, dtype=np.float32)
        for q in q_tokens:
            if q not in self.idf:
                continue
            idf_val = self.idf[q]
            for i, doc_toks in enumerate(self.doc_tokens):
                f = doc_toks.count(q)
                if f > 0:
                    denom = f + self.k1 * (1 - self.b + self.b * self.doc_lens[i] / self.avgdl)
                    scores[i] += idf_val * (f * (self.k1 + 1)) / denom
        return scores


class DemoEngine:
    """Singleton engine managing models, corpus embeddings, and multi-hop retrieval pipelines."""

    _instance = None

    def __init__(self):
        self.corpus: List[Dict[str, Any]] = []
        self.questions: List[Dict[str, Any]] = []
        self.corpus_embs: Optional[np.ndarray] = None
        self.bm25: Optional[SimpleBM25] = None
        self.bi_encoder = None
        self.cross_encoder = None
        self.use_fallback = False
        self.load_status = {
            "corpus_loaded": False,
            "questions_loaded": False,
            "bi_encoder_loaded": False,
            "cross_encoder_loaded": False,
            "mode": "uninitialized"
        }
        self._initialize_data()

    @classmethod
    def get_instance(cls) -> "DemoEngine":
        if cls._instance is None:
            cls._instance = DemoEngine()
        return cls._instance

    def _initialize_data(self):
        """Loads corpus, questions, and BM25 index."""
        if CORPUS_PATH.exists():
            try:
                with open(CORPUS_PATH, "r", encoding="utf-8") as f:
                    self.corpus = json.load(f).get("corpus", [])
                corpus_texts = [f"{d['title']} {d['text']}" for d in self.corpus]
                self.bm25 = SimpleBM25(corpus_texts)
                self.load_status["corpus_loaded"] = True
            except Exception:
                self.corpus = []

        if QUESTIONS_PATH.exists():
            try:
                with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
                    self.questions = json.load(f).get("questions", [])
                self.load_status["questions_loaded"] = True
            except Exception:
                self.questions = []

    def _ensure_models(self):
        """Lazily loads neural models or falls back to deterministic hashing."""
        if self.load_status["mode"] != "uninitialized":
            return

        try:
            from sentence_transformers import SentenceTransformer, CrossEncoder
            self.bi_encoder = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
            self.load_status["bi_encoder_loaded"] = True
            try:
                self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", local_files_only=True)
                self.load_status["cross_encoder_loaded"] = True
            except Exception:
                self.cross_encoder = None
            self.load_status["mode"] = "neural"
        except Exception:
            self.use_fallback = True
            self.load_status["mode"] = "fallback"

        # Precompute or load corpus embeddings
        if self.corpus:
            corpus_texts = [f"{d['title']} {d['text']}" for d in self.corpus]
            if not self.use_fallback and self.bi_encoder is not None:
                if EMBS_CACHE_PATH.exists():
                    try:
                        self.corpus_embs = np.load(EMBS_CACHE_PATH)
                    except Exception:
                        self.corpus_embs = None
                if self.corpus_embs is None or self.corpus_embs.shape[0] != len(self.corpus):
                    self.corpus_embs = self.bi_encoder.encode(corpus_texts, normalize_embeddings=True)
                    try:
                        np.save(EMBS_CACHE_PATH, self.corpus_embs)
                    except Exception:
                        pass
            else:
                # Deterministic term-frequency pseudo-embedding fallback
                self.corpus_embs = self._compute_fallback_embs(corpus_texts)

    def _compute_fallback_embs(self, texts: List[str]) -> np.ndarray:
        """Deterministic fallback embedding using character & word hashes."""
        dim = 64
        embs = np.zeros((len(texts), dim), dtype=np.float32)
        for i, text in enumerate(texts):
            words = re.findall(r"\w+", text.lower())
            for w in words:
                h = hash(w) % dim
                embs[i, h] += 1.0
            norm = np.linalg.norm(embs[i])
            if norm > 0:
                embs[i] /= norm
        return embs

    def _encode_text(self, text: str) -> np.ndarray:
        """Encodes a single query string."""
        if not self.use_fallback and self.bi_encoder is not None:
            return self.bi_encoder.encode(text, normalize_embeddings=True)
        else:
            return self._compute_fallback_embs([text])[0]

    def _cross_encoder_rerank(self, query: str, candidate_indices: List[int]) -> List[int]:
        """Reranks candidate documents with cross-encoder; falls back to lexical alignment."""
        if not candidate_indices:
            return []
        if not self.use_fallback and self.cross_encoder is not None:
            pairs = [(query, f"{self.corpus[idx]['title']}: {self.corpus[idx]['text']}") for idx in candidate_indices]
            scores = self.cross_encoder.predict(pairs)
            sorted_candidates = [idx for _, idx in sorted(zip(scores, candidate_indices), key=lambda x: -x[0])]
            return sorted_candidates
        else:
            # Fallback reranking: title token match bonus + text overlap
            q_tokens = set(re.findall(r"\w+", query.lower()))
            scores = []
            for idx in candidate_indices:
                doc = self.corpus[idx]
                t_tokens = set(re.findall(r"\w+", doc["title"].lower()))
                b_tokens = set(re.findall(r"\w+", doc["text"].lower()))
                s = len(q_tokens & t_tokens) * 3.0 + len(q_tokens & b_tokens) * 0.5
                scores.append(s)
            sorted_candidates = [idx for _, idx in sorted(zip(scores, candidate_indices), key=lambda x: -x[0])]
            return sorted_candidates

    def execute_query(
        self,
        question: str,
        pipeline: str = "r1_k10",
        gold_titles: Optional[List[str]] = None,
        gold_doc_ids: Optional[List[str]] = None,
        show_gold: bool = False
    ) -> Dict[str, Any]:
        """Executes retrieval pipeline over the pooled demo corpus."""
        self._ensure_models()
        t_start = time.perf_counter()

        if not self.corpus:
            return {
                "error": "Demo corpus is empty or missing. Run scripts/build_demo_assets.py first.",
                "disclaimer": "Demo, not a benchmark result: interactive multi-hop retrieval over pooled corpus (single query)."
            }

        gold_titles_norm = {t.lower() for t in (gold_titles or [])}
        gold_ids_set = set(gold_doc_ids or [])

        timing = {
            "encoding_ms": 0.0,
            "retrieval_ms": 0.0,
            "rerank_ms": 0.0,
            "total_ms": 0.0
        }

        # Step 1 Encoding
        t0 = time.perf_counter()
        q1_emb = self._encode_text(question)
        timing["encoding_ms"] += (time.perf_counter() - t0) * 1000.0

        # Step 1 Retrieval
        t0 = time.perf_counter()
        cos_scores = np.dot(self.corpus_embs, q1_emb)
        cos_ranks = np.argsort(-cos_scores)
        bm25_scores = self.bm25.score(question) if self.bm25 else np.zeros(len(self.corpus))
        bm25_ranks = np.argsort(-bm25_scores)

        # Build Step 1 hybrid ranking
        hybrid_scores = {}
        for r, idx in enumerate(cos_ranks, 1):
            hybrid_scores[idx] = hybrid_scores.get(idx, 0.0) + 1.0 / (60.0 + r)
        for r, idx in enumerate(bm25_ranks, 1):
            hybrid_scores[idx] = hybrid_scores.get(idx, 0.0) + 1.0 / (60.0 + r)
        step1_hybrid_ranks = [idx for idx, _ in sorted(hybrid_scores.items(), key=lambda x: -x[1])]
        timing["retrieval_ms"] += (time.perf_counter() - t0) * 1000.0

        pipeline = pipeline.lower()
        p1_doc = None
        step2_query = None
        step1_final_ranks = step1_hybrid_ranks
        step2_ranks = []
        final_ranks = []

        if pipeline == "cosine":
            final_ranks = cos_ranks.tolist()
            p1_doc = None
        elif pipeline == "hybrid":
            final_ranks = step1_hybrid_ranks
            p1_doc = None
        else:
            # Multi-hop pipelines: g2e or r1_k*
            if pipeline == "g2e":
                p1_idx = step1_hybrid_ranks[0]
                p1_doc = {
                    "id": self.corpus[p1_idx]["id"],
                    "title": self.corpus[p1_idx]["title"],
                    "text": self.corpus[p1_idx]["text"],
                    "score": float(hybrid_scores[p1_idx]),
                    "selection_method": "Hybrid Top-1 (G2)"
                }
                step1_final_ranks = step1_hybrid_ranks
            else:
                # R1 reranked: parse K from pipeline (r1_k10, r1_k20, r1_k50)
                k_val = 10
                if "k20" in pipeline:
                    k_val = 20
                elif "k50" in pipeline:
                    k_val = 50
                k_val = min(k_val, len(step1_hybrid_ranks))

                candidates = step1_hybrid_ranks[:k_val]
                t0 = time.perf_counter()
                reranked_candidates = self._cross_encoder_rerank(question, candidates)
                timing["rerank_ms"] += (time.perf_counter() - t0) * 1000.0

                p1_idx = reranked_candidates[0]
                p1_doc = {
                    "id": self.corpus[p1_idx]["id"],
                    "title": self.corpus[p1_idx]["title"],
                    "text": self.corpus[p1_idx]["text"],
                    "score": 1.0,
                    "selection_method": f"Cross-Encoder Top-1 (R1-K{k_val})"
                }
                # Step 1 final list: reranked top-K + rest of hybrid list
                step1_final_ranks = reranked_candidates + step1_hybrid_ranks[k_val:]

            # Step 2: Query reformulation q2 = q + " " + text(p1)
            p1_text = f"{p1_doc['title']}: {p1_doc['text']}"
            step2_query = f"{question} {p1_text}"

            t0 = time.perf_counter()
            q2_emb = self._encode_text(step2_query)
            timing["encoding_ms"] += (time.perf_counter() - t0) * 1000.0

            # Step 2 Cosine retrieval with p1 MASKED
            t0 = time.perf_counter()
            q2_scores = np.dot(self.corpus_embs, q2_emb).copy()
            # Mask p1 so it cannot be selected as hop 2
            q2_scores[p1_idx] = -1e9
            step2_sorted = np.argsort(-q2_scores)
            step2_ranks = [idx for idx in step2_sorted if idx != p1_idx]
            timing["retrieval_ms"] += (time.perf_counter() - t0) * 1000.0

            # Step 3: RRF Fusion of top_s1 and top_s2 (matching Phase 1 RRF_top10 standard)
            t0 = time.perf_counter()
            top_s1 = step1_final_ranks[:10]
            top_s2 = step2_ranks[:10]
            fused_scores = {}
            for r, idx in enumerate(top_s1):
                fused_scores[idx] = fused_scores.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            for r, idx in enumerate(top_s2):
                fused_scores[idx] = fused_scores.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
            
            # Sort top items desc by RRF score, then stable by idx
            sorted_fused = sorted(fused_scores.keys(), key=lambda x: (-fused_scores[x], x))
            
            # Fill any remaining slots up to corpus length from step1_final_ranks
            seen = set(sorted_fused)
            remaining = [idx for idx in step1_final_ranks if idx not in seen]
            final_ranks = sorted_fused + remaining
            timing["retrieval_ms"] += (time.perf_counter() - t0) * 1000.0

        timing["total_ms"] = (time.perf_counter() - t_start) * 1000.0

        # Build Top-10 output
        top10_list = []
        gold_count = 0
        step1_rank_map = {idx: r for r, idx in enumerate(step1_final_ranks, 1)}
        step2_rank_map = {idx: r for r, idx in enumerate(step2_ranks, 1)} if step2_ranks else {}

        for rank, idx in enumerate(final_ranks[:10], 1):
            doc = self.corpus[idx]
            is_gold = (doc["title"].lower() in gold_titles_norm) or (doc["id"] in gold_ids_set)
            if is_gold:
                gold_count += 1
            is_p1 = (p1_doc is not None and doc["id"] == p1_doc["id"])

            s2_rank = "Masked" if is_p1 else step2_rank_map.get(idx, "-")

            top10_list.append({
                "rank": rank,
                "id": doc["id"],
                "title": doc["title"],
                "snippet": doc["text"][:180] + ("..." if len(doc["text"]) > 180 else ""),
                "score": round(float(hybrid_scores[idx] if pipeline == "hybrid" else (cos_scores[idx] if pipeline == "cosine" else fused_scores.get(idx, 0.0))), 4),
                "is_gold": is_gold,
                "is_p1": is_p1,
                "step1_rank": step1_rank_map.get(idx, "-"),
                "step2_rank": s2_rank
            })

        # Helper to format top-5 for step inspection
        def _format_step_list(indices):
            res = []
            for r, idx in enumerate(indices[:5], 1):
                d = self.corpus[idx]
                res.append({
                    "rank": r,
                    "id": d["id"],
                    "title": d["title"],
                    "is_gold": (d["title"].lower() in gold_titles_norm) or (d["id"] in gold_ids_set)
                })
            return res

        return {
            "disclaimer": "Demo, not a benchmark result: interactive multi-hop retrieval over pooled corpus (single query).",
            "pipeline": pipeline,
            "question": question,
            "show_gold": show_gold,
            "gold_titles": gold_titles or [],
            "gold_found_in_top10": gold_count,
            "total_gold_count": len(gold_titles or []),
            "p1": p1_doc,
            "step2_query": step2_query,
            "latency_split": {
                "encoding_ms": round(timing["encoding_ms"], 1),
                "retrieval_ms": round(timing["retrieval_ms"], 1),
                "rerank_ms": round(timing["rerank_ms"], 1),
                "total_ms": round(timing["total_ms"], 1)
            },
            "step1_top5": _format_step_list(step1_final_ranks),
            "step2_top5": _format_step_list(step2_ranks) if step2_ranks else [],
            "top10": top10_list
        }
