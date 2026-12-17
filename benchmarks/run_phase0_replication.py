"""
Phase 0: Setup and Replication Gate Runner.

Replicates multi-hop retrieval benchmark across:
1. HotpotQA (distractor setting, corpus N=4,922, dev N=200, test N=300)
2. MuSiQue (corpus N=6,950, dev N=200, test N=300)
3. 2WikiMultiHopQA (corpus N=3,196, dev N=200, test N=300)

Replication Gate:
- Method A All@10 within +-0.5 point of earlier run (69.33 / 23.67 / 42.67)
- Method E All@10 within +-0.5 point of earlier run (74.00 / 27.33 / 55.00)
- D-E paired diff within +-0.5 point of earlier run (-4.00 / -1.33 / -5.00)

Adds Missing Baselines:
- G2->E: Hybrid dense+BM25 first stage picks p1, then iterative text step 2
- E-oracle: Iterative text with the TRUE gold hop-1 passage
- E': Iterative text with RRF k=60 fusion

Saves full results to results/phase0_replication_results.json.
"""

import sys
import os

sys.stdout.reconfigure(encoding="utf-8")
import json
import time
import math
import random
import re
import hashlib
import platform
from pathlib import Path
from typing import Dict, Any, List, Tuple, Set, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn.functional as F
import datasets
from rank_bm25 import BM25Okapi
from huggingface_hub import hf_hub_download
import sentence_transformers
import transformers

from core.embeddings import EmbeddingEngine
from core.memory.base import QueryResult
from core.memory.flat_cosine import FlatCosineBackend
from core.memory.bm25_backend import BM25Backend
from core.memory.hybrid_rrf import HybridRRFBackend
from core.memory.hopfield_residual import HopfieldResidualBackend
from core.memory.multihop_vector_mixing import MultiHopVectorMixingBackend
from core.memory.iterative_text import IterativeTextBackend

CACHE_DIR = Path("data/embedding_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def compute_wilson_ci(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Compute 95% Wilson score confidence interval for a proportion."""
    if n == 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2 * n)) / denom
    spread = (z * math.sqrt((p * (1.0 - p) + (z**2) / (4 * n)) / n)) / denom
    ci_low = max(0.0, min(1.0, center - spread))
    ci_high = max(0.0, min(1.0, center + spread))
    return ci_low, ci_high


def compute_paired_bootstrap_ci(
    diffs: List[float],
    b_resamples: int = 20000,
    confidence: float = 0.95,
    seed: int = 42
) -> Tuple[float, float, float]:
    """Compute paired bootstrap difference and 95% percentile confidence interval."""
    rng = np.random.RandomState(seed)
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    arr = np.array(diffs, dtype=np.float64)
    mean_diff = float(np.mean(arr))
    boot_indices = rng.randint(0, n, size=(b_resamples, n))
    boot_means = np.mean(arr[boot_indices], axis=1)
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    return mean_diff, ci_low, ci_high


# ======================================================================
# Dataset Loaders
# ======================================================================

def load_hotpotqa_dataset(num_total: int = 500, seed: int = 42):
    hp = datasets.load_dataset("hotpot_qa", "distractor", split="validation")
    rng = random.Random(seed)
    indices = list(range(len(hp)))
    rng.shuffle(indices)
    selected_indices = indices[:num_total]

    corpus_dict = {}
    queries = []

    for idx in selected_indices:
        ex = hp[idx]
        q_id = ex["id"]
        q_text = ex["question"]
        raw_type = ex.get("type", "bridge")
        q_type = "comparison" if raw_type == "comparison" else "bridge"
        supp_titles = set(ex["supporting_facts"]["title"])

        q_doc_ids = []
        for title, sentences in zip(ex["context"]["title"], ex["context"]["sentences"]):
            p_text = f"{title}\n" + " ".join(sentences)
            h = hashlib.md5(f"{title}_{p_text}".encode("utf-8")).hexdigest()[:10]
            doc_key = f"hp_{h}"
            if doc_key not in corpus_dict:
                corpus_dict[doc_key] = {"id": doc_key, "title": title, "text": p_text}
            q_doc_ids.append((doc_key, title))

        gold_doc_ids = [d_id for d_id, t in q_doc_ids if t in supp_titles]
        hop1_id = gold_doc_ids[0] if len(gold_doc_ids) >= 1 else None
        hop2_id = gold_doc_ids[1] if len(gold_doc_ids) >= 2 else hop1_id

        queries.append({
            "id": q_id,
            "question": q_text,
            "type": q_type,
            "gold_doc_ids": gold_doc_ids,
            "hop1_id": hop1_id,
            "hop2_id": hop2_id
        })

    return list(corpus_dict.values()), queries


def load_musique_dataset(num_total: int = 500, seed: int = 42):
    mq = datasets.load_dataset("dgslibisey/MuSiQue", split="validation")
    rng = random.Random(seed)
    indices = list(range(len(mq)))
    rng.shuffle(indices)
    selected_indices = indices[:num_total]

    corpus_dict = {}
    para_key_to_id = {}
    queries = []

    for idx in selected_indices:
        ex = mq[idx]
        q_id = ex["id"]
        q_text = ex["question"]
        decomp = ex.get("question_decomposition", [])

        q_pidx_to_dockey = {}
        for p in ex["paragraphs"]:
            p_idx = p["idx"]
            p_title = p["title"]
            p_body = p["paragraph_text"]
            p_text = f"{p_title}\n{p_body}"
            norm_key = (p_title.strip(), p_body.strip())
            if norm_key not in para_key_to_id:
                h = hashlib.md5(f"{p_title}_{p_body}".encode("utf-8")).hexdigest()[:10]
                doc_key = f"mq_{h}"
                para_key_to_id[norm_key] = doc_key
                corpus_dict[doc_key] = {"id": doc_key, "title": p_title, "text": p_text}
            else:
                doc_key = para_key_to_id[norm_key]
            q_pidx_to_dockey[p_idx] = doc_key

        gold_doc_ids = list(dict.fromkeys([q_pidx_to_dockey[p["idx"]] for p in ex["paragraphs"] if p.get("is_supporting")]))
        hop1_id = None
        hop2_id = None
        if len(decomp) >= 2:
            h1_idx = decomp[0]["paragraph_support_idx"]
            h2_idx = decomp[1]["paragraph_support_idx"]
            hop1_id = q_pidx_to_dockey.get(h1_idx)
            hop2_id = q_pidx_to_dockey.get(h2_idx)
        elif len(gold_doc_ids) >= 2:
            hop1_id, hop2_id = gold_doc_ids[0], gold_doc_ids[1]

        queries.append({
            "id": q_id,
            "question": q_text,
            "type": "bridge",
            "gold_doc_ids": gold_doc_ids,
            "hop1_id": hop1_id,
            "hop2_id": hop2_id
        })

    return list(corpus_dict.values()), queries


def load_2wikimultihop_dataset(num_total: int = 500, seed: int = 42):
    path_2w = hf_hub_download(repo_id="voidful/2WikiMultihopQA", filename="dev.json", repo_type="dataset")
    with open(path_2w, "r", encoding="utf-8") as f:
        data = json.load(f)

    rng = random.Random(seed)
    indices = list(range(len(data)))
    rng.shuffle(indices)
    selected_indices = indices[:num_total]

    corpus_dict = {}
    queries = []

    for idx in selected_indices:
        ex = data[idx]
        q_id = ex["_id"]
        q_text = ex["question"]
        raw_type = ex.get("type", "compositional")
        q_type = "comparison" if raw_type in ["comparison", "bridge_comparison"] else "bridge"
        supp_titles = list(dict.fromkeys([s[0] for s in ex.get("supporting_facts", [])]))

        q_doc_ids = []
        for item in ex["context"]:
            title = item[0]
            sentences = item[1]
            p_text = f"{title}\n" + " ".join(sentences)
            h = hashlib.md5(f"{title}_{p_text}".encode("utf-8")).hexdigest()[:10]
            doc_key = f"2w_{h}"
            if doc_key not in corpus_dict:
                corpus_dict[doc_key] = {"id": doc_key, "title": title, "text": p_text}
            q_doc_ids.append((doc_key, title))

        gold_doc_ids = [d_id for d_id, t in q_doc_ids if t in supp_titles]
        hop1_id = gold_doc_ids[0] if len(gold_doc_ids) >= 1 else None
        hop2_id = gold_doc_ids[1] if len(gold_doc_ids) >= 2 else hop1_id

        queries.append({
            "id": q_id,
            "question": q_text,
            "type": q_type,
            "gold_doc_ids": gold_doc_ids,
            "hop1_id": hop1_id,
            "hop2_id": hop2_id
        })

    return list(corpus_dict.values()), queries


# ======================================================================
# Benchmark Replication Evaluator
# ======================================================================

def run_phase0():
    print("=" * 80)
    print("PHASE 0: SETUP AND REPLICATION GATE")
    print("=" * 80, flush=True)

    # Environment
    env_info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "sentence_transformers_version": sentence_transformers.__version__,
        "transformers_version": transformers.__version__,
        "datasets_version": datasets.__version__
    }
    print("Environment:")
    for k, v in env_info.items():
        print(f"  {k}: {v}")

    embedder = EmbeddingEngine(model_name="sentence-transformers/all-MiniLM-L6-v2")

    dataset_configs = [
        ("HotpotQA (Distractor)", load_hotpotqa_dataset, "hotpotqa_distractor", 16.0, 32.0, (30.0, 1), (0.3, 3)),
        ("MuSiQue", load_musique_dataset, "musique", 16.0, 4.0, (300.0, 1), (0.8, 1)),
        ("2WikiMultiHopQA", load_2wikimultihop_dataset, "2wikimultihop", 4.0, 4.0, (30.0, 1), (0.3, 1))
    ]

    target_numbers = {
        "HotpotQA (Distractor)": {"A": 0.6933, "E": 0.7400, "D": 0.7000, "D_minus_E": -0.0400},
        "MuSiQue": {"A": 0.2367, "E": 0.2733, "D": 0.2600, "D_minus_E": -0.0133},
        "2WikiMultiHopQA": {"A": 0.4267, "E": 0.5500, "D": 0.5000, "D_minus_E": -0.0500}
    }

    phase0_results = {
        "environment": env_info,
        "target_numbers": target_numbers,
        "datasets": {}
    }

    gate_passed = True

    for ds_name, loader_fn, cache_tag, best_d_w, best_dprime_w, best_c_cfg, best_f_cfg in dataset_configs:
        print("\n" + "#" * 75)
        print(f"Evaluating: {ds_name}")
        print("#" * 75, flush=True)

        corpus, queries = loader_fn(num_total=500, seed=42)
        dev_queries = queries[:200]
        test_queries = queries[200:500]

        # Corpus metadata & hash
        corpus_text_concat = "".join(c["text"] for c in corpus)
        corpus_sha256 = hashlib.sha256(corpus_text_concat.encode("utf-8")).hexdigest()
        skipped_invalid_dev = sum(1 for q in dev_queries if not q["gold_doc_ids"])
        skipped_invalid_test = sum(1 for q in test_queries if not q["gold_doc_ids"])

        print(f"Corpus size: {len(corpus):,} passages | SHA-256: {corpus_sha256}")
        print(f"Dev queries: {len(dev_queries)} (invalid: {skipped_invalid_dev}) | Test queries: {len(test_queries)} (invalid: {skipped_invalid_test})")

        # Load or compute corpus embeddings
        cache_path = CACHE_DIR / f"multihop_{cache_tag}_corpus_{len(corpus)}.npy"
        if cache_path.exists():
            print(f"Loading cached corpus embeddings from {cache_path}...")
            corpus_embeddings = np.load(cache_path)
        else:
            print(f"Computing corpus embeddings for {cache_tag}...")
            corpus_embeddings = embedder.model.encode(
                [c["text"] for c in corpus],
                batch_size=128,
                show_progress_bar=False,
                normalize_embeddings=True
            )
            np.save(cache_path, corpus_embeddings)

        doc_ids = [c["id"] for c in corpus]
        doc_id_to_idx = {c["id"]: i for i, c in enumerate(corpus)}
        corpus_texts = [c["text"] for c in corpus]

        # Build BM25 index
        print("Building BM25 index...")
        tokenized_corpus = [doc.lower().split() for doc in corpus_texts]
        bm25 = BM25Okapi(tokenized_corpus)

        # Encode queries
        print("Encoding dev and test queries...")
        dev_q_embs = embedder.model.encode([q["question"] for q in dev_queries], normalize_embeddings=True)
        test_q_embs = embedder.model.encode([q["question"] for q in test_queries], normalize_embeddings=True)

        def map_gold(q_list):
            mapped = []
            for q in q_list:
                g_set = set(doc_id_to_idx[d] for d in q["gold_doc_ids"] if d in doc_id_to_idx)
                h1 = doc_id_to_idx.get(q["hop1_id"])
                h2 = doc_id_to_idx.get(q["hop2_id"])
                mapped.append((g_set, h1, h2))
            return mapped

        dev_mapped = map_gold(dev_queries)
        test_mapped = map_gold(test_queries)

        # Step 2 Re-embeddings for Method E
        print("Pre-encoding Method E step-2 augmented queries...")
        dev_s1 = dev_q_embs @ corpus_embeddings.T
        dev_p1 = np.argmax(dev_s1, axis=1)
        dev_q2_texts = [f"{dev_queries[i]['question']}\n{corpus_texts[dev_p1[i]]}" for i in range(len(dev_queries))]
        dev_q2_embs = embedder.model.encode(dev_q2_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)

        test_s1 = test_q_embs @ corpus_embeddings.T
        test_p1 = np.argmax(test_s1, axis=1)
        test_q2_texts = [f"{test_queries[i]['question']}\n{corpus_texts[test_p1[i]]}" for i in range(len(test_queries))]
        test_q2_embs = embedder.model.encode(test_q2_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)

        # Step 2 Re-embeddings for Baseline G2->E
        print("Pre-encoding Baseline G2->E step-2 augmented queries...")
        def get_g2_top1(q_text, q_emb):
            dense_s = corpus_embeddings @ q_emb
            dense_order = np.argsort(-dense_s, kind="stable")
            dense_ranks = {idx: r + 1 for r, idx in enumerate(dense_order)}
            sparse_s = np.array(bm25.get_scores(q_text.lower().split()))
            sparse_order = np.argsort(-sparse_s, kind="stable")
            sparse_ranks = {idx: r + 1 for r, idx in enumerate(sparse_order)}
            rrf = {idx: (1.0 / (60.0 + dense_ranks[idx])) + (1.0 / (60.0 + sparse_ranks[idx])) for idx in range(len(corpus))}
            return sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[0], sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]

        dev_g2_p1 = [get_g2_top1(q["question"], dev_q_embs[i])[0] for i, q in enumerate(dev_queries)]
        dev_g2_texts = [f"{dev_queries[i]['question']}\n{corpus_texts[dev_g2_p1[i]]}" for i in range(len(dev_queries))]
        dev_q2_g2_embs = embedder.model.encode(dev_g2_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)

        test_g2_p1 = [get_g2_top1(q["question"], test_q_embs[i])[0] for i, q in enumerate(test_queries)]
        test_g2_texts = [f"{test_queries[i]['question']}\n{corpus_texts[test_g2_p1[i]]}" for i in range(len(test_queries))]
        test_q2_g2_embs = embedder.model.encode(test_g2_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)

        # Step 2 Re-embeddings for Baseline E-oracle
        print("Pre-encoding Baseline E-oracle step-2 augmented queries...")
        dev_oracle_h1 = [dev_mapped[i][1] or 0 for i in range(len(dev_queries))]
        dev_oracle_texts = [f"{dev_queries[i]['question']}\n{corpus_texts[dev_oracle_h1[i]]}" for i in range(len(dev_queries))]
        dev_q2_oracle_embs = embedder.model.encode(dev_oracle_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)

        test_oracle_h1 = [test_mapped[i][1] or 0 for i in range(len(test_queries))]
        test_oracle_texts = [f"{test_queries[i]['question']}\n{corpus_texts[test_oracle_h1[i]]}" for i in range(len(test_queries))]
        test_q2_oracle_embs = embedder.model.encode(test_oracle_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)

        # --------------------------------------------------------------
        # Retrieval Functions
        # --------------------------------------------------------------
        def eval_flat_cosine(q_emb):
            s = corpus_embeddings @ q_emb
            return np.argsort(-s, kind="stable")[:10].tolist()

        def eval_hopfield_residual(q_emb, beta, n_iter):
            z = q_emb.copy()
            for _ in range(n_iter):
                dots = corpus_embeddings @ z
                attn = np.exp(beta * (dots - np.max(dots)))
                attn = attn / np.sum(attn)
                u = attn @ corpus_embeddings
                z = z + u
                z = z / np.linalg.norm(z)
            return np.argsort(-(corpus_embeddings @ z), kind="stable")[:10].tolist()

        def eval_designed_multihop(q_emb, w):
            s1 = corpus_embeddings @ q_emb
            p1 = int(np.argsort(-s1, kind="stable")[0])
            p1_score = float(s1[p1])
            z = q_emb + w * corpus_embeddings[p1]
            z = z / np.linalg.norm(z)
            s2 = corpus_embeddings @ z
            s2_masked = s2.copy()
            s2_masked[p1] = -1e9
            comb = np.maximum(s1, s2_masked)
            comb[p1] = p1_score
            return np.argsort(-comb, kind="stable")[:10].tolist(), p1, np.argsort(-s2_masked, kind="stable")[:10].tolist()

        def eval_designed_multihop_rrf(q_emb, w, rrf_k=60.0):
            s1 = corpus_embeddings @ q_emb
            p1 = int(np.argsort(-s1, kind="stable")[0])
            top_s1 = np.argsort(-s1, kind="stable")[:10].tolist()
            z = q_emb + w * corpus_embeddings[p1]
            z = z / np.linalg.norm(z)
            s2 = corpus_embeddings @ z
            s2_masked = s2.copy()
            s2_masked[p1] = -1e9
            top_s2 = np.argsort(-s2_masked, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + r + 1)
            return sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]

        def eval_rocchio_k1_masked(q_emb, alpha):
            s1 = corpus_embeddings @ q_emb
            p1 = int(np.argsort(-s1, kind="stable")[0])
            p1_score = float(s1[p1])
            qp = q_emb + alpha * corpus_embeddings[p1]
            qp = qp / np.linalg.norm(qp)
            s2 = corpus_embeddings @ qp
            s2_masked = s2.copy()
            s2_masked[p1] = -1e9
            comb = np.maximum(s1, s2_masked)
            comb[p1] = p1_score
            return np.argsort(-comb, kind="stable")[:10].tolist()

        def eval_iterative_text_max(i, is_dev=False):
            s1 = dev_s1[i] if is_dev else test_s1[i]
            p1 = dev_p1[i] if is_dev else test_p1[i]
            p1_score = float(s1[p1])
            q2_emb = dev_q2_embs[i] if is_dev else test_q2_embs[i]
            s2 = corpus_embeddings @ q2_emb
            s2_masked = s2.copy()
            s2_masked[p1] = -1e9
            comb = np.maximum(s1, s2_masked)
            comb[p1] = p1_score
            return np.argsort(-comb, kind="stable")[:10].tolist()

        def eval_iterative_text_rrf(i, is_dev=False, rrf_k=60.0):
            s1 = dev_s1[i] if is_dev else test_s1[i]
            p1 = dev_p1[i] if is_dev else test_p1[i]
            top_s1 = np.argsort(-s1, kind="stable")[:10].tolist()
            q2_emb = dev_q2_embs[i] if is_dev else test_q2_embs[i]
            s2 = corpus_embeddings @ q2_emb
            s2_masked = s2.copy()
            s2_masked[p1] = -1e9
            top_s2 = np.argsort(-s2_masked, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + r + 1)
            return sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]

        def eval_g2_to_e_rrf(i, is_dev=False, rrf_k=60.0):
            q_text = dev_queries[i]["question"] if is_dev else test_queries[i]["question"]
            q_emb = dev_q_embs[i] if is_dev else test_q_embs[i]
            p1_g2, top_s1_g2 = get_g2_top1(q_text, q_emb)
            q2_emb = dev_q2_g2_embs[i] if is_dev else test_q2_g2_embs[i]
            s2 = corpus_embeddings @ q2_emb
            s2_masked = s2.copy()
            s2_masked[p1_g2] = -1e9
            top_s2 = np.argsort(-s2_masked, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1_g2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + r + 1)
            return sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]

        def eval_e_oracle_max(i, is_dev=False):
            h1 = dev_oracle_h1[i] if is_dev else test_oracle_h1[i]
            q2_emb = dev_q2_oracle_embs[i] if is_dev else test_q2_oracle_embs[i]
            s2 = corpus_embeddings @ q2_emb
            s2_masked = s2.copy()
            s2_masked[h1] = -1e9
            step2_order = np.argsort(-s2_masked, kind="stable")[:10].tolist()
            ranked = [h1] + [idx for idx in step2_order if idx != h1]
            return ranked[:10]

        def eval_e_oracle_rrf(i, is_dev=False, rrf_k=60.0):
            s1 = dev_s1[i] if is_dev else test_s1[i]
            h1 = dev_oracle_h1[i] if is_dev else test_oracle_h1[i]
            order1 = [idx for idx in np.argsort(-s1, kind="stable").tolist() if idx != h1]
            top_s1 = [h1] + order1[:9]
            q2_emb = dev_q2_oracle_embs[i] if is_dev else test_q2_oracle_embs[i]
            s2 = corpus_embeddings @ q2_emb
            s2_masked = s2.copy()
            s2_masked[h1] = -1e9
            top_s2 = np.argsort(-s2_masked, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + r + 1)
            return sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]

        def eval_rocchio_prf(q_emb, alpha, k_prf):
            s1 = corpus_embeddings @ q_emb
            topk = np.argsort(-s1, kind="stable")[:k_prf]
            c = np.mean(corpus_embeddings[topk], axis=0)
            qn = q_emb + alpha * c
            qn = qn / np.linalg.norm(qn)
            return np.argsort(-(corpus_embeddings @ qn), kind="stable")[:10].tolist()

        def eval_bm25(q_text):
            scores = np.array(bm25.get_scores(q_text.lower().split()))
            return np.argsort(-scores, kind="stable")[:10].tolist()

        def eval_hybrid_rrf(q_text, q_emb):
            return get_g2_top1(q_text, q_emb)[1]

        def eval_oracle_hop1_max(q_emb, h1, w):
            z = q_emb + w * corpus_embeddings[h1]
            z = z / np.linalg.norm(z)
            s2 = corpus_embeddings @ z
            s2_masked = s2.copy()
            s2_masked[h1] = -1e9
            order = np.argsort(-s2_masked, kind="stable").tolist()
            return ([h1] + [idx for idx in order if idx != h1])[:10]

        def eval_oracle_hop1_rrf(q_emb, h1, w, rrf_k=60.0):
            s1 = corpus_embeddings @ q_emb
            order1 = [idx for idx in np.argsort(-s1, kind="stable").tolist() if idx != h1]
            top_s1 = [h1] + order1[:9]
            z = q_emb + w * corpus_embeddings[h1]
            z = z / np.linalg.norm(z)
            s2 = corpus_embeddings @ z
            s2_masked = s2.copy()
            s2_masked[h1] = -1e9
            top_s2 = np.argsort(-s2_masked, kind="stable")[:10].tolist()
            rrf = {}
            for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + r + 1)
            for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + r + 1)
            return sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10]

        # --------------------------------------------------------------
        # Method List
        # --------------------------------------------------------------
        all_methods = [
            ("Method A: FlatCosine", lambda i, dev: eval_flat_cosine(dev_q_embs[i] if dev else test_q_embs[i])),
            ("Method B: Hopfield Control (n=1)", lambda i, dev: eval_flat_cosine(dev_q_embs[i] if dev else test_q_embs[i])),
            (f"Method C: Hopfield Residual (beta={best_c_cfg[0]}, iter={best_c_cfg[1]})", lambda i, dev: eval_hopfield_residual(dev_q_embs[i] if dev else test_q_embs[i], best_c_cfg[0], best_c_cfg[1])),
            (f"Method D: Designed Multi-Hop Hopfield (w={best_d_w})", lambda i, dev: eval_designed_multihop(dev_q_embs[i] if dev else test_q_embs[i], best_d_w)[0]),
            (f"Method D': Designed Multi-Hop Hopfield (RRF k=60) (w={best_dprime_w})", lambda i, dev: eval_designed_multihop_rrf(dev_q_embs[i] if dev else test_q_embs[i], best_dprime_w)),
            (f"Method D Ablation: Rocchio k=1 + Masking (alpha={best_d_w})", lambda i, dev: eval_rocchio_k1_masked(dev_q_embs[i] if dev else test_q_embs[i], best_d_w)),
            ("Method E: Iterative Text Baseline", lambda i, dev: eval_iterative_text_max(i, is_dev=dev)),
            ("Method E': Iterative Text (RRF k=60)", lambda i, dev: eval_iterative_text_rrf(i, is_dev=dev)),
            (f"Method F: Rocchio PRF (alpha={best_f_cfg[0]}, k={best_f_cfg[1]})", lambda i, dev: eval_rocchio_prf(dev_q_embs[i] if dev else test_q_embs[i], best_f_cfg[0], best_f_cfg[1])),
            ("Method G1: BM25", lambda i, dev: eval_bm25(dev_queries[i]["question"] if dev else test_queries[i]["question"])),
            ("Method G2: HybridRRF", lambda i, dev: eval_hybrid_rrf(dev_queries[i]["question"] if dev else test_queries[i]["question"], dev_q_embs[i] if dev else test_q_embs[i])),
            ("Baseline G2->E: Hybrid first stage then iterative text (RRF)", lambda i, dev: eval_g2_to_e_rrf(i, is_dev=dev)),
            (f"Method H: Oracle hop-1 for vector mixing (w={best_d_w})", lambda i, dev: eval_oracle_hop1_max(dev_q_embs[i] if dev else test_q_embs[i], (dev_mapped[i][1] if dev else test_mapped[i][1]) or 0, best_d_w)),
            (f"Method H': Oracle hop-1 (RRF k=60) (w={best_dprime_w})", lambda i, dev: eval_oracle_hop1_rrf(dev_q_embs[i] if dev else test_q_embs[i], (dev_mapped[i][1] if dev else test_mapped[i][1]) or 0, best_dprime_w)),
            ("Baseline E-oracle: Iterative text with TRUE hop-1 (max-cosine)", lambda i, dev: eval_e_oracle_max(i, is_dev=dev)),
            ("Baseline E-oracle: Iterative text with TRUE hop-1 (RRF k=60)", lambda i, dev: eval_e_oracle_rrf(i, is_dev=dev)),
        ]

        # --------------------------------------------------------------
        # 1. Evaluate on Dev Split (N=200) to find Strongest Non-Oracle Baseline
        # --------------------------------------------------------------
        print("\n--- Evaluating on Dev Split (N=200) ---", flush=True)
        dev_scores = {}
        for m_name, fn in all_methods:
            hits = 0
            for i, q in enumerate(dev_queries):
                ret = fn(i, True)
                g_set = dev_mapped[i][0]
                if g_set.issubset(set(ret[:10])):
                    hits += 1
            dev_acc = hits / len(dev_queries)
            dev_scores[m_name] = dev_acc
            print(f"  Dev All@10: {m_name:65s}: {dev_acc*100:.2f}%")

        # Candidate baselines pool for selection on dev:
        # {A cosine, G2 hybrid dense+BM25 RRF, E iterative text max-fusion, E' iterative text RRF, G2->E hybrid first stage then iterative text}
        baseline_pool = [
            "Method A: FlatCosine",
            "Method G2: HybridRRF",
            "Method E: Iterative Text Baseline",
            "Method E': Iterative Text (RRF k=60)",
            "Baseline G2->E: Hybrid first stage then iterative text (RRF)"
        ]
        strongest_dev_baseline = max(baseline_pool, key=lambda b: dev_scores[b])
        print(f"\n[STRONGEST DEV BASELINE]: '{strongest_dev_baseline}' ({dev_scores[strongest_dev_baseline]*100:.2f}%)")

        # --------------------------------------------------------------
        # 2. Evaluate on Test Split (N=300)
        # --------------------------------------------------------------
        print("\n--- Evaluating on Held-Out Test Split (N=300) ---", flush=True)
        test_results = {}
        per_query_test = {}

        for m_name, fn in all_methods:
            t0 = time.perf_counter()
            all10_list = []
            h1_list = []
            h2_list = []

            for i, q in enumerate(test_queries):
                ret = fn(i, False)
                g_set, h1, h2 = test_mapped[i]
                top10_set = set(ret[:10])
                all10 = 1.0 if g_set.issubset(top10_set) else 0.0
                h1_hit = 1.0 if (h1 is not None and h1 in top10_set) else 0.0
                h2_hit = 1.0 if (h2 is not None and h2 in top10_set) else 0.0
                all10_list.append(all10)
                h1_list.append(h1_hit)
                h2_list.append(h2_hit)

            latency = (time.perf_counter() - t0) / len(test_queries) * 1000.0
            mean_all10 = float(np.mean(all10_list))
            ci_low, ci_high = compute_wilson_ci(int(sum(all10_list)), len(all10_list))

            test_results[m_name] = {
                "all_in_10": mean_all10,
                "wilson_ci_low": ci_low,
                "wilson_ci_high": ci_high,
                "hop1_in_10": float(np.mean(h1_list)),
                "hop2_in_10": float(np.mean(h2_list)),
                "latency_ms": latency
            }
            per_query_test[m_name] = all10_list
            print(f"  Test All@10: {m_name:65s}: {mean_all10*100:.2f}% [{ci_low*100:.2f}%, {ci_high*100:.2f}%]")

        # --------------------------------------------------------------
        # 3. Replication Gate Verification
        # --------------------------------------------------------------
        print("\n--- REPLICATION GATE CHECK ---")
        targets = target_numbers[ds_name]
        reprod_a = test_results["Method A: FlatCosine"]["all_in_10"]
        reprod_e = test_results["Method E: Iterative Text Baseline"]["all10" if "all10" in test_results["Method E: Iterative Text Baseline"] else "all_in_10"]
        m_d_key = [k for k in test_results if k.startswith("Method D:")][0]
        reprod_d = test_results[m_d_key]["all_in_10"]
        reprod_diff_d_e = reprod_d - reprod_e

        diff_a = abs(reprod_a - targets["A"])
        diff_e = abs(reprod_e - targets["E"])
        diff_de = abs(reprod_diff_d_e - targets["D_minus_E"])

        pass_a = diff_a <= 0.005
        pass_e = diff_e <= 0.005
        pass_de = diff_de <= 0.005

        print(f"  Target A: {targets['A']*100:.2f}% | Reproduced A: {reprod_a*100:.2f}% | Diff: {diff_a*100:.2f} pts | Pass: {pass_a}")
        print(f"  Target E: {targets['E']*100:.2f}% | Reproduced E: {reprod_e*100:.2f}% | Diff: {diff_e*100:.2f} pts | Pass: {pass_e}")
        print(f"  Target D-E: {targets['D_minus_E']*100:.2f}% | Reproduced D-E: {reprod_diff_d_e*100:.2f}% | Diff: {diff_de*100:.2f} pts | Pass: {pass_de}")

        if not (pass_a and pass_e and pass_de):
            gate_passed = False
            print(f"[GATE FAILED] for {ds_name}!")
        else:
            print(f"[GATE PASSED] for {ds_name} (within +-0.5 point)!")

        # --------------------------------------------------------------
        # 4. Paired Bootstrap Differences vs Strongest Baseline and Cosine
        # --------------------------------------------------------------
        paired_diffs = {}
        strongest_test_all10 = per_query_test[strongest_dev_baseline]
        cosine_test_all10 = per_query_test["Method A: FlatCosine"]
        m_d_test_all10 = per_query_test[m_d_key]
        m_dprime_key = [k for k in test_results if k.startswith("Method D':")][0]
        m_dprime_test_all10 = per_query_test[m_dprime_key]
        m_e_test_all10 = per_query_test["Method E: Iterative Text Baseline"]

        # D vs E
        diff_de = [d - e for d, e in zip(m_d_test_all10, m_e_test_all10)]
        m_diff, l_ci, h_ci = compute_paired_bootstrap_ci(diff_de, b_resamples=20000)
        paired_diffs["D_vs_E"] = {"mean": m_diff, "ci_low": l_ci, "ci_high": h_ci, "excludes_zero": (l_ci > 0 or h_ci < 0)}

        # D' vs E
        diff_dpe = [dp - e for dp, e in zip(m_dprime_test_all10, m_e_test_all10)]
        m_diff, l_ci, h_ci = compute_paired_bootstrap_ci(diff_dpe, b_resamples=20000)
        paired_diffs["D_prime_vs_E"] = {"mean": m_diff, "ci_low": l_ci, "ci_high": h_ci, "excludes_zero": (l_ci > 0 or h_ci < 0)}

        # D vs Strongest
        diff_ds = [d - s for d, s in zip(m_d_test_all10, strongest_test_all10)]
        m_diff, l_ci, h_ci = compute_paired_bootstrap_ci(diff_ds, b_resamples=20000)
        paired_diffs["D_vs_strongest"] = {"baseline": strongest_dev_baseline, "mean": m_diff, "ci_low": l_ci, "ci_high": h_ci, "excludes_zero": (l_ci > 0 or h_ci < 0)}

        # D' vs Strongest
        diff_dps = [dp - s for dp, s in zip(m_dprime_test_all10, strongest_test_all10)]
        m_diff, l_ci, h_ci = compute_paired_bootstrap_ci(diff_dps, b_resamples=20000)
        paired_diffs["D_prime_vs_strongest"] = {"baseline": strongest_dev_baseline, "mean": m_diff, "ci_low": l_ci, "ci_high": h_ci, "excludes_zero": (l_ci > 0 or h_ci < 0)}

        # D vs Cosine
        diff_da = [d - a for d, a in zip(m_d_test_all10, cosine_test_all10)]
        m_diff, l_ci, h_ci = compute_paired_bootstrap_ci(diff_da, b_resamples=20000)
        paired_diffs["D_vs_A"] = {"mean": m_diff, "ci_low": l_ci, "ci_high": h_ci, "excludes_zero": (l_ci > 0 or h_ci < 0)}

        # D' vs Cosine
        diff_dpa = [dp - a for dp, a in zip(m_dprime_test_all10, cosine_test_all10)]
        m_diff, l_ci, h_ci = compute_paired_bootstrap_ci(diff_dpa, b_resamples=20000)
        paired_diffs["D_prime_vs_A"] = {"mean": m_diff, "ci_low": l_ci, "ci_high": h_ci, "excludes_zero": (l_ci > 0 or h_ci < 0)}

        # G2->E vs Strongest
        m_g2e_test_all10 = per_query_test["Baseline G2->E: Hybrid first stage then iterative text (RRF)"]
        diff_g2e_s = [g - s for g, s in zip(m_g2e_test_all10, strongest_test_all10)]
        m_diff, l_ci, h_ci = compute_paired_bootstrap_ci(diff_g2e_s, b_resamples=20000)
        paired_diffs["G2_to_E_vs_strongest"] = {"mean": m_diff, "ci_low": l_ci, "ci_high": h_ci, "excludes_zero": (l_ci > 0 or h_ci < 0)}

        # Per question-type breakdown
        comp_indices = [i for i, q in enumerate(test_queries) if q.get("type") == "comparison"]
        bridge_indices = [i for i, q in enumerate(test_queries) if q.get("type") == "bridge"]

        question_type_breakdown = {
            "comparison": {
                "count": len(comp_indices),
                "flag_n_less_30": len(comp_indices) < 30,
                "scores": {m: float(np.mean([per_query_test[m][i] for i in comp_indices])) if comp_indices else 0.0 for m in test_results}
            },
            "bridge": {
                "count": len(bridge_indices),
                "flag_n_less_30": len(bridge_indices) < 30,
                "scores": {m: float(np.mean([per_query_test[m][i] for i in bridge_indices])) if bridge_indices else 0.0 for m in test_results}
            }
        }

        # --------------------------------------------------------------
        # 5. Method D vs Rocchio Identity Verification
        # --------------------------------------------------------------
        m_ablation_key = [k for k in test_results if "Ablation" in k][0]
        rank_matches = sum(1 for d, r in zip(per_query_test[m_d_key], per_query_test[m_ablation_key]) if d == r)
        assert rank_matches == len(test_queries), "Method D must match Rocchio k=1 ablation exactly!"

        phase0_results["datasets"][ds_name] = {
            "corpus_size": len(corpus),
            "corpus_sha256": corpus_sha256,
            "dev_queries_count": len(dev_queries),
            "test_queries_count": len(test_queries),
            "skipped_invalid_dev": skipped_invalid_dev,
            "skipped_invalid_test": skipped_invalid_test,
            "dev_scores": dev_scores,
            "strongest_dev_baseline": strongest_dev_baseline,
            "test_results": test_results,
            "paired_diffs": paired_diffs,
            "question_type_breakdown": question_type_breakdown,
            "replication_gate": {
                "pass_a": pass_a,
                "pass_e": pass_e,
                "pass_de": pass_de,
                "overall_pass": (pass_a and pass_e and pass_de)
            }
        }

    phase0_results["gate_passed_all"] = gate_passed

    # Save to JSON
    out_path = RESULTS_DIR / "phase0_replication_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(phase0_results, f, indent=2)

    print("\n" + "=" * 80)
    print(f"Results successfully saved to: {out_path}")
    print(f"OVERALL REPLICATION GATE STATUS: {'PASSED' if gate_passed else 'FAILED'}")
    print("=" * 80, flush=True)

    if not gate_passed:
        sys.exit(1)


if __name__ == "__main__":
    run_phase0()
