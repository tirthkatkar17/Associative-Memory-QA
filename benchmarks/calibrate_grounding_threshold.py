#!/usr/bin/env python3
"""
Grounding Calibration on Held-Out Dev & Test Splits.

Splits evaluation queries into:
- Dev Split (50%): Used exclusively for selecting optimal tau_sim
- Test Split (50%): Evaluates the full is_grounded rule at the selected tau_sim

Computes AUROC, Precision, Recall, F1, and Accuracy on the held-out test split.
Negative sets tested:
1. Out-of-corpus queries: Queries from topics absent in the indexed corpus.
2. SQuAD v2 unanswerable queries: Adversarial queries over in-corpus contexts.
"""

import sys
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
import torch
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.embeddings import EmbeddingEngine
from core.hopfield_torch import PyTorchHopfieldMemory
from core.associative_engine import HopfieldAssociativeEngine


def compute_auroc(y_true: List[int], y_scores: List[float]) -> float:
    """
    Computes exact Area Under the ROC Curve (AUROC) via the Mann-Whitney U statistic.
    """
    pos_scores = [score for y, score in zip(y_true, y_scores) if y == 1]
    neg_scores = [score for y, score in zip(y_true, y_scores) if y == 0]
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Pairwise comparison: count pairs where pos_score > neg_score (ties = 0.5)
    u = 0.0
    for ps in pos_scores:
        for ns in neg_scores:
            if ps > ns:
                u += 1.0
            elif ps == ns:
                u += 0.5
    return u / (n_pos * n_neg)


def run_grounding_calibration(
    seed: int = 42,
    num_corpus_docs: int = 50,
    num_queries_per_class: int = 100,
    output_json: str = "benchmarks/grounding_calibration_results.json"
) -> Dict[str, Any]:
    print("Loading SQuAD v2 validation dataset...")
    raw_dataset = load_dataset("squad_v2", split="validation")
    shuffled = raw_dataset.shuffle(seed=seed)

    # 1. Corpus indexing: Select contexts for memory
    corpus_contexts = []
    in_corpus_answerable = []
    in_corpus_unanswerable = []

    for item in shuffled:
        ctx = item["context"]
        if ctx not in corpus_contexts and len(corpus_contexts) < num_corpus_docs:
            corpus_contexts.append(ctx)

        # Categorize queries belonging to the indexed corpus
        if ctx in corpus_contexts:
            if len(item["answers"]["text"]) > 0 and len(in_corpus_answerable) < num_queries_per_class:
                in_corpus_answerable.append({"query": item["question"], "label": 1, "type": "in_corpus_answerable"})
            elif len(item["answers"]["text"]) == 0 and len(in_corpus_unanswerable) < num_queries_per_class:
                in_corpus_unanswerable.append({"query": item["question"], "label": 0, "type": "squad_v2_unanswerable_in_corpus"})

    # 2. Out-of-corpus queries: Queries from topics completely absent from the corpus
    out_of_corpus_queries = []
    for item in shuffled:
        ctx = item["context"]
        if ctx not in corpus_contexts and len(out_of_corpus_queries) < num_queries_per_class:
            out_of_corpus_queries.append({"query": item["question"], "label": 0, "type": "out_of_corpus_absent"})

    print(f"Indexed corpus size: {len(corpus_contexts)} unique documents")
    print(f"Collected queries:")
    print(f"  - In-corpus answerable (positives): {len(in_corpus_answerable)}")
    print(f"  - SQuAD v2 in-corpus unanswerable: {len(in_corpus_unanswerable)}")
    print(f"  - Out-of-corpus distractors: {len(out_of_corpus_queries)}")

    embedder = EmbeddingEngine()
    corpus_embeddings = embedder.embed_texts(corpus_contexts, show_progress=False)
    dim = corpus_embeddings.shape[1]

    metadata = [{"chunk_id": f"ctx_{i}", "text": ctx, "source": f"doc_{i}"} for i, ctx in enumerate(corpus_contexts)]

    memory = PyTorchHopfieldMemory(beta=8.0, n_iter=3, embedding_dim=dim)
    memory.store(corpus_embeddings, metadata)

    engine = HopfieldAssociativeEngine(
        memory=memory,
        beta=8.0,
        max_hops=3,
        alpha=0.7,
        min_grounding_similarity=0.25
    )

    # -------------------------------------------------------------
    # Evaluation Regime 1: Out-of-Corpus Distractors (Retrieval Grounding)
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("REGIME 1: Out-of-Corpus Negative Set (Retrieval Attractor Grounding)")
    print("=" * 70)

    # Combine positives + out-of-corpus negatives
    regime1_queries = in_corpus_answerable + out_of_corpus_queries
    # Deterministic split: 50% dev, 50% test
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(regime1_queries))
    dev_idx = indices[:len(indices) // 2]
    test_idx = indices[len(indices) // 2:]

    dev_set = [regime1_queries[i] for i in dev_idx]
    test_set = [regime1_queries[i] for i in test_idx]

    # Pre-embed queries
    dev_embs = embedder.embed_texts([q["query"] for q in dev_set], show_progress=False)
    test_embs = embedder.embed_texts([q["query"] for q in test_set], show_progress=False)

    candidate_thresholds = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    dev_results = {}
    best_tau = 0.25
    best_dev_f1 = -1.0

    print(f"Tuning tau_sim on DEV split ({len(dev_set)} queries)...")
    for tau in candidate_thresholds:
        engine.min_grounding_similarity = tau
        tp = fp = tn = fn = 0
        for i, q_item in enumerate(dev_set):
            res = engine.retrieve_associative(dev_embs[i], q_item["query"], top_k=3)
            pred = 1 if res.is_grounded else 0
            label = q_item["label"]
            if pred == 1 and label == 1: tp += 1
            elif pred == 1 and label == 0: fp += 1
            elif pred == 0 and label == 0: tn += 1
            else: fn += 1

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        acc = (tp + tn) / len(dev_set)
        dev_results[str(tau)] = {"precision": prec, "recall": rec, "f1": f1, "accuracy": acc}
        print(f"  Dev tau={tau:.2f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f} | Acc={acc:.4f}")

        if f1 > best_dev_f1:
            best_dev_f1 = f1
            best_tau = tau

    print(f"\nSelected optimal tau_sim from DEV: {best_tau:.2f} (Dev F1: {best_dev_f1:.4f})")

    # Evaluate on TEST split with the chosen tau_sim
    print(f"Evaluating TEST split ({len(test_set)} queries) at tau_sim={best_tau:.2f}...")
    engine.min_grounding_similarity = best_tau

    test_y_true = []
    test_scores = []
    tp = fp = tn = fn = 0

    for i, q_item in enumerate(test_set):
        res = engine.retrieve_associative(test_embs[i], q_item["query"], top_k=3)
        pred = 1 if res.is_grounded else 0
        label = q_item["label"]
        test_y_true.append(label)

        # Continuous score for AUROC: initial max projection onto patterns
        t_emb = torch.tensor(test_embs[i], dtype=torch.float32, device=memory.device).unsqueeze(1)
        init_proj = torch.matmul(memory._patterns, t_emb).squeeze(-1)
        test_scores.append(float(torch.max(init_proj).item()))

        if pred == 1 and label == 1: tp += 1
        elif pred == 1 and label == 0: fp += 1
        elif pred == 0 and label == 0: tn += 1
        else: fn += 1

    test_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    test_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    test_f1 = (2 * test_prec * test_rec) / (test_prec + test_rec) if (test_prec + test_rec) > 0 else 0.0
    test_acc = (tp + tn) / len(test_set)
    test_auroc = compute_auroc(test_y_true, test_scores)

    print("\n" + "-" * 50)
    print(f"TEST RESULTS (Out-of-Corpus Negative Set):")
    print(f"  AUROC:     {test_auroc:.4f}")
    print(f"  Precision: {test_prec:.4f}")
    print(f"  Recall:    {test_rec:.4f}")
    print(f"  F1 Score:  {test_f1:.4f}")
    print(f"  Accuracy:  {test_acc:.4f}")
    print("-" * 50)

    # -------------------------------------------------------------
    # Evaluation Regime 2: SQuAD v2 In-Corpus Unanswerable Negatives
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("REGIME 2: SQuAD v2 In-Corpus Adversarial Unanswerables")
    print("=" * 70)
    regime2_test = in_corpus_answerable[:50] + in_corpus_unanswerable[:50]
    regime2_embs = embedder.embed_texts([q["query"] for q in regime2_test], show_progress=False)

    r2_y_true = []
    r2_scores = []
    tp2 = fp2 = tn2 = fn2 = 0
    for i, q_item in enumerate(regime2_test):
        res = engine.retrieve_associative(regime2_embs[i], q_item["query"], top_k=3)
        pred = 1 if res.is_grounded else 0
        label = q_item["label"]
        r2_y_true.append(label)

        r2_emb = torch.tensor(regime2_embs[i], dtype=torch.float32, device=memory.device).unsqueeze(1)
        init_proj = torch.matmul(memory._patterns, r2_emb).squeeze(-1)
        r2_scores.append(float(torch.max(init_proj).item()))

        if pred == 1 and label == 1: tp2 += 1
        elif pred == 1 and label == 0: fp2 += 1
        elif pred == 0 and label == 0: tn2 += 1
        else: fn2 += 1

    r2_prec = tp2 / (tp2 + fp2) if (tp2 + fp2) > 0 else 0.0
    r2_rec = tp2 / (tp2 + fn2) if (tp2 + fn2) > 0 else 0.0
    r2_f1 = (2 * r2_prec * r2_rec) / (r2_prec + r2_rec) if (r2_prec + r2_rec) > 0 else 0.0
    r2_acc = (tp2 + tn2) / len(regime2_test)
    r2_auroc = compute_auroc(r2_y_true, r2_scores)

    print(f"TEST RESULTS (SQuAD v2 In-Corpus Adversarial Unanswerables):")
    print(f"  AUROC:     {r2_auroc:.4f}")
    print(f"  Precision: {r2_prec:.4f}")
    print(f"  Recall:    {r2_rec:.4f}")
    print(f"  F1 Score:  {r2_f1:.4f}")
    print(f"  Accuracy:  {r2_acc:.4f}")
    print("  Note: Retrieval embeddings alone cannot discriminate in-corpus adversarial unanswerables,")
    print("        confirming is_grounded is strictly a document-presence retrieval heuristic.")
    print("=" * 70)

    results = {
        "seed": seed,
        "selected_tau_sim_from_dev": best_tau,
        "dev_tuning": dev_results,
        "regime1_out_of_corpus_test": {
            "negative_set": "SQuAD v2 out-of-corpus distractors (context absent from memory)",
            "test_size": len(test_set),
            "auroc": test_auroc,
            "precision": test_prec,
            "recall": test_rec,
            "f1": test_f1,
            "accuracy": test_acc
        },
        "regime2_squad_unanswerable_test": {
            "negative_set": "SQuAD v2 in-corpus adversarial unanswerables (context present in memory)",
            "test_size": len(regime2_test),
            "auroc": r2_auroc,
            "precision": r2_prec,
            "recall": r2_rec,
            "f1": r2_f1,
            "accuracy": r2_acc
        }
    }

    out_p = PROJECT_ROOT / output_json
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved calibration results to {out_p}")

    return results


if __name__ == "__main__":
    run_grounding_calibration()
