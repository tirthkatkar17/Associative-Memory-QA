import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import List, Dict, Any, Optional

import numpy as np
import torch
from tqdm import tqdm
from datasets import load_dataset

from core.embeddings import EmbeddingEngine
from core.hopfield_torch import PyTorchHopfieldMemory
from core.baselines import DenseRetriever
from benchmarks.metrics import normalize_answer
from core.query_handler import QueryProcessor


def deterministic_query_seed(query: str, rep: int, base_seed: int = 42) -> int:
    """Generate a stable, deterministic integer seed independent of Python hash randomization."""
    payload = f"{base_seed}:{rep}:{query}".encode("utf-8")
    h = hashlib.sha256(payload).hexdigest()
    return int(h[:8], 16)


def inject_noise(query: str, noise_level: float = 0.2, seed: int = 42) -> str:
    """Injects typos and truncation with deterministic random state."""
    if noise_level <= 0.0:
        return query

    rng = random.Random(seed)
    words = query.split()
    if not words:
        return query

    chars = "abcdefghijklmnopqrstuvwxyz"
    num_to_corrupt = int(max(1, len(words) * noise_level))
    indices = rng.sample(range(len(words)), min(num_to_corrupt, len(words)))

    for idx in indices:
        word = words[idx]
        if len(word) > 3:
            char_idx = rng.randint(1, len(word) - 2)
            word = word[:char_idx] + rng.choice(chars) + word[char_idx + 1:]
        words[idx] = word

    # Truncation at end for higher noise levels
    if noise_level > 0.3 and len(words) > 3:
        words = words[:-1]

    return " ".join(words)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Hopfield vs Dense on Noisy Queries")
    parser.add_argument("--subset", type=int, default=None, help="Subset size (default: None for full SQuAD validation split)")
    parser.add_argument("--top_k", type=int, default=3, help="Top-k evaluation depth")
    parser.add_argument("--noise_levels", type=float, nargs="+", default=[0.0, 0.1, 0.3, 0.5])
    parser.add_argument("--repeats", type=int, default=3, help="Number of noisy perturbations per query")
    parser.add_argument("--output", type=str, default="benchmarks/noisy_ablation_results.json", help="Path to save JSON results")
    parser.add_argument("--base_seed", type=int, default=42, help="Base random seed")
    args = parser.parse_args()

    # Set deterministic global seeds
    random.seed(args.base_seed)
    np.random.seed(args.base_seed)
    torch.manual_seed(args.base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.base_seed)

    print("Loading SQuAD dataset...")
    squad = load_dataset("squad", split="validation")
    if args.subset is not None and args.subset < len(squad):
        print(f"Selecting subset: {args.subset} of {len(squad)} samples...")
        squad = squad.select(range(args.subset))
    else:
        print(f"Evaluating across full corpus split: {len(squad)} samples.")

    unique_contexts = sorted(list(set(squad["context"])))
    metadata = [{"chunk_id": str(i), "text": c} for i, c in enumerate(unique_contexts)]

    print(f"Embedding {len(unique_contexts)} unique contexts with batching...")
    embedder = EmbeddingEngine(model_name="all-MiniLM-L6-v2")
    patterns = embedder.embed_texts(unique_contexts, show_progress=True)

    print("Initializing Retrievers...")
    dpr = DenseRetriever()
    dpr.store(patterns, metadata)

    hopfield = PyTorchHopfieldMemory(beta=8.0, n_iter=3, similarity_threshold=0.0)
    hopfield.store(patterns, metadata)

    processor = QueryProcessor()

    def evaluate_retriever(retriever_func, query_variants, ground_truths):
        all_retrieved = []
        for v in query_variants:
            emb = embedder.embed_query(v)
            retrieved = retriever_func(emb, top_k=args.top_k)
            all_retrieved.append(retrieved)

        pooled = []
        for r_list in all_retrieved:
            for r in r_list:
                if isinstance(r, dict):
                    pooled.append((r.get("similarity_score", 0.0), r["text"]))
                else:
                    pooled.append((r.similarity_score, r.text))

        pooled.sort(key=lambda x: x[0], reverse=True)
        seen = set()
        final_retrieved = []
        for _, text in pooled:
            if text not in seen:
                seen.add(text)
                final_retrieved.append(text)
            if len(final_retrieved) >= args.top_k:
                break

        norm_gts = [normalize_answer(gt) for gt in ground_truths if gt]
        recall = 1.0 if any(any(ngt in normalize_answer(t) for ngt in norm_gts) for t in final_retrieved) else 0.0
        return recall

    print("\nRunning Noisy Evaluation...")
    raw_counts = {nl: {"Dense": 0.0, "Hopfield": 0.0} for nl in args.noise_levels}
    total_evals = len(squad) * args.repeats

    for item in tqdm(squad, desc="Evaluating Queries"):
        orig_query = item["question"]
        ground_truths = item["answers"]["text"]

        for nl in args.noise_levels:
            for rep in range(args.repeats):
                seed = deterministic_query_seed(orig_query, rep, base_seed=args.base_seed)
                noisy_query = inject_noise(orig_query, nl, seed=seed)

                pq = processor.process(noisy_query)
                variants = pq.variants

                # Dense evaluation
                r_dense = evaluate_retriever(dpr.retrieve, variants, ground_truths)
                raw_counts[nl]["Dense"] += r_dense

                # Hopfield evaluation
                r_hop = evaluate_retriever(hopfield.retrieve, variants, ground_truths)
                raw_counts[nl]["Hopfield"] += r_hop

    summary_results: Dict[str, Any] = {
        "dataset": "squad_validation",
        "num_questions": len(squad),
        "num_unique_contexts": len(unique_contexts),
        "top_k": args.top_k,
        "repeats": args.repeats,
        "noise_levels": args.noise_levels,
        "base_seed": args.base_seed,
        "metrics_by_noise_level": {}
    }

    print("\n" + "=" * 54)
    print(f"Noisy Query Robustness (Recall@{args.top_k})")
    print("=" * 54)
    print(f"{'Noise Level':<15} | {'Dense (Fusion)':<16} | {'Hopfield (Fusion)':<16}")
    print("-" * 54)

    for nl in args.noise_levels:
        d_rec = raw_counts[nl]["Dense"] / total_evals
        h_rec = raw_counts[nl]["Hopfield"] / total_evals
        summary_results["metrics_by_noise_level"][str(nl)] = {
            "dense_recall": round(float(d_rec), 4),
            "hopfield_recall": round(float(h_rec), 4)
        }
        print(f"{nl:<15} | {d_rec * 100:>15.2f}% | {h_rec * 100:>15.2f}%")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary_results, f, indent=2)
        print(f"\nSaved noisy ablation results to: {out_path}")


if __name__ == "__main__":
    main()
