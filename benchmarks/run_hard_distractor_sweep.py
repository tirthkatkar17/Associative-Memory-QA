import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import torch
import torch.nn.functional as F
import numpy as np
from datasets import load_dataset
from core.embeddings import EmbeddingEngine
from core.memory.flat_cosine import FlatCosineBackend
from core.memory.faiss_backend import FaissHNSWBackend
from core.memory.hopfield_backend import HopfieldBackend
from core.memory.bm25_backend import BM25Backend
from benchmarks.run_scaling_sweep import build_real_dataset

def create_near_duplicate_text(text: str, seed: int) -> str:
    """Create a lexical near-duplicate by swapping adjacent words or inserting synonyms."""
    words = text.split()
    if len(words) < 5:
        return text + f" (variant {seed})"
    rng = np.random.RandomState(seed)
    words_copy = list(words)
    # Swap 2-3 pairs
    for _ in range(min(3, len(words) // 4)):
        idx = rng.randint(0, len(words) - 1)
        words_copy[idx], words_copy[(idx + 1) % len(words)] = words_copy[(idx + 1) % len(words)], words_copy[idx]
    return " ".join(words_copy)

def run_hard_distractor_sweep():
    print("=== Hard-Distractor Robustness Sweep ===")
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("Loading real dataset and cached embeddings...")
    corpus_embs, corpus_meta, query_embs, queries, query_gold_ids = build_real_dataset(
        num_corpus=10000,
        num_queries=1000,
        seed=42
    )
    dim = corpus_embs.shape[1]

    # Map gold IDs to their indices in the corpus
    cid_to_idx = {m["id"]: i for i, m in enumerate(corpus_meta)}
    unique_gold_cids = sorted(list(set(query_gold_ids)))
    print(f"Dataset has {len(query_gold_ids)} queries referencing {len(unique_gold_cids)} unique gold passages.")

    # Distractor counts to sweep: D distractors per gold passage
    distractor_counts = [0, 1, 2, 5, 10, 20]

    # Pre-generate max distractors (20 per gold passage)
    max_d = max(distractor_counts)
    rng = np.random.RandomState(seed)

    precomputed_distractors = {}
    for g_cid in unique_gold_cids:
        g_idx = cid_to_idx[g_cid]
        g_vec = corpus_embs[g_idx]
        g_txt = corpus_meta[g_idx]["text"]

        d_vecs = []
        d_metas = []
        for d_i in range(max_d):
            # Noise with sigma=0.45 produces cosine similarity ~ 0.90 to 0.92
            noise = rng.randn(dim).astype(np.float32)
            noise = noise / np.linalg.norm(noise)
            # v_new = normalize(g_vec + 0.45 * noise)
            perturbed = g_vec + 0.45 * noise
            perturbed = perturbed / np.linalg.norm(perturbed)
            
            d_cid = f"distractor_{g_cid}_d{d_i}"
            d_txt = create_near_duplicate_text(g_txt, seed=seed + d_i * 100)
            d_vecs.append(perturbed)
            d_metas.append({"id": d_cid, "text": d_txt, "is_distractor": True})

        precomputed_distractors[g_cid] = (np.array(d_vecs), d_metas)

    results = {
        "benchmark": "Hard-Distractor Robustness Sweep",
        "description": "Evaluates Gold Passage Recall@1 and Recall@10 as near-duplicate hard distractors (cos ~ 0.91) are added per gold passage under both Strict Gold-ID and Equivalence-Class scoring.",
        "distractor_counts": distractor_counts,
        "backends": {}
    }

    backend_names = [
        "FlatCosine",
        "FaissHNSW",
        "Hopfield (n_iter=1, beta=8.0)",
        "Hopfield (n_iter=3, residual)",
        "Hopfield (n_iter=3, legacy_momentum)",
        "BM25"
    ]
    for b_name in backend_names:
        results["backends"][b_name] = {
            "strict_recall@1": [],
            "strict_recall@10": [],
            "equiv_recall@1": [],
            "equiv_recall@10": [],
            "recall@1": [],
            "recall@10": []
        }

    for D in distractor_counts:
        print(f"\n--- Testing Distractor Count D = {D} per gold passage ---")
        # Build expanded corpus
        curr_corpus_embs = [corpus_embs]
        curr_corpus_meta = list(corpus_meta)

        if D > 0:
            for g_cid in unique_gold_cids:
                d_vecs, d_metas = precomputed_distractors[g_cid]
                curr_corpus_embs.append(d_vecs[:D])
                curr_corpus_meta.extend(d_metas[:D])

        merged_embs = np.vstack(curr_corpus_embs)
        total_corpus_size = len(merged_embs)
        print(f"Total corpus size: {total_corpus_size} passages ({total_corpus_size - len(corpus_embs)} hard distractors added).")

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. FlatCosine
        fc = FlatCosineBackend(device=device, normalize=True)
        fc.add(merged_embs, curr_corpus_meta)

        # 2. FaissHNSW
        hnsw = FaissHNSWBackend(dimension=dim, m=32, ef_construction=64, ef_search=64, metric="cosine")
        hnsw.add(merged_embs, curr_corpus_meta)

        # 3. Hopfield n_iter=1
        hop1 = HopfieldBackend(beta=8.0, n_iter=1, update_rule="residual", device=device)
        hop1.add(merged_embs, curr_corpus_meta)

        # 4. Hopfield n_iter=3 residual
        hop3_res = HopfieldBackend(beta=8.0, n_iter=3, update_rule="residual", residual_weight=1.0, device=device)
        hop3_res.add(merged_embs, curr_corpus_meta)

        # 5. Hopfield n_iter=3 legacy_momentum
        hop3_mom = HopfieldBackend(beta=8.0, n_iter=3, update_rule="legacy_momentum", momentum_alpha=0.7, device=device)
        hop3_mom.add(merged_embs, curr_corpus_meta)

        # 6. BM25
        bm25 = BM25Backend()
        bm25.add([m["text"] for m in curr_corpus_meta], curr_corpus_meta)

        active_backends = {
            "FlatCosine": fc,
            "FaissHNSW": hnsw,
            "Hopfield (n_iter=1, beta=8.0)": hop1,
            "Hopfield (n_iter=3, residual)": hop3_res,
            "Hopfield (n_iter=3, legacy_momentum)": hop3_mom,
            "BM25": bm25
        }

        for b_name, b_obj in active_backends.items():
            strict_r1_hits = 0
            strict_r10_hits = 0
            equiv_r1_hits = 0
            equiv_r10_hits = 0
            is_bm25 = (b_name == "BM25")

            for i in range(len(queries)):
                gold = query_gold_ids[i]
                equiv_class = {gold}
                if D > 0:
                    equiv_class.update({f"distractor_{gold}_d{d_i}" for d_i in range(D)})

                if is_bm25:
                    res = b_obj.query(queries[i], top_k=10)
                else:
                    res = b_obj.query(query_embs[i:i+1], top_k=10)

                top_ids = [r.id for r in res]
                if len(top_ids) > 0 and top_ids[0] == gold:
                    strict_r1_hits += 1
                if gold in top_ids:
                    strict_r10_hits += 1

                if len(top_ids) > 0 and top_ids[0] in equiv_class:
                    equiv_r1_hits += 1
                if any(tid in equiv_class for tid in top_ids):
                    equiv_r10_hits += 1

            s_r1 = float(strict_r1_hits / len(queries))
            s_r10 = float(strict_r10_hits / len(queries))
            e_r1 = float(equiv_r1_hits / len(queries))
            e_r10 = float(equiv_r10_hits / len(queries))

            b_dict = results["backends"][b_name]
            b_dict["strict_recall@1"].append(s_r1)
            b_dict["strict_recall@10"].append(s_r10)
            b_dict["equiv_recall@1"].append(e_r1)
            b_dict["equiv_recall@10"].append(e_r10)
            # Aliases for backwards compatibility
            b_dict["recall@1"].append(s_r1)
            b_dict["recall@10"].append(s_r10)

            print(f" -> {b_name:35s} | Strict R@10={s_r10*100:5.1f}% | Equiv R@10={e_r10*100:5.1f}% | Strict R@1={s_r1*100:5.1f}% | Equiv R@1={e_r1*100:5.1f}%")

    out_file = PROJECT_ROOT / "benchmarks" / "hard_distractor_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n=== COMPARATIVE SUMMARY TABLE: Distractor Sweep (Strict Gold-ID vs Equivalence Class) ===")
    header = f"{'Backend':<35} | Metric | " + " | ".join([f"D={d:<2}" for d in distractor_counts])
    print(header)
    print("-" * len(header))
    for b_name in backend_names:
        row_s = f"{b_name:<35} | Strict | " + " | ".join([f"{r*100:>4.1f}%" for r in results["backends"][b_name]["strict_recall@10"]])
        row_e = f"{'':<35} | Equiv  | " + " | ".join([f"{r*100:>4.1f}%" for r in results["backends"][b_name]["equiv_recall@10"]])
        print(row_s)
        print(row_e)

    print(f"\nSaved hard-distractor results to {out_file}")

if __name__ == "__main__":
    run_hard_distractor_sweep()
