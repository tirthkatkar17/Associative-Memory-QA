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
from core.memory.embedding_cache import EmbeddingCache
from core.memory.flat_cosine import FlatCosineBackend
from core.memory.hopfield_backend import HopfieldBackend

def run_drift_analysis():
    print("=== Modern Hopfield State-Drift Hypothesis Test ===")
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    embedder_name = "sentence-transformers/all-MiniLM-L6-v2"
    from benchmarks.run_scaling_sweep import build_real_dataset

    print("Loading real dataset and cached embeddings...")
    corpus_embs, corpus_meta, query_embs, queries, gold_ids = build_real_dataset(
        num_corpus=10000,
        num_queries=1000,
        seed=42
    )
    print(f"Loaded {len(corpus_embs)} corpus vectors, {len(query_embs)} queries.")

    # 1. Evaluate FlatCosine baseline
    print("Running FlatCosine baseline...")
    fc = FlatCosineBackend(device="cpu", normalize=True)
    fc.add(corpus_embs, corpus_meta)

    cosine_top10 = []
    for q_emb in query_embs:
        res = fc.query(q_emb, top_k=10)
        cosine_top10.append([r.id for r in res])

    # 2. Evaluate Hopfield (n_iter=3, beta=8.0, legacy_momentum)
    print("Running Hopfield (n_iter=3) baseline...")
    hop = HopfieldBackend(beta=8.0, n_iter=3, update_rule="legacy_momentum", momentum_alpha=0.7, device="cpu")
    hop.add(corpus_embs, corpus_meta)

    hop_top10 = []
    for q_emb in query_embs:
        res = hop.query(q_emb, top_k=10)
        hop_top10.append([r.id for r in res])

    # 3. Identify drifting queries: Cosine succeeds (gold in top-10) but Hopfield fails (gold NOT in top-10)
    drifting_indices = []
    for i in range(len(queries)):
        gold = gold_ids[i]
        cos_hit = gold in cosine_top10[i]
        hop_hit = gold in hop_top10[i]
        if cos_hit and not hop_hit:
            drifting_indices.append(i)

    print(f"\nFound {len(drifting_indices)} queries ({len(drifting_indices)/len(queries)*100:.2f}%) where Cosine succeeds but Hopfield(n_iter=3) FAILS.")

    # 4. Detailed iteration-by-iteration trajectory logging
    patterns = torch.from_numpy(corpus_embs).float()
    patterns = F.normalize(patterns, p=2, dim=-1)  # (N, d)
    cid_to_idx = {m["id"]: i for i, m in enumerate(corpus_meta)}

    trajectory_data = []

    for idx in drifting_indices:
        q_emb = query_embs[idx]
        gold_cid = gold_ids[idx]
        gold_idx = cid_to_idx[gold_cid]
        gold_vec = patterns[gold_idx]

        q_t = torch.from_numpy(q_emb).float().unsqueeze(0)
        state = F.normalize(q_t, p=2, dim=-1)
        z0 = state.clone()

        step_records = []
        beta = 8.0
        alpha = 0.7

        for step in range(4):  # t = 0 (initial), 1, 2, 3
            # Compute projections and attention
            projections = torch.matmul(patterns, state.t()).squeeze(-1)  # (N,)
            scaled = beta * projections
            attn = F.softmax(scaled - torch.max(scaled), dim=-1)

            # Rank of gold passage (1-based)
            sorted_indices = torch.argsort(attn, descending=True)
            gold_rank = int((sorted_indices == gold_idx).nonzero(as_tuple=True)[0].item()) + 1

            # Attention metrics
            gold_attn = float(attn[gold_idx].item())
            top1_attn = float(torch.max(attn).item())
            top1_idx = int(torch.argmax(attn).item())
            top1_cid = corpus_meta[top1_idx]["id"]
            top1_title = corpus_meta[top1_idx].get("title", corpus_meta[top1_idx].get("text", "")[:50])

            # State drift metrics
            cos_with_z0 = float(torch.dot(state.squeeze(0), z0.squeeze(0)).item())
            cos_with_gold = float(torch.dot(state.squeeze(0), gold_vec).item())

            step_records.append({
                "iteration": step,
                "gold_rank": gold_rank,
                "gold_attention": gold_attn,
                "top1_attention": top1_attn,
                "top1_id": top1_cid,
                "top1_title": top1_title,
                "cos_sim_with_initial_query": cos_with_z0,
                "cos_sim_with_gold_passage": cos_with_gold
            })

            # Update state for next step
            if step < 3:
                readout = torch.matmul(attn.unsqueeze(0), patterns)
                state = (1.0 - alpha) * state + alpha * readout
                state = F.normalize(state, p=2, dim=-1)

        trajectory_data.append({
            "query_index": idx,
            "question": queries[idx],
            "gold_id": gold_cid,
            "gold_title": corpus_meta[gold_idx].get("title", corpus_meta[gold_idx].get("text", "")[:50]),
            "steps": step_records
        })

    # 5. Compute aggregate drift statistics per iteration
    num_drifting = len(trajectory_data)
    aggregate_stats = {}
    for step in range(4):
        ranks = [t["steps"][step]["gold_rank"] for t in trajectory_data]
        gold_attns = [t["steps"][step]["gold_attention"] for t in trajectory_data]
        top1_attns = [t["steps"][step]["top1_attention"] for t in trajectory_data]
        cos_z0s = [t["steps"][step]["cos_sim_with_initial_query"] for t in trajectory_data]
        cos_golds = [t["steps"][step]["cos_sim_with_gold_passage"] for t in trajectory_data]

        aggregate_stats[f"iteration_{step}"] = {
            "mean_gold_rank": float(np.mean(ranks)),
            "median_gold_rank": float(np.median(ranks)),
            "mean_gold_attention": float(np.mean(gold_attns)),
            "mean_top1_attention_mass": float(np.mean(top1_attns)),
            "mean_cosine_with_initial_query": float(np.mean(cos_z0s)),
            "mean_cosine_with_gold_passage": float(np.mean(cos_golds)),
            "pct_gold_in_top10": float(np.mean([1.0 if r <= 10 else 0.0 for r in ranks]) * 100.0)
        }

    print("\n--- Aggregate Trajectory for Drifting Queries (N = {}) ---".format(num_drifting))
    print(f"{'Step':<6} | {'Gold Rank (Mean/Med)':<22} | {'Gold Attn':<12} | {'Top-1 Attn Mass':<18} | {'Cos(z_t, z_0)':<15} | {'Gold in Top-10':<15}")
    print("-" * 95)
    for step in range(4):
        s = aggregate_stats[f"iteration_{step}"]
        print(f"t={step:<4} | {s['mean_gold_rank']:>6.1f} / {s['median_gold_rank']:>4.0f}        | {s['mean_gold_attention']:>10.6f} | {s['mean_top1_attention_mass']:>16.4f}   | {s['mean_cosine_with_initial_query']:>13.4f} | {s['pct_gold_in_top10']:>12.1f}%")

    # Pick 3 representative case studies
    case_studies = trajectory_data[:3]

    output_report = {
        "analysis_name": "Hopfield Multi-Step State-Drift Hypothesis Test",
        "dataset": "SQuAD (10k real passages, 1000 validation queries)",
        "model": embedder_name,
        "hopfield_config": {
            "beta": 8.0,
            "n_iter": 3,
            "update_rule": "legacy_momentum",
            "momentum_alpha": 0.7
        },
        "total_queries_evaluated": len(queries),
        "cosine_gold_recall@10": float(np.mean([1.0 if gold_ids[i] in cosine_top10[i] else 0.0 for i in range(len(queries))])),
        "hopfield_n3_gold_recall@10": float(np.mean([1.0 if gold_ids[i] in hop_top10[i] else 0.0 for i in range(len(queries))])),
        "num_drifting_queries": num_drifting,
        "pct_drifting_queries": float(num_drifting / len(queries) * 100.0),
        "aggregate_per_iteration_stats": aggregate_stats,
        "representative_case_studies": case_studies
    }

    out_file = PROJECT_ROOT / "benchmarks" / "drift_analysis_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output_report, f, indent=2)

    print(f"\nSaved drift analysis report to {out_file}")

if __name__ == "__main__":
    run_drift_analysis()
