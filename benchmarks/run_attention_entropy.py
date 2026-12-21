"""
Attention Entropy and Top-1 Attention Mass Sweep across Beta values.

Evaluates N = 5,000 real passages from SQuAD corpus with 1,000 real queries.
Measures:
- Top-1 Attention Mass: max_i a_i
- Attention Entropy: H(a) = - sum_i a_i log(a_i + 1e-12)
- Normalized Entropy: H_norm(a) = H(a) / log(N)
- Effective Attractor Support Size: N_eff = exp(H(a))

Determines which beta values reach the sharp-attractor regime (top-1 mass -> 1.0, N_eff -> 1).
"""

import sys
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.run_scaling_sweep import build_real_dataset


def run_attention_entropy_sweep():
    print("=== Attention Entropy & Top-1 Attention Mass Sweep (N=5,000) ===", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)

    corpus_embs, corpus_meta, query_embs, queries, query_gold_ids = build_real_dataset(
        num_corpus=5000,
        num_queries=1000,
        seed=42
    )

    X = torch.from_numpy(corpus_embs).float().to(device) # (N, d)
    Q = torch.from_numpy(query_embs).float().to(device)  # (Q, d)
    N = X.shape[0]
    num_queries = Q.shape[0]
    log_N = np.log(N)

    betas = [1.0, 8.0, 30.0, 100.0, 300.0, 1000.0]

    results = {
        "metadata": {
            "num_patterns": N,
            "num_queries": num_queries,
            "embedder": "sentence-transformers/all-MiniLM-L6-v2",
            "dimension": int(X.shape[1]),
            "betas": betas,
            "device": device
        },
        "beta_metrics": {}
    }

    # Pre-calculate similarity dot products: S = Q @ X^T (Q, N)
    print("Computing pairwise dot products...", flush=True)
    S = torch.matmul(Q, X.t()) # (Q, N)

    for b in betas:
        # Scaled logits
        logits = b * S # (Q, N)
        attn = F.softmax(logits, dim=-1) # (Q, N)

        # 1. Top-1 Attention Mass
        top1_mass, _ = torch.max(attn, dim=-1) # (Q,)
        top1_mean = float(top1_mass.mean().item())
        top1_std = float(top1_mass.std().item())
        top1_p50 = float(torch.median(top1_mass).item())

        # 2. Entropy: H = - sum(a * log(a + 1e-12))
        log_attn = torch.log(attn + 1e-12)
        entropy = -torch.sum(attn * log_attn, dim=-1) # (Q,)
        entropy_mean = float(entropy.mean().item())
        entropy_std = float(entropy.std().item())

        # 3. Normalized Entropy: H / log(N)
        norm_entropy = entropy / log_N
        norm_entropy_mean = float(norm_entropy.mean().item())

        # 4. Effective Pattern Count: exp(H)
        n_eff = torch.exp(entropy)
        n_eff_mean = float(n_eff.mean().item())
        n_eff_p50 = float(torch.median(n_eff).item())

        # Regime Classification
        if top1_mean > 0.90:
            regime = "Extremely Sharp / Delta Function"
        elif top1_mean > 0.40:
            regime = "Sharp Attractor Basin"
        elif top1_mean > 0.05:
            regime = "Moderate Temperature Sharpening"
        else:
            regime = "Diffuse / Soft Temperature"

        results["beta_metrics"][str(b)] = {
            "beta": b,
            "top1_mass_mean": top1_mean,
            "top1_mass_std": top1_std,
            "top1_mass_p50": top1_p50,
            "entropy_mean": entropy_mean,
            "entropy_std": entropy_std,
            "normalized_entropy_mean": norm_entropy_mean,
            "effective_patterns_mean": n_eff_mean,
            "effective_patterns_p50": n_eff_p50,
            "regime": regime
        }

        print(f" -> beta={b:<6} | Top-1 Mass = {top1_mean*100:5.2f}% (p50={top1_p50*100:5.2f}%) | Entropy = {entropy_mean:5.2f} / {log_N:5.2f} (Norm: {norm_entropy_mean:5.3f}) | N_eff = {n_eff_mean:6.1f} patterns | [{regime}]", flush=True)

    out_file = PROJECT_ROOT / "benchmarks" / "attention_entropy_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved Attention Entropy results to {out_file}", flush=True)


if __name__ == "__main__":
    run_attention_entropy_sweep()
