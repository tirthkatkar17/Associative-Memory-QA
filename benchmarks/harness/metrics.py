"""
Standard Information Retrieval Metrics with Bootstrap Confidence Intervals.

Metrics:
- Recall@k for k in {1, 5, 10, 20}
- MRR (Mean Reciprocal Rank)
- nDCG@10 (Normalized Discounted Cumulative Gain with graded relevance)
- HotpotQA Strict Recall@k (1.0 if all supporting facts are retrieved in top-k, else 0.0)
- Bootstrap 95% Confidence Intervals over resamples with fixed seed
"""

from typing import List, Dict, Set, Tuple, Union, Optional, Any
import numpy as np


def compute_recall_at_k(retrieved_ids: List[str], gold_ids: Set[str], k: int) -> float:
    """Fraction of relevant documents retrieved in top-k (or binary hit for single-label)."""
    if not gold_ids:
        return 0.0
    top_k_ids = set(retrieved_ids[:k])
    intersection = gold_ids.intersection(top_k_ids)
    return len(intersection) / float(len(gold_ids))


def compute_mrr(retrieved_ids: List[str], gold_ids: Set[str]) -> float:
    """Reciprocal rank of the first relevant document retrieved."""
    if not gold_ids:
        return 0.0
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in gold_ids:
            return 1.0 / float(rank)
    return 0.0


def compute_ndcg_at_k(retrieved_ids: List[str], qrels: Dict[str, Union[int, float]], k: int = 10) -> float:
    """
    Computes Normalized Discounted Cumulative Gain at k (nDCG@k).
    qrels: Dict[doc_id, relevance_score]
    """
    if not qrels or k <= 0:
        return 0.0

    # Discounted Cumulative Gain (DCG)
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        rel = float(qrels.get(doc_id, 0.0))
        if rel > 0:
            dcg += (2.0 ** rel - 1.0) / np.log2(rank + 1.0)

    # Ideal Discounted Cumulative Gain (IDCG)
    ideal_rels = sorted([float(r) for r in qrels.values() if float(r) > 0], reverse=True)[:k]
    if not ideal_rels:
        return 0.0

    idcg = 0.0
    for rank, rel in enumerate(ideal_rels, start=1):
        idcg += (2.0 ** rel - 1.0) / np.log2(rank + 1.0)

    return float(dcg / idcg) if idcg > 0 else 0.0


def compute_strict_recall_at_k(retrieved_ids: List[str], gold_ids: Set[str], k: int) -> float:
    """
    Strict multi-hop recall: 1.0 if ALL gold documents are in top-k, else 0.0.
    """
    if not gold_ids:
        return 0.0
    top_k_set = set(retrieved_ids[:k])
    return 1.0 if gold_ids.issubset(top_k_set) else 0.0


def compute_bootstrap_ci(
    values: List[float],
    num_bootstraps: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42
) -> Tuple[float, float, float]:
    """
    Computes non-parametric bootstrap mean and confidence interval.
    Returns (mean, ci_lower, ci_upper).
    """
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean_val = float(np.mean(arr))

    rng = np.random.RandomState(seed)
    boot_indices = rng.randint(0, n, size=(num_bootstraps, n))
    boot_means = np.mean(arr[boot_indices], axis=1)

    alpha = 1.0 - confidence_level
    ci_lower = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_upper = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))

    return mean_val, ci_lower, ci_upper


def evaluate_query_run(
    all_retrieved: List[List[str]],
    all_qrels: List[Dict[str, Union[int, float]]],
    is_multihop: bool = False,
    seed: int = 42
) -> Dict[str, Dict[str, float]]:
    """
    Evaluates a full list of query retrievals and returns aggregate metrics with 95% bootstrap CIs.
    """
    num_queries = len(all_retrieved)
    if num_queries == 0 or len(all_qrels) != num_queries:
        raise ValueError(f"Retrieval count ({len(all_retrieved)}) does not match qrels count ({len(all_qrels)})")

    r1_list = []
    r5_list = []
    r10_list = []
    r20_list = []
    mrr_list = []
    ndcg10_list = []
    strict_r4_list = []

    for retrieved, qrels in zip(all_retrieved, all_qrels):
        gold_ids = {doc_id for doc_id, rel in qrels.items() if float(rel) > 0}

        r1_list.append(compute_recall_at_k(retrieved, gold_ids, 1))
        r5_list.append(compute_recall_at_k(retrieved, gold_ids, 5))
        r10_list.append(compute_recall_at_k(retrieved, gold_ids, 10))
        r20_list.append(compute_recall_at_k(retrieved, gold_ids, 20))
        mrr_list.append(compute_mrr(retrieved, gold_ids))
        ndcg10_list.append(compute_ndcg_at_k(retrieved, qrels, 10))

        if is_multihop:
            strict_r4_list.append(compute_strict_recall_at_k(retrieved, gold_ids, 4))

    metrics = {
        "recall@1": dict(zip(["mean", "ci_low", "ci_high"], compute_bootstrap_ci(r1_list, seed=seed))),
        "recall@5": dict(zip(["mean", "ci_low", "ci_high"], compute_bootstrap_ci(r5_list, seed=seed))),
        "recall@10": dict(zip(["mean", "ci_low", "ci_high"], compute_bootstrap_ci(r10_list, seed=seed))),
        "recall@20": dict(zip(["mean", "ci_low", "ci_high"], compute_bootstrap_ci(r20_list, seed=seed))),
        "mrr": dict(zip(["mean", "ci_low", "ci_high"], compute_bootstrap_ci(mrr_list, seed=seed))),
        "ndcg@10": dict(zip(["mean", "ci_low", "ci_high"], compute_bootstrap_ci(ndcg10_list, seed=seed))),
    }

    if is_multihop:
        metrics["strict_recall@4"] = dict(zip(["mean", "ci_low", "ci_high"], compute_bootstrap_ci(strict_r4_list, seed=seed)))

    return metrics


def extract_per_query_metrics(
    all_retrieved: List[List[str]],
    all_qrels: List[Dict[str, Union[int, float]]],
    is_multihop: bool = False
) -> Dict[str, np.ndarray]:
    """Returns raw 1D numpy arrays of per-query metrics."""
    ndcg_list = []
    r10_list = []
    mrr_list = []
    r1_list = []

    for retrieved, qrels in zip(all_retrieved, all_qrels):
        gold_ids = {doc_id for doc_id, rel in qrels.items() if float(rel) > 0}
        ndcg_list.append(compute_ndcg_at_k(retrieved, qrels, 10))
        r10_list.append(compute_recall_at_k(retrieved, gold_ids, 10))
        mrr_list.append(compute_mrr(retrieved, gold_ids))
        r1_list.append(compute_recall_at_k(retrieved, gold_ids, 1))

    return {
        "ndcg@10": np.array(ndcg_list, dtype=np.float64),
        "recall@10": np.array(r10_list, dtype=np.float64),
        "mrr": np.array(mrr_list, dtype=np.float64),
        "recall@1": np.array(r1_list, dtype=np.float64),
    }


def compute_paired_bootstrap_difference(
    variant_scores: np.ndarray,
    baseline_scores: np.ndarray,
    num_bootstraps: int = 2000,
    confidence_level: float = 0.95,
    num_hypotheses: int = 1,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Computes paired bootstrap confidence interval on per-query metric differences:
    diff_i = variant_scores[i] - baseline_scores[i]

    Includes both unadjusted 95% CI and Bonferroni-corrected CI for num_hypotheses.
    """
    diffs = variant_scores - baseline_scores
    n = len(diffs)
    mean_diff = float(np.mean(diffs))

    rng = np.random.RandomState(seed)
    boot_indices = rng.randint(0, n, size=(num_bootstraps, n))
    boot_means = np.mean(diffs[boot_indices], axis=1)

    alpha = 1.0 - confidence_level
    ci_low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))

    # Bonferroni adjustment
    bonf_alpha = min(1.0, alpha / float(max(1, num_hypotheses)))
    bonf_ci_low = float(np.percentile(boot_means, 100.0 * (bonf_alpha / 2.0)))
    bonf_ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - bonf_alpha / 2.0)))

    # Significance test (excludes 0)
    sig_unadjusted = bool(ci_low > 0.0 or ci_high < 0.0)
    sig_bonferroni = bool(bonf_ci_low > 0.0 or bonf_ci_high < 0.0)

    return {
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "bonf_ci_low": bonf_ci_low,
        "bonf_ci_high": bonf_ci_high,
        "num_hypotheses": num_hypotheses,
        "sig_unadjusted": sig_unadjusted,
        "sig_bonferroni": sig_bonferroni
    }
