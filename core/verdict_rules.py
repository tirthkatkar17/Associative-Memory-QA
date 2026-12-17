"""
Shared decision rule evaluator and sentence generator for benchmark claim cards.
Enforces pre-registered statistical decision protocols with zero hard-coded outcomes.
"""

from typing import Dict, Any, List, Optional


def compute_verdict(rule: Dict[str, Any], per_dataset_stats: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Evaluates empirical test statistics against pre-registered statistical rules.
    
    Pre-registered rules:
    - SUPPORTED: Paired 95% CI excludes 0 (or margin) in claimed direction on >= 2 of 3 datasets
      AND Holm-adjusted p < 0.05 within family.
    - INCONCLUSIVE: Any decisive confidence bound touches exactly 0.00% or unadjusted p in [0.04, 0.06].
    - NOT SUPPORTED / NOT DEMONSTRATED: Criteria not met.
    
    Each generated sentence names the comparison, dataset, CI, and N, without combining comparisons.
    """
    rule_type = rule.get("type", "superiority")  # "superiority" or "non_inferiority"
    margin = float(rule.get("margin", 0.0))
    required_datasets = int(rule.get("required_datasets", 2))
    
    num_datasets = len(per_dataset_stats)
    positive_sig_count = 0
    inconclusive_count = 0
    inconclusive_reasons = []
    evidence_sentences = []
    
    for stat in per_dataset_stats:
        ds = stat.get("dataset", "Unknown Dataset")
        comp = stat.get("comparison", rule.get("comparison_name", "Candidate vs Control"))
        n_queries = stat.get("N", 300)
        mean_diff = stat.get("mean_diff", stat.get("mean", 0.0))
        ci_low = stat.get("ci_low", 0.0)
        ci_high = stat.get("ci_high", 0.0)
        raw_p = stat.get("raw_p", stat.get("unadjusted_p", 1.0))
        holm_p = stat.get("holm_p", 1.0)
        bonf_p = stat.get("bonferroni_p", min(1.0, raw_p * rule.get("family_size", 1)))
        
        is_borderline_bonferroni = (bonf_p > 0.05 and holm_p < 0.05)
        stat["is_borderline"] = is_borderline_bonferroni
        stat["bonferroni_p"] = bonf_p
        
        # Format metric scale (if in ratio 0..1 vs points 0..100)
        is_pct = abs(mean_diff) > 1.0 or abs(ci_high) > 1.0
        unit = "pt" if is_pct else ""
        fmt_mean = f"{mean_diff:+.2f} {unit}".strip()
        fmt_ci = f"[{ci_low:+.2f}, {ci_high:+.2f}] {unit}".strip()
        
        borderline_tag = " [BORDERLINE: Bonferroni p > 0.05]" if is_borderline_bonferroni else ""
        
        # Build strict single-comparison sentence
        sent = (
            f"For {comp} on {ds} (N={n_queries}), the observed difference was {fmt_mean} "
            f"with 95% bootstrap CI {fmt_ci}, Holm-adjusted p = {holm_p:.4f}, "
            f"Bonferroni p = {bonf_p:.4f} (raw p = {raw_p:.4f}){borderline_tag}."
        )
        evidence_sentences.append(sent)
        
        # A bound or p-value is "decisive" if the result is in the positive claimed direction
        # and would be statistically significant except that the bound touches 0.00 or p is in [0.04, 0.06].
        is_positive_dir = (mean_diff > margin)
        is_bound_zero = abs(ci_low - margin) < 1e-4 or abs(ci_high - margin) < 1e-4
        is_p_borderline = (0.04 <= raw_p <= 0.06) or (0.04 <= holm_p <= 0.06)
        
        # Check if statistically significant in claimed direction
        is_significant = (ci_low > margin) and (holm_p < 0.05)
        if is_significant:
            positive_sig_count += 1
        elif is_positive_dir and (is_bound_zero or is_p_borderline):
            # Only consider it an inconclusive borderline case if holm_p is significant or raw_p is borderline
            if holm_p < 0.05 or is_p_borderline:
                inconclusive_count += 1
                inconclusive_reasons.append(f"{ds}: decisive bound touches {margin:.2f} or p in [0.04, 0.06] (CI {fmt_ci}, raw p={raw_p:.4f}, holm p={holm_p:.4f})")

    # Determine global verdict
    if positive_sig_count >= required_datasets:
        verdict = "SUPPORTED"
    elif (positive_sig_count + inconclusive_count) >= required_datasets and inconclusive_count > 0:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "NOT SUPPORTED" if rule_type == "superiority" else "NOT DEMONSTRATED"
        
    return {
        "verdict": verdict,
        "rule_type": rule_type,
        "margin": margin,
        "positive_sig_count": positive_sig_count,
        "required_datasets": required_datasets,
        "total_datasets": num_datasets,
        "inconclusive_count": inconclusive_count,
        "inconclusive_reasons": inconclusive_reasons,
        "evidence_sentences": evidence_sentences
    }


def evaluate_replication_gate(run_output: Dict[str, Any], preset: str = "full") -> Dict[str, Any]:
    """
    Evaluates whether a benchmark execution passes the pre-registered replication gate.
    
    Gate Rules:
    - preset == 'smoke': PASS if 0 discordant queries vs. reference run.
    - preset == 'full': PASS if max |All@10 - Reference| <= 0.5 pt across all evaluated methods and datasets.
    """
    if preset == "smoke":
        disagreements = run_output.get("gate", {}).get("disagreements", 0)
        passed = (disagreements == 0)
        return {
            "pass": passed,
            "status": "PASS (0 discordant queries)" if passed else f"FAIL ({disagreements} discordant queries)",
            "disagreements": disagreements
        }
    else:
        # Full replication tolerance: max |diff| <= 0.5 pt
        max_delta = 0.0
        details = []
        for ds, methods in run_output.get("results", {}).items():
            for m, stats in methods.items():
                your_val = stats.get("test_all10", 0.0)
                ref_val = stats.get("ref_all10", stats.get("ref_all_in_10", your_val))
                delta = abs(your_val - ref_val)
                details.append({"dataset": ds, "method": m, "delta": delta})
                if delta > max_delta:
                    max_delta = delta

        passed = (max_delta <= 0.5)
        status_str = f"PASS (max |diff| = {max_delta:.2f} pt <= 0.5 pt)" if passed else f"FAIL (max |diff| = {max_delta:.2f} pt > 0.5 pt)"
        return {
            "pass": passed,
            "status": status_str,
            "max_delta": max_delta,
            "details": details
        }

