"""
Tests for shared decision rule evaluator in core/verdict_rules.py.
Verifies exact reproduction of verdicts printed in benchmark reports.
"""

import pytest
from core.verdict_rules import compute_verdict


def test_claim1_r1_superiority():
    rule = {"type": "superiority", "margin": 0.0, "required_datasets": 2, "comparison_name": "R1 vs G2->E"}
    stats = [
        {"dataset": "HotpotQA (Distractor)", "mean_diff": 5.33, "ci_low": 2.67, "ci_high": 8.00, "raw_p": 0.0001, "holm_p": 0.0003, "N": 300},
        {"dataset": "MuSiQue", "mean_diff": 6.67, "ci_low": 2.67, "ci_high": 11.00, "raw_p": 0.0002, "holm_p": 0.0022, "N": 300},
        {"dataset": "2WikiMultiHopQA", "mean_diff": 3.33, "ci_low": 1.00, "ci_high": 5.67, "raw_p": 0.0007, "holm_p": 0.0084, "N": 300},
    ]
    res = compute_verdict(rule, stats)
    assert res["verdict"] == "SUPPORTED"
    assert res["positive_sig_count"] == 3
    assert len(res["evidence_sentences"]) == 3
    for s in res["evidence_sentences"]:
        assert "N=300" in s
        assert "95% bootstrap CI" in s


def test_claim3_r3_soft_readout_not_supported():
    rule = {"type": "superiority", "margin": 0.0, "required_datasets": 2, "comparison_name": "R3 vs C1"}
    stats = [
        {"dataset": "HotpotQA (Distractor)", "mean_diff": -0.33, "ci_low": -1.67, "ci_high": 0.67, "raw_p": 0.7819, "holm_p": 1.0000, "N": 300},
        {"dataset": "MuSiQue", "mean_diff": 0.33, "ci_low": 0.00, "ci_high": 1.00, "raw_p": 0.7394, "holm_p": 1.0000, "N": 300},
        {"dataset": "2WikiMultiHopQA", "mean_diff": 0.33, "ci_low": 0.00, "ci_high": 1.00, "raw_p": 0.7406, "holm_p": 1.0000, "N": 300},
    ]
    res = compute_verdict(rule, stats)
    assert res["verdict"] == "NOT SUPPORTED"
    assert res["positive_sig_count"] == 0


def test_claim4_r4_gating_non_inferiority_not_demonstrated():
    rule = {"type": "non_inferiority", "margin": -1.0, "required_datasets": 2, "comparison_name": "R4 vs R1"}
    stats = [
        {"dataset": "HotpotQA (Distractor)", "mean_diff": -3.33, "ci_low": -5.67, "ci_high": -1.00, "raw_p": 0.9847, "holm_p": 1.0000, "N": 300},
        {"dataset": "MuSiQue", "mean_diff": -4.33, "ci_low": -7.00, "ci_high": -2.00, "raw_p": 0.9990, "holm_p": 1.0000, "N": 300},
        {"dataset": "2WikiMultiHopQA", "mean_diff": -8.00, "ci_low": -11.33, "ci_high": -5.00, "raw_p": 1.0000, "holm_p": 1.0000, "N": 300},
    ]
    res = compute_verdict(rule, stats)
    assert res["verdict"] == "NOT DEMONSTRATED"
    assert res["positive_sig_count"] == 0


def test_inconclusive_boundary_detection():
    rule = {"type": "superiority", "margin": 0.0, "required_datasets": 2, "comparison_name": "Candidate vs Control"}
    stats = [
        {"dataset": "Dataset 1", "mean_diff": 4.0, "ci_low": 1.5, "ci_high": 6.5, "raw_p": 0.002, "holm_p": 0.008, "N": 300},
        {"dataset": "Dataset 2", "mean_diff": 2.0, "ci_low": 0.00, "ci_high": 4.5, "raw_p": 0.048, "holm_p": 0.048, "N": 300},
        {"dataset": "Dataset 3", "mean_diff": -1.0, "ci_low": -3.0, "ci_high": 1.0, "raw_p": 0.35, "holm_p": 0.70, "N": 300},
    ]
    res = compute_verdict(rule, stats)
    assert res["verdict"] == "INCONCLUSIVE"
    assert res["inconclusive_count"] >= 1


def test_borderline_bonferroni_detection():
    rule = {"type": "superiority", "margin": 0.0, "required_datasets": 2, "family_size": 12, "comparison_name": "R1 vs G2->E"}
    stats = [
        {"dataset": "HotpotQA", "mean_diff": 5.33, "ci_low": 2.67, "ci_high": 8.00, "raw_p": 0.00005, "holm_p": 0.0006, "bonferroni_p": 0.0006, "N": 300},
        {"dataset": "MuSiQue", "mean_diff": 6.67, "ci_low": 2.67, "ci_high": 11.00, "raw_p": 0.0016, "holm_p": 0.0160, "bonferroni_p": 0.0192, "N": 300},
        {"dataset": "2WikiMultiHopQA", "mean_diff": 3.33, "ci_low": 1.00, "ci_high": 5.67, "raw_p": 0.0043, "holm_p": 0.0301, "bonferroni_p": 0.0516, "N": 300},
    ]
    res = compute_verdict(rule, stats)
    assert res["verdict"] == "SUPPORTED"
    assert any("[BORDERLINE: Bonferroni p > 0.05]" in s for s in res["evidence_sentences"])
    assert stats[2]["is_borderline"] is True
    assert stats[0]["is_borderline"] is False
