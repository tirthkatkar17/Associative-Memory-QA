import sys
import json
import subprocess
from pathlib import Path

# Ensure UTF-8 output on Windows
sys.stdout.reconfigure(encoding='utf-8')

# Load old git commit JSON
old_json_str = subprocess.check_output(['git', 'show', '557a34a:results/multihop_benchmark_results.json'], encoding='utf-8')
old_json = json.loads(old_json_str)

# Load current JSON
with open('results/multihop_benchmark_results.json', 'r', encoding='utf-8') as f:
    curr_json = json.load(f)

def print_integrity_table():
    print("### TABLE 0: Data Integrity Audit — git commit 557a34a vs Current JSON")
    print("| Dataset | Method / Metric | Value in commit 557a34a | Value in Current JSON | Discrepant Hallucinated Value in Prior Chat | Which File/Commit Contained Discrepancy? |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    
    # Check items
    # 2Wiki A All@5 (34.0 vs 22.0)
    old_2w_a_all5 = old_json['datasets']['2WikiMultiHopQA']['test_metrics_summary']['Method A: FlatCosine']['all_supporting_recall@5']['mean'] * 100.0
    cur_2w_a_all5 = curr_json['datasets']['2WikiMultiHopQA']['test_metrics_summary']['Method A: FlatCosine']['all_supporting_recall@5']['mean'] * 100.0
    print(f"| 2WikiMultiHopQA | FlatCosine All@5 | {old_2w_a_all5:.2f}% | {cur_2w_a_all5:.2f}% | 22.0% | NEITHER (hallucinated in previous chat response text) |")

    # 2Wiki A Any@10 (100.0 vs 96.7)
    old_2w_a_any10 = old_json['datasets']['2WikiMultiHopQA']['test_metrics_summary']['Method A: FlatCosine']['any_supporting_recall@10']['mean'] * 100.0
    cur_2w_a_any10 = curr_json['datasets']['2WikiMultiHopQA']['test_metrics_summary']['Method A: FlatCosine']['any_supporting_recall@10']['mean'] * 100.0
    print(f"| 2WikiMultiHopQA | FlatCosine Any@10 | {old_2w_a_any10:.2f}% | {cur_2w_a_any10:.2f}% | 96.7% | NEITHER (hallucinated in previous chat response text) |")

    # 2Wiki A Hop1@10 (98.3 vs 86.7, current 70.0)
    old_2w_a_h1 = old_json['datasets']['2WikiMultiHopQA']['test_metrics_summary']['Method A: FlatCosine']['hop1_recall@10']['mean'] * 100.0
    cur_2w_a_h1 = curr_json['datasets']['2WikiMultiHopQA']['test_metrics_summary']['Method A: FlatCosine']['hop1_recall@10']['mean'] * 100.0
    print(f"| 2WikiMultiHopQA | FlatCosine Hop1@10 | {old_2w_a_h1:.2f}% | {cur_2w_a_h1:.2f}% | 86.7% | 557a34a has 98.33%; 86.7% was chat hallucination; current has 70.00% (fixed canonical hop-1 ordering) |")

    # MuSiQue A Any@10 (94.7 vs 84.3)
    old_mq_a_any10 = old_json['datasets']['MuSiQue']['test_metrics_summary']['Method A: FlatCosine']['any_supporting_recall@10']['mean'] * 100.0
    cur_mq_a_any10 = curr_json['datasets']['MuSiQue']['test_metrics_summary']['Method A: FlatCosine']['any_supporting_recall@10']['mean'] * 100.0
    print(f"| MuSiQue | FlatCosine Any@10 | {old_mq_a_any10:.2f}% | {cur_mq_a_any10:.2f}% | 84.3% | NEITHER (hallucinated in previous chat response text) |")

    # MuSiQue BM25 All@10 (7.7 vs 21.7)
    old_mq_bm25_all10 = old_json['datasets']['MuSiQue']['test_metrics_summary']['Method G1: BM25']['all_supporting_recall@10']['mean'] * 100.0
    cur_mq_bm25_all10 = curr_json['datasets']['MuSiQue']['test_metrics_summary']['Method G1: BM25']['all_supporting_recall@10']['mean'] * 100.0
    print(f"| MuSiQue | BM25 All@10 | {old_mq_bm25_all10:.2f}% | {cur_mq_bm25_all10:.2f}% | 21.7% | NEITHER (hallucinated in previous chat response text) |")


def print_headline_table(ds_key):
    ds_data = curr_json['datasets'][ds_key]
    print(f"\n### Headline Results on Held-Out Test Set (N=300): {ds_key}")
    print(f"Corpus size: {ds_data['corpus_size']:,} passages. Embedder: `all-MiniLM-L6-v2` (d=384, use_projection=False).")
    print("| Method | All@5 (%) | All@10 (%) | Hop1@10 (%) | Hop2@10 (%) | Latency (ms) |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for m_name, m_stats in ds_data['test_metrics_summary'].items():
        all5 = m_stats['all_supporting_recall@5']['mean'] * 100.0
        all10 = m_stats['all_supporting_recall@10']['mean'] * 100.0
        h1 = m_stats['hop1_recall@10']['mean'] * 100.0
        h2 = m_stats['hop2_recall@10']['mean'] * 100.0
        lat = m_stats['latency_ms_per_query']
        print(f"| {m_name} | {all5:.2f}% | {all10:.2f}% | {h1:.2f}% | {h2:.2f}% | {lat:.2f}ms |")


def print_dev_tuning_table():
    print("\n### Dev Split Hyperparameter Tuning Summary (N=200 per dataset, 37 configs tried)")
    print("| Dataset | Method C (Residual) | Method D (Max-Cosine) | Method D' (RRF k=60) | Method F (Rocchio PRF) | Total Configs Tried |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for ds_key in ['HotpotQA (Distractor)', 'MuSiQue', '2WikiMultiHopQA']:
        dt = curr_json['datasets'][ds_key]['dev_tuning']
        c_str = f"beta={dt['selected_method_c']['beta']}, iter={dt['selected_method_c']['n_iter']}"
        d_str = f"w={dt['selected_method_d']['w']}"
        dp_str = f"w={dt['selected_method_d_prime']['w']}"
        f_str = f"alpha={dt['selected_method_f']['alpha']}, k={dt['selected_method_f']['k_prf']}"
        print(f"| {ds_key} | {c_str} | {d_str} | {dp_str} | {f_str} | {dt['total_configs_tried']} |")


def print_paired_diffs():
    print("\n### Paired Bootstrap Differences vs Strongest Baseline and FlatCosine (B=20,000 resamples)")
    print("| Dataset | Comparison | Mean Difference (%) | 95% Bootstrap CI | Excludes 0? | Win Verdict |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for ds_key in ['HotpotQA (Distractor)', 'MuSiQue', '2WikiMultiHopQA']:
        p_diffs = curr_json['datasets'][ds_key]['paired_differences']
        for pair_key in ['D_vs_E', 'D_prime_vs_E', 'D_vs_A', 'D_prime_vs_A', 'D_vs_strongest_non_oracle', 'D_prime_vs_strongest_non_oracle']:
            item = p_diffs[pair_key]
            comp_name = item.get('comparison', pair_key)
            m_diff = item['mean_diff'] * 100.0
            l_ci = item['ci_low'] * 100.0
            h_ci = item['ci_high'] * 100.0
            excl = "YES" if item['excludes_zero'] else "NO"
            if l_ci > 0.0:
                verdict = "WIN (Candidate beats Baseline)"
            elif h_ci < 0.0:
                verdict = "LOSS (Baseline beats Candidate)"
            else:
                verdict = "TIE (CI contains 0)"
            print(f"| {ds_key} | {comp_name} | {m_diff:+.2f}% | [{l_ci:+.2f}%, {h_ci:+.2f}%] | {excl} | {verdict} |")


def print_mechanism_test():
    print("\n### Mechanism Test: Bridge Questions Only Split by Bridge Entity Named in Hop-1 Text")
    print("| Dataset | Bridge Subset | N | Method D All@10 | Method D' All@10 | Method E All@10 | Diff (D - E) [95% CI] | Diff (D' - E) [95% CI] |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for ds_key in ['HotpotQA (Distractor)', 'MuSiQue', '2WikiMultiHopQA']:
        mech = curr_json['datasets'][ds_key]['mechanism_test_bridge_naming']
        for sub_key, sub_label in [('bridge_named_in_hop1_text', 'Bridge Named in Hop 1'), ('bridge_not_named_in_hop1_text', 'Bridge NOT Named in Hop 1')]:
            sub_data = mech[sub_key]
            n = sub_data['n_queries']
            d_mean = sub_data['Method_D_all_supporting@10']['mean'] * 100.0
            dp_mean = sub_data['Method_D_prime_all_supporting@10']['mean'] * 100.0
            e_mean = sub_data['Method_E_all_supporting@10']['mean'] * 100.0
            diff_de = sub_data['paired_difference_D_minus_E']['mean_diff'] * 100.0
            ci_de = f"[{sub_data['paired_difference_D_minus_E']['ci_low']*100:+.2f}%, {sub_data['paired_difference_D_minus_E']['ci_high']*100:+.2f}%]"
            diff_dpe = sub_data['paired_difference_D_prime_minus_E']['mean_diff'] * 100.0
            ci_dpe = f"[{sub_data['paired_difference_D_prime_minus_E']['ci_low']*100:+.2f}%, {sub_data['paired_difference_D_prime_minus_E']['ci_high']*100:+.2f}%]"
            print(f"| {ds_key} | {sub_label} | {n} | {d_mean:.2f}% | {dp_mean:.2f}% | {e_mean:.2f}% | {diff_de:+.2f}% {ci_de} | {diff_dpe:+.2f}% {ci_dpe} |")


def print_polarization_table():
    print("\n### Comparison Questions Polarization Analysis")
    print("| Dataset | N (Comparison) | cos(pA, pB) | cos(q, pA) | cos(q, pB) | cos(z, pA) | cos(z, pB) | Polarization Gap Δcos |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for ds_key in ['HotpotQA (Distractor)', 'MuSiQue', '2WikiMultiHopQA']:
        pol = curr_json['datasets'][ds_key]['comparison_polarization_analysis']
        n = pol['comparison_queries_count']
        if n == 0 or pol['inter_passage_cos_pA_pB'] is None:
            print(f"| {ds_key} | {n} (Flag: N < 30) | N/A | N/A | N/A | N/A | N/A | N/A |")
        else:
            flag = " (Flag: N < 30)" if pol['small_sample_flag'] else ""
            print(f"| {ds_key} | {n}{flag} | {pol['inter_passage_cos_pA_pB']:.4f} | {pol['initial_cos_q_pA']:.4f} | {pol['initial_cos_q_pB']:.4f} | {pol['mixed_cos_z_pA']:.4f} | {pol['mixed_cos_z_pB']:.4f} | {pol['polarization_gap']:+.4f} |")


def print_decision_rule_verdict():
    print("\n### Pre-Registered Decision Rule Verdict")
    pr = curr_json['pre_registered_decision_rule']
    print(f"- **Criterion:** {pr['criterion']}")
    print(f"- **Method D Verdict:** {pr['method_d_verdict']} (Datasets won: {pr['method_d_datasets_won']}/{pr['total_datasets']})")
    print(f"- **Method D' Verdict:** {pr['method_d_prime_verdict']} (Datasets won: {pr['method_d_prime_datasets_won']}/{pr['total_datasets']})")

if __name__ == '__main__':
    print_integrity_table()
    print_dev_tuning_table()
    for ds in ['HotpotQA (Distractor)', 'MuSiQue', '2WikiMultiHopQA']:
        print_headline_table(ds)
    print_paired_diffs()
    print_mechanism_test()
    print_polarization_table()
    print_decision_rule_verdict()
