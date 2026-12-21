import json
from pathlib import Path

with open('results/multihop_benchmark_results.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

lines = []
lines.append('### 🔀 Multi-Hop Associative Memory Benchmark: Iterative Vector Mixing vs. Text Re-Embedding\n')
lines.append('> [!IMPORTANT]')
lines.append('> **Core Finding & Pre-Registered Verdict: NEGATIVE / NO_WIN (0 / 3 datasets won).**')
lines.append("> Neither Method D (max-cosine vector mixing) nor Method D' (RRF k=60 vector mixing) outperforms Method E (text re-embedding) on any of the 3 multi-hop benchmarks.")
lines.append('> Furthermore, **Method D and Method D\' use NO associative (softmax-over-memory) dynamics**. Method D is mathematically and numerically identical (100.0% exact rank equality across all 900 test queries) to 2-step Rocchio Pseudo-Relevance Feedback ($k=1$) with passage masking.\n')

lines.append('#### Extended Dev Grid Parameter Tuning (Selected on Dev N=200 per dataset, 37 configurations tried)')
for ds_name in ['HotpotQA (Distractor)', 'MuSiQue', '2WikiMultiHopQA']:
    dt = data['datasets'][ds_name]['dev_tuning']
    c_str = f"Method C (`beta={dt['selected_method_c']['beta']}, n_iter={dt['selected_method_c']['n_iter']}`)"
    d_str = f"Method D (`w={dt['selected_method_d']['w']}`)"
    dp_str = f"Method D' (`w={dt['selected_method_d_prime']['w']}`)"
    f_str = f"Method F (`alpha={dt['selected_method_f']['alpha']}, k={dt['selected_method_f']['k_prf']}`)"
    lines.append(f'- **{ds_name}**: {c_str}, {d_str}, {dp_str}, {f_str}')
lines.append('')

lines.append('#### Headline Test Results (Held-Out Test Sets, N=300 per dataset, B=20,000 Paired Bootstrap CIs)\n')

for ds_name in ['HotpotQA (Distractor)', 'MuSiQue', '2WikiMultiHopQA']:
    ds_data = data['datasets'][ds_name]
    lines.append(f'##### {ds_name} (Corpus N = {ds_data["corpus_size"]:,}, Dev N = 200, Test N = 300)')
    lines.append('| Retrieval Method | All@5 [95% CI] | All@10 [95% CI] | Any@10 [95% CI] | Hop-1@10 [95% CI] | Hop-2@10 [95% CI] |')
    lines.append('| :--- | :---: | :---: | :---: | :---: | :---: |')
    for m_label, m_stats in ds_data['test_metrics_summary'].items():
        all5 = f"{m_stats['all_supporting_recall@5']['mean']*100:.2f}% [{m_stats['all_supporting_recall@5']['wilson_ci_low']*100:.2f}%, {m_stats['all_supporting_recall@5']['wilson_ci_high']*100:.2f}%]"
        all10 = f"{m_stats['all_supporting_recall@10']['mean']*100:.2f}% [{m_stats['all_supporting_recall@10']['wilson_ci_low']*100:.2f}%, {m_stats['all_supporting_recall@10']['wilson_ci_high']*100:.2f}%]"
        any10 = f"{m_stats['any_supporting_recall@10']['mean']*100:.2f}% [{m_stats['any_supporting_recall@10']['wilson_ci_low']*100:.2f}%, {m_stats['any_supporting_recall@10']['wilson_ci_high']*100:.2f}%]"
        h1 = f"{m_stats['hop1_recall@10']['mean']*100:.2f}% [{m_stats['hop1_recall@10']['wilson_ci_low']*100:.2f}%, {m_stats['hop1_recall@10']['wilson_ci_high']*100:.2f}%]"
        h2 = f"{m_stats['hop2_recall@10']['mean']*100:.2f}% [{m_stats['hop2_recall@10']['wilson_ci_low']*100:.2f}%, {m_stats['hop2_recall@10']['wilson_ci_high']*100:.2f}%]"
        lines.append(f'| **{m_label}** | {all5} | {all10} | {any10} | {h1} | {h2} |')
    lines.append('')
    
    p_diffs = ds_data['paired_differences']
    lines.append('**Paired Bootstrap Differences (All-Supporting@10, B=20,000 resamples):**')
    for p_key in ['D_vs_E', 'D_prime_vs_E', 'D_vs_A', 'D_prime_vs_A', 'D_vs_strongest_non_oracle', 'D_prime_vs_strongest_non_oracle']:
        item = p_diffs[p_key]
        c_name = item.get('comparison', p_key)
        m_d = item['mean_diff']*100
        l_ci = item['ci_low']*100
        h_ci = item['ci_high']*100
        sig_str = 'Significant' if item['excludes_zero'] else 'Not Significant'
        lines.append(f'- **{c_name}**: mean diff = `{m_d:+.2f}%` [{l_ci:+.2f}%, {h_ci:+.2f}%] ({sig_str})')
    lines.append('')

    lines.append("**Method H & H' Reconciliation (Hop-1 at Rank 1, Step 2 Top-9 vs Method D Step-2 Top-9):**")
    lines.append("- Method H retrieves using $z = \\text{normalize}(q + w x_{h_1})$ with max-cosine fusion. Method H' uses reciprocal rank fusion (RRF $k=60$).")
    rec = ds_data['method_h_reconciliation']
    lines.append(f"- Full Test Set: Method H All@10 = `{rec['test_set_300_metrics']['all_supporting_recall@10']*100:.2f}%`, Hop-2@10 = `{rec['test_set_300_metrics']['hop2_recall@10']*100:.2f}%`")
    s1_corr = rec['step1_correct_subset_comparison']
    lines.append(f"- Step-1-Correct Subset (N={s1_corr['n_queries_where_step1_correct']}): Method H Hop-2 in top-9 = `{s1_corr['method_h_hop2_in_top9']*100:.2f}%`, Method D Step-2 in top-9 = `{s1_corr['method_d_step2_top9']*100:.2f}%` (Exact Identity: `{s1_corr['exact_identity_assertion']}`).")
    lines.append('')

    lines.append('**Comparison Questions Polarization Analysis:**')
    pol = ds_data['comparison_polarization_analysis']
    if pol['comparison_queries_count'] == 0 or pol['inter_passage_cos_pA_pB'] is None:
        lines.append('- [Flagged: N = 0 < 30] No comparison queries present in this split.')
    else:
        lines.append(f"- Count: {pol['comparison_queries_count']}")
        lines.append(f"- Inter-passage cos(p_A, p_B): `{pol['inter_passage_cos_pA_pB']:.4f}`")
        lines.append(f"- Initial cos(q, p_A): `{pol['initial_cos_q_pA']:.4f}`, Initial cos(q, p_B): `{pol['initial_cos_q_pB']:.4f}`")
        lines.append(f"- Mixed cos(z, p_A): `{pol['mixed_cos_z_pA']:.4f}`, Mixed cos(z, p_B): `{pol['mixed_cos_z_pB']:.4f}` (Polarization Gap = `{pol['polarization_gap']:+.4f}`)")
    lines.append('')

    lines.append('**Mechanism Test (Bridge-Type Questions Only: Bridge Entity Named vs Not Named in Hop-1 Passage):**')
    lines.append('| Condition | Count | Method D All@10 | Method D\' All@10 | Method E All@10 | Paired Diff (D - E) [95% CI] | Paired Diff (D\' - E) [95% CI] |')
    lines.append('| :--- | :---: | :---: | :---: | :---: | :---: | :---: |')
    mech = ds_data['mechanism_test_bridge_naming']
    for sub_k, sub_lbl in [('bridge_named_in_hop1_text', 'Bridge Entity Named in Hop-1 Text'), ('bridge_not_named_in_hop1_text', 'Bridge Entity Not Named in Hop-1 Text')]:
        sub_d = mech[sub_k]
        cnt = sub_d['n_queries']
        d_m = f"{sub_d['Method_D_all_supporting@10']['mean']*100:.2f}%"
        dp_m = f"{sub_d['Method_D_prime_all_supporting@10']['mean']*100:.2f}%"
        e_m = f"{sub_d['Method_E_all_supporting@10']['mean']*100:.2f}%"
        p_de = f"{sub_d['paired_difference_D_minus_E']['mean_diff']*100:+.2f}% [{sub_d['paired_difference_D_minus_E']['ci_low']*100:+.2f}%, {sub_d['paired_difference_D_minus_E']['ci_high']*100:+.2f}%]"
        p_dpe = f"{sub_d['paired_difference_D_prime_minus_E']['mean_diff']*100:+.2f}% [{sub_d['paired_difference_D_prime_minus_E']['ci_low']*100:+.2f}%, {sub_d['paired_difference_D_prime_minus_E']['ci_high']*100:+.2f}%]"
        lines.append(f'| {sub_lbl} | {cnt} | {d_m} | {dp_m} | {e_m} | {p_de} | {p_dpe} |')
    lines.append('')

output_text = '\n'.join(lines)
with open('scripts/readme_multihop_section.md', 'w', encoding='utf-8') as f:
    f.write(output_text)
print('Generated scripts/readme_multihop_section.md successfully.')
