"""
Script to read results/phase0_replication_results.json and print Phase 0 report tables verbatim.
"""

import sys
import json
from pathlib import Path
def tabulate(rows, headers, tablefmt="github"):
    widths = [len(str(h)) for h in headers]
    for r in rows:
        for i, val in enumerate(r):
            widths[i] = max(widths[i], len(str(val)))
    header_line = "| " + " | ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "|-" + "-|-".join("-" * widths[i] for i in range(len(headers))) + "-|"
    body_lines = ["| " + " | ".join(str(val).ljust(widths[i]) for i, val in enumerate(r)) + " |" for r in rows]
    return "\n".join([header_line, sep_line] + body_lines)

sys.stdout.reconfigure(encoding="utf-8")

RESULTS_PATH = Path("results/phase0_replication_results.json")
if not RESULTS_PATH.exists():
    print(f"Error: Results file not found at {RESULTS_PATH}")
    sys.exit(1)

with open(RESULTS_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

print("=" * 100)
print("PHASE 0 REPLICATION & GATE REPORT")
print("=" * 100)

# 1. Environment & Setup
print("\n### 1. Environment & Hardware")
env = data["environment"]
env_rows = [[k, str(v)] for k, v in env.items()]
print(tabulate(env_rows, headers=["Property", "Value"], tablefmt="github"))

# 2. Corpus Metadata & Skipped Invalid Queries
print("\n### 2. Corpus Provenance, SHA-256 Hashes, and Query Validity")
corpus_rows = []
for ds_name, ds_data in data["datasets"].items():
    corpus_rows.append([
        ds_name,
        f"{ds_data['corpus_size']:,}",
        ds_data["corpus_sha256"][:16] + "..." + ds_data["corpus_sha256"][-8:],
        ds_data["dev_queries_count"],
        ds_data["skipped_invalid_dev"],
        ds_data["test_queries_count"],
        ds_data["skipped_invalid_test"]
    ])
corpus_headers = ["Dataset", "Corpus Size", "Corpus SHA-256 Hash", "Dev N", "Dev Invalid", "Test N", "Test Invalid"]
print(tabulate(corpus_rows, headers=corpus_headers, tablefmt="github"))

# 3. Replication Gate Audit Table
print("\n### 3. Replication Gate Audit (Tolerance: ±0.50 points)")
gate_rows = []
for ds_name, ds_data in data["datasets"].items():
    t = data["target_numbers"][ds_name]
    reprod_a = ds_data["test_results"]["Method A: FlatCosine"]["all_in_10"]
    reprod_e = ds_data["test_results"]["Method E: Iterative Text Baseline"]["all_in_10"]
    m_d_key = [k for k in ds_data["test_results"] if k.startswith("Method D:")][0]
    reprod_d = ds_data["test_results"][m_d_key]["all_in_10"]
    reprod_diff_de = reprod_d - reprod_e

    diff_a = (reprod_a - t["A"]) * 100
    diff_e = (reprod_e - t["E"]) * 100
    diff_de = (reprod_diff_de - t["D_minus_E"]) * 100

    pass_a = abs(diff_a) <= 0.50
    pass_e = abs(diff_e) <= 0.50
    pass_de = abs(diff_de) <= 0.50
    status = "PASS" if (pass_a and pass_e and pass_de) else "FAIL"

    gate_rows.append([
        ds_name,
        f"A: {t['A']*100:.2f}%", f"{reprod_a*100:.2f}% ({diff_a:+.2f} pts)", "PASS" if pass_a else "FAIL",
        f"E: {t['E']*100:.2f}%", f"{reprod_e*100:.2f}% ({diff_e:+.2f} pts)", "PASS" if pass_e else "FAIL",
        f"D-E: {t['D_minus_E']*100:.2f}%", f"{reprod_diff_de*100:.2f}% ({diff_de:+.2f} pts)", "PASS" if pass_de else "FAIL",
        status
    ])

gate_headers = [
    "Dataset",
    "Target A", "Reprod A (Δ)", "Gate A",
    "Target E", "Reprod E (Δ)", "Gate E",
    "Target D-E", "Reprod D-E (Δ)", "Gate D-E",
    "Overall"
]
print(tabulate(gate_rows, headers=gate_headers, tablefmt="github"))

# 4. Dev Split Pre-Registered Baseline Pool & Strongest Baseline Selection
print("\n### 4. Dev Split Baseline Selection (N=200 queries per dataset)")
print("Baseline pool: {Method A (cosine), Method G2 (hybrid RRF), Method E (iterative text max), Method E' (iterative text RRF), Baseline G2->E (hybrid 1st stage then iterative text)}")
dev_rows = []
for ds_name, ds_data in data["datasets"].items():
    dev_s = ds_data["dev_scores"]
    strongest = ds_data["strongest_dev_baseline"]
    score_ep = dev_s.get("Method E': Iterative Text (RRF k=60)", 0.0) * 100
    score_g2e = dev_s.get("Baseline G2->E: Hybrid first stage then iterative text (RRF)", 0.0) * 100
    dev_rows.append([
        ds_name,
        f"{dev_s['Method A: FlatCosine']*100:.2f}%",
        f"{dev_s['Method G2: HybridRRF']*100:.2f}%",
        f"{dev_s['Method E: Iterative Text Baseline']*100:.2f}%",
        f"{score_ep:.2f}%",
        f"{score_g2e:.2f}%",
        f"**{strongest}** ({dev_s[strongest]*100:.2f}%)"
    ])
dev_headers = ["Dataset", "A: Cosine", "G2: HybridRRF", "E: IterText (Max)", "E': IterText (RRF)", "G2->E: Hybrid->Text", "Strongest Dev Baseline"]
print(tabulate(dev_rows, headers=dev_headers, tablefmt="github"))

# 5. Headline Test Results (Held-Out Test N=300 per dataset)
print("\n### 5. Headline Test Split Evaluation (Held-Out Test N=300 per dataset)")
for ds_name, ds_data in data["datasets"].items():
    print(f"\n#### Dataset: {ds_name} (Corpus N = {ds_data['corpus_size']:,}, Test N = {ds_data['test_queries_count']})")
    test_rows = []
    for m_name, res in ds_data["test_results"].items():
        all10_str = f"{res['all_in_10']*100:.2f}% [{res['wilson_ci_low']*100:.2f}%, {res['wilson_ci_high']*100:.2f}%]"
        test_rows.append([
            m_name,
            all10_str,
            f"{res['hop1_in_10']*100:.2f}%",
            f"{res['hop2_in_10']*100:.2f}%",
            f"{res['latency_ms']:.2f} ms"
        ])
    headers = ["Retrieval Method", "All-Supporting@10 [95% Wilson CI]", "Hop-1@10", "Hop-2@10", "Latency"]
    print(tabulate(test_rows, headers=headers, tablefmt="github"))

# 6. Paired Bootstrap Hypothesis Testing vs Strongest Baseline and Cosine
print("\n### 6. Paired Bootstrap Differences on Held-Out Test Set (B=20,000 resamples)")
diff_rows = []
for ds_name, ds_data in data["datasets"].items():
    pdiff = ds_data["paired_diffs"]
    strongest_base = ds_data["strongest_dev_baseline"]
    for comp_key, d in pdiff.items():
        mean_diff = d["mean"] * 100
        ci_l = d["ci_low"] * 100
        ci_h = d["ci_high"] * 100
        excl_zero = "YES" if d["excludes_zero"] else "NO"
        verdict = "WIN" if d["ci_low"] > 0 else ("LOSS" if d["ci_high"] < 0 else "TIE")
        diff_rows.append([
            ds_name,
            comp_key,
            f"{mean_diff:+.2f}%",
            f"[{ci_l:+.2f}%, {ci_h:+.2f}%]",
            excl_zero,
            verdict
        ])
diff_headers = ["Dataset", "Comparison", "Mean Diff (%)", "95% Bootstrap CI", "Excludes 0?", "Outcome"]
print(tabulate(diff_rows, headers=diff_headers, tablefmt="github"))

# 7. Question-Type Breakdown
print("\n### 7. Question-Type Breakdown: Comparison vs Bridge Questions")
qtype_rows = []
for ds_name, ds_data in data["datasets"].items():
    qb = ds_data["question_type_breakdown"]
    n_comp = qb["comparison"]["count"]
    n_bridge = qb["bridge"]["count"]
    flag_comp = " [FLAG: N<30]" if qb["comparison"]["flag_n_less_30"] else ""
    flag_bridge = " [FLAG: N<30]" if qb["bridge"]["flag_n_less_30"] else ""

    m_d_key = [k for k in ds_data["test_results"] if k.startswith("Method D:")][0]
    m_dp_key = [k for k in ds_data["test_results"] if k.startswith("Method D':")][0]

    qtype_rows.append([
        ds_name,
        f"Comparison (N={n_comp}){flag_comp}",
        f"{qb['comparison']['scores'].get('Method A: FlatCosine', 0.0)*100:.2f}%",
        f"{qb['comparison']['scores'].get(m_d_key, 0.0)*100:.2f}%",
        f"{qb['comparison']['scores'].get(m_dp_key, 0.0)*100:.2f}%",
        f"{qb['comparison']['scores'].get('Method E: Iterative Text Baseline', 0.0)*100:.2f}%",
        f"{qb['comparison']['scores'].get('Baseline G2->E: Hybrid first stage then iterative text (RRF)', 0.0)*100:.2f}%"
    ])
    qtype_rows.append([
        ds_name,
        f"Bridge (N={n_bridge}){flag_bridge}",
        f"{qb['bridge']['scores'].get('Method A: FlatCosine', 0.0)*100:.2f}%",
        f"{qb['bridge']['scores'].get(m_d_key, 0.0)*100:.2f}%",
        f"{qb['bridge']['scores'].get(m_dp_key, 0.0)*100:.2f}%",
        f"{qb['bridge']['scores'].get('Method E: Iterative Text Baseline', 0.0)*100:.2f}%",
        f"{qb['bridge']['scores'].get('Baseline G2->E: Hybrid first stage then iterative text (RRF)', 0.0)*100:.2f}%"
    ])

qtype_headers = ["Dataset", "Question Subtype", "Method A (Cosine)", "Method D", "Method D'", "Method E", "Baseline G2->E"]
print(tabulate(qtype_rows, headers=qtype_headers, tablefmt="github"))

# 8. Pre-Registered Decision Rule Verdict
print("\n" + "=" * 100)
print(f"PRE-REGISTERED DECISION RULE STATUS: {'ALL GATES PASSED' if data['gate_passed_all'] else 'GATE FAILED'}")
print("=" * 100)
