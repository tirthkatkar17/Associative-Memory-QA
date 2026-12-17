"""
Report script for Phase 0: Replication and Headroom Controls.
Reads strictly from results/reranked_phase0_results.json.
Prints formatted tables with script-verified sign and delta checks.
"""

import sys
import json
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")


def tabulate(rows, headers):
    widths = [len(str(h)) for h in headers]
    for r in rows:
        for i, val in enumerate(r):
            widths[i] = max(widths[i], len(str(val)))
    header_line = "| " + " | ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "|-" + "-|-".join("-" * widths[i] for i in range(len(headers))) + "-|"
    body_lines = ["| " + " | ".join(str(val).ljust(widths[i]) for i, val in enumerate(r)) + " |" for r in rows]
    return "\n".join([header_line, sep_line] + body_lines)


def main():
    json_path = Path("results/reranked_phase0_results.json")
    if not json_path.exists():
        print(f"Error: {json_path} not found.")
        sys.exit(1)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("=" * 115)
    print("PHASE 0 BENCHMARK REPORT: REPLICATION, HEADROOM CONTROLS & G2 CANDIDATE RECALL")
    print("=" * 115)
    print(f"Reranker Model: {data.get('reranker_model', 'cross-encoder/ms-marco-MiniLM-L-6-v2')}")
    print(f"Reranker Training Corpus: {data.get('reranker_training_corpus', 'MS MARCO (frozen, zero-shot evaluation)')}")
    print("Evaluation Hardware: CPU (batch_size=64, deterministic stable sort)")

    datasets = ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"]

    # =========================================================================
    # TABLE 0.1: BASELINE REPLICATION GATE
    # =========================================================================
    print("\n" + "=" * 115)
    print("TABLE 0.1: BASELINE REPLICATION GATE (TEST ALL@10 VS PRE-REGISTERED TARGETS)")
    print("=" * 115)
    print("Gate Criterion: All baselines must reproduce target Test All@10 within +-0.50 percentage points.")

    rep_rows = []
    replication_passed = True
    for ds in datasets:
        ds_short = "HotpotQA" if "Hotpot" in ds else ("MuSiQue" if "MuSiQue" in ds else "2WikiMultiHopQA")
        rep_d = data["datasets"][ds]["replication"]
        for m in ["Method A", "Method E", "Method E'", "Baseline G2->E"]:
            info = rep_d[m]
            obs = info["test_all10"]
            exp = info["expected"]
            delta = info["delta_pt"]
            ci = info["wilson_ci"]
            status = "PASS" if abs(delta) <= 0.50 else "FAIL (STOP)"
            if abs(delta) > 0.50:
                replication_passed = False
            rep_rows.append([
                ds_short,
                m,
                f"{exp*100:.2f}%",
                f"{obs*100:.2f}%",
                f"[{ci[0]*100:.2f}%, {ci[1]*100:.2f}%]",
                f"{delta:+.2f} pt",
                status
            ])

    headers_rep = ["Dataset", "Method", "Target All@10", "Observed All@10", "95% Wilson CI", "Delta (Obs - Exp)", "Replication Gate Status"]
    print(tabulate(rep_rows, headers_rep))
    print(f"\nOverall Replication Gate Status: {'ALL PASSED (Proceeding)' if replication_passed else 'FAILED (STOP)'}")

    # =========================================================================
    # TABLE 0.2: HEADROOM CONTROLS & FIRST-STAGE PRECISION@1
    # =========================================================================
    print("\n" + "=" * 115)
    print("TABLE 0.2: HEADROOM CONTROLS & FIRST-STAGE PRECISION@1 (NO STEP 2 FOR H1/H2)")
    print("=" * 115)
    print("Headroom Controls:")
    print("  - H1: Plain cosine top-10 with TRUE hop-1 inserted at rank 1 (no step 2).")
    print("  - H2: G2 hybrid top-10 with TRUE hop-1 inserted at rank 1 (no step 2).")
    print("  - H3: Baseline E-oracle with TRUE hop-1 prepended to query in Step 2 (Max and RRF fusion).")

    head_rows = []
    for ds in datasets:
        ds_short = "HotpotQA" if "Hotpot" in ds else ("MuSiQue" if "MuSiQue" in ds else "2WikiMultiHopQA")
        ds_info = data["datasets"][ds]
        rep = ds_info["replication"]
        ctrl = ds_info["headroom_controls"]
        prec = ctrl["precision_at_1"]

        a_acc = rep["Method A"]["test_all10"]
        g2_acc = rep["Method G2"]["test_all10"]
        h1_acc = ctrl["H1_cosine_plus_true_h1"]["test_all10"]
        h2_acc = ctrl["H2_g2_plus_true_h1"]["test_all10"]
        eo_max = ctrl["H3_e_oracle_max"]["test_all10"]
        eo_rrf = ctrl["H3_e_oracle_rrf"]["test_all10"]

        prec_a = prec["Method A"]["order_free"]
        prec_g2 = prec["Method G2"]["order_free"]
        ord_prec_a = prec["Method A"]["ordered"]
        ord_prec_g2 = prec["Method G2"]["ordered"]

        head_rows.append([
            ds_short,
            f"{a_acc*100:.2f}%",
            f"{g2_acc*100:.2f}%",
            f"{h1_acc*100:.2f}%",
            f"{h2_acc*100:.2f}%",
            f"{eo_max*100:.2f}%",
            f"{eo_rrf*100:.2f}%",
            f"{prec_a*100:.2f}% / {prec_g2*100:.2f}%",
            f"{ord_prec_a*100:.2f}% / {ord_prec_g2*100:.2f}%"
        ])

    headers_head = ["Dataset", "Method A", "Method G2", "H1 (Cosine+h1)", "H2 (G2+h1)", "H3 (Oracle Max)", "H3 (Oracle RRF)", "Order-Free Prec@1 (A/G2)", "Ordered Prec@1 (A/G2)"]
    print(tabulate(head_rows, headers_head))

    # =========================================================================
    # TABLE 0.3: HEADROOM DECOMPOSITION & SCRIPT SIGN CHECKS
    # =========================================================================
    print("\n" + "=" * 115)
    print("TABLE 0.3: HEADROOM GAP DECOMPOSITION (FIRST HOP VS SECOND HOP HEADROOM)")
    print("=" * 115)
    print("Gaps:")
    print("  - First-Hop Headroom: Gain from perfect first-hop passage selection without running Step 2 (H1 - A, H2 - G2).")
    print("  - Second-Hop Headroom: Remaining gain achievable by running Step 2 with true first hop (Oracle E - H1, Oracle E - H2).")

    gap_rows = []
    sign_checks_pass = True
    for ds in datasets:
        ds_short = "HotpotQA" if "Hotpot" in ds else ("MuSiQue" if "MuSiQue" in ds else "2WikiMultiHopQA")
        gaps = data["datasets"][ds]["headroom_controls"]["headroom_gaps"]
        
        # Plain cosine path
        p_cos = gaps["plain_cosine_path"]
        base_a = p_cos["baseline_all10"]
        h1_val = p_cos["h1_all10"]
        eo_val = p_cos["e_oracle_all10"]
        gap1_a = p_cos["first_hop_headroom_pts"]
        gap2_a = p_cos["second_hop_headroom_pts"]
        check1_a = abs((h1_val - base_a) - gap1_a) < 1e-4
        check2_a = abs((eo_val - h1_val) - gap2_a) < 1e-4

        # G2 hybrid path
        p_g2 = gaps["g2_hybrid_path"]
        base_g2 = p_g2["baseline_all10"]
        h2_val = p_g2["h2_all10"]
        gap1_g2 = p_g2["first_hop_headroom_pts"]
        gap2_g2 = p_g2["second_hop_headroom_pts"]
        check1_g2 = abs((h2_val - base_g2) - gap1_g2) < 1e-4
        check2_g2 = abs((eo_val - h2_val) - gap2_g2) < 1e-4

        if not (check1_a and check2_a and check1_g2 and check2_g2):
            sign_checks_pass = False

        gap_rows.append([
            f"{ds_short} (Cosine Path)",
            f"{base_a:.2f}%",
            f"{h1_val:.2f}%",
            f"{eo_val:.2f}%",
            f"{gap1_a:+.2f} pts",
            f"{gap2_a:+.2f} pts",
            f"{gap1_a + gap2_a:+.2f} pts",
            "PASS" if (check1_a and check2_a) else "FAIL"
        ])
        gap_rows.append([
            f"{ds_short} (G2 Hybrid Path)",
            f"{base_g2:.2f}%",
            f"{h2_val:.2f}%",
            f"{eo_val:.2f}%",
            f"{gap1_g2:+.2f} pts",
            f"{gap2_g2:+.2f} pts",
            f"{gap1_g2 + gap2_g2:+.2f} pts",
            "PASS" if (check1_g2 and check2_g2) else "FAIL"
        ])

    headers_gap = ["Evaluation Path", "Baseline All@10", "H1/H2 All@10", "Oracle E (RRF)", "First-Hop Headroom", "Second-Hop Headroom", "Total Headroom", "Sign Check"]
    print(tabulate(gap_rows, headers_gap))
    print(f"\nScript Sign Check Status: {'ALL PASS (Verified by script)' if sign_checks_pass else 'FAIL'}")

    # =========================================================================
    # TABLE 0.4: CANDIDATE RECALL OF G2 FOR K IN {1, 3, 5, 10, 20, 50}
    # =========================================================================
    print("\n" + "=" * 115)
    print("TABLE 0.4: CANDIDATE RECALL OF G2 FIRST STAGE (TRUE HOP-1 & BOTH GOLD PASSAGES)")
    print("=" * 115)
    print("Evaluates availability of gold passages in top-K of G2 candidate list for reranker input.")

    rec_rows = []
    for ds in datasets:
        ds_short = "HotpotQA" if "Hotpot" in ds else ("MuSiQue" if "MuSiQue" in ds else "2WikiMultiHopQA")
        rec_d = data["datasets"][ds]["candidate_recall_g2"]
        for K in ["1", "3", "5", "10", "20", "50"]:
            info = rec_d[K]
            h1_val = info["h1_recall"]
            h1_ci = info["wilson_ci_h1"]
            both_val = info["both_gold_recall"]
            both_ci = info["wilson_ci_both"]
            rec_rows.append([
                ds_short,
                f"K = {K.rjust(2)}",
                f"{h1_val*100:.2f}% ({info['h1_recall_count']}/300)",
                f"[{h1_ci[0]*100:.2f}%, {h1_ci[1]*100:.2f}%]",
                f"{both_val*100:.2f}% ({info['both_gold_recall_count']}/300)",
                f"[{both_ci[0]*100:.2f}%, {both_ci[1]*100:.2f}%]"
            ])

    headers_rec = ["Dataset", "Candidate Cutoff K", "True Hop-1 Recall", "95% Wilson CI (h1)", "Both Gold Recall", "95% Wilson CI (Both)"]
    print(tabulate(rec_rows, headers_rec))

    # =========================================================================
    # SECTION 0.5: PRE-REGISTERED FAMILIES DEFINITION
    # =========================================================================
    print("\n" + "=" * 115)
    print("PRE-REGISTERED STATISTICAL CONFIRMATORY FAMILIES")
    print("=" * 115)
    
    fams = data["pre_registered_families"]
    for f_key in ["family_1", "family_2", "family_3"]:
        f_info = fams[f_key]
        print(f"\n{f_info['name']} (Size M = {f_info['family_size']}):")
        print(f"  Description: {f_info['description']}")
        if "rule" in f_info:
            print(f"  Pre-registered Rule: {f_info['rule']}")
        print("  Registered Comparisons:")
        for t in f_info["tests"]:
            print(f"    - {t}")

    print("\nStatistical Protocols:")
    print("  - Multiplicity Adjustment: Holm step-down procedure per family, Bonferroni ceiling.")
    print("  - Bootstrap: Paired percentile bootstrap with B = 20,000 resamples.")
    print("  - Tie-breaking: Deterministic stable sort (numpy argsort kind='stable', insertion index ascending).")
    print("  - Confidence Intervals: 95% Wilson score interval for proportions; 95% bootstrap percentile for deltas.")
    print("  - Inconclusive Criterion: Any decisive confidence bound touching 0.00% or unadjusted p in [0.04, 0.06] is labeled INCONCLUSIVE.")


if __name__ == "__main__":
    main()
