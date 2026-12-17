"""
scripts/generate_static_snapshot.py
Generates results/benchmark_snapshot.html:
A 100% self-contained offline HTML snapshot of benchmark results, formulas, and verdicts.
STRICT RULE: ZERO external URLs (no http://, https://, external CDNs, fonts, or tracking scripts).
"""

import json
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.benchmark_api import (
    get_summary_table,
    get_benchmark_claims,
    get_benchmark_families,
    get_calibration_results,
    get_overview_summary
)


def html_escape(text: str) -> str:
    if text is None:
        return ""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def generate_snapshot():
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "benchmark_snapshot.html"

    summary_data = get_summary_table()
    claims_data = get_benchmark_claims()
    families_data = get_benchmark_families()
    overview_data = get_overview_summary()
    calibration_data = get_calibration_results()

    # Pre-render Claims Rows
    claims_rows_html = []
    for claim in claims_data.get("claims", []):
        c_id = html_escape(claim.get("id", ""))
        title = html_escape(claim.get("title", ""))
        verdict = claim.get("verdict", "INCONCLUSIVE")
        badge_class = "badge-supported" if verdict == "SUPPORTED" else ("badge-rejected" if verdict == "REJECTED" else "badge-inconclusive")
        criteria = html_escape(claim.get("criteria_summary", ""))
        
        # Per dataset stats
        datasets_html = []
        for stats in claim.get("per_dataset_stats", []):
            ds = html_escape(stats.get("dataset", ""))
            mean_diff = stats.get("mean_diff", 0.0)
            ci_low = stats.get("ci_low", 0.0)
            ci_high = stats.get("ci_high", 0.0)
            p_val = stats.get("raw_p", 1.0)
            holm_p = stats.get("holm_p", 1.0)
            bonf_p = stats.get("bonferroni_p", 1.0)
            borderline = stats.get("is_borderline", False)
            
            datasets_html.append(f"""
                <div class="stat-pill">
                    <span class="stat-label">{ds}</span>: 
                    <span class="stat-val">{'+' if mean_diff >= 0 else ''}{mean_diff:.2f} pt</span>
                    <span class="stat-ci">[{ci_low:.2f}, {ci_high:.2f}]</span>
                    <span class="stat-p">raw p={p_val:.4f} (Holm p={holm_p:.4f}, Bonf p={bonf_p:.4f})</span>
                    {'<span class="stat-borderline">[BORDERLINE: Bonferroni p &gt; 0.05]</span>' if borderline else ''}
                </div>
            """)

        claims_rows_html.append(f"""
            <tr class="claim-row">
                <td class="cell-id"><strong>{c_id}</strong></td>
                <td class="cell-statement">
                    <div><strong>{title}</strong></div>
                    <div class="sub-rule"><strong>Criteria:</strong> {criteria}</div>
                    <div class="dataset-stats-list">{''.join(datasets_html)}</div>
                </td>
                <td class="cell-verdict"><span class="badge {badge_class}">{html_escape(verdict)}</span></td>
            </tr>
        """)

    # Pre-render Summary Table Rows
    summary_rows_html = []
    for row in summary_data.get("rows", []):
        ds = html_escape(row.get("dataset", ""))
        method = html_escape(row.get("method", ""))
        role = html_escape(row.get("role", ""))
        all10 = row.get("test_all10", 0.0)
        ci = row.get("wilson_ci", [0.0, 0.0])
        diff_base = row.get("diff_vs_baseline", 0.0)
        lat = row.get("live_latency_ms", 0.0)

        delta_str = f"{'+' if diff_base >= 0 else ''}{diff_base:.2f} pt" if diff_base != 0.0 else "-"
        summary_rows_html.append(f"""
            <tr>
                <td><strong>{ds}</strong></td>
                <td>{method} <span class="role-tag">{role}</span></td>
                <td class="mono font-bold">{all10:.2f}%</td>
                <td class="mono font-muted">[{ci[0]:.2f}, {ci[1]:.2f}]</td>
                <td class="mono {'text-pos' if diff_base > 0 else ('text-neg' if diff_base < 0 else '')}">{delta_str}</td>
                <td class="mono font-muted">{f'{lat:.1f} ms' if lat > 0 else 'N/A'}</td>
            </tr>
        """)

    # Pre-render Families
    families_rows = []
    for fam in families_data.get("families", []):
        fid = html_escape(fam.get("family_id", ""))
        fname = html_escape(fam.get("name", ""))
        study = html_escape(fam.get("study", ""))
        m_size = fam.get("size", 0)
        scope = html_escape(fam.get("scope", ""))
        src = html_escape(fam.get("source_file", ""))
        families_rows.append(f"""
            <tr>
                <td class="mono font-bold">{fid}</td>
                <td><strong>{fname}</strong><div class="font-muted" style="font-size:11px;">{study}</div></td>
                <td class="mono font-bold text-center" style="color:var(--blue-light);">{m_size}</td>
                <td>{scope}</td>
                <td class="mono font-muted" style="font-size:11px;">{src}</td>
            </tr>
        """)

    families_html = [f"""
        <div class="table-wrap">
            <table>
                <thead>
                    <tr>
                        <th style="width: 110px;">Family ID</th>
                        <th>Name &amp; Study</th>
                        <th style="width: 80px;" class="text-center">Tests (M)</th>
                        <th>Registered Scope</th>
                        <th>Artifact Provenance</th>
                    </tr>
                </thead>
                <tbody>{''.join(families_rows)}</tbody>
            </table>
        </div>
    """]

    # Embedded JSON data block
    reference_blob = {
        "summary": summary_data,
        "claims": claims_data,
        "families": families_data,
        "overview": overview_data,
        "calibration": calibration_data
    }
    reference_json_str = json.dumps(reference_blob, indent=2).replace("</script>", "<\\/script>")

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Modern Hopfield Multi-Hop QA Benchmark: Static Snapshot</title>
    <style>
        :root {{
            --bg: #0f172a;
            --surface: #1e293b;
            --surface-card: #182234;
            --border: #334155;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --blue: #3b82f6;
            --blue-light: #60a5fa;
            --emerald: #10b981;
            --rose: #f43f5e;
            --amber: #f59e0b;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            background-color: var(--bg);
            color: var(--text-main);
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            line-height: 1.6;
            padding: 24px;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        header {{
            border-bottom: 1px solid var(--border);
            padding-bottom: 20px;
            margin-bottom: 28px;
        }}
        .header-tag {{
            display: inline-block;
            font-family: monospace;
            font-size: 11px;
            text-transform: uppercase;
            font-weight: bold;
            color: var(--blue-light);
            background: rgba(59, 130, 246, 0.15);
            padding: 4px 8px;
            border-radius: 4px;
            margin-bottom: 8px;
        }}
        h1 {{ font-size: 26px; font-weight: 800; color: #fff; margin-bottom: 6px; }}
        .header-meta {{ font-size: 13px; color: var(--text-muted); }}
        .provenance-bar {{
            background: rgba(30, 41, 59, 0.8);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 12px 16px;
            margin-bottom: 24px;
            font-family: monospace;
            font-size: 12px;
            color: var(--text-muted);
            display: flex;
            flex-wrap: wrap;
            gap: 16px;
            justify-content: space-between;
        }}
        .section-card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 28px;
        }}
        .section-header {{
            border-bottom: 1px solid var(--border);
            padding-bottom: 14px;
            margin-bottom: 18px;
        }}
        .section-title {{ font-size: 18px; font-weight: 700; color: #fff; }}
        .section-sub {{ font-size: 13px; color: var(--text-muted); margin-top: 4px; }}
        
        .pipeline-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 16px;
            margin-bottom: 20px;
        }}
        .stage-box {{
            background: var(--surface-card);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 16px;
        }}
        .stage-num {{ font-size: 10px; font-weight: bold; text-transform: uppercase; color: var(--blue-light); }}
        .stage-name {{ font-size: 14px; font-weight: bold; margin: 4px 0 8px 0; }}
        .stage-desc {{ font-size: 12px; color: var(--text-muted); }}
        .formula-box {{
            background: #090d16;
            border-left: 3px solid var(--blue);
            padding: 10px 14px;
            font-family: monospace;
            font-size: 13px;
            margin-top: 8px;
            border-radius: 0 4px 4px 0;
            color: #93c5fd;
        }}

        .table-wrap {{ overflow-x: auto; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
            text-align: left;
        }}
        th {{
            background: rgba(15, 23, 42, 0.6);
            padding: 10px 12px;
            color: var(--text-muted);
            font-weight: 600;
            border-bottom: 1px solid var(--border);
        }}
        td {{
            padding: 10px 12px;
            border-bottom: 1px solid rgba(51, 65, 85, 0.4);
        }}
        tr:hover td {{ background: rgba(51, 65, 85, 0.2); }}
        
        .mono {{ font-family: monospace; }}
        .font-bold {{ font-weight: 700; }}
        .font-muted {{ color: var(--text-muted); }}
        .text-pos {{ color: var(--emerald); }}
        .text-neg {{ color: var(--rose); }}
        
        .badge {{
            display: inline-block;
            padding: 3px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: bold;
            font-family: monospace;
        }}
        .badge-supported {{ background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }}
        .badge-rejected {{ background: rgba(244, 63, 94, 0.2); color: #fb7185; border: 1px solid rgba(244, 63, 94, 0.4); }}
        .badge-inconclusive {{ background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }}
        .badge-sig {{ background: rgba(16, 185, 129, 0.2); color: #34d399; }}
        .badge-insig {{ background: rgba(148, 163, 184, 0.2); color: #94a3b8; }}
        
        .role-tag {{
            font-size: 10px;
            background: rgba(148, 163, 184, 0.15);
            padding: 2px 6px;
            border-radius: 3px;
            color: var(--text-muted);
            margin-left: 4px;
        }}
        .sub-rule {{ font-size: 11px; color: var(--text-muted); margin-top: 4px; }}
        .dataset-stats-list {{ display: flex; flex-direction: column; gap: 4px; margin-top: 6px; }}
        .stat-pill {{ font-family: monospace; font-size: 11px; }}
        .stat-label {{ font-weight: bold; color: var(--blue-light); }}
        .stat-val {{ font-weight: bold; color: #fff; }}
        .stat-ci {{ color: var(--text-muted); }}
        .stat-p {{ color: #cbd5e1; }}
        .stat-borderline {{ color: var(--amber); font-weight: bold; margin-left: 4px; }}

        .family-card {{
            background: var(--surface-card);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 16px;
            margin-top: 16px;
        }}
        .family-header {{ margin-bottom: 12px; }}
        .family-header h3 {{ font-size: 15px; font-weight: bold; color: #fff; display: flex; align-items: center; justify-content: space-between; }}
        .family-header p {{ font-size: 12px; color: var(--text-muted); margin-top: 2px; }}
        .tag {{ font-family: monospace; font-size: 11px; font-weight: normal; color: var(--blue-light); }}
        
        footer {{
            border-top: 1px solid var(--border);
            padding-top: 16px;
            font-size: 12px;
            color: var(--text-muted);
            text-align: center;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <span class="header-tag">Self-Contained Offline Verification Artifact</span>
            <h1>Modern Hopfield Multi-Hop Retrieval Benchmark</h1>
            <p class="header-meta">Pre-registered hypothesis testing, cross-encoder first-hop reranking, and formal claims analysis across HotpotQA, MuSiQue, and 2WikiMultiHopQA.</p>
        </header>

        <div class="provenance-bar">
            <span><strong>Source:</strong> results/reranked_phase3_results.json</span>
            <span><strong>N (Test):</strong> 300 queries / dataset</span>
            <span><strong>N (Dev):</strong> 200 queries / dataset</span>
            <span><strong>Pre-registration:</strong> Locked before test eval</span>
            <span><strong>Offline Integrity:</strong> ZERO external URLs</span>
        </div>

        <!-- Section 1: Evaluated Retrieval Pipeline -->
        <div class="section-card">
            <div class="section-header">
                <div class="section-title">Evaluated Multi-Hop Retrieval Pipeline</div>
                <div class="section-sub">Standard dense/hybrid first-hop vs. Cross-encoder neural reranked anchor selection and query reformulation.</div>
            </div>

            <div class="pipeline-grid">
                <div class="stage-box">
                    <span class="stage-num">Stage 1</span>
                    <div class="stage-name">Hybrid Candidate Pool</div>
                    <div class="stage-desc">Retrieve top-K candidates via reciprocal rank fusion of dense cosine similarity and BM25 lexical search.</div>
                    <div class="formula-box">RRF(cos, bm25, k=60)</div>
                </div>
                <div class="stage-box">
                    <span class="stage-num">Stage 2</span>
                    <div class="stage-name">Neural First-Hop Rerank</div>
                    <div class="stage-desc">CrossEncoder scores top-K pairs (q, d_i); pick highest-scoring candidate as anchor passage p_1.</div>
                    <div class="formula-box">p_1 = argmax_d CrossEncoder(q, d)</div>
                </div>
                <div class="stage-box">
                    <span class="stage-num">Stage 3</span>
                    <div class="stage-name">Second-Hop Reformulation</div>
                    <div class="stage-desc">Encode expanded query with anchor passage text appended; retrieve second hop with p_1 masked.</div>
                    <div class="formula-box">q_2 = encode(q + " " + text(p_1))</div>
                </div>
                <div class="stage-box">
                    <span class="stage-num">Stage 4</span>
                    <div class="stage-name">Final Reciprocal Rank Fusion</div>
                    <div class="stage-desc">Fuse Stage 1 list and Stage 2 list to produce the final top-10 retrieved document ranking.</div>
                    <div class="formula-box">Final = RRF(Step_1, Step_2, k_0=60)</div>
                </div>
            </div>
        </div>

        <!-- Section 2: Formal Pre-Registered Claims Verdicts -->
        <div class="section-card">
            <div class="section-header">
                <div class="section-title">Pre-Registered Claims &amp; Formal Verdicts</div>
                <div class="section-sub">Strict decision rules applied to paired bootstrap CIs (B=20,000 resamples) and Holm-Bonferroni corrections.</div>
            </div>

            <div class="table-wrap">
                <table>
                    <thead>
                        <tr>
                            <th style="width: 100px;">Claim</th>
                            <th>Hypothesis, Decision Rule &amp; Empirical Statistics</th>
                            <th style="width: 130px;">Formal Verdict</th>
                        </tr>
                    </thead>
                    <tbody>
                        {''.join(claims_rows_html)}
                    </tbody>
                </table>
            </div>
        </div>

        <!-- Section 3: Summary Table -->
        <div class="section-card">
            <div class="section-header">
                <div class="section-title">Benchmark Finalists Summary Table</div>
                <div class="section-sub">Test All@10 retrieval accuracy with 95% Wilson confidence intervals across all three benchmark datasets.</div>
            </div>

            <div class="table-wrap">
                <table>
                    <thead>
                        <tr>
                            <th>Dataset</th>
                            <th>Pipeline Method</th>
                            <th>Test All@10</th>
                            <th>95% Wilson CI</th>
                            <th>Diff vs. Baseline (G2&rarr;E)</th>
                            <th>Live Latency</th>
                        </tr>
                    </thead>
                    <tbody>
                        {''.join(summary_rows_html)}
                    </tbody>
                </table>
            </div>
        </div>

        <!-- Section 4: Registered Multi-Comparison Families -->
        <div class="section-card">
            <div class="section-header">
                <div class="section-title">Registered Comparison Families (Holm-Bonferroni FWER Control)</div>
                <div class="section-sub">Each family controls Family-Wise Error Rate (&alpha;=0.05) over M pre-registered pairwise comparisons.</div>
            </div>

            {''.join(families_html)}
        </div>

        <!-- Section 5: Mathematical Equivalence Note -->
        <div class="section-card">
            <div class="section-header">
                <div class="section-title">Mathematical Note: Continuous Modern Hopfield &amp; Cosine Equivalence</div>
                <div class="section-sub">Analytical proof that single-sentence modern Hopfield energy reduction identically recovers cosine similarity.</div>
            </div>

            <div style="font-size: 13px; color: #cbd5e1; space-y-3;">
                <p><strong>Continuous Modern Hopfield Energy:</strong></p>
                <div class="formula-box">E(xi) = -lse(&beta; X^T xi) + 1/2 xi^T xi + 1/2 &beta;^-1 log(N) + 1/2 M^2</div>
                <p style="margin-top: 10px;"><strong>Proposition 2.1 (Exact Reduction to Standard Cosine):</strong></p>
                <p>When each passage consists of a single vector (m_d = 1) and query/title projection coefficients &eta; = &gamma; = 0 with l_2-normalized embeddings, the Log-Mean-Exp score simplifies identically to:</p>
                <div class="formula-box">score(q, d) = &beta;^-1 log(1/1 exp(&beta; cos(q, x_d))) = cos(q, x_d)</div>
                <p style="margin-top: 8px;">Hence for single-vector passages, Modern Hopfield retrieval is mathematically identical to standard cosine similarity for all &beta; &gt; 0.</p>
            </div>
        </div>

        <!-- Reference JSON Embed -->
        <script id="reference-data" type="application/json">
{reference_json_str}
        </script>

        <footer>
            Modern Hopfield Multi-Hop Retrieval Benchmark &bull; Static Snapshot Generated Offline &bull; Zero External Network Calls
        </footer>
    </div>
</body>
</html>
"""

    out_file.write_text(html_content, encoding="utf-8")
    print(f"Generated static snapshot at: {out_file} ({out_file.stat().st_size} bytes)")


if __name__ == "__main__":
    generate_snapshot()
