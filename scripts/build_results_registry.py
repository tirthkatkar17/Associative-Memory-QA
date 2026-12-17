import os
import sys
import json
import subprocess
from pathlib import Path

def get_git_file_commit(path_str):
    try:
        res = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", path_str],
            capture_output=True, text=True, check=True
        )
        commit = res.stdout.strip()
        if commit:
            return commit
    except Exception:
        pass
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "uncommitted"

def build_registry():
    files_spec = [
        {
            "id": "phase0_replication_results",
            "file_path": "results/phase0_replication_results.json",
            "producing_script": "benchmarks/run_phase0_replication.py",
            "title": "Phase 0 Replication & Baseline Pipeline Gates",
            "category": "replication",
            "datasets": ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"],
            "metric_keys": ["all_in_10", "wilson_ci_low", "gate_passed_all"],
            "description": "Initial replication gate establishing baseline All@10 retrieval rates across methods A, G2, E, E', and G2->E."
        },
        {
            "id": "pre_phase2_results",
            "file_path": "results/pre_phase2_results.json",
            "producing_script": "benchmarks/run_pre_phase2_comprehensive.py",
            "title": "Pre-Phase 2 Comprehensive Evaluation",
            "category": "baselines",
            "datasets": ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"],
            "metric_keys": ["dev_scores", "test_results", "paired_differences"],
            "description": "Cross-dataset evaluations of transformed first-stage and single-vector hybrid pipelines prior to Phase 2."
        },
        {
            "id": "phase2_results",
            "file_path": "results/phase2_results.json",
            "producing_script": "benchmarks/run_phase2_experiments.py",
            "title": "Phase 2 Confirmatory Analysis (Composite & Ablations)",
            "category": "multi_hop",
            "datasets": ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"],
            "metric_keys": ["single_vector_hybrid", "confirmatory_family_analysis", "reigning_strongest_baseline"],
            "description": "Confirmatory analysis of composite retrieval vs title and BM25 ablations under pre-registered multiplicity rules."
        },
        {
            "id": "phase3_results",
            "file_path": "results/phase3_results.json",
            "producing_script": "benchmarks/run_phase3_experiments.py",
            "title": "Phase 3 Confirmatory Multi-Hop Experiments",
            "category": "multi_hop",
            "datasets": ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"],
            "metric_keys": ["confirmatory_family", "fusion_scale_check"],
            "description": "Multi-hop confirmatory evaluation including z-score vs RRF fusion and scale verification."
        },
        {
            "id": "phase3_closeout_results",
            "file_path": "results/phase3_closeout_results.json",
            "producing_script": "benchmarks/run_phase3_closeout.py",
            "title": "Phase 3 Closeout (Family S & Family C Synthesis)",
            "category": "multi_hop",
            "datasets": ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"],
            "metric_keys": ["family_s", "family_c", "flatness_analysis", "latency_live_vs_cached"],
            "description": "Deduplicated Family S (superiority vs G2->E) and Family C (ablation claims) with Holm and Bonferroni p-values."
        },
        {
            "id": "phase4_results",
            "file_path": "results/phase4_results.json",
            "producing_script": "benchmarks/run_phase4_trained_variants.py",
            "title": "Phase 4 Trained Projection Layer Variants (T1-T3)",
            "category": "trained_variants",
            "datasets": ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"],
            "metric_keys": ["confirmatory_family_phase4", "training_details", "hyperparameters"],
            "description": "Multi-seed evaluation of learned projection matrices (T1 query, T2 passage, T3 joint) vs frozen baselines."
        },
        {
            "id": "reranked_phase0_results",
            "file_path": "results/reranked_phase0_results.json",
            "producing_script": "benchmarks/run_reranked_phase0.py",
            "title": "Reranked First-Hop Headroom & Upper Bound Audit (Phase 0)",
            "category": "reranked_first_hop",
            "datasets": ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"],
            "metric_keys": ["headroom_controls", "replication", "candidate_recall_g2"],
            "description": "Headroom analysis (H1-H4) showing oracle first-hop insertion ceilings vs iterative re-encoding."
        },
        {
            "id": "reranked_phase1_results",
            "file_path": "results/reranked_phase1_results.json",
            "producing_script": "benchmarks/run_reranked_phase1.py",
            "title": "Cross-Encoder First-Hop Candidate Reranking (Phase 1)",
            "category": "reranked_first_hop",
            "datasets": ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"],
            "metric_keys": ["family_1_confirmatory_results", "k_sweep", "headroom_controls", "dev_vs_test_gap"],
            "description": "Cross-encoder top-K reranking (R1) vs single-shot (R2) and baseline G2->E, with optimism and question-type breakdowns."
        },
        {
            "id": "reranked_phase2_results",
            "file_path": "results/reranked_phase2_results.json",
            "producing_script": "benchmarks/run_reranked_phase2.py",
            "title": "Soft First-Hop Readout & Controls C1-C4 (Phase 2)",
            "category": "reranked_first_hop",
            "datasets": ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"],
            "metric_keys": ["family_2_confirmatory_results", "test_scores", "paired_differences"],
            "description": "Hopfield continuous softmax readout (R3) over reranked candidates vs hard argmax (C1), uniform mean (C2), and oracle C4."
        },
        {
            "id": "reranked_phase3_results",
            "file_path": "results/reranked_phase3_results.json",
            "producing_script": "benchmarks/run_reranked_phase3.py",
            "title": "Confidence-Gated Iteration R4 & Final Synthesis (Phase 3)",
            "category": "reranked_first_hop",
            "datasets": ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"],
            "metric_keys": ["family_3_confirmatory_results", "auroc", "test_gating_sweep", "mcnemar_small_differences"],
            "description": "Predictive AUROC of first-stage margins, confidence-gated skipping (R4), and final synthesis of all pipeline finalists."
        },
        {
            "id": "multihop_benchmark_results",
            "file_path": "results/multihop_benchmark_results.json",
            "producing_script": "benchmarks/run_multihop_hopfield_benchmark.py",
            "title": "Comprehensive Multi-Hop Benchmark (Fixed Splits)",
            "category": "multi_hop",
            "datasets": ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"],
            "metric_keys": ["test_metrics_summary", "method_h_reconciliation", "comparison_polarization_analysis"],
            "description": "Foundational multi-hop evaluation comparing Hopfield associative memory against BM25, dense cosine, and hybrid."
        },
        {
            "id": "temporal_benchmark_results",
            "file_path": "results/temporal_benchmark_results.json",
            "producing_script": "benchmarks/run_temporal_benchmark.py",
            "title": "Temporal & Regulatory Amendments Benchmark (eCFR)",
            "category": "temporal_legal",
            "datasets": ["eCFR Regulations", "Corporate Policies"],
            "metric_keys": ["summary_metrics", "dev_tuning_results", "selected_dev_config"],
            "description": "Retrieval accuracy over legally amended document corpora at fixed evaluation dates."
        },
        {
            "id": "scaling_sweep_results",
            "file_path": "benchmarks/scaling_sweep_results.json",
            "producing_script": "benchmarks/run_scaling_sweep.py",
            "title": "Corpus Scaling Sweep & 1M Passage Extrapolation",
            "category": "scale_and_latency",
            "datasets": ["SQuAD 10k"],
            "metric_keys": ["empirical_results_10k", "extrapolation_1m"],
            "description": "Empirical latency and memory consumption from 1k to 10k passages with theoretical extrapolation to 1M."
        },
        {
            "id": "scaling_100k_results",
            "file_path": "benchmarks/scaling_100k_results.json",
            "producing_script": "benchmarks/run_100k_scaling.py",
            "title": "100k Passage Empirical Scaling Benchmark",
            "category": "scale_and_latency",
            "datasets": ["Real-world 100k Corpus"],
            "metric_keys": ["backends", "num_corpus", "num_queries"],
            "description": "Wall-clock search latency and memory footprint measured across Exact Flat Cosine, IVF-FAISS, and HNSW."
        },
        {
            "id": "attention_entropy_results",
            "file_path": "benchmarks/attention_entropy_results.json",
            "producing_script": "benchmarks/run_attention_entropy.py",
            "title": "Hopfield Attention Entropy & Temperature Sweep",
            "category": "hopfield_dynamics",
            "datasets": ["BEIR-SciFact", "HotpotQA"],
            "metric_keys": ["beta_metrics"],
            "description": "Quantification of Hopfield attention entropy, participation ratio, and rank sharpness across inverse temperatures beta."
        },
        {
            "id": "drift_analysis_results",
            "file_path": "benchmarks/drift_analysis_results.json",
            "producing_script": "benchmarks/run_drift_analysis.py",
            "title": "Iterative Query State Drift Analysis",
            "category": "hopfield_dynamics",
            "datasets": ["HotpotQA"],
            "metric_keys": ["num_drifting_queries", "pct_drifting_queries", "aggregate_per_iteration_stats"],
            "description": "Tracking query vector displacement and gold recall degradation across repeated Hopfield update iterations."
        },
        {
            "id": "hard_distractor_results",
            "file_path": "benchmarks/hard_distractor_results.json",
            "producing_script": "benchmarks/run_hard_distractor_sweep.py",
            "title": "Hard Lexical Distractor Robustness Sweep",
            "category": "robustness",
            "datasets": ["HotpotQA Hard Distractors"],
            "metric_keys": ["distractor_counts", "backends"],
            "description": "Recall@10 degradation as adversarially injected BM25/dense distractor passages scale from 0 to 50 per query."
        },
        {
            "id": "per_type_corruption_results",
            "file_path": "benchmarks/per_type_corruption_results.json",
            "producing_script": "benchmarks/run_per_type_corruption.py",
            "title": "Fine-Grained Query Noise & Corruption Analysis",
            "category": "robustness",
            "datasets": ["BEIR-SciFact", "BEIR-NFCorpus", "HotpotQA"],
            "metric_keys": ["corruption_types", "rates"],
            "description": "Retrieval resilience across typos, character swaps, word dropouts, and synonym replacements at rates 0.1 to 0.5."
        },
        {
            "id": "extended_dev_grid_results",
            "file_path": "results/extended_dev_grid_results.json",
            "producing_script": "benchmarks/run_extended_dev_grid.py",
            "title": "Extended Hyperparameter Grid & Landscape Flatness",
            "category": "hyperparameters",
            "datasets": ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"],
            "metric_keys": ["datasets"],
            "description": "Full dev grid search across beta, gamma, alpha, and pooling modes, measuring dev landscape flatness."
        },
        {
            "id": "phase1_identity_audit_results",
            "file_path": "results/phase1_identity_audit_results.json",
            "producing_script": "benchmarks/run_phase1_audit.py",
            "title": "Hopfield Mathematical Identity Audit",
            "category": "mathematical_proofs",
            "datasets": ["HotpotQA (Distractor)", "MuSiQue", "2WikiMultiHopQA"],
            "metric_keys": ["datasets", "is_self_test"],
            "description": "Empirical verification that 1-step unnormalized Hopfield energy ordering is strictly identical to cosine ranking."
        }
    ]

    registry = {
        "version": "1.0",
        "description": "Central catalog of all committed benchmark result files, schemas, and metadata.",
        "studies": {}
    }

    for item in files_spec:
        p = Path(item["file_path"])
        found = p.exists()
        git_hash = get_git_file_commit(str(p)) if found else "missing"
        file_size = p.stat().st_size if found else 0
        mtime = os.path.getmtime(p) if found else 0
        top_keys = []
        if found:
            try:
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                top_keys = list(d.keys()) if isinstance(d, dict) else [f"list_{len(d)}"]
            except Exception:
                top_keys = ["error_reading"]

        registry["studies"][item["id"]] = {
            "id": item["id"],
            "title": item["title"],
            "category": item["category"],
            "file_path": item["file_path"],
            "producing_script": item["producing_script"],
            "is_reference": True,
            "status": "found" if found else "missing",
            "git_commit": git_hash,
            "file_size_bytes": file_size,
            "last_modified": mtime,
            "datasets": item["datasets"],
            "metric_keys": item["metric_keys"],
            "top_level_schema_keys": top_keys,
            "description": item["description"],
            "queries_n": 300 if "phase" in item["id"] or "multihop" in item["id"] else None
        }

    out_path = Path("results/registry.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
    print(f"[DONE] Built results/registry.json with {len(registry['studies'])} registered studies.")

if __name__ == "__main__":
    build_registry()
