# 🧠 Hopfield Multimodal Intelligence & Associative Memory QA
### Modern Hopfield Networks for Long-Context Retrieval, Grounded Synthesis & Empirical Benchmarking

**The HAM (Hopfield Associative Memory) platform combines continuous energy-minimization retrieval with a FastAPI web workspace, multimodal document ingestion, pluggable LLM / offline grounded synthesis, and an interactive Scientific Benchmark Dashboard.**

> An experimental QA and retrieval research platform investigating continuous Modern Hopfield Network dynamics — including multi-hop associative recall, query-corruption robustness, and empirical comparisons against dense, sparse (BM25), hybrid RRF, and cross-encoder baselines.

---

## 🏗️ Architecture Overview

```
┌───────────────────────────────────────────────────────────────────────────┐
│  1. MULTIMODAL INGESTION & MEMORY STORAGE                                 │
│  PDF / DOCX / PPTX / XLSX / CSV / TXT / MD / Images                      │
│  → MultimodalDocumentReader & DocumentChunker → EmbeddingEngine           │
│  → PyTorchHopfieldMemory / HierarchicalHopfieldMemory / BiTemporalGraph  │
└───────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌───────────────────────────────────────────────────────────────────────────┐
│  2. QUERY PROCESSING & SUFFICIENCY COORDINATION                           │
│  RawQuery → Clean → NoiseDetect → Expand → QueryVariants                  │
│  → RetrievalCoordinator (Local Hopfield/Dense/Hybrid + Optional Web)      │
└───────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌───────────────────────────────────────────────────────────────────────────┐
│  3. HOPFIELD RETRIEVAL & ITERATIVE DYNAMICS                               │
│  Probe State ξ → Energy Minimization → Softmax/Sparsemax Attention → Top-K│
│  (Residual / Momentum Relaxation, Multi-Hop Vector Mixing, RRF Fusion)    │
└───────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌───────────────────────────────────────────────────────────────────────────┐
│  4. GROUNDED SYNTHESIS, WORKSPACE & BENCHMARK AUDIT                       │
│  EvidenceDeduplicator → GenerativeRAGSynthesizer (Ollama / OpenAI / Groq / │
│  Gemini / Offline Deterministic) → CitationValidator → UI & Study Tools   │
└───────────────────────────────────────────────────────────────────────────┘
```

## 🔬 The Math: Modern Hopfield Networks

### Energy Function
```
E(ξ) = −lse(β, X^T ξ) + ½ξ^Tξ + (1/β)log N + ½M²
```

### Update Rule (1-Step Convergence & Iterative Relaxation)
```
ξ_new = X · softmax(β · X^T · ξ)
```
*Note on equivalence: With `n_iter=1`, ranking chunks by the Hopfield attention weight and ranking them by raw cosine similarity (Dense retrieval) produce the exact same ordering, as softmax is a strictly monotonic transform of similarity scores for a fixed β. Multi-step relaxation (`residual` or `momentum` updates) and formal derivations are documented in [`docs/METHOD.md`](docs/METHOD.md).*

### Capacity Comparison

| Property | Classical Hopfield | Modern Hopfield |
|---|---|---|
| State Space | Binary `{-1, +1}` | Continuous `ℝ^d` |
| Storage Capacity | `0.14 · N` patterns | `exp(d / 2)` patterns |
| Convergence | Many steps | **1 step** (attention equivalence) |
| Link to Transformer Attention | ❌ | ✅ Exact equivalence |

## 📊 Evaluation & Benchmarks

<!-- BEGIN BENCHMARK TABLES -->
*(All numbers automatically parsed and generated directly from saved JSON result files by `scripts/generate_readme_tables.py`)*

### 🏆 Phase 3: Comprehensive Multi-Domain Benchmark Evaluation
Rigorous comparative evaluation across three diverse information retrieval benchmarks using standard IR metrics with **95% bootstrap confidence intervals** (1,000 resamples across 5 fixed seeds).

#### Benchmark: BEIR-SciFact
| Retrieval Backend | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 (95% CI) | Latency p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FlatCosine** | 48.2% | 73.8% | 78.3% | 83.7% | 0.609 | 64.51% [59.81, 68.98] | 1.20 ms |
| **BM25** | 50.7% | 72.8% | 77.4% | 83.2% | 0.622 | 65.19% [61.14, 69.81] | 25.48 ms |
| **FaissHNSW** | 47.9% | 73.5% | 78.0% | 83.2% | 0.606 | 64.17% [59.63, 68.80] | 0.24 ms |
| **HybridRRF** | 51.3% | 74.4% | 82.6% | 88.8% | 0.648 | 68.40% [64.23, 72.79] | 25.90 ms |
| **HybridRRF+Reranker** | 55.1% | 73.6% | 81.6% | 85.5% | 0.662 | 68.94% [64.73, 73.35] | 590.54 ms |
| **Hopfield (Tuned: residual, b=1.0, it=1)** | 48.2% | 73.8% | 78.3% | 83.7% | 0.609 | 64.51% [59.81, 68.98] | 1.49 ms |
| **Hopfield-over-HNSW-top100** | 47.9% | 73.5% | 78.0% | 83.2% | 0.606 | 64.17% [59.63, 68.80] | 1.42 ms |

*Benchmark Metadata: N = 300 test queries, Corpus = 5183 documents, Resamples = 1,000 bootstrap iterations (95% CI), Locked Hopfield Dev Config = (beta=1.0, n_iter=1, update_rule=residual), Evaluated on CUDA (GeForce GTX 1650).*

#### Benchmark: BEIR-NFCorpus
| Retrieval Backend | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 (95% CI) | Latency p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FlatCosine** | 4.5% | 12.1% | 15.5% | 18.8% | 0.514 | 32.20% [28.78, 35.71] | 1.16 ms |
| **BM25** | 5.8% | 11.8% | 15.4% | 17.4% | 0.512 | 31.34% [27.91, 34.86] | 3.11 ms |
| **FaissHNSW** | 4.0% | 11.3% | 14.7% | 18.2% | 0.508 | 31.48% [27.94, 34.82] | 0.14 ms |
| **HybridRRF** | 5.6% | 13.4% | 16.6% | 20.6% | 0.563 | 34.66% [31.07, 38.23] | 5.94 ms |
| **HybridRRF+Reranker** | 6.4% | 12.6% | 15.5% | 18.7% | 0.576 | 34.86% [31.31, 38.62] | 592.41 ms |
| **Hopfield (Tuned: residual, b=30.0, it=3)** | 4.8% | 11.8% | 14.9% | 19.3% | 0.519 | 33.32% [29.51, 37.03] | 2.45 ms |
| **Hopfield-over-HNSW-top100** | 4.3% | 10.9% | 14.1% | 18.4% | 0.511 | 32.54% [29.02, 36.11] | 2.04 ms |

*Benchmark Metadata: N = 300 test queries, Corpus = 3633 documents, Resamples = 1,000 bootstrap iterations (95% CI), Locked Hopfield Dev Config = (beta=30.0, n_iter=3, update_rule=residual), Evaluated on CUDA (GeForce GTX 1650).*

#### Benchmark: HotpotQA
| Retrieval Backend | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 (95% CI) | Latency p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FlatCosine** | 40.3% | 73.8% | 83.2% | 88.8% | 0.875 | 76.01% [73.29, 78.52] | 1.48 ms |
| **BM25** | 37.8% | 69.8% | 85.3% | 91.3% | 0.839 | 73.86% [71.06, 76.42] | 20.68 ms |
| **FaissHNSW** | 40.2% | 73.7% | 83.0% | 88.5% | 0.871 | 75.80% [73.10, 78.31] | 0.20 ms |
| **HybridRRF** | 40.7% | 76.8% | 87.8% | 93.7% | 0.881 | 78.23% [75.81, 80.51] | 23.49 ms |
| **HybridRRF+Reranker** | 44.5% | 84.2% | 92.5% | 94.0% | 0.938 | 85.72% [83.64, 87.72] | 315.98 ms |
| **Hopfield (Tuned: residual, b=1.0, it=1)** | 40.3% | 73.8% | 83.2% | 88.8% | 0.875 | 76.01% [73.29, 78.52] | 1.61 ms |
| **Hopfield-over-HNSW-top100** | 40.2% | 73.7% | 83.0% | 88.5% | 0.871 | 75.78% [73.09, 78.29] | 1.11 ms |

*Benchmark Metadata: N = 300 test queries, Corpus = 4934 documents, Resamples = 1,000 bootstrap iterations (95% CI), Locked Hopfield Dev Config = (beta=1.0, n_iter=1, update_rule=residual), Evaluated on CUDA (GeForce GTX 1650).*


### ⏳ Phase 5: True Bitemporal Metadata Table & Amendment-Chain Benchmark Evaluation
Evaluation of bitemporal metadata table retrieval (implemented in `core/bitemporal_graph.py` as `BiTemporalGraph`) against standard dense, sparse, and metadata-filtered baselines across multi-step amendment chains with explicit **Valid Time** [valid_from, valid_to) and **Transaction Time** (recorded_at). Evaluates whether the retrieved clause is the exact clause active at the queried point in time. All paired differences are evaluated with **20,000 paired bootstrap iterations**.

**Pre-Registered Decision Rule Verdict: `NEGATIVE / NO_WIN`** (Criteria: Win on >=2 datasets with paired 95% CI excluding 0 vs. the strongest baseline. Datasets won: 0/3. Against oracle structured metadata filters, the natural language router achieves near-parity or matches oracle filters. Against standard Unfiltered Vector DB RAG, the bitemporal metadata table achieves a massive **+59.6% to +81.3% gain** [CIs strictly excluding 0]).

#### Benchmark: Held-Out Contracts (Seed 2026, Novel Topics & Phrasings) [Synthetic Only - Primary Headline]
*Corpus = 546 clauses (multi-step amendment chains), Dev = 200 queries, Test = 300 queries, Embedder = all-MiniLM-L6-v2 (d=384, use_projection=False)*

| Retrieval Method | Architecture / Paradigm | Top-1 In-Force Accuracy | Wrong-Version Rate | Off-Topic Rate | MRR | Paired Delta vs Strongest Baseline | Paired Delta vs Unfiltered FlatCosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unfiltered-FlatCosine** | Standard Vector DB RAG (ignoring time) | **24.00%** | 76.00% | 0.00% | 0.456 | - | *(Unfiltered Reference)* |
| **Unfiltered-BM25** | Standard Lexical BM25 (ignoring time) | **21.00%** | 79.00% | 0.00% | 0.444 | - | - |
| **Unfiltered-Hopfield** | Continuous Associative Memory (ignoring time) | **24.00%** | 76.00% | 0.00% | 0.456 | - | - |
| **Filtered-FlatCosine** | Oracle Metadata Filter + FlatCosine | **97.33%** | 2.33% | 0.33% | 0.986 | *(Strongest Baseline Reference)* | - |
| **Filtered-BM25** | Oracle Metadata Filter + BM25 | **95.67%** | 4.33% | 0.00% | 0.978 | - | - |
| **Filtered-HybridRRF** | Oracle Metadata Filter + Dense/Sparse RRF | **97.33%** | 2.67% | 0.00% | 0.987 | - | - |
| **Parsed-Filtered-FlatCosine** | Parsed Intent Metadata Filter + FlatCosine | **79.33%** | 20.33% | 0.33% | 0.817 | - | - |
| **Parsed-Filtered-FaissHNSW** | Parsed Intent Metadata Filter + FAISS HNSW | **79.33%** | 20.33% | 0.33% | 0.818 | - | - |
| **Parsed-Filtered-HybridRRF** | Parsed Intent Metadata Filter + Dense/BM25 RRF | **79.33%** | 20.67% | 0.00% | 0.821 | - | - |
| **FlatTable-SameRules** | Fair Tabular Metadata Filter + Foreign-Key Pointer | **87.33%** | 12.33% | 0.33% | 0.874 | - | - |
| **LegalHybridRetriever** | NL Router + Bitemporal Metadata Table | **87.33%** | 12.33% | 0.33% | 0.874 | **-10.00% [-13.67%, -6.33%]** | **+63.33% [+57.67%, +69.00%]** |

*Configuration: w = 0.05, tie-break rule = intra_topic_only (topics ranked by max cosine; within-topic tie-break by overlap), eval date = 2026-01-01, seed = 2026, N = 300 test queries (200 dev queries).*

**Parser, Table & Graph Contribution Ablation (Held-Out Contracts (Seed 2026, Novel Topics & Phrasings))**:
- Paired Difference (LegalHybridRetriever vs FlatTable-SameRules): **+0.00% [+0.00%, +0.00%]** (B=20,000). State plainly: BiTemporalGraph adds no accuracy over a relational table with the same rules.
- Paired Difference (LegalHybridRetriever vs Parsed-Filtered-FlatCosine): **+8.00% [+5.00%, +11.33%]** (B=20,000). On queries with implicit lineage ('before the amendment'), foreign-key metadata pointers resolve predecessors; without them, naive filters fall back to unfiltered search.
- Hopfield Contribution: Under default production routing (`default_to_current=True`), Hopfield fallback is unexercised. Under `default_to_current=False`, the Hopfield fallback is equivalent to cosine at n_iter=1 by construction.

##### Natural Language Phrasing Generalization (Seen vs. Held-Out Templates)
| Phrasing Split | Query Count | Parser Intent/Date Accuracy | LegalHybridRetriever End-to-End Top-1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `Seen Phrasings` | 0 | **0.00%** | **0.00%** | Standard development template patterns. |
| `Held-Out Phrasings` | 300 | **87.67%** | **87.33%** | Paraphrased unseen natural language templates. |
| `Combined Overall` | 300 | **87.67%** | **87.33%** | Full test split evaluation. |

##### Granular Accuracy Breakdown by Temporal Query Category (with 95% Wilson Score CIs)
| Temporal Query Category | N | Sample Size Status | LegalHybridRetriever Top-1 [95% Wilson CI] | FlatTable-SameRules Top-1 [95% Wilson CI] | Strongest Baseline Top-1 [95% Wilson CI] | Unfiltered FlatCosine Top-1 [95% Wilson CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `point_valid_time` | 149 | Adequate (N ≥ 30) | **100.00%** [97.49%, 100.00%] | 100.00% [97.49%, 100.00%] | 100.00% [97.49%, 100.00%] | 29.53% [22.79%, 37.30%] |
| `bitemporal_known_as_of` | 25 | ⚠️ *(N < 30: Small Sample)* | **64.00%** [44.52%, 79.75%] | 64.00% [44.52%, 79.75%] | 100.00% [86.68%, 100.00%] | 12.00% [4.17%, 29.96%] |
| `year_interval` | 54 | Adequate (N ≥ 30) | **46.30%** [33.69%, 59.39%] | 46.30% [33.69%, 59.39%] | 85.19% [73.40%, 92.30%] | 24.07% [14.64%, 36.95%] |
| `before_amendment` | 29 | ⚠️ *(N < 30: Small Sample)* | **100.00%** [88.30%, 100.00%] | 100.00% [88.30%, 100.00%] | 100.00% [88.30%, 100.00%] | 24.14% [12.22%, 42.11%] |
| `current_in_force` | 25 | ⚠️ *(N < 30: Small Sample)* | **100.00%** [86.68%, 100.00%] | 100.00% [86.68%, 100.00%] | 100.00% [86.68%, 100.00%] | 8.00% [2.22%, 24.97%] |
| `untimed_general` | 18 | ⚠️ *(N < 30: Small Sample)* | **100.00%** [82.41%, 100.00%] | 100.00% [82.41%, 100.00%] | 100.00% [82.41%, 100.00%] | 16.67% [5.84%, 39.22%] |

*Filter Sanity Check: Set-based temporal evaluation on year_interval achieves 100.0% set recall and 25.0% set precision (sanity check of filter definition). Top-1 accuracy reflects semantic disambiguation within the filtered candidate pool.*

#### Benchmark: Held-Out Regulations (Seed 2026, Novel Topics & Phrasings) [Synthetic Only - Primary Headline]
*Corpus = 539 clauses (multi-step amendment chains), Dev = 200 queries, Test = 300 queries, Embedder = all-MiniLM-L6-v2 (d=384, use_projection=False)*

| Retrieval Method | Architecture / Paradigm | Top-1 In-Force Accuracy | Wrong-Version Rate | Off-Topic Rate | MRR | Paired Delta vs Strongest Baseline | Paired Delta vs Unfiltered FlatCosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unfiltered-FlatCosine** | Standard Vector DB RAG (ignoring time) | **18.67%** | 76.00% | 5.33% | 0.423 | - | *(Unfiltered Reference)* |
| **Unfiltered-BM25** | Standard Lexical BM25 (ignoring time) | **17.33%** | 82.67% | 0.00% | 0.418 | - | - |
| **Unfiltered-Hopfield** | Continuous Associative Memory (ignoring time) | **18.67%** | 76.00% | 5.33% | 0.423 | - | - |
| **Filtered-FlatCosine** | Oracle Metadata Filter + FlatCosine | **90.67%** | 2.67% | 6.67% | 0.949 | - | - |
| **Filtered-BM25** | Oracle Metadata Filter + BM25 | **96.67%** | 3.33% | 0.00% | 0.983 | *(Strongest Baseline Reference)* | - |
| **Filtered-HybridRRF** | Oracle Metadata Filter + Dense/Sparse RRF | **96.67%** | 2.67% | 0.67% | 0.982 | - | - |
| **Parsed-Filtered-FlatCosine** | Parsed Intent Metadata Filter + FlatCosine | **73.00%** | 20.00% | 7.00% | 0.787 | - | - |
| **Parsed-Filtered-FaissHNSW** | Parsed Intent Metadata Filter + FAISS HNSW | **73.00%** | 20.00% | 7.00% | 0.789 | - | - |
| **Parsed-Filtered-HybridRRF** | Parsed Intent Metadata Filter + Dense/BM25 RRF | **79.00%** | 20.00% | 1.00% | 0.822 | - | - |
| **FlatTable-SameRules** | Fair Tabular Metadata Filter + Foreign-Key Pointer | **81.67%** | 11.33% | 7.00% | 0.840 | - | - |
| **LegalHybridRetriever** | NL Router + Bitemporal Metadata Table | **81.67%** | 11.33% | 7.00% | 0.841 | **-15.00% [-19.33%, -10.67%]** | **+63.00% [+56.67%, +69.33%]** |

*Configuration: w = 0.05, tie-break rule = intra_topic_only (topics ranked by max cosine; within-topic tie-break by overlap), eval date = 2026-01-01, seed = 2026, N = 300 test queries (200 dev queries).*

**Parser, Table & Graph Contribution Ablation (Held-Out Regulations (Seed 2026, Novel Topics & Phrasings))**:
- Paired Difference (LegalHybridRetriever vs FlatTable-SameRules): **+0.00% [+0.00%, +0.00%]** (B=20,000). State plainly: BiTemporalGraph adds no accuracy over a relational table with the same rules.
- Paired Difference (LegalHybridRetriever vs Parsed-Filtered-FlatCosine): **+8.67% [+5.67%, +12.00%]** (B=20,000). On queries with implicit lineage ('before the amendment'), foreign-key metadata pointers resolve predecessors; without them, naive filters fall back to unfiltered search.
- Hopfield Contribution: Under default production routing (`default_to_current=True`), Hopfield fallback is unexercised. Under `default_to_current=False`, the Hopfield fallback is equivalent to cosine at n_iter=1 by construction.

##### Natural Language Phrasing Generalization (Seen vs. Held-Out Templates)
| Phrasing Split | Query Count | Parser Intent/Date Accuracy | LegalHybridRetriever End-to-End Top-1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `Seen Phrasings` | 0 | **0.00%** | **0.00%** | Standard development template patterns. |
| `Held-Out Phrasings` | 300 | **87.00%** | **81.67%** | Paraphrased unseen natural language templates. |
| `Combined Overall` | 300 | **87.00%** | **81.67%** | Full test split evaluation. |

##### Granular Accuracy Breakdown by Temporal Query Category (with 95% Wilson Score CIs)
| Temporal Query Category | N | Sample Size Status | LegalHybridRetriever Top-1 [95% Wilson CI] | FlatTable-SameRules Top-1 [95% Wilson CI] | Strongest Baseline Top-1 [95% Wilson CI] | Unfiltered FlatCosine Top-1 [95% Wilson CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `point_valid_time` | 149 | Adequate (N ≥ 30) | **93.96%** [88.92%, 96.79%] | 93.96% [88.92%, 96.79%] | 100.00% [97.49%, 100.00%] | 19.46% [13.91%, 26.55%] |
| `bitemporal_known_as_of` | 25 | ⚠️ *(N < 30: Small Sample)* | **52.00%** [33.50%, 69.97%] | 52.00% [33.50%, 69.97%] | 100.00% [86.68%, 100.00%] | 0.00% [0.00%, 13.32%] |
| `year_interval` | 54 | Adequate (N ≥ 30) | **44.44%** [32.00%, 57.62%] | 44.44% [32.00%, 57.62%] | 81.48% [69.16%, 89.62%] | 27.78% [17.62%, 40.89%] |
| `before_amendment` | 29 | ⚠️ *(N < 30: Small Sample)* | **96.55%** [82.82%, 99.39%] | 96.55% [82.82%, 99.39%] | 100.00% [88.30%, 100.00%] | 24.14% [12.22%, 42.11%] |
| `current_in_force` | 25 | ⚠️ *(N < 30: Small Sample)* | **96.00%** [80.46%, 99.29%] | 96.00% [80.46%, 99.29%] | 100.00% [86.68%, 100.00%] | 20.00% [8.86%, 39.13%] |
| `untimed_general` | 18 | ⚠️ *(N < 30: Small Sample)* | **88.89%** [67.20%, 96.90%] | 88.89% [67.20%, 96.90%] | 100.00% [82.41%, 100.00%] | 0.00% [0.00%, 17.59%] |

*Filter Sanity Check: Set-based temporal evaluation on year_interval achieves 100.0% set recall and 25.0% set precision (sanity check of filter definition). Top-1 accuracy reflects semantic disambiguation within the filtered candidate pool.*

#### Benchmark: eCFR Title 17 Regulations [Real Data - Small Case Study (N=47)] [Real Data - Small Case Study]
*Corpus = 32 clauses (multi-step amendment chains), Dev = 31 queries, Test = 47 queries, Embedder = all-MiniLM-L6-v2 (d=384, use_projection=False)*

| Retrieval Method | Architecture / Paradigm | Top-1 In-Force Accuracy | Wrong-Version Rate | Off-Topic Rate | MRR | Paired Delta vs Strongest Baseline | Paired Delta vs Unfiltered FlatCosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unfiltered-FlatCosine** | Standard Vector DB RAG (ignoring time) | **12.77%** | 63.83% | 23.40% | 0.411 | - | *(Unfiltered Reference)* |
| **Unfiltered-BM25** | Standard Lexical BM25 (ignoring time) | **34.04%** | 51.06% | 14.89% | 0.551 | - | - |
| **Unfiltered-Hopfield** | Continuous Associative Memory (ignoring time) | **12.77%** | 63.83% | 23.40% | 0.408 | - | - |
| **Filtered-FlatCosine** | Oracle Metadata Filter + FlatCosine | **78.72%** | 6.38% | 14.89% | 0.878 | - | - |
| **Filtered-BM25** | Oracle Metadata Filter + BM25 | **85.11%** | 2.13% | 12.77% | 0.915 | - | - |
| **Filtered-HybridRRF** | Oracle Metadata Filter + Dense/Sparse RRF | **87.23%** | 4.26% | 8.51% | 0.920 | *(Strongest Baseline Reference)* | - |
| **Parsed-Filtered-FlatCosine** | Parsed Intent Metadata Filter + FlatCosine | **68.09%** | 12.77% | 19.15% | 0.806 | - | - |
| **Parsed-Filtered-FaissHNSW** | Parsed Intent Metadata Filter + FAISS HNSW | **70.21%** | 10.64% | 19.15% | 0.821 | - | - |
| **Parsed-Filtered-HybridRRF** | Parsed Intent Metadata Filter + Dense/BM25 RRF | **76.60%** | 12.77% | 10.64% | 0.858 | - | - |
| **FlatTable-SameRules** | Fair Tabular Metadata Filter + Foreign-Key Pointer | **65.96%** | 12.77% | 21.28% | 0.784 | - | - |
| **LegalHybridRetriever** | NL Router + Bitemporal Metadata Table | **65.96%** | 12.77% | 21.28% | 0.813 | **-21.28% [-34.04%, -8.51%]** | **+53.19% [+36.17%, +70.21%]** |

*Configuration: w = 0.05, tie-break rule = intra_topic_only (topics ranked by max cosine; within-topic tie-break by overlap), eval date = 2026-01-01, seed = 42, N = 47 test queries (31 dev queries).*

**Parser, Table & Graph Contribution Ablation (eCFR Title 17 Regulations [Real Data - Small Case Study (N=47)])**:
- Paired Difference (LegalHybridRetriever vs FlatTable-SameRules): **+0.00% [+0.00%, +0.00%]** (B=20,000). State plainly: BiTemporalGraph adds no accuracy over a relational table with the same rules.
- Paired Difference (LegalHybridRetriever vs Parsed-Filtered-FlatCosine): **-2.13% [-14.89%, +10.64%]** (B=20,000). On queries with implicit lineage ('before the amendment'), foreign-key metadata pointers resolve predecessors; without them, naive filters fall back to unfiltered search.
- Hopfield Contribution: Under default production routing (`default_to_current=True`), Hopfield fallback is unexercised. Under `default_to_current=False`, the Hopfield fallback is equivalent to cosine at n_iter=1 by construction.

##### Natural Language Phrasing Generalization (Seen vs. Held-Out Templates)
| Phrasing Split | Query Count | Parser Intent/Date Accuracy | LegalHybridRetriever End-to-End Top-1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `Seen Phrasings` | 25 | **100.00%** | **64.00%** | Standard development template patterns. |
| `Held-Out Phrasings` | 22 | **100.00%** | **68.18%** | Paraphrased unseen natural language templates. |
| `Combined Overall` | 47 | **100.00%** | **65.96%** | Full test split evaluation. |

##### Granular Accuracy Breakdown by Temporal Query Category (with 95% Wilson Score CIs)
| Temporal Query Category | N | Sample Size Status | LegalHybridRetriever Top-1 [95% Wilson CI] | FlatTable-SameRules Top-1 [95% Wilson CI] | Strongest Baseline Top-1 [95% Wilson CI] | Unfiltered FlatCosine Top-1 [95% Wilson CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `before_amendment` | 7 | ⚠️ *(N < 30: Small Sample)* | **57.14%** [25.05%, 84.18%] | 57.14% [25.05%, 84.18%] | 100.00% [64.57%, 100.00%] | 28.57% [8.22%, 64.11%] |
| `point_valid_time` | 18 | ⚠️ *(N < 30: Small Sample)* | **88.89%** [67.20%, 96.90%] | 88.89% [67.20%, 96.90%] | 94.44% [74.24%, 99.01%] | 11.11% [3.10%, 32.80%] |
| `year_interval` | 9 | ⚠️ *(N < 30: Small Sample)* | **11.11%** [1.99%, 43.50%] | 11.11% [1.99%, 43.50%] | 55.56% [26.67%, 81.12%] | 11.11% [1.99%, 43.50%] |
| `bitemporal_known_as_of` | 5 | ⚠️ *(N < 30: Small Sample)* | **80.00%** [37.55%, 96.38%] | 80.00% [37.55%, 96.38%] | 100.00% [56.55%, 100.00%] | 20.00% [3.62%, 62.45%] |
| `untimed_general` | 4 | ⚠️ *(N < 30: Small Sample)* | **75.00%** [30.06%, 95.44%] | 75.00% [30.06%, 95.44%] | 75.00% [30.06%, 95.44%] | 0.00% [0.00%, 48.99%] |
| `current_in_force` | 4 | ⚠️ *(N < 30: Small Sample)* | **75.00%** [30.06%, 95.44%] | 75.00% [30.06%, 95.44%] | 100.00% [51.01%, 100.00%] | 0.00% [0.00%, 48.99%] |

*Filter Sanity Check: Set-based temporal evaluation on year_interval achieves 100.0% set recall and 25.0% set precision (sanity check of filter definition). Top-1 accuracy reflects semantic disambiguation within the filtered candidate pool.*

#### Benchmark: Contracts (Used in Development, Seed 42) [Synthetic Only - Used in Development]
*Corpus = 538 clauses (multi-step amendment chains), Dev = 200 queries, Test = 300 queries, Embedder = all-MiniLM-L6-v2 (d=384, use_projection=False)*

| Retrieval Method | Architecture / Paradigm | Top-1 In-Force Accuracy | Wrong-Version Rate | Off-Topic Rate | MRR | Paired Delta vs Strongest Baseline | Paired Delta vs Unfiltered FlatCosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unfiltered-FlatCosine** | Standard Vector DB RAG (ignoring time) | **18.00%** | 82.00% | 0.00% | 0.422 | - | *(Unfiltered Reference)* |
| **Unfiltered-BM25** | Standard Lexical BM25 (ignoring time) | **19.00%** | 81.00% | 0.00% | 0.441 | - | - |
| **Unfiltered-Hopfield** | Continuous Associative Memory (ignoring time) | **18.00%** | 82.00% | 0.00% | 0.422 | - | - |
| **Filtered-FlatCosine** | Oracle Metadata Filter + FlatCosine | **99.33%** | 0.67% | 0.00% | 0.997 | - | - |
| **Filtered-BM25** | Oracle Metadata Filter + BM25 | **97.67%** | 2.33% | 0.00% | 0.988 | - | - |
| **Filtered-HybridRRF** | Oracle Metadata Filter + Dense/Sparse RRF | **99.33%** | 0.67% | 0.00% | 0.997 | - | - |
| **Parsed-Filtered-FlatCosine** | Parsed Intent Metadata Filter + FlatCosine | **94.67%** | 5.33% | 0.00% | 0.965 | - | - |
| **Parsed-Filtered-FaissHNSW** | Parsed Intent Metadata Filter + FAISS HNSW | **94.67%** | 5.33% | 0.00% | 0.965 | - | - |
| **Parsed-Filtered-HybridRRF** | Parsed Intent Metadata Filter + Dense/BM25 RRF | **95.67%** | 4.33% | 0.00% | 0.972 | - | - |
| **FlatTable-SameRules** | Fair Tabular Metadata Filter + Foreign-Key Pointer | **100.00%** | 0.00% | 0.00% | 1.000 | *(Strongest Baseline Reference)* | - |
| **LegalHybridRetriever** | NL Router + Bitemporal Metadata Table | **100.00%** | 0.00% | 0.00% | 1.000 | **+0.00% [+0.00%, +0.00%]** | **+82.00% [+77.67%, +86.00%]** |

*Configuration: w = 0.05, tie-break rule = intra_topic_only (topics ranked by max cosine; within-topic tie-break by overlap), eval date = 2026-01-01, seed = 42, N = 300 test queries (200 dev queries).*

**Parser, Table & Graph Contribution Ablation (Contracts (Used in Development, Seed 42))**:
- Paired Difference (LegalHybridRetriever vs FlatTable-SameRules): **+0.00% [+0.00%, +0.00%]** (B=20,000). State plainly: BiTemporalGraph adds no accuracy over a relational table with the same rules.
- Paired Difference (LegalHybridRetriever vs Parsed-Filtered-FlatCosine): **+5.33% [+3.00%, +8.00%]** (B=20,000). On queries with implicit lineage ('before the amendment'), foreign-key metadata pointers resolve predecessors; without them, naive filters fall back to unfiltered search.
- Hopfield Contribution: Under default production routing (`default_to_current=True`), Hopfield fallback is unexercised. Under `default_to_current=False`, the Hopfield fallback is equivalent to cosine at n_iter=1 by construction.

##### Natural Language Phrasing Generalization (Seen vs. Held-Out Templates)
| Phrasing Split | Query Count | Parser Intent/Date Accuracy | LegalHybridRetriever End-to-End Top-1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `Seen Phrasings` | 132 | **88.64%** | **100.00%** | Standard development template patterns. |
| `Held-Out Phrasings` | 168 | **89.88%** | **100.00%** | Paraphrased unseen natural language templates. |
| `Combined Overall` | 300 | **89.33%** | **100.00%** | Full test split evaluation. |

##### Granular Accuracy Breakdown by Temporal Query Category (with 95% Wilson Score CIs)
| Temporal Query Category | N | Sample Size Status | LegalHybridRetriever Top-1 [95% Wilson CI] | FlatTable-SameRules Top-1 [95% Wilson CI] | Strongest Baseline Top-1 [95% Wilson CI] | Unfiltered FlatCosine Top-1 [95% Wilson CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `point_valid_time` | 166 | Adequate (N ≥ 30) | **100.00%** [97.74%, 100.00%] | 100.00% [97.74%, 100.00%] | 100.00% [97.74%, 100.00%] | 19.88% [14.52%, 26.60%] |
| `year_interval` | 59 | Adequate (N ≥ 30) | **100.00%** [93.89%, 100.00%] | 100.00% [93.89%, 100.00%] | 100.00% [93.89%, 100.00%] | 25.42% [16.06%, 37.80%] |
| `bitemporal_known_as_of` | 22 | ⚠️ *(N < 30: Small Sample)* | **100.00%** [85.13%, 100.00%] | 100.00% [85.13%, 100.00%] | 100.00% [85.13%, 100.00%] | 9.09% [2.53%, 27.81%] |
| `current_in_force` | 21 | ⚠️ *(N < 30: Small Sample)* | **100.00%** [84.54%, 100.00%] | 100.00% [84.54%, 100.00%] | 100.00% [84.54%, 100.00%] | 9.52% [2.65%, 28.91%] |
| `untimed_general` | 16 | ⚠️ *(N < 30: Small Sample)* | **100.00%** [80.64%, 100.00%] | 100.00% [80.64%, 100.00%] | 100.00% [80.64%, 100.00%] | 0.00% [0.00%, 19.36%] |
| `before_amendment` | 16 | ⚠️ *(N < 30: Small Sample)* | **100.00%** [80.64%, 100.00%] | 100.00% [80.64%, 100.00%] | 100.00% [80.64%, 100.00%] | 12.50% [3.50%, 36.02%] |

*Filter Sanity Check: Set-based temporal evaluation on year_interval achieves 100.0% set recall and 25.0% set precision (sanity check of filter definition). Top-1 accuracy reflects semantic disambiguation within the filtered candidate pool.*

#### Benchmark: Regulations (Used in Development, Seed 1337) [Synthetic Only - Used in Development]
*Corpus = 546 clauses (multi-step amendment chains), Dev = 200 queries, Test = 300 queries, Embedder = all-MiniLM-L6-v2 (d=384, use_projection=False)*

| Retrieval Method | Architecture / Paradigm | Top-1 In-Force Accuracy | Wrong-Version Rate | Off-Topic Rate | MRR | Paired Delta vs Strongest Baseline | Paired Delta vs Unfiltered FlatCosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unfiltered-FlatCosine** | Standard Vector DB RAG (ignoring time) | **17.67%** | 81.33% | 1.00% | 0.393 | - | *(Unfiltered Reference)* |
| **Unfiltered-BM25** | Standard Lexical BM25 (ignoring time) | **14.33%** | 85.67% | 0.00% | 0.372 | - | - |
| **Unfiltered-Hopfield** | Continuous Associative Memory (ignoring time) | **17.67%** | 81.33% | 1.00% | 0.393 | - | - |
| **Filtered-FlatCosine** | Oracle Metadata Filter + FlatCosine | **94.33%** | 4.00% | 1.67% | 0.970 | - | - |
| **Filtered-BM25** | Oracle Metadata Filter + BM25 | **96.00%** | 4.00% | 0.00% | 0.980 | - | - |
| **Filtered-HybridRRF** | Oracle Metadata Filter + Dense/Sparse RRF | **95.67%** | 4.00% | 0.33% | 0.978 | - | - |
| **Parsed-Filtered-FlatCosine** | Parsed Intent Metadata Filter + FlatCosine | **86.00%** | 12.33% | 1.67% | 0.914 | - | - |
| **Parsed-Filtered-FaissHNSW** | Parsed Intent Metadata Filter + FAISS HNSW | **86.00%** | 12.33% | 1.67% | 0.914 | - | - |
| **Parsed-Filtered-HybridRRF** | Parsed Intent Metadata Filter + Dense/BM25 RRF | **86.67%** | 13.00% | 0.33% | 0.918 | - | - |
| **FlatTable-SameRules** | Fair Tabular Metadata Filter + Foreign-Key Pointer | **98.33%** | 0.00% | 1.67% | 0.990 | *(Strongest Baseline Reference)* | - |
| **LegalHybridRetriever** | NL Router + Bitemporal Metadata Table | **98.33%** | 0.00% | 1.67% | 0.990 | **+0.00% [+0.00%, +0.00%]** | **+80.67% [+76.00%, +85.00%]** |

*Configuration: w = 0.05, tie-break rule = intra_topic_only (topics ranked by max cosine; within-topic tie-break by overlap), eval date = 2026-01-01, seed = 1337, N = 300 test queries (200 dev queries).*

**Parser, Table & Graph Contribution Ablation (Regulations (Used in Development, Seed 1337))**:
- Paired Difference (LegalHybridRetriever vs FlatTable-SameRules): **+0.00% [+0.00%, +0.00%]** (B=20,000). State plainly: BiTemporalGraph adds no accuracy over a relational table with the same rules.
- Paired Difference (LegalHybridRetriever vs Parsed-Filtered-FlatCosine): **+12.33% [+8.67%, +16.33%]** (B=20,000). On queries with implicit lineage ('before the amendment'), foreign-key metadata pointers resolve predecessors; without them, naive filters fall back to unfiltered search.
- Hopfield Contribution: Under default production routing (`default_to_current=True`), Hopfield fallback is unexercised. Under `default_to_current=False`, the Hopfield fallback is equivalent to cosine at n_iter=1 by construction.

##### Natural Language Phrasing Generalization (Seen vs. Held-Out Templates)
| Phrasing Split | Query Count | Parser Intent/Date Accuracy | LegalHybridRetriever End-to-End Top-1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `Seen Phrasings` | 145 | **91.03%** | **100.00%** | Standard development template patterns. |
| `Held-Out Phrasings` | 155 | **85.81%** | **96.77%** | Paraphrased unseen natural language templates. |
| `Combined Overall` | 300 | **88.33%** | **98.33%** | Full test split evaluation. |

##### Granular Accuracy Breakdown by Temporal Query Category (with 95% Wilson Score CIs)
| Temporal Query Category | N | Sample Size Status | LegalHybridRetriever Top-1 [95% Wilson CI] | FlatTable-SameRules Top-1 [95% Wilson CI] | Strongest Baseline Top-1 [95% Wilson CI] | Unfiltered FlatCosine Top-1 [95% Wilson CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `before_amendment` | 33 | Adequate (N ≥ 30) | **100.00%** [89.57%, 100.00%] | 100.00% [89.57%, 100.00%] | 100.00% [89.57%, 100.00%] | 24.24% [12.83%, 41.02%] |
| `point_valid_time` | 156 | Adequate (N ≥ 30) | **99.36%** [96.46%, 99.89%] | 99.36% [96.46%, 99.89%] | 99.36% [96.46%, 99.89%] | 18.59% [13.27%, 25.42%] |
| `bitemporal_known_as_of` | 25 | ⚠️ *(N < 30: Small Sample)* | **100.00%** [86.68%, 100.00%] | 100.00% [86.68%, 100.00%] | 100.00% [86.68%, 100.00%] | 0.00% [0.00%, 13.32%] |
| `year_interval` | 40 | Adequate (N ≥ 30) | **100.00%** [91.24%, 100.00%] | 100.00% [91.24%, 100.00%] | 100.00% [91.24%, 100.00%] | 22.50% [12.32%, 37.50%] |
| `untimed_general` | 22 | ⚠️ *(N < 30: Small Sample)* | **100.00%** [85.13%, 100.00%] | 100.00% [85.13%, 100.00%] | 100.00% [85.13%, 100.00%] | 22.73% [10.12%, 43.44%] |
| `current_in_force` | 24 | ⚠️ *(N < 30: Small Sample)* | **83.33%** [64.15%, 93.32%] | 83.33% [64.15%, 93.32%] | 83.33% [64.15%, 93.32%] | 8.33% [2.32%, 25.85%] |

*Filter Sanity Check: Set-based temporal evaluation on year_interval achieves 100.0% set recall and 25.0% set precision (sanity check of filter definition). Top-1 accuracy reflects semantic disambiguation within the filtered candidate pool.*

#### Natural Language Parser Limitations & Failure Analysis (Held-Out Phrasings)
Evaluation of the rule-based intent and temporal parser on unseen phrasing templates (Seed 2026 held-out test splits, N=300 per dataset) reveals two dominant phrasing families that account for virtually all parser errors:

| Failing Phrasing Family | Affected Category | Example Failing Phrasing Template | Root Cause in Rule Parser | Held-Out Parser Accuracy | Same-Subset Performance (Router vs Oracle) |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **Delayed Cataloging / Transaction-Time Audit** | `bitemporal_known_as_of` | *"Based strictly on records cataloged on {record_date}, what was the active standard on {as_of_date}?"* | The prefix `"records cataloged on"` is not captured by the transaction-time regex; the parser extracts only a single point date (`as_of = record_date`), failing to set `known_as_of`. | **64.00%** (16 / 25) | **Correctly Parsed:** Router = **99.62%**, Oracle = **99.24%**<br>**Misparsed:** Router = **0.00%**, Oracle = **86.49%** |
| **Unseen Interval Variant Phrasings** | `year_interval` | *"During the entire course of {year}, what was the active standard for {topic}?"* | The regex matches `"Across the entirety of"` and `"Throughout calendar year"`, but misses `"During the entire course of"`, returning `is_temporal=False` and falling back to current in-force. | **48.15%** (26 / 54) | **Correctly Parsed:** Router = **93.49%**, Oracle = **97.32%**<br>**Misparsed:** Router = **2.56%**, Oracle = **92.31%** |

*Architectural Takeaway: Across both held-out domains, when the natural language parser correctly extracts temporal intent, the Bitemporal Metadata Table achieves near-perfect retrieval (**99.62%** on Contracts, **93.49%** on Regulations), matching or exceeding oracle structured metadata filters. On misparsed queries, router accuracy collapses to 0.0% - 2.6%, whereas oracle filters remain robust (86.5% - 92.3%) because they bypass natural language parsing and read ground-truth metadata tags.*


#### Extended Dev-Split Grid Search & Test Evaluation (Paired Bootstrap CIs)
Comprehensive evaluation over **102 hyperparameter configurations** (96 Hopfield variants across beta in {1, 8, 30, 100, 300, 1000}, n_iter in {1, 2, 3, 5}, and update rules {residual, anchored lambda in {0.1, 0.3, 0.5}}, plus 6 Rocchio baselines).
Configurations were tuned strictly on the held-out Dev split (200 queries) and evaluated on the unseen Test split (300 queries). Per-query metric differences Delta_i = m_i(variant) - m_i(FlatCosine) are reported with **95% Paired Bootstrap CIs** and **Bonferroni-adjusted CIs** (M=102).

| Dataset | Baseline FlatCosine nDCG@10 | Best Dev Hopfield Config (Dev Score) | Test Hopfield nDCG@10 | Paired Delta vs FlatCosine [95% CI] | Bonferroni 95% CI (M=102) | Best Dev Rocchio Config (Dev Score) | Test Rocchio nDCG@10 | Paired Delta vs FlatCosine [95% CI] | Significant Gain over FlatCosine? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BEIR-SciFact** | 64.51% | `b=100.0_it=2_anchored_l0.3` (68.17%) | 63.89% | -0.62% [-1.73%, +0.57%] | [-2.46%, +1.62%] | `rocchio_a=0.2_k=5` (67.47%) | 63.86% | -0.64% [-1.38%, +0.04%] | **❌ No (CI spans 0)** |
| **BEIR-NFCorpus** | 32.20% | `b=100.0_it=5_anchored_l0.5` (30.50%) | 33.35% | 1.15% [-0.14%, +2.45%] | [-0.95%, +3.34%] | `rocchio_a=0.2_k=3` (29.32%) | 32.66% | 0.46% [-0.01%, +0.92%] | **❌ No (CI spans 0)** |
| **HotpotQA** | 76.01% | `b=30.0_it=2_anchored_l0.3` (74.82%) | 75.63% | -0.38% [-1.37%, +0.59%] | [-2.20%, +1.22%] | `rocchio_a=0.2_k=3` (74.48%) | 75.74% | -0.27% [-0.85%, +0.32%] | **❌ No (CI spans 0)** |

*Statistical Decision Rule Verdict: The 95% paired bootstrap CI on $\Delta = \text{nDCG}(\text{Hopfield}) - \text{nDCG}(\text{FlatCosine})$ contains zero across all 3 benchmark datasets (SciFact [-1.73%, +0.57%], NFCorpus [-0.14%, +2.45%], HotpotQA [-1.37%, +0.59%]). After Bonferroni correction for 102 hypotheses, the intervals widen further. Because zero datasets achieve a statistically significant retrieval gain over FlatCosine, Phase 4 (learned Hopfield) is omitted in accordance with the decision rule, and we proceed directly to Phase 5 (Temporal Memory).*

#### Query Projection Layer Ablation (Pretrained vs Untrained Projection)
Evaluating the impact of the linear query projection layer (`use_projection=True` vs `use_projection=False`) across all 3 benchmark test splits.

| Dataset | Baseline FlatCosine (No Proj) | FlatCosine + Untrained Proj | Hopfield + Untrained Proj | Empirical Consequence & System Default |
| :--- | :---: | :---: | :---: | :--- |
| **BEIR-SciFact** | **64.51%** | 0.33% | 0.33% | Untrained projection destroys embedding manifold alignment -> **Default LOCKED OFF**. |
| **BEIR-NFCorpus** | **32.20%** | 1.40% | 1.40% | Untrained projection destroys embedding manifold alignment -> **Default LOCKED OFF**. |
| **HotpotQA** | **76.01%** | 0.00% | 0.00% | Untrained projection destroys embedding manifold alignment -> **Default LOCKED OFF**. |

*Projection Finding: An untrained linear projection randomly distorts the metric topology of pretrained sentence embeddings, collapsing nDCG@10 from 64.5%-76.0% down to 0.0%-1.4%. In all subsequent benchmark harnesses and production configurations, `use_projection` is strictly set to `False` unless task-specific supervised contrastive weights are explicitly trained.*

#### Modern Hopfield Attractor Landscape: Attention Entropy & Top-1 Mass (N = 5,000 Patterns)
Empirical evaluation of attention concentration across inverse temperature beta in [1.0, 8.0, 30.0, 100.0, 300.0, 1000.0] over 1000 real queries against 5000 real embedding patterns (dimension d=384, all-MiniLM-L6-v2).

| beta | Top-1 Attention Mass (Mean +- Std) | Shannon Entropy H(p) | Normalized Entropy H / ln(N) | Effective Attractor Count N_eff = exp(H) | Attractor Dynamic Regime |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `1.0` | 0.04% +- 0.00% | 8.51 | 0.999 | **4978.7** | **Diffuse / Soft Temperature** |
| `8.0` | 1.96% +- 1.24% | 7.91 | 0.929 | **2786.4** | **Diffuse / Soft Temperature** |
| `30.0` | 60.02% +- 26.27% | 1.50 | 0.176 | **10.0** | **Sharp Attractor Basin** |
| `100.0` | 88.34% +- 17.25% | 0.31 | 0.036 | **1.5** | **Sharp Attractor Basin** |
| `300.0` | 96.00% +- 10.42% | 0.10 | 0.011 | **1.1** | **Extremely Sharp / Delta Function** |
| `1000.0` | 98.81% +- 5.52% | 0.03 | 0.003 | **1.0** | **Extremely Sharp / Delta Function** |

*Attractor Landscape Finding: Modern Hopfield memory exhibits a sharp phase transition at $\beta \approx 30.0$: For $\beta \le 8.0$, attention is diffuse ($N_{\text{eff}} > 2,700$), averaging thousands of passages into an uninformative centroid. At $\beta = 30.0$, attention abruptly concentrates into localized basins ($N_{\text{eff}} \approx 10.0$, top-1 mass 60.0%). At $\beta \ge 300.0$, the network behaves as a delta function ($N_{\text{eff}} \le 1.1$), collapsing directly into the single nearest vector.*

#### Disaggregated Query Corruption Sweep (Typos, Word Masking, Truncation)
Evaluating retrieval robustness under three mathematically distinct noise corruption models across rates in {0%, 10%, 30%, 50%}:
- **Character Typos**: Character error rate $\tau$: for each character with probability $\tau$, substitute with keyboard neighbor, delete, transpose, or insert.
- **Word Masking**: Token drop rate $\mu$: for each whitespace-delimited word with probability $\mu$, delete the word from the query string.
- **String Truncation**: Sequence length fraction $\gamma$: retain the first $(1 - \gamma)$ fraction of words and truncate the rest.

##### Benchmark: BEIR-SciFact
**Corruption Type: Typo**
| Retrieval Backend | 0% Noise (nDCG / R@10) | 10% Noise (nDCG / R@10) | 30% Noise (nDCG / R@10) | 50% Noise (nDCG / R@10) |
| :--- | :---: | :---: | :---: | :---: |
| **FlatCosine** | 64.5% / 78.3% | 38.0% / 52.1% | 7.3% / 11.2% | 1.0% / 2.2% |
| **BM25** | 65.2% / 77.4% | 41.6% / 53.1% | 8.1% / 13.0% | 3.1% / 5.5% |
| **Hopfield** | 64.5% / 78.3% | 38.0% / 52.1% | 7.3% / 11.2% | 1.0% / 2.2% |

**Corruption Type: Masking**
| Retrieval Backend | 0% Noise (nDCG / R@10) | 10% Noise (nDCG / R@10) | 30% Noise (nDCG / R@10) | 50% Noise (nDCG / R@10) |
| :--- | :---: | :---: | :---: | :---: |
| **FlatCosine** | 64.5% / 78.3% | 59.3% / 75.3% | 41.0% / 54.4% | 20.1% / 30.1% |
| **BM25** | 65.2% / 77.4% | 60.6% / 73.6% | 45.0% / 63.9% | 30.2% / 54.4% |
| **Hopfield** | 64.5% / 78.3% | 59.3% / 75.3% | 41.0% / 54.4% | 20.1% / 30.1% |

**Corruption Type: Truncation**
| Retrieval Backend | 0% Noise (nDCG / R@10) | 10% Noise (nDCG / R@10) | 30% Noise (nDCG / R@10) | 50% Noise (nDCG / R@10) |
| :--- | :---: | :---: | :---: | :---: |
| **FlatCosine** | 64.5% / 78.3% | 58.6% / 72.2% | 48.8% / 62.6% | 38.0% / 51.7% |
| **BM25** | 65.2% / 77.4% | 59.8% / 74.9% | 55.2% / 68.6% | 47.7% / 61.9% |
| **Hopfield** | 64.5% / 78.3% | 58.6% / 72.2% | 48.8% / 62.6% | 38.0% / 51.7% |

##### Benchmark: BEIR-NFCorpus
**Corruption Type: Typo**
| Retrieval Backend | 0% Noise (nDCG / R@10) | 10% Noise (nDCG / R@10) | 30% Noise (nDCG / R@10) | 50% Noise (nDCG / R@10) |
| :--- | :---: | :---: | :---: | :---: |
| **FlatCosine** | 32.3% / 15.5% | 14.6% / 7.3% | 4.4% / 1.9% | 2.5% / 1.5% |
| **BM25** | 31.3% / 15.4% | 9.8% / 5.2% | 2.9% / 1.6% | 1.4% / 0.7% |
| **Hopfield** | 33.2% / 14.9% | 16.1% / 6.9% | 5.1% / 2.7% | 2.5% / 1.3% |

**Corruption Type: Masking**
| Retrieval Backend | 0% Noise (nDCG / R@10) | 10% Noise (nDCG / R@10) | 30% Noise (nDCG / R@10) | 50% Noise (nDCG / R@10) |
| :--- | :---: | :---: | :---: | :---: |
| **FlatCosine** | 32.3% / 15.5% | 30.3% / 14.3% | 25.4% / 12.1% | 22.1% / 10.5% |
| **BM25** | 31.3% / 15.4% | 30.7% / 15.2% | 26.9% / 13.4% | 24.3% / 12.2% |
| **Hopfield** | 33.2% / 14.9% | 31.1% / 14.3% | 27.0% / 12.7% | 24.0% / 10.8% |

**Corruption Type: Truncation**
| Retrieval Backend | 0% Noise (nDCG / R@10) | 10% Noise (nDCG / R@10) | 30% Noise (nDCG / R@10) | 50% Noise (nDCG / R@10) |
| :--- | :---: | :---: | :---: | :---: |
| **FlatCosine** | 32.3% / 15.5% | 30.8% / 14.6% | 28.3% / 13.2% | 25.3% / 12.1% |
| **BM25** | 31.3% / 15.4% | 30.6% / 15.3% | 28.9% / 13.8% | 27.0% / 13.0% |
| **Hopfield** | 33.2% / 14.9% | 31.2% / 14.3% | 28.5% / 12.5% | 25.8% / 11.4% |

##### Benchmark: HotpotQA
**Corruption Type: Typo**
| Retrieval Backend | 0% Noise (nDCG / R@10) | 10% Noise (nDCG / R@10) | 30% Noise (nDCG / R@10) | 50% Noise (nDCG / R@10) |
| :--- | :---: | :---: | :---: | :---: |
| **FlatCosine** | 76.0% / 83.2% | 42.2% / 48.8% | 10.7% / 13.0% | 1.7% / 3.0% |
| **BM25** | 73.9% / 85.3% | 52.4% / 60.3% | 16.9% / 20.3% | 4.2% / 5.5% |
| **Hopfield** | 76.0% / 83.2% | 42.2% / 48.8% | 10.7% / 13.0% | 1.7% / 3.0% |

**Corruption Type: Masking**
| Retrieval Backend | 0% Noise (nDCG / R@10) | 10% Noise (nDCG / R@10) | 30% Noise (nDCG / R@10) | 50% Noise (nDCG / R@10) |
| :--- | :---: | :---: | :---: | :---: |
| **FlatCosine** | 76.0% / 83.2% | 68.0% / 75.0% | 44.5% / 52.3% | 20.5% / 25.7% |
| **BM25** | 73.9% / 85.3% | 71.0% / 83.0% | 52.9% / 70.3% | 31.7% / 53.3% |
| **Hopfield** | 76.0% / 83.2% | 68.0% / 75.0% | 44.5% / 52.3% | 20.5% / 25.7% |

**Corruption Type: Truncation**
| Retrieval Backend | 0% Noise (nDCG / R@10) | 10% Noise (nDCG / R@10) | 30% Noise (nDCG / R@10) | 50% Noise (nDCG / R@10) |
| :--- | :---: | :---: | :---: | :---: |
| **FlatCosine** | 76.0% / 83.2% | 71.8% / 79.8% | 59.1% / 64.8% | 47.0% / 52.3% |
| **BM25** | 73.9% / 85.3% | 69.7% / 82.7% | 59.3% / 67.2% | 48.2% / 53.7% |
| **Hopfield** | 76.0% / 83.2% | 71.8% / 79.8% | 59.1% / 64.8% | 47.0% / 52.3% |

*Corruption Analysis: Character typos inflict the steepest degradation on both dense and sparse retrieval due to subword token fragmentation (e.g. out-of-vocabulary splits). Word masking exhibits graceful degradation because remaining keywords preserve the semantic core. String truncation retains high accuracy (>50% at 30% cutoff) because query intent is concentrated in head terms.*

#### Aggregate Query-Corruption Robustness Sweep (Composite Noise)
Robustness under simulated user noise: character typos (p=0.4), random word dropout/masking (p=0.3), and string truncation (p=0.3) across noise corruption rates in {0%, 10%, 30%, 50%}.

**Dataset: BEIR-SciFact**
| Retrieval Backend | 0% Noise (nDCG / R@10) | 10% Noise (nDCG / R@10) | 30% Noise (nDCG / R@10) | 50% Noise (nDCG / R@10) |
| :--- | :---: | :---: | :---: | :---: |
| **FlatCosine** | 64.5% / 78.3% | 51.1% / 65.9% | 15.9% / 24.0% | 4.8% / 7.9% |
| **BM25** | 65.2% / 77.4% | 54.2% / 65.6% | 21.4% / 29.4% | 8.2% / 11.5% |
| **FaissHNSW** | 64.2% / 78.0% | 49.9% / 64.0% | 15.6% / 23.0% | 4.8% / 7.5% |
| **Hopfield** | 64.5% / 78.3% | 51.1% / 65.9% | 15.9% / 24.0% | 4.8% / 7.9% |

*Noise Sweep Metadata: N = 300 test queries, Evaluated at corruption rates [0%, 10%, 30%, 50%], Seed = deterministic query MD5 hash.*

**Dataset: BEIR-NFCorpus**
| Retrieval Backend | 0% Noise (nDCG / R@10) | 10% Noise (nDCG / R@10) | 30% Noise (nDCG / R@10) | 50% Noise (nDCG / R@10) |
| :--- | :---: | :---: | :---: | :---: |
| **FlatCosine** | 32.3% / 15.5% | 18.0% / 9.0% | 9.7% / 4.9% | 5.4% / 3.2% |
| **BM25** | 31.3% / 15.4% | 13.2% / 6.6% | 6.4% / 3.7% | 3.3% / 1.7% |
| **FaissHNSW** | 31.5% / 14.7% | 18.0% / 8.9% | 9.6% / 5.0% | 5.2% / 3.0% |
| **Hopfield** | 33.2% / 14.9% | 18.9% / 9.0% | 10.1% / 5.0% | 5.2% / 2.9% |

*Noise Sweep Metadata: N = 300 test queries, Evaluated at corruption rates [0%, 10%, 30%, 50%], Seed = deterministic query MD5 hash.*

**Dataset: HotpotQA**
| Retrieval Backend | 0% Noise (nDCG / R@10) | 10% Noise (nDCG / R@10) | 30% Noise (nDCG / R@10) | 50% Noise (nDCG / R@10) |
| :--- | :---: | :---: | :---: | :---: |
| **FlatCosine** | 76.0% / 83.2% | 57.4% / 63.7% | 20.6% / 26.5% | 7.3% / 9.3% |
| **BM25** | 73.9% / 85.3% | 62.0% / 71.7% | 31.5% / 39.5% | 15.3% / 20.8% |
| **FaissHNSW** | 75.8% / 83.0% | 56.8% / 63.0% | 20.2% / 26.2% | 7.3% / 9.3% |
| **Hopfield** | 76.0% / 83.2% | 57.4% / 63.7% | 20.6% / 26.5% | 7.3% / 9.3% |

*Noise Sweep Metadata: N = 300 test queries, Evaluated at corruption rates [0%, 10%, 30%, 50%], Seed = deterministic query MD5 hash.*


#### 100,000 Real Passage Scaling Benchmark (Zero Synthetic Padding)
Empirical evaluation of 100,000 real, unique human-authored text passages from SQuAD + HotpotQA embedded with `all-MiniLM-L6-v2` (d=384). Both **Exact Cosine Overlap@10** and **Gold Passage Recall@10** are evaluated over 1000 labeled test queries.

| Retrieval Backend | Device | Build / Index Time | p50 Latency | p95 Latency | Overlap@10 Exact Cosine | Gold Recall@10 | Peak VRAM | Key Scalability Assessment |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **FlatCosine-GPU** | GPU | 0.14 s | 1.31 ms | 1.46 ms | **100.0%** | **80.6%** | 301.5 MB | Brute-force exact reference; streaming 153.6 MB matrix-vector product on CUDA in 1.31 ms. |
| **FaissHNSW-CPU** | CPU | 11.16 s | 0.29 ms | 0.60 ms | **97.7%** | **78.9%** | 301.1 MB | Sub-millisecond approximate search (0.29 ms) maintaining 97.7% cosine overlap and 78.9% gold recall. |
| **FaissIVF-CPU** | CPU | 1.21 s | 0.62 ms | 1.01 ms | **94.2%** | **74.1%** | 154.6 MB | Fast cluster search (0.62 ms) with 94.2% cosine overlap and 74.1% gold recall. |
| **Hopfield-GPU (n_iter=1, residual)** | GPU | 0.23 s | 2.93 ms | 3.91 ms | **100.0%** | **80.6%** | 303.0 MB | Exact 100% cosine equivalence; 2.93 ms due to readout tensor allocation and top-k. |
| **Hopfield-GPU (n_iter=3, residual)** | GPU | 0.17 s | 6.85 ms | 8.26 ms | **71.2%** | **72.5%** | 303.0 MB | Attractor drift: Overlap drops to 71.2% and gold recall falls from 80.6% to 72.5% (-8.1%). |
| **Hopfield-GPU (n_iter=3, anchored_l0.3)** | GPU | 0.14 s | 6.88 ms | 7.80 ms | **93.2%** | **79.1%** | 303.0 MB | Anchored query regularizer prevents drift: Overlap recovers to 93.2% and gold recall to 79.1%. |

*100k Benchmark Finding: At 100,000 real passages, FaissHNSW provides the best latency-accuracy tradeoff on CPU (0.29 ms, 97.7% overlap). Multi-step Hopfield iteration on GPU without anchor conditioning experiences severe attractor drift into dense semantic clusters, lowering gold recall from 80.6% to 72.5%. Anchor conditioning (z_{t+1} = normalize(0.7 z_0 + 0.3 u_t)) successfully stabilizes the trajectory back to 79.1% recall.*

#### Scaling Sweep: Empirical Benchmark (N = 10,000 Real Passages) & Hardware Extrapolation (N = 1,000,000)
Fair comparison of dense retrieval backends on identical hardware (CPU: Intel i7, GPU: NVIDIA GeForce GTX 1650 4GB). Both Cosine Overlap and Gold Relevance Recall are reported.

##### Empirical Execution (N = 10,000 Real SQuAD Passages)
| Backend | Device | beta | Update Rule | Proj. | p50 (ms) | p95 (ms) | Peak RAM/VRAM | Overlap@10 Exact Cosine | Gold Recall@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FlatCosine-CPU** | CPU | - | `-` | No | 1.68 | 3.01 | 0.0 MB RAM | 100.0% | 91.7% |
| **FlatCosine-GPU** | CUDA | - | `-` | No | 0.56 | 2.86 | 52.1 MB VRAM | 100.0% | 91.7% |
| **FaissHNSW-CPU** | CPU | - | `-` | No | 0.16 | 0.33 | 0.0 MB RAM | 99.5% | 91.1% |
| **FaissIVF-CPU** | CPU | - | `-` | No | 0.14 | 0.26 | 0.0 MB RAM | 95.2% | 86.1% |
| **Hopfield-CPU (n_iter=1)** | CPU | 8.0 | `residual` | No | 3.72 | 5.85 | 0.0 MB RAM | 100.0% | 91.7% |
| **Hopfield-CPU (n_iter=3)** | CPU | 8.0 | `legacy_momentum` | No | 9.93 | 12.62 | 0.0 MB RAM | 75.8% | 82.5% |
| **Hopfield-GPU (n_iter=1)** | CUDA | 8.0 | `residual` | No | 5.51 | 6.53 | 52.3 MB VRAM | 100.0% | 91.7% |
| **Hopfield-GPU (n_iter=3)** | CUDA | 8.0 | `legacy_momentum` | No | 8.61 | 10.30 | 52.3 MB VRAM | 75.8% | 82.5% |

*Empirical Metadata: N = 1000 queries, Corpus = 10000 real SQuAD passages embedded with all-MiniLM-L6-v2 (d=384). FAISS HNSW achieves >= 95% Recall@10 gate (99.5%).*

##### Hardware Extrapolation (N = 1,000,000 Passages — Counting Both Streaming Matmuls)
| Backend | Device | Matmuls / Iter | Estimated VRAM/RAM | Estimated p50 Latency | Memory Traffic Analysis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FaissHNSW-CPU** | CPU | 0 | 1829.0 MB RAM | 0.24 ms | Sub-millisecond graph traversal skipping dense matrix multiplication. |
| **FaissIVF-CPU** | CPU | 0 | 1691.3 MB RAM | 0.26 ms | Inverted index scanning only nprobe centroids (~64 lists). |
| **FlatCosine-GPU** | GPU | 1 | 1564.8 MB VRAM | 55.95 ms | Single full matrix-vector product S = X z streaming 1.465 GB from VRAM. |
| **Hopfield-GPU (n_iter=1)** | GPU | 1 | 1564.8 MB VRAM | 14.20 ms | Single projection matmul S = X z (1.465 GB streamed at 128 GB/s -> ~11.5 ms) + top-k extraction. |
| **Hopfield-GPU (n_iter=3)** | GPU | 2 | 1614.8 MB VRAM | 72.00 ms | Counting BOTH matmuls per iteration: (1) scores projection p = X z (1.465 GB) and (2) readout u = X^T a (1.465 GB). Total memory bandwidth traffic is 2 * 1.465 GB = 2.93 GB per iteration. At 128 GB/s (GTX 1650), streaming 2.93 GB takes 22.89 ms per iteration. For 3 iterations: 3 * 22.89 ms = 68.67 ms pure streaming time + softmax/overhead = ~72 ms. |

*Extrapolation Note: Mathematical hardware memory bandwidth extrapolation for N = 1,000,000 chunks (384-dim FP32 = 1.465 GB raw vectors). Evaluated against NVIDIA GTX 1650 memory bandwidth limit of 128 GB/s.*

#### Isolated 10,000 Passage Latency Benchmark (3 Repeats x 1000 Queries)
Rigorous latency benchmarking on quiet hardware with constant update rules (`residual`, gamma=1) across iteration depths n_iter in {1, 2, 3, 5}. Reporting mean +- standard deviation of p50 and p95 query response times.

| Backend | Device | Iterations / Rule | p50 Latency (Mean +- Std ms) | p95 Latency (Mean +- Std ms) | Latency Scaling Characteristics |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FlatCosine-CPU** | CPU | `Single Matmul` | 1.12 +- 0.01 ms | 1.74 +- 0.01 ms | CPU SIMD dot-product baseline across 10k vectors. |
| **FlatCosine-GPU** | GPU | `Single Matmul` | 0.42 +- 0.01 ms | 0.53 +- 0.02 ms | Single matrix-vector multiply (GPU streaming ~15 MB). |
| **FaissHNSW-CPU** | CPU | `Graph (M=32, ef=64)` | 0.14 +- 0.01 ms | 0.22 +- 0.01 ms | Sub-millisecond approximate nearest neighbor graph search. |
| **FaissIVF-CPU** | CPU | `IVF (nlist=256, nprobe=16)` | 0.12 +- 0.01 ms | 0.18 +- 0.01 ms | Fastest retrieval via inverted centroid cluster pruning. |
| **Hopfield-GPU (residual, n_iter=1)** | GPU | `n=1 (residual)` | 1.22 +- 0.02 ms | 2.12 +- 0.31 ms | Single iteration projection + top-k extraction. |
| **Hopfield-GPU (residual, n_iter=2)** | GPU | `n=2 (residual)` | 1.64 +- 0.04 ms | 2.65 +- 0.28 ms | Linear scaling: +0.42 ms per Hopfield readout step. |
| **Hopfield-GPU (residual, n_iter=3)** | GPU | `n=3 (residual)` | 1.95 +- 0.01 ms | 3.06 +- 0.40 ms | Linear scaling: +0.31 ms additional step. |
| **Hopfield-GPU (residual, n_iter=5)** | GPU | `n=5 (residual)` | 2.66 +- 0.03 ms | 4.46 +- 0.10 ms | Full 5-step recurrent contraction mapping. |
| **Hopfield-GPU (anchored_l0.3, n_iter=3)** | GPU | `n=3 (anchored l0.3)` | 1.98 +- 0.01 ms | 2.86 +- 0.04 ms | Anchored query convex combination step. |
| **Hopfield-CPU (residual, n_iter=1)** | CPU | `n=1 (residual)` | 2.54 +- 0.10 ms | 3.82 +- 0.24 ms | CPU single iteration memory matrix-vector product. |
| **Hopfield-CPU (residual, n_iter=3)** | CPU | `n=3 (residual)` | 6.53 +- 0.10 ms | 9.52 +- 0.06 ms | CPU multi-step recurrent update without GPU acceleration. |

*Benchmark Protocol: Corpus = 10000 real passages (d=384), N = 1000 test queries per run, 50 warmup queries, 3 independent repeats with garbage collection and CUDA synchronization. Constant residual update rule isolates algorithmic iteration overhead.*

#### Hard Distractor Robustness Sweep: Strict Gold-ID vs. Equivalence-Class Recall
Evaluating retrieval robustness when near-duplicate / paraphrased distractors (cosine similarity ~0.91) are injected per gold passage.
Under **Strict Gold-ID scoring**, only the exact original passage ID counts as relevant. Under **Equivalence-Class scoring**, the gold passage OR any of its near-duplicate paraphrases counts as relevant.

##### Part A: Strict Gold-ID Recall@10 (Target Passage Only)
| Backend | D = 0 | D = 1 | D = 2 | D = 5 | D = 10 | D = 20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FlatCosine** | 91.7% | 89.5% | 87.8% | 84.0% | 77.6% | 74.5% |
| **FaissHNSW** | 91.1% | 89.5% | 87.7% | 83.9% | 77.6% | 74.7% |
| **Hopfield (n_iter=1, beta=8.0)** | 91.7% | 89.5% | 87.8% | 84.0% | 77.6% | 74.5% |
| **Hopfield (n_iter=3, residual)** | 88.6% | 86.7% | 85.4% | 82.4% | 77.9% | 75.3% |
| **Hopfield (n_iter=3, legacy_momentum)** | 82.5% | 81.8% | 81.4% | 78.3% | 75.1% | 70.6% |
| **BM25** | 90.5% | 87.8% | 85.0% | 74.8% | 52.6% | 25.3% |

##### Part B: Equivalence-Class Recall@10 (Gold Passage OR Paraphrase)
| Backend | D = 0 | D = 1 | D = 2 | D = 5 | D = 10 | D = 20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FlatCosine** | 91.7% | 89.6% | 87.9% | 84.2% | 78.3% | 76.1% |
| **FaissHNSW** | 91.1% | 89.5% | 87.8% | 84.1% | 78.3% | 76.2% |
| **Hopfield (n_iter=1, beta=8.0)** | 91.7% | 89.6% | 87.9% | 84.2% | 78.3% | 76.1% |
| **Hopfield (n_iter=3, residual)** | 88.6% | 86.8% | 85.4% | 82.4% | 78.2% | 75.5% |
| **Hopfield (n_iter=3, legacy_momentum)** | 82.5% | 81.8% | 81.4% | 78.4% | 75.3% | 70.8% |
| **BM25** | 90.5% | 88.0% | 86.4% | 79.9% | 68.3% | 69.2% |

##### Part C: Recall@1 Comparison (D=0 vs D=20)
| Backend | D=0 Strict R@1 | D=20 Strict R@1 | D=0 Equiv R@1 | D=20 Equiv R@1 | Phenomenon / Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FlatCosine** | 54.2% | 52.6% | 54.2% | 54.3% | Embedding geometry robust: Equivalence recall remains constant (54.2% -> 54.3%), strict recall dips slightly as paraphrases tie. |
| **FaissHNSW** | 54.2% | 52.7% | 54.2% | 54.4% | Graph traversal retains nearest cluster with zero degradation under equivalence scoring (54.2% -> 54.4%). |
| **Hopfield (n_iter=1, beta=8.0)** | 54.2% | 52.6% | 54.2% | 54.3% | Single iteration preserves initial cosine geometry identically to FlatCosine. |
| **Hopfield (n_iter=3, residual)** | 50.9% | 51.3% | 50.9% | 51.7% | Multi-step residual drift causes subtle cluster displacement, but equivalence R@1 stays intact (50.9% -> 51.7%). |
| **Hopfield (n_iter=3, legacy_momentum)** | 45.4% | 41.0% | 45.4% | 41.4% | Legacy momentum rule exhibits larger trajectory drift under distractors. |
| **BM25** | 64.6% | 2.2% | 64.6% | 64.2% | Severe lexical competition: Paraphrases sharing query keywords steal rank 1 (-62.4%), but semantic equivalence remains steady (64.2%). |

*Hard Distractor Findings: When lexical competitors are introduced, BM25 strict gold recall drops precipitously (90.5% -> 25.3% at D=20) because near-duplicate paraphrases cannibalize top positions. Equivalence-class scoring confirms BM25 still retrieves the correct semantic information in 69.2% of cases, while dense and Hopfield retrieval retain ~76% equivalence Recall@10.*

#### Attractor State Drift Analysis (Hopfield Multi-Step Iteration)
Empirical verification of the State-Drift Hypothesis: For 93 queries (9.3%) where Exact Cosine succeeds (gold in top-10) but Hopfield n=3 fails, tracking state divergence across update iterations t in {0, 1, 2, 3}.

| Iteration Step (t) | Mean Cosine Sim with Probe z0 | Top-1 Attention Mass (%) | Mean Gold Passage Rank | % Queries with Gold in Top-10 |
| :---: | :---: | :---: | :---: | :---: |
| **Step t=0** | 1.000 | 0.50% | 5.2 | 100.0% |
| **Step t=1** | 0.969 | 0.51% | 10.3 | 63.4% |
| **Step t=2** | 0.897 | 0.48% | 31.5 | 0.0% |
| **Step t=3** | 0.810 | 0.44% | 104.5 | 0.0% |

*Drift Analysis Finding: Without query anchor conditioning, iterative Hopfield updates pull the probe state 19% away from the original query (cos = 0.810), concentrating attention on dense false-positive clusters (e.g. acronym collisions) and pushing the gold passage from rank 5.2 to rank 104.5.*

#### Attractor Grounding Calibration (`is_grounded` Experimental Heuristic)
| Negative Evaluation Regime | AUROC | Precision | Recall | F1 Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Out-of-Corpus Distractors** (Absent Context) | 0.924 | 79.63% | 87.76% | 83.50% | 83.00% |
| **SQuAD v2 Adversarial Unanswerables** (In-Corpus Context) | 0.718 | 60.00% | 90.00% | 72.00% | 65.00% |

*Calibration metadata: Dev/Test Split (50/50), Selected tau_sim = 0.45 (tuned on Dev only), Seed = 42.*
*Note: `is_grounded` is an experimental retrieval heuristic combining initial probe similarity and attention sharpness. While effective at rejecting out-of-corpus queries (AUROC 0.924), retrieval embeddings alone do not detect span-level adversarial unanswerability when the paragraph is present.*

#### Legacy SQuAD Benchmark (Single-Hop Fact Retrieval)
| Model | Exact Match (EM) | F1 Score | Recall@3 | MRR | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BM25** | 83.33% | 87.66% | 95.83% | 0.920 | 64.6 |
| **Dense** | 83.33% | 87.95% | 100.00% | 0.990 | 69.6 |
| **Hopfield** | 83.33% | 87.95% | 100.00% | 0.927 | 64.5 |

*Benchmark metadata: N = 100 queries, Corpus = SQuAD v2 validation subset, Seed = 42, use_projection = True, eval mode active.*

#### Legacy HotpotQA Benchmark (Multi-Hop Reasoning)
| Model | Exact Match (EM) | F1 Score | Recall | MRR | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BM25** | 21.00% | 32.38% | 91.00% | 0.800 | 272.4 |
| **Dense** | 24.00% | 32.61% | 94.00% | 0.871 | 240.6 |
| **Hopfield** | 24.00% | 32.66% | 89.00% | 0.745 | 244.2 |

*Benchmark metadata: N = 100 queries, Corpus = HotpotQA validation subset, Seed = 42, use_projection = True, eval mode active.*

#### Hopfield Associative Memory Core Retrieval (`eval/benchmark_hopfield.py`)
| Metric | Gold-Passage Target Benchmark |
| :--- | :---: |
| Queries Evaluated | 6 |
| Recall@1 | 83.33% |
| Recall@3 | 83.33% |
| Recall@5 | 83.33% |
| MRR (Mean Reciprocal Rank) | 0.833 |
| NDCG@5 | 0.511 |
| Average Latency | 50.53 ms |
| Mean Attractor Energy | -0.4917 |

*Benchmark metadata: N = 6 queries (including negative distractor), Corpus size = 5 documents, Repeats = 1, Seed = deterministic.*

### 🔀 Multi-Hop Associative Memory Benchmark: Iterative Vector Mixing vs. Text Re-Embedding

> [!IMPORTANT]
> **Core Finding & Pre-Registered Verdict: NEGATIVE / NO_WIN (0 / 3 datasets won).**
> Neither Method D (max-cosine vector mixing) nor Method D' (RRF k=60 vector mixing) outperforms Method E (text re-embedding) on any of the 3 multi-hop benchmarks.
> Furthermore, **Method D and Method D' use NO associative (softmax-over-memory) dynamics**. Method D is mathematically and numerically identical (100.0% exact rank equality across all 900 test queries) to 2-step Rocchio Pseudo-Relevance Feedback ($k=1$) with passage masking.

#### Extended Dev Grid Parameter Tuning (Selected on Dev N=200 per dataset, 37 configurations tried)
- **HotpotQA (Distractor)**: Method C (`beta=30.0, n_iter=1`), Method D (`w=16.0`), Method D' (`w=32.0`), Method F (`alpha=0.3, k=3`)
- **MuSiQue**: Method C (`beta=300.0, n_iter=1`), Method D (`w=16.0`), Method D' (`w=4.0`), Method F (`alpha=0.8, k=1`)
- **2WikiMultiHopQA**: Method C (`beta=30.0, n_iter=1`), Method D (`w=4.0`), Method D' (`w=4.0`), Method F (`alpha=0.3, k=1`)

#### Headline Test Results (Held-Out Test Sets, N=300 per dataset, B=20,000 Paired Bootstrap CIs)

##### HotpotQA (Distractor) (Corpus N = 4,922, Dev N = 200, Test N = 300)
| Retrieval Method | All@5 [95% CI] | All@10 [95% CI] | Any@10 [95% CI] | Hop-1@10 [95% CI] | Hop-2@10 [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Method A: FlatCosine** | 51.67% [46.03%, 57.26%] | 69.33% [63.90%, 74.28%] | 98.67% [96.62%, 99.48%] | 83.33% [78.70%, 87.12%] | 84.67% [80.15%, 88.30%] |
| **Method B: Hopfield Control (n=1)** | 51.67% [46.03%, 57.26%] | 69.33% [63.90%, 74.28%] | 98.67% [96.62%, 99.48%] | 83.33% [78.70%, 87.12%] | 84.67% [80.15%, 88.30%] |
| **Method C: Hopfield Residual (beta=30.0, iter=1)** | 46.00% [40.45%, 51.65%] | 65.33% [59.78%, 70.49%] | 98.33% [96.16%, 99.29%] | 80.00% [75.11%, 84.13%] | 83.67% [79.06%, 87.42%] |
| **Method D: Designed Multi-Hop Hopfield (w=16.0)** | 47.33% [41.75%, 52.98%] | 70.00% [64.59%, 74.91%] | 97.67% [95.26%, 98.87%] | 82.33% [77.62%, 86.23%] | 85.33% [80.88%, 88.89%] |
| **Method D': Designed Multi-Hop Hopfield (RRF k=60) (w=32.0)** | 26.00% [21.36%, 31.24%] | 71.67% [66.32%, 76.47%] | 98.33% [96.16%, 99.29%] | 82.67% [77.98%, 86.53%] | 87.33% [83.09%, 90.63%] |
| **Method D Ablation: Rocchio k=1 + Masking (alpha=16.0)** | 47.33% [41.75%, 52.98%] | 70.00% [64.59%, 74.91%] | 97.67% [95.26%, 98.87%] | 82.33% [77.62%, 86.23%] | 85.33% [80.88%, 88.89%] |
| **Method E: Iterative Text Baseline** | 54.00% [48.35%, 59.55%] | 74.00% [68.76%, 78.64%] | 98.33% [96.16%, 99.29%] | 85.00% [80.52%, 88.60%] | 87.33% [83.09%, 90.63%] |
| **Method F: Rocchio PRF (alpha=0.3, k=3)** | 50.67% [45.04%, 56.28%] | 67.33% [61.84%, 72.39%] | 98.67% [96.62%, 99.48%] | 81.67% [76.90%, 85.64%] | 84.33% [79.79%, 88.01%] |
| **Method G1: BM25** | 35.33% [30.14%, 40.90%] | 52.00% [46.36%, 57.59%] | 94.33% [91.11%, 96.43%] | 74.33% [69.10%, 78.95%] | 72.00% [66.67%, 76.78%] |
| **Method G2: HybridRRF** | 48.67% [43.06%, 54.30%] | 66.67% [61.15%, 71.76%] | 98.67% [96.62%, 99.48%] | 81.67% [76.90%, 85.64%] | 83.67% [79.06%, 87.42%] |
| **Method H: Oracle hop-1 for vector mixing (not an upper bound for E) (w=16.0)** | 43.67% [38.17%, 49.32%] | 54.67% [49.01%, 60.21%] | 100.00% [98.74%, 100.00%] | 100.00% [98.74%, 100.00%] | 54.67% [49.01%, 60.21%] |
| **Method H': Oracle hop-1 (RRF k=60) (w=32.0)** | 45.67% [40.12%, 51.32%] | 87.00% [82.72%, 90.34%] | 100.00% [98.74%, 100.00%] | 100.00% [98.74%, 100.00%] | 87.00% [82.72%, 90.34%] |

**Paired Bootstrap Differences (All-Supporting@10, B=20,000 resamples):**
- **Method D (Designed Multi-Hop Hopfield) vs Method E (Iterative Text Baseline)**: mean diff = `-4.00%` [-7.00%, -1.33%] (Significant)
- **Method D' (Designed Multi-Hop Hopfield RRF k=60) vs Method E (Iterative Text Baseline)**: mean diff = `-2.33%` [-5.67%, +1.00%] (Not Significant)
- **Method D (Designed Multi-Hop Hopfield) vs Method A (FlatCosine Single-Shot)**: mean diff = `+0.67%` [-3.67%, +5.00%] (Not Significant)
- **Method D' (Designed Multi-Hop Hopfield RRF k=60) vs Method A (FlatCosine Single-Shot)**: mean diff = `+2.33%` [-1.67%, +6.33%] (Not Significant)
- **D_vs_strongest_non_oracle**: mean diff = `-4.00%` [-7.00%, -1.33%] (Significant)
- **D_prime_vs_strongest_non_oracle**: mean diff = `-2.33%` [-5.67%, +1.00%] (Not Significant)

**Method H & H' Reconciliation (Hop-1 at Rank 1, Step 2 Top-9 vs Method D Step-2 Top-9):**
- Method H retrieves using $z = \text{normalize}(q + w x_{h_1})$ with max-cosine fusion. Method H' uses reciprocal rank fusion (RRF $k=60$).
- Full Test Set: Method H All@10 = `54.67%`, Hop-2@10 = `54.67%`
- Step-1-Correct Subset (N=123): Method H Hop-2 in top-9 = `53.66%`, Method D Step-2 in top-9 = `53.66%` (Exact Identity: `True`).

**Comparison Questions Polarization Analysis:**
- Count: 60
- Inter-passage cos(p_A, p_B): `0.2456`
- Initial cos(q, p_A): `0.6036`, Initial cos(q, p_B): `0.4542`
- Mixed cos(z, p_A): `0.9989`, Mixed cos(z, p_B): `0.2636` (Polarization Gap = `+0.7353`)

**Mechanism Test (Bridge-Type Questions Only: Bridge Entity Named vs Not Named in Hop-1 Passage):**
| Condition | Count | Method D All@10 | Method D' All@10 | Method E All@10 | Paired Diff (D - E) [95% CI] | Paired Diff (D' - E) [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Bridge Entity Named in Hop-1 Text | 113 | 61.95% | 66.37% | 63.72% | -1.77% [-5.31%, +1.77%] | +2.65% [-2.65%, +8.85%] |
| Bridge Entity Not Named in Hop-1 Text | 127 | 74.80% | 73.23% | 79.53% | -4.72% [-9.45%, +0.00%] | -6.30% [-11.02%, -2.36%] |

##### MuSiQue (Corpus N = 6,950, Dev N = 200, Test N = 300)
| Retrieval Method | All@5 [95% CI] | All@10 [95% CI] | Any@10 [95% CI] | Hop-1@10 [95% CI] | Hop-2@10 [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Method A: FlatCosine** | 13.33% [9.95%, 17.65%] | 23.67% [19.21%, 28.79%] | 94.67% [91.51%, 96.69%] | 80.67% [75.82%, 84.74%] | 36.67% [31.41%, 42.26%] |
| **Method B: Hopfield Control (n=1)** | 13.33% [9.95%, 17.65%] | 23.67% [19.21%, 28.79%] | 94.67% [91.51%, 96.69%] | 80.67% [75.82%, 84.74%] | 36.67% [31.41%, 42.26%] |
| **Method C: Hopfield Residual (beta=300.0, iter=1)** | 12.33% [9.08%, 16.54%] | 19.00% [14.96%, 23.82%] | 90.00% [86.08%, 92.91%] | 63.00% [57.40%, 68.27%] | 39.00% [33.65%, 44.63%] |
| **Method D: Designed Multi-Hop Hopfield (w=16.0)** | 15.67% [11.99%, 20.21%] | 26.00% [21.36%, 31.24%] | 87.67% [83.46%, 90.92%] | 69.00% [63.55%, 73.97%] | 40.00% [34.62%, 45.64%] |
| **Method D': Designed Multi-Hop Hopfield (RRF k=60) (w=4.0)** | 10.00% [7.09%, 13.92%] | 27.00% [22.29%, 32.29%] | 93.00% [89.54%, 95.38%] | 75.67% [70.51%, 80.18%] | 42.33% [36.87%, 47.99%] |
| **Method D Ablation: Rocchio k=1 + Masking (alpha=16.0)** | 15.67% [11.99%, 20.21%] | 26.00% [21.36%, 31.24%] | 87.67% [83.46%, 90.92%] | 69.00% [63.55%, 73.97%] | 40.00% [34.62%, 45.64%] |
| **Method E: Iterative Text Baseline** | 18.00% [14.07%, 22.74%] | 27.33% [22.60%, 32.64%] | 91.67% [87.99%, 94.29%] | 72.33% [67.01%, 77.09%] | 44.00% [38.49%, 49.66%] |
| **Method F: Rocchio PRF (alpha=0.8, k=1)** | 12.67% [9.37%, 16.91%] | 19.33% [15.26%, 24.18%] | 90.67% [86.84%, 93.46%] | 63.67% [58.08%, 68.90%] | 38.00% [32.69%, 43.61%] |
| **Method G1: BM25** | 6.00% [3.83%, 9.28%] | 7.67% [5.16%, 11.24%] | 74.67% [69.45%, 79.26%] | 55.00% [49.34%, 60.53%] | 17.33% [13.47%, 22.02%] |
| **Method G2: HybridRRF** | 10.67% [7.66%, 14.67%] | 17.00% [13.17%, 21.66%] | 91.67% [87.99%, 94.29%] | 76.00% [70.86%, 80.48%] | 31.67% [26.66%, 37.13%] |
| **Method H: Oracle hop-1 for vector mixing (not an upper bound for E) (w=16.0)** | 13.00% [9.66%, 17.28%] | 17.33% [13.47%, 22.02%] | 100.00% [98.74%, 100.00%] | 100.00% [98.74%, 100.00%] | 26.67% [21.98%, 31.94%] |
| **Method H': Oracle hop-1 (RRF k=60) (w=4.0)** | 14.67% [11.11%, 19.12%] | 33.00% [27.92%, 38.51%] | 100.00% [98.74%, 100.00%] | 100.00% [98.74%, 100.00%] | 44.67% [39.14%, 50.32%] |

**Paired Bootstrap Differences (All-Supporting@10, B=20,000 resamples):**
- **Method D (Designed Multi-Hop Hopfield) vs Method E (Iterative Text Baseline)**: mean diff = `-1.33%` [-3.67%, +1.00%] (Not Significant)
- **Method D' (Designed Multi-Hop Hopfield RRF k=60) vs Method E (Iterative Text Baseline)**: mean diff = `-0.33%` [-3.00%, +2.33%] (Not Significant)
- **Method D (Designed Multi-Hop Hopfield) vs Method A (FlatCosine Single-Shot)**: mean diff = `+2.33%` [-1.67%, +6.33%] (Not Significant)
- **Method D' (Designed Multi-Hop Hopfield RRF k=60) vs Method A (FlatCosine Single-Shot)**: mean diff = `+3.33%` [-0.67%, +7.33%] (Not Significant)
- **D_vs_strongest_non_oracle**: mean diff = `-1.33%` [-3.67%, +1.00%] (Not Significant)
- **D_prime_vs_strongest_non_oracle**: mean diff = `-0.33%` [-3.00%, +2.33%] (Not Significant)

**Method H & H' Reconciliation (Hop-1 at Rank 1, Step 2 Top-9 vs Method D Step-2 Top-9):**
- Method H retrieves using $z = \text{normalize}(q + w x_{h_1})$ with max-cosine fusion. Method H' uses reciprocal rank fusion (RRF $k=60$).
- Full Test Set: Method H All@10 = `17.33%`, Hop-2@10 = `26.67%`
- Step-1-Correct Subset (N=128): Method H Hop-2 in top-9 = `33.59%`, Method D Step-2 in top-9 = `33.59%` (Exact Identity: `True`).

**Comparison Questions Polarization Analysis:**
- [Flagged: N = 0 < 30] No comparison queries present in this split.

**Mechanism Test (Bridge-Type Questions Only: Bridge Entity Named vs Not Named in Hop-1 Passage):**
| Condition | Count | Method D All@10 | Method D' All@10 | Method E All@10 | Paired Diff (D - E) [95% CI] | Paired Diff (D' - E) [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Bridge Entity Named in Hop-1 Text | 93 | 29.03% | 30.11% | 29.03% | +0.00% [-4.30%, +4.30%] | +1.08% [-3.23%, +5.38%] |
| Bridge Entity Not Named in Hop-1 Text | 207 | 24.64% | 25.60% | 26.57% | -1.93% [-4.83%, +0.48%] | -0.97% [-4.35%, +2.42%] |

##### 2WikiMultiHopQA (Corpus N = 3,196, Dev N = 200, Test N = 300)
| Retrieval Method | All@5 [95% CI] | All@10 [95% CI] | Any@10 [95% CI] | Hop-1@10 [95% CI] | Hop-2@10 [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Method A: FlatCosine** | 34.00% [28.87%, 39.53%] | 42.67% [37.20%, 48.32%] | 100.00% [98.74%, 100.00%] | 70.00% [64.59%, 74.91%] | 72.00% [66.67%, 76.78%] |
| **Method B: Hopfield Control (n=1)** | 34.00% [28.87%, 39.53%] | 42.67% [37.20%, 48.32%] | 100.00% [98.74%, 100.00%] | 70.00% [64.59%, 74.91%] | 72.00% [66.67%, 76.78%] |
| **Method C: Hopfield Residual (beta=30.0, iter=1)** | 33.00% [27.92%, 38.51%] | 42.67% [37.20%, 48.32%] | 99.00% [97.10%, 99.66%] | 69.00% [63.55%, 73.97%] | 69.67% [64.24%, 74.59%] |
| **Method D: Designed Multi-Hop Hopfield (w=4.0)** | 37.67% [32.37%, 43.27%] | 50.00% [44.38%, 55.62%] | 99.33% [97.60%, 99.82%] | 73.67% [68.41%, 78.33%] | 76.00% [70.86%, 80.48%] |
| **Method D': Designed Multi-Hop Hopfield (RRF k=60) (w=4.0)** | 22.67% [18.29%, 27.73%] | 52.67% [47.02%, 58.25%] | 99.67% [98.14%, 99.94%] | 74.67% [69.45%, 79.26%] | 77.00% [71.91%, 81.40%] |
| **Method D Ablation: Rocchio k=1 + Masking (alpha=4.0)** | 37.67% [32.37%, 43.27%] | 50.00% [44.38%, 55.62%] | 99.33% [97.60%, 99.82%] | 73.67% [68.41%, 78.33%] | 76.00% [70.86%, 80.48%] |
| **Method E: Iterative Text Baseline** | 43.00% [37.52%, 48.66%] | 55.00% [49.34%, 60.53%] | 100.00% [98.74%, 100.00%] | 76.67% [71.56%, 81.10%] | 79.33% [74.39%, 83.53%] |
| **Method F: Rocchio PRF (alpha=0.3, k=1)** | 31.33% [26.35%, 36.79%] | 44.00% [38.49%, 49.66%] | 99.67% [98.14%, 99.94%] | 71.00% [65.63%, 75.84%] | 71.33% [65.97%, 76.16%] |
| **Method G1: BM25** | 21.00% [16.77%, 25.96%] | 28.33% [23.53%, 33.68%] | 90.33% [86.46%, 93.18%] | 57.00% [51.34%, 62.48%] | 59.67% [54.03%, 65.06%] |
| **Method G2: HybridRRF** | 31.00% [26.03%, 36.45%] | 41.33% [35.90%, 46.98%] | 99.33% [97.60%, 99.82%] | 69.00% [63.55%, 73.97%] | 70.67% [65.28%, 75.53%] |
| **Method H: Oracle hop-1 for vector mixing (not an upper bound for E) (w=4.0)** | 36.00% [30.78%, 41.58%] | 44.67% [39.14%, 50.32%] | 100.00% [98.74%, 100.00%] | 100.00% [98.74%, 100.00%] | 46.67% [41.10%, 52.32%] |
| **Method H': Oracle hop-1 (RRF k=60) (w=4.0)** | 40.67% [35.26%, 46.31%] | 68.67% [63.21%, 73.65%] | 100.00% [98.74%, 100.00%] | 100.00% [98.74%, 100.00%] | 77.33% [72.27%, 81.71%] |

**Paired Bootstrap Differences (All-Supporting@10, B=20,000 resamples):**
- **Method D (Designed Multi-Hop Hopfield) vs Method E (Iterative Text Baseline)**: mean diff = `-5.00%` [-8.33%, -2.00%] (Significant)
- **Method D' (Designed Multi-Hop Hopfield RRF k=60) vs Method E (Iterative Text Baseline)**: mean diff = `-2.33%` [-5.33%, +0.67%] (Not Significant)
- **Method D (Designed Multi-Hop Hopfield) vs Method A (FlatCosine Single-Shot)**: mean diff = `+7.33%` [+2.67%, +12.00%] (Significant)
- **Method D' (Designed Multi-Hop Hopfield RRF k=60) vs Method A (FlatCosine Single-Shot)**: mean diff = `+10.00%` [+5.67%, +14.33%] (Significant)
- **D_vs_strongest_non_oracle**: mean diff = `-5.00%` [-8.33%, -2.00%] (Significant)
- **D_prime_vs_strongest_non_oracle**: mean diff = `-2.33%` [-5.33%, +0.67%] (Not Significant)

**Method H & H' Reconciliation (Hop-1 at Rank 1, Step 2 Top-9 vs Method D Step-2 Top-9):**
- Method H retrieves using $z = \text{normalize}(q + w x_{h_1})$ with max-cosine fusion. Method H' uses reciprocal rank fusion (RRF $k=60$).
- Full Test Set: Method H All@10 = `44.67%`, Hop-2@10 = `46.67%`
- Step-1-Correct Subset (N=134): Method H Hop-2 in top-9 = `47.01%`, Method D Step-2 in top-9 = `47.01%` (Exact Identity: `True`).

**Comparison Questions Polarization Analysis:**
- Count: 129
- Inter-passage cos(p_A, p_B): `0.1885`
- Initial cos(q, p_A): `0.5544`, Initial cos(q, p_B): `0.3899`
- Mixed cos(z, p_A): `0.9838`, Mixed cos(z, p_B): `0.2465` (Polarization Gap = `+0.7373`)

**Mechanism Test (Bridge-Type Questions Only: Bridge Entity Named vs Not Named in Hop-1 Passage):**
| Condition | Count | Method D All@10 | Method D' All@10 | Method E All@10 | Paired Diff (D - E) [95% CI] | Paired Diff (D' - E) [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Bridge Entity Named in Hop-1 Text | 82 | 58.54% | 60.98% | 63.41% | -4.88% [-10.98%, +0.00%] | -2.44% [-8.54%, +3.66%] |
| Bridge Entity Not Named in Hop-1 Text | 89 | 55.06% | 56.18% | 61.80% | -6.74% [-13.48%, +0.00%] | -5.62% [-11.24%, +0.00%] |

<!-- END BENCHMARK TABLES -->

---

## 📁 Project Structure

```
Associative-Memory-QA/
├── api.py                              # FastAPI server (QA, uploads, chats, visual studio, study decks)
├── app.py                              # Standalone Streamlit UI
├── train_projection.py                 # Query projection training script
├── requirements.txt                    # Full dependencies (app + benchmarks + Streamlit)
├── requirements-deploy.txt             # Production FastAPI container dependencies
├── Dockerfile                          # Container image definition (Cloud Run / Docker)
├── docker-compose.yml                  # Multi-service stack (FastAPI + Ollama)
├── pytest.ini                          # Pytest configuration
├── static/
│   ├── index.html                      # Main Web Platform UI (Chat, Uploads, Knowledge Graph, Visual Studio)
│   ├── benchmark_dashboard.js          # Interactive Scientific Benchmark Dashboard frontend
│   └── vendor/                         # Vendored offline assets (KaTeX, Marked, Mermaid, Plotly)
├── core/
│   ├── pipeline.py                     # HopfieldQAPipeline & PipelineConfig orchestrator
│   ├── hopfield_torch.py               # PyTorchHopfieldMemory, sparsemax & QueryProjectionLayer
│   ├── associative_engine.py           # HopfieldAssociativeEngine (multi-hop attractor dynamics)
│   ├── hopfield_hierarchical.py        # HierarchicalHopfieldMemory
│   ├── embeddings.py                   # DocumentChunker + EmbeddingEngine (all-MiniLM-L6-v2)
│   ├── query_handler.py                # QueryProcessor (cleaning, noise detection, variants)
│   ├── llm_provider.py                 # Pluggable LLM providers (Ollama, OpenAI/Groq/Gemini, Offline, Mock)
│   ├── generative_synthesizer.py       # GenerativeRAGSynthesizer (grounded synthesis & claims)
│   ├── answer_generator.py             # Deterministic extractive/template answer generator
│   ├── citation_validator.py           # Inline [E#] claim & citation verification
│   ├── evidence_deduplicator.py        # Chunk deduplication diagnostics
│   ├── format_detector.py              # Query intent & exam/format detection
│   ├── format_guidance.py              # Structured answer format templates
│   ├── multimodal_reader.py            # PDF, DOCX, PPTX, XLSX, CSV, TXT, MD & image extraction
│   ├── vision_provider.py              # Page/diagram vision summaries
│   ├── vqa.py                          # Visual question answering helpers
│   ├── web_search.py                   # DuckDuckGo, Wikipedia, Composite & Mock web search
│   ├── retrieval_coordinator.py        # SufficiencyEvaluator & hybrid local/web coordinator
│   ├── knowledge_memory.py             # Persistent web knowledge memory store
│   ├── knowledge_graph.py              # Entity & topic graph builder
│   ├── visual_studio.py                # Diagram & concept visualization generator
│   ├── study_assistant.py              # Flashcard & study deck generator
│   ├── chat_manager.py                 # Persistent multi-chat session manager
│   ├── bitemporal_graph.py             # Bitemporal legal validity graph
│   ├── hybrid_retriever.py             # Router between Hopfield memory and temporal graph
│   ├── benchmark_api.py                # FastAPI router (/api/benchmarks/*) & localhost runner
│   ├── verdict_rules.py                # Pre-registered statistical verdict rules
│   ├── demo_engine.py                  # Benchmark demo & explorer helpers
│   └── memory/                         # Pluggable retrieval backends (FlatCosine, BM25, FAISS, Hopfield, RRF, Reranker)
├── benchmarks/                         # Phase 0–5, BEIR, HotpotQA, MuSiQue, 2Wiki, eCFR & scaling scripts
├── results/                            # Committed benchmark JSON outputs, registry.json & static snapshot
├── scripts/                            # Table/snapshot generators, index builders & report printers
├── docs/                               # METHOD.md, DASHBOARD.md, equation_notes.md, open_items.md
├── models/                             # Trained projection weights (projection_squad.pt)
├── notebooks/                          # Verification & benchmark replication notebooks
├── tests/                              # 28 pytest suites covering retrieval, API, dashboard & synthesis
└── utils/
    ├── file_utils.py                   # Multi-format document text extraction
    └── visualization.py                # Plotly visualizations for Streamlit UI
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(For the FastAPI server container without benchmark/Streamlit extras, use `pip install -r requirements-deploy.txt`.)*

### 2. Launch the FastAPI Web Platform & Benchmark Dashboard (Recommended)
```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.
- **Inference Mode:** By default, the server connects to local Ollama (`http://localhost:11434/v1` with `llama3.2`). If Ollama is not installed, open **Model & Inference Settings** in the UI and select **Offline (`100% Private`)** for deterministic grounded extraction, or configure **Groq**, **OpenAI**, **Gemini**, or a **Custom** OpenAI-compatible URL.
- **Benchmark Runner (Optional):** To execute live benchmark presets (`self_test`, `smoke`, `full`) from the **Scientific Benchmarks** tab on localhost, set `BENCH_RUNNER_ENABLED=1` before launching Uvicorn (see [`docs/DASHBOARD.md`](docs/DASHBOARD.md)).

```powershell
# Windows PowerShell with Benchmark Runner + Offline Deterministic Default
$env:BENCH_RUNNER_ENABLED = "1"
$env:LLM_PROVIDER = "deterministic"
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

### 3. Alternative: Launch the Standalone Streamlit UI
```bash
streamlit run app.py
```

### 4. Programmatic Usage
```python
from core.pipeline import HopfieldQAPipeline, PipelineConfig

config = PipelineConfig(
    embedding_model="all-MiniLM-L6-v2",
    chunk_size=512,
    chunk_overlap=64,
    hopfield_beta=8.0,
    hopfield_n_iter=1,
    top_k=5,
    use_fusion=True,
    llm_provider="deterministic",  # or "ollama", "openai", "mock"
)

pipeline = HopfieldQAPipeline(config)
pipeline.add_document("Modern Hopfield networks store exponentially many continuous patterns.", source="notes.txt")

result = pipeline.query("How many patterns can Modern Hopfield networks store?")
print(result.answer.answer)
print(f"Confidence: {result.answer.confidence:.2%}")
print(f"Latency: {result.total_time_ms:.1f} ms")
```

### 5. Run the Test Suite & Regenerate Benchmark Artifacts
```bash
# Run unit and integration tests
pytest tests/

# Regenerate README benchmark tables from results/*.json
python scripts/generate_readme_tables.py --update-readme

# Regenerate standalone offline benchmark HTML snapshot
python scripts/generate_static_snapshot.py
```

---

## ⚙️ Key Parameters & Environment Variables

### `PipelineConfig` Defaults (`core/pipeline.py`)

| Parameter | Default | Description |
|---|---|---|
| `embedding_model` | `"all-MiniLM-L6-v2"` | SentenceTransformer backbone (`d = 384`) |
| `hopfield_beta` | `8.0` | Inverse temperature controlling attractor sharpness |
| `hopfield_n_iter` | `1` | Number of Hopfield relaxation iterations |
| `chunk_size` / `chunk_overlap` | `512` / `64` | Document chunking window and overlap |
| `top_k` | `5` | Number of retrieved evidence passages |
| `use_fusion` | `True` | Multi-query variant Reciprocal Rank Fusion (RRF) |
| `default_retriever` | `"hopfield"` | Retrieval mode: `"hopfield"`, `"dense"`, or `"hybrid"` |

### Environment Variables (`api.py` & `core/llm_provider.py`)

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `"ollama"` (or auto-detected from API keys) | `"ollama"`, `"openai"`, `"mock"`, or `"deterministic"` |
| `LLM_BASE_URL` | `"http://localhost:11434/v1"` | OpenAI-compatible or Ollama endpoint URL |
| `LLM_MODEL` | `"llama3.2"` | Model identifier for the active provider |
| `LLM_FALLBACK_TO_DETERMINISTIC` | `"false"` | Fallback to grounded deterministic extraction if LLM is unreachable |
| `WEB_SEARCH_ENABLED` | `"true"` (in `api.py`) | Enable sufficiency-gated web search fallback |
| `BENCH_RUNNER_ENABLED` | `"0"` | Set to `"1"` to enable localhost benchmark execution in the dashboard |

---

## 🧩 Key Features

- **Modern Hopfield & Multi-Hop Retrieval** — PyTorch-backed continuous associative memory (`softmax` and `sparsemax` energies), iterative residual/momentum dynamics, multi-hop vector mixing, and optional trained query projection (`models/projection_squad.pt`).
- **Interactive Web Workspace (`api.py` + `static/index.html`)** — Multi-chat session history, document management, Visual Studio diagram generation, Study Assistant flashcard decks, and entity/topic Knowledge Graph exploration.
- **Scientific Benchmark Dashboard (`static/benchmark_dashboard.js`)** — Provenance-tracked audit UI backed by `results/registry.json` and `core/benchmark_api.py` with zero hardcoded metrics, vendored offline assets (`static/vendor/`), and an exportable static snapshot (`results/benchmark_snapshot.html`).
- **Pluggable LLM & 100% Offline Grounded Mode** — Supports local Ollama, OpenAI, Groq, Gemini, custom OpenAI-compatible endpoints, and zero-network deterministic grounded extraction with inline `[E#]` citation validation.
- **Multimodal Document Ingestion** — Extracts structured text, tables, and page metadata from PDF, DOCX, PPTX, XLSX, CSV, TXT, MD, and image files.
- **Sufficiency-Gated Web Augmentation** — Evaluates local retrieval sufficiency before optionally querying DuckDuckGo/Wikipedia and caching verified snippets in persistent knowledge memory.
- **Experimental Bitemporal Legal Router** — Evaluates valid-time and transaction-time amendment chains in `core/bitemporal_graph.py` and `core/hybrid_retriever.py` (see `benchmarks/run_legal_amendments.py`).

---

## 🐳 Docker & Cloud Deployment

### Docker (Single Container — Offline Grounded Mode)
`Dockerfile` pre-downloads `all-MiniLM-L6-v2` at build time and runs `api:app` with `LLM_PROVIDER=mock` and `LLM_FALLBACK_TO_DETERMINISTIC=true`:

```bash
docker build -t hopfield-qa .
docker run -p 8080:8080 hopfield-qa
```
Open **http://localhost:8080**.

### Docker Compose (FastAPI + Local Ollama)
`docker-compose.yml` launches both `ollama/ollama` (port `11434`) and `hopfield-qa` (port `8000`) configured with `LLM_MODEL=llama3.2:1b`:

```bash
docker compose up --build
```
Open **http://localhost:8000**.

### Free-Tier Deployment on Google Cloud Run

Cloud Run has a monthly free allowance for request-based services, which can cover a small demo; see the [Cloud Run pricing docs](https://cloud.google.com/run/pricing). A Google Cloud billing account is required, and source deployments also use Cloud Build and Artifact Registry.

1. Install the Google Cloud CLI, sign in with `gcloud auth login`, create/select a project, and enable billing.
2. From the repository root in PowerShell, deploy:

   ```powershell
   gcloud config set project YOUR_PROJECT_ID
   gcloud run deploy hopfield-qa `
     --source . `
     --region asia-south1 `
     --allow-unauthenticated `
     --memory 2Gi `
     --cpu 2 `
     --concurrency 1 `
     --min 0 `
     --max 1 `
     --timeout 300 `
     --set-env-vars LLM_PROVIDER=mock,LLM_FALLBACK_TO_DETERMINISTIC=true,WEB_SEARCH_ENABLED=false
   ```

3. Open the HTTPS service URL printed by `gcloud`. Note that Cloud Run instances have an ephemeral filesystem and share one in-memory document index/chat store without per-user authentication; use only for public demo documents.

---

## 📖 Documentation & References

### Project Docs
- [`docs/METHOD.md`](docs/METHOD.md) — Mathematical derivations, update-rule equivalence, and multi-hop analysis
- [`docs/DASHBOARD.md`](docs/DASHBOARD.md) — Scientific Benchmark Dashboard user & security guide
- [`docs/equation_notes.md`](docs/equation_notes.md) — Equation notes and formulation details
- [`docs/open_items.md`](docs/open_items.md) — Tracked open items and empirical caveats

### Academic References
1. Ramsauer et al. (2021). *"Hopfield Networks is All You Need."* ICLR 2021.
2. Hopfield, J.J. (1982). *"Neural networks and physical systems with emergent collective computational abilities."* PNAS.
3. Lewis et al. (2020). *"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks."* NeurIPS 2020.
4. Vaswani et al. (2017). *"Attention is All You Need."* NeurIPS 2017.

