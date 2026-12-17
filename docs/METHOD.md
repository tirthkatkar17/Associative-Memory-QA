# Mathematical Foundations and Retrieval Architecture

This document specifies the exact equations, energy functions, update rules, and retrieval formulations implemented in `core/memory/`.

---

## 1. Modern Hopfield Continuous Energy Function

Following Ramsauer et al. (2020), the continuous Modern Hopfield Network defines an energy landscape over a continuous probe state $z \in \mathbb{R}^d$ and stored memory patterns $X = [x_1, \dots, x_N]^T \in \mathbb{R}^{N \times d}$ (with $\|x_i\|_2 = 1$):

$$E(z) = -\frac{1}{\beta} \log \sum_{i=1}^N \exp(\beta x_i^T z) + \frac{1}{2} \|z\|_2^2 + \frac{1}{\beta} \log N + \frac{1}{2} M^2$$

where:
- $\beta > 0$ is the inverse temperature parameter governing the sharpness of attractor basins.
- $\text{lse}(\beta X^T z) = \log \sum_{i=1}^N \exp(\beta x_i^T z)$ is the LogSumExp function.
- When $z$ is constrained to the unit sphere ($\|z\|_2 = 1$), the quadratic penalty $\frac{1}{2} \|z\|_2^2 = \frac{1}{2}$ is constant, and energy minimization corresponds directly to maximizing the softmax partition function over pattern alignments.

---

## 2. Attractor Readout and Attention Dynamics

Given a probe state $z^{(t)} \in \mathbb{R}^d$ at iteration $t$, the inner product projection onto all stored memory patterns is:

$$p_i^{(t)} = x_i^T z^{(t)}, \quad p^{(t)} = X z^{(t)} \in \mathbb{R}^N$$

The activation attention weights over memory patterns are:

$$a^{(t)} = \text{softmax}\left(\beta p^{(t)}\right) = \frac{\exp(\beta X z^{(t)})}{\sum_{j=1}^N \exp(\beta x_j^T z^{(t)})}$$

The associative readout vector $u^{(t)} \in \mathbb{R}^d$ is the weighted linear combination of stored patterns:

$$u^{(t)} = X^T a^{(t)} = \sum_{i=1}^N a_i^{(t)} x_i$$

---

## 3. Consolidated Relaxation Update Rules

To prevent attractor collapse (where the state collapses into a single dominant pattern across multiple iterations) and ensure numerical stability on text embedding manifolds, we consolidate the iterative dynamics into two clearly parameterized rules:

### 3.1. Residual Update Rule (`update_rule="residual"`, `update_rule="legacy_residual"`)
Inspired by transformer residual connections, the update adds a weighted fraction $\gamma$ of the associative readout to the current probe state before projecting back to the unit sphere:

$$z^{(t+1)} = \frac{z^{(t)} + \gamma u^{(t)}}{\|z^{(t)} + \gamma u^{(t)}\|_2}$$

where $\gamma = \text{residual\_weight} \in (0, \infty)$ (default $\gamma = 1.0$, which reproduces the original `core/hopfield_torch.py` implementation where $z^{(t+1)} = \text{normalize}(z^{(t)} + u^{(t)})$).

### 3.2. Alpha-Momentum Update Rule (`update_rule="momentum"`, `update_rule="legacy_momentum"`)
Formulates the update as a convex combination between the current state and the associative readout:

$$z^{(t+1)} = \frac{(1 - \alpha) z^{(t)} + \alpha u^{(t)}}{\|(1 - \alpha) z^{(t)} + \alpha u^{(t)}\|_2}$$

where $\alpha = \text{momentum\_alpha} \in (0, 1]$ (default $\alpha = 0.7$).

In legacy mode (`update_rule="legacy_momentum"`), $u^{(t)}$ is **unnormalized** (`normalize_readout=False`), reproducing the original `core/associative_engine.py` implementation.

### 3.3. Update Rule Equivalence and Readout Normalization Analysis
- **Exact Directional Equivalence:** When the readout vector $u^{(t)}$ is unnormalized, the residual formulation $z^{(t)} + \gamma u^{(t)}$ and the momentum formulation $(1 - \alpha) z^{(t)} + \alpha u^{(t)}$ point in the **exact same direction** if and only if:
  $$\alpha = \frac{\gamma}{1 + \gamma} \iff \gamma = \frac{\alpha}{1 - \alpha}$$
  Under this parameterization, their $L_2$-sphere normalized states $z^{(t+1)}$ are algebraically identical.
- **Why Readout Normalization Breaks Equivalence:** If one normalizes the readout $\hat{u} = u / \|u\|_2$, equivalence no longer holds. Because $u = \sum_i a_i x_i$ is a convex combination of unit vectors, $\|u\|_2 \le 1$ measures attractor sharpness:
  - If attention is focused on one pattern, $\|u\|_2 \approx 1$.
  - If attention is uniformly diffused across $N$ mutually orthogonal patterns, $\|u\|_2 = 1 / \sqrt{N}$.
  Dividing by $\|u\|_2$ scales up diffuse noise by $\sqrt{N}$, which destabilizes retrieval. The original `core/associative_engine.py` intentionally left $u$ unnormalized so that low-confidence diffuse readouts exert negligible pull on the state.
- **Single-Iteration Equivalence ($n_{\text{iter}} = 1$):**
  For a single retrieval step ($n_{\text{iter}} = 1$), ranking documents by Hopfield attention $a_i^{(0)}$ is strictly identical to ranking by raw cosine similarity $x_i^T z^{(0)}$, because $\text{softmax}(\beta \cdot)$ is a strictly monotonic transformation of scalar dot products.

---

## 4. Hybrid Reciprocal Rank Fusion (RRF)

For combining dense vector retrieval with sparse lexical retrieval (BM25), the hybrid layer computes parameter-free rank fusion:

$$\text{RRF}(d) = \sum_{m \in \mathcal{M}} \frac{w_m}{k_0 + r_m(d)}$$

where:
- $\mathcal{M} = \{\text{dense}, \text{sparse}\}$
- $r_m(d) \in \{1, 2, \dots\}$ is the 1-based rank of document $d$ in system $m$.
- $k_0$ is the smoothing constant (default $k_0 = 60$).
- $w_m$ is the modality weight (default $w_{\text{dense}} = 1.0, w_{\text{sparse}} = 1.0$).

---

## 5. LexicalBoost Reweighting Formulation

The modular lexical boost wrapper reweights candidate scores $s(d)$ from any backend based on entity salient token overlap:

$$s_{\text{boosted}}(d) = s(d) \times \mu(d)$$

$$\mu(d) = \begin{cases} 
1.0 + \lambda_{\text{entity}} \cdot \text{overlap}(q, d), & \text{if } \text{overlap}(q, d) > 0 \\ 
0.3 \times w_{\text{source}}(d), & \text{if } \text{overlap}(q, d) = 0 \text{ and } \max_{d'} \text{overlap} > 0 \\
1.0, & \text{otherwise}
\end{cases}$$

where:
- $\text{overlap}(q, d) = \frac{|\text{entities}(q) \cap \text{tokens}(d)|}{|\text{entities}(q)|} \in [0, 1]$.
- $\lambda_{\text{entity}}$ is the entity boost multiplier (default 3.0).
- $w_{\text{source}}(d) = 1.0$ if document $d$ shares a source document with any entity-matching candidate, otherwise $0.005$ (penalizing foreign document drift).


---

## 7. Scaling Sweep, Fair Timing & Inference Evaluation Audit

### 7.1 Scaling Sweep Data & ANN Verification Audit
In initial synthetic scaling tests, vectors sampled from isotropic Gaussian distributions on the sphere ($S^{d-1}$, $d=384$) exhibited severe dimensional concentration: all pairwise dot products concentrated tightly around $0 \pm 1/\sqrt{384} \approx 0 \pm 0.051$. Under these synthetic conditions, true nearest neighbor distances differed by less than $10^{-3}$, degrading graph-based search (FaissHNSW).

When evaluated on **real semantic text embeddings** (`sentence-transformers/all-MiniLM-L6-v2`, $d=384$) across $N = 10,000$ passages from the SQuAD corpus:
- **FaissHNSW-CPU** ($M=32, \text{efConstruction}=64, \text{efSearch}=64$):
  - **`overlap@10_exact_cosine`**: **99.52%** (passing the $\ge 0.95$ gate).
  - **`gold_recall@10`**: **91.10%**.
  - **Latency**: p50 = **0.18 ms**, p95 = **0.37 ms**.
- **FaissIVF-CPU** ($nlist=100, nprobe=10$):
  - **`overlap@10_exact_cosine`**: **95.18%**.
  - **`gold_recall@10`**: **86.10%**.
  - **Latency**: p50 = **0.16 ms**, p95 = **0.29 ms**.

### 7.2 Fair Timing Benchmark (1,000 Real Labeled Queries, Warmup 50)
Hardware: Intel Host CPU / NVIDIA GeForce GTX 1650 (4.0 GB VRAM).

| Backend | Device | Build Time (s) | p50 Latency (ms) | p95 Latency (ms) | Overlap@10 vs Cosine | Gold Recall@10 | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FlatCosine-CPU** | CPU | 0.014 | 2.18 | 5.13 | 100.00% | **91.70%** | 0.0 MB |
| **FlatCosine-GPU** | CUDA | 0.123 | **1.42** | **2.21** | 100.00% | **91.70%** | 52.1 MB |
| **FaissHNSW-CPU** | CPU | 0.468 | **0.18** | **0.37** | 99.52% | 91.10% | 0.0 MB |
| **FaissIVF-CPU** | CPU | 0.201 | **0.16** | **0.29** | 95.18% | 86.10% | 0.0 MB |
| **Hopfield-CPU ($n_{\text{iter}}=1$)** | CPU | 0.014 | 3.87 | 6.49 | 100.00% | **91.70%** | 0.0 MB |
| **Hopfield-GPU ($n_{\text{iter}}=1$)** | CUDA | 0.027 | 3.39 | 4.51 | 100.00% | **91.70%** | 52.3 MB |
| **Hopfield-CPU ($n_{\text{iter}}=3$)** | CPU | 0.018 | 11.55 | 16.58 | 75.83% | 82.50% | 0.0 MB |
| **Hopfield-GPU ($n_{\text{iter}}=3$)** | CUDA | 0.024 | 4.61 | 5.73 | 75.83% | 82.50% | 52.3 MB |

### 7.3 Extrapolation to N = 1,000,000 Chunks
*(Note: Explicit mathematical/hardware extrapolation counting BOTH streaming matmuls per iteration, not an empirical execution)*
- Raw vectors: $1,000,000 \times 384 \times 4\text{ bytes} = 1,464.84\text{ MB} = 1.465\text{ GB}$.
- GPU VRAM footprint: ~1.61 GB (comfortably fits within GTX 1650 4.0 GB VRAM).
- GPU Streaming Bandwidth Analysis:
  - For $n_{\text{iter}}=1$: Single scores projection $p = X z$ streams $1.465\text{ GB}$ at $128\text{ GB/s} \to 11.45\text{ ms} + \text{top-}k \approx 14.2\text{ ms}$.
  - For $n_{\text{iter}}=3$: Each iteration performs **two** full matmuls: (1) scores projection $p = X z$ ($1.465\text{ GB}$) and (2) associative readout $u = X^T a$ ($1.465\text{ GB}$). Total memory traffic is $2 \times 1.465\text{ GB} = 2.93\text{ GB}$ per iteration. At $128\text{ GB/s}$ (GTX 1650 memory bus limit), streaming $2.93\text{ GB}$ takes $22.89\text{ ms}$ per iteration. For 3 iterations, hardware lower bound is $3 \times 22.89\text{ ms} = 68.67\text{ ms} \to \text{p50} \approx 72.0\text{ ms}$.
- HNSW Graph: Estimated build time $\approx 288\text{ s}$ ($\approx 4.8\text{ min}$); RAM $\approx 1.83\text{ GB}$; query latency $\approx 0.24\text{ ms}$.

### 7.4 Dropout & Deterministic Evaluation Audit
- **SQuAD**:
  - With Dropout Active (`training` mode, historical baseline): **MRR = 0.9375** (reproducing the historical table).
  - With Dropout Disabled (`eval()` mode, proper deterministic inference): **MRR = 0.9271**.
- **HotpotQA**:
  - Training mode: **MRR = 0.7633**, Recall = **0.87**.
  - Eval mode: **MRR = 0.7633**, Recall = **0.86**.

---

## 8. Phase 3: Comprehensive Multi-Domain Evaluation, Robustness & State Drift

### 8.1 Empirical Benchmark Suite
Evaluated across three distinct retrieval paradigms:
1. **BEIR SciFact** (5,183 scientific abstracts, biomedical claims)
2. **BEIR NFCorpus** (3,633 medical records, nutrition/clinical trials)
3. **HotpotQA** (4,934 multi-hop Wikipedia contexts)

### 8.2 Dev-Split Hyperparameter Tuning Protocol
Hyperparameters ($\beta \in \{1.0, 8.0, 30.0\}$, $n_{\text{iter}} \in \{1, 3, 5\}$, $\text{update\_rule} \in \{\text{residual}, \text{legacy\_momentum}\}$) were selected strictly on held-out dev splits ($N = 200$ queries) prior to test split evaluation:
- **SciFact**: $\beta=1.0, n_{\text{iter}}=1, \text{residual}$ (nDCG@10 = 67.50%). Multi-step iterations cause state drift.
- **NFCorpus**: $\beta=30.0, n_{\text{iter}}=3, \text{residual}$ (nDCG@10 = 29.45%). High inverse temperature $\beta=30$ sharpens attention around relevant clinical evidence, outperforming FlatCosine (32.20%) on test split with 33.32% nDCG@10.
- **HotpotQA**: $\beta=1.0, n_{\text{iter}}=1, \text{residual}$ (nDCG@10 = 74.54%). Single step avoids multi-hop entity drift.

### 8.3 State-Drift Hypothesis Test
When testing the hypothesis for why Hopfield $n_{\text{iter}}=3$ can underperform Exact Cosine on dense multi-hop corpora:
- Across 93 queries where Cosine succeeds (gold in top-10) but Hopfield $n=3$ fails:
  - Iteration $t=0$: Gold Rank 5.2, Cos($z_0, z_0$) = 1.000, 100% in top-10.
  - Iteration $t=1$: Gold Rank 10.3, Cos($z_1, z_0$) = 0.969, 63.4% in top-10.
  - Iteration $t=2$: Gold Rank 31.5, Cos($z_2, z_0$) = 0.897, 0.0% in top-10.
  - Iteration $t=3$: Gold Rank 104.5, Cos($z_3, z_0$) = 0.810, 0.0% in top-10.
- **Root Cause**: Without query anchor conditioning ($z^{(t+1)} = (1-\lambda)z^{(0)} + \lambda u^{(t)}$), unconstrained continuous relaxation allows the probe vector to be pulled into high-density false-positive basins (e.g. repetitive abbreviations), rotating the query representation $19\%$ away from $z^{(0)}$.

### 8.4 Hard Distractor Sweep
Injected near-duplicate / paraphrased distractors ($\cos \approx 0.91$) at counts $D \in \{0, 1, 2, 5, 10, 20\}$.
BM25 recall@10 collapsed from 90.5% down to 25.3% (-65.2% drop) due to inverted document frequency dilution and lexical saturation. In contrast, FlatCosine and Hopfield retained ~75% recall, exhibiting strong semantic robustness to near-duplicates.

---

## 9. Phase 5: Bitemporal Memory, Fairness Ablations & Evaluation Tightening

### 9.1 Bitemporal Metadata Table Formulation
In dynamic legal contracts, commercial leases, and regulatory codes, documents undergo amendments over time. Standard vector databases ignore time entirely, retrieving superseded or future versions based on raw semantic similarity. The bitemporal metadata table component (implemented in `core/bitemporal_graph.py` as `BiTemporalGraph`) models two orthogonal temporal dimensions per clause $c$:
1. **Valid Time ($T_v = [v_{\text{from}}, v_{\text{to}})$)**: The interval during which the rule or clause was legally in force in the real world.
2. **Transaction Time ($T_x = [\tau_{\text{from}}, \tau_{\text{to}})$)**: The interval during which the fact was recorded in the database system (allowing point-in-time "as-of" historical audits).

### 9.2 Fair Tabular Baseline vs Graph Traversal (`FlatTable-SameRules`)
To isolate whether a graph data structure (DAG of supersession edges) provides any empirical retrieval gain over a relational flat table:
- **`FlatTable-SameRules`**: A tabular metadata representation with foreign-key columns (`supersedes_id`, `superseded_by_id`) and temporal intervals. It implements the exact same rules as the graph router:
  - Point-in-time validity: $v_{\text{from}} \le t < v_{\text{to}}$.
  - Interval overlap: $\max(v_{\text{from}}, t_{\text{start}}) < \min(v_{\text{to}}, t_{\text{end}})$, weighted by duration overlap ratio.
  - Transaction-time as-of filtering: $\tau_{\text{from}} \le \tau_{\text{as\_of}} < \tau_{\text{to}}$.
  - Implicit lineage ("before the amendment"): Resolves predecessor via foreign-key lookup `clause.supersedes_id` on the currently active version.
  - Untimed queries: Defaults to the version currently active at evaluation date.
- **Empirical Finding**: Across all 5 benchmark corpora (Held-out Contracts, Held-out Regulations, eCFR Title 17, and Development sets), `LegalHybridRetriever` and `FlatTable-SameRules` produce **identical retrieval accuracy to the hundredth of a percent** (mean paired difference = **+0.00% [0.00%, 0.00%]**, $B=20,000$).
- **Conclusion**: **BiTemporalGraph adds no accuracy over a relational table with the same rules.** The entire empirical advantage over naive vector search (+58% to +82%) is driven by:
  1. Intent and temporal entity parsing from natural language queries.
  2. Temporal validity interval filtering.
  3. Relational predecessor lookup for implicit amendment references.

### 9.3 Dev/Test Hygiene Protocol & Oracle Accuracy Shift Explanation
To eliminate overfitting and circularity from manual router development:
- **Novel Held-Out Test Corpora (Seed 2026)**: Generated with 10 completely unseen contract/regulatory topics (e.g., carbon credits, AI compute allocations, satellite spectrum leasing, dark fiber IRUs, subsea cables, biotechnology material transfer, algorithmic trading co-location, LNG bunkering, space payload launches, offshore renewable energy) and novel phrasing templates.
- **Reporting Separation**: All primary headline metrics are reported strictly on the new held-out test corpora. All previous benchmark results are explicitly labeled as *"Used in Development"*.
- **Regulations Oracle Accuracy Shift (98.33% vs 96.67%)**:
  - In `Regulations (Used in Development, Seed 1337)`: `FlatTable-SameRules` and `LegalHybridRetriever` achieved **98.33%** (295/300 hits) because queries were written with familiar development templates matching the parser regexes (98.33% intent parse accuracy).
  - In `Held-Out Regulations (Seed 2026, Novel Topics & Phrasings)`: The strongest oracle baseline (`Filtered-HybridRRF`) achieved **96.67%** (290/300 hits). Even with perfect ground-truth date filtering, the candidate pool contains 10 novel technical domains with high cross-subparagraph terminological density. Dense + sparse RRF confused 8 queries with another version of the same topic (0.0267 wrong-version error rate) and 2 queries with an adjacent topic (0.0067 off-topic rate). The $-1.67\%$ difference represents this natural dense/sparse ranking challenge on unseen regulatory domains.

### 9.4 Deterministic Evaluation Anchor
Dynamic calls to system time (`date.today()`) introduce non-determinism as real-world dates advance. All components (intent parser, graph queries, corpus generators, tabular baselines) parameterize time against a fixed evaluation anchor:
$$\text{DEFAULT\_EVAL\_DATE} = \text{datetime.date}(2026, 1, 1)$$
This date is recorded in all configuration files and benchmark output JSONs.

### 9.5 Real Regulatory Data Provenance (eCFR Title 17 Small Case Study)
- **Source & Endpoints**: Fetched directly from the official eCFR Versioner REST API (`https://www.ecfr.gov/api/versioner/v1/versions/title-17.json`) and section XML endpoint (`https://www.ecfr.gov/api/versioner/v1/full/{date}/title-17.xml?part={part}&section={section}`).
- **Actual Statutory Sections**: Sourced from CFTC General Regulations under Part 1:
  - § 1.10 (Financial reports of FCMs and introducing brokers, 5 versions: 2016 to 2020)
  - § 1.12 (Maintenance of minimum financial requirements, 4 versions: 2016 to 2024)
  - § 1.16 (Qualifications of accountants, 3 versions: 2016 to 2020)
  - § 1.26 (Deposit of instruments purchased with customer funds, 5 versions: 2016 to 2025)
  - § 1.31 (Books and records; keeping and inspection, 3 versions: 2016 to 2017)
  - § 1.32 (Segregated account daily computation, 4 versions: 2016 to 2025)
  - § 1.33 (Monthly and confirmation statements, 3 versions: 2016 to 2018)
  - § 1.52 (SRO adoption and surveillance of minimum financial requirements, 5 versions: 2016 to 2024)
- **Correction Regarding Earlier Section List**: An earlier prose summary mistakenly referenced a different hypothetical set of rules (1.35, 10b-5, 12b-2, 39.13, 144). The underlying cached JSON (`benchmarks/real_ecfr_corpus.json`) has always contained the exact 8 CFTC Part 1 sections listed above.
- **Full-Text Rebuild & Paragraph Chunking**: All 32 clauses across the 8 sections were audited and re-fetched from the eCFR API. While stored text in `benchmarks/real_ecfr_corpus.json` was truncated at 1,500 characters by the builder, full section texts range from 2,283 to 46,323 characters. Paragraph chunking (150 words per chunk, 30-word overlap) yields 922 chunks ($< 256$ tokens) and retrieval uses MaxSim ($\text{score}(q, c) = \max_{p \in c} \cos(q, p)$), preserving 100% of the statutory text.
- **Consecutive Version Text Equality Audit**: On truncated 1500-char text, 5 pairs appeared identical because their introductory subsection (a) preambles remained constant across amendments. On **full API text**, SHA-256 hashing confirms **0 consecutive versions are identical** (all 32 versions have distinct lengths and distinct hashes; statutory amendments took place in subsequent subsections).
- **Removal of Arbitrary Interval Duration Weight ($w=0.15 \to w=0.0$)**: While $w \ge 0.05$ boosted synthetic dev set interval accuracy because synthetic amendments occurred at uniform cadences across topics, on real eCFR data $w > 0$ severely degraded accuracy by boosting unamended multi-year clauses from unrelated statutory sections ahead of the gold clause. Setting $w=0.0$ removes this ad-hoc parameter, restores pure unweighted semantic similarity over the valid candidate pool, and raises eCFR `year_interval` Top-1 accuracy from 11.11% back to 22.22% (matching the strongest oracle baseline).
- **Set-Based Interval Metric (Sanity Check of Filter Definition)**: Evaluating whether the interval overlap condition recovers all candidate versions valid during the queried year yields 100.0% set recall and 25.0% set precision. This serves strictly as a mathematical sanity check that the filter predicate does not drop valid versions.
- **Why Router Accuracy Shifted from 72.34% to 65.96% in Earlier Runs**: In the initial router implementation, `year_interval` queries ranked overlapping nodes using unweighted cosine similarity. When the router was updated to prioritize longer-duration valid clauses by adding a duration weighting term ($+0.15 \times \frac{\text{overlap\_days}}{\text{total\_query\_days}}$), long-lived clauses covering 100% of the calendar year received a $+0.15$ score boost. On 3 queries where the gold clause was amended mid-year (governing ~58% of the year), a completely unchanged, multi-year clause from an unrelated section received the full $+0.15$ boost and outscored the gold clause, causing 3 queries out of 47 ($-6.38\%$) to miss Top-1 ($72.34\% \to 65.96\%$). With full-text paragraph chunking and $w=0.0$, LegalHybridRetriever achieves **61.70%** [47.43%, 74.21%], identically matching `FlatTable-SameRules` (+0.00% paired difference) and decisively outperforming Unfiltered FlatCosine (19.15%, +42.55% paired difference).
- **API vs Derived Fields**:
  - *From API*: `section`, `title`, `valid_from` (`amendment_date`), `valid_to` (subsequent version's date), `recorded_at` (`issue_date`), `text` (real statutory XML extracted via XPath).
  - *Derived*: `id` (e.g. `ecfr_sec_1_10_v1`), `topic_id`, `version`, relational foreign keys `supersedes_id` and `superseded_by_id`.
- **Scope & Label**: Labeled explicitly as a *"small case study ($N=47$)"*.

### 9.6 Statistical Methodology
- **Wilson Score Confidence Intervals**: For binomial proportions near boundaries (0.0% or 100.0%), bootstrap intervals collapse to degenerate zero width. Wilson score intervals with continuity correction are applied to all per-category accuracy proportions.
- **Paired Bootstrap Differences**: For comparative evaluation between retrievers, 20,000 paired bootstrap resamples on per-query differences are computed.
- **Pre-Registered Decision Rule**: A retrieval paradigm "wins" if and only if the paired bootstrap CI strictly excludes zero on at least 2 benchmark datasets. Under this rule, `LegalHybridRetriever` vs `Filtered-HybridRRF` (oracle metadata) reports **NEGATIVE / NO_WIN (0/3 datasets won)**, while decisively beating naive Unfiltered RAG.

### 9.7 Hopfield Fallback Status
In `LegalHybridRetriever`, dense retrieval (Hopfield or FlatCosine) serves as a fallback when temporal routing cannot extract constraints.
- Under production defaults (`default_to_current=True`), all untimed general topic queries default to the currently in-force clause, so Hopfield fallback is unexercised.
- Under `default_to_current=False` (unconstrained fallback), **the Hopfield fallback is equivalent to cosine at n_iter=1 by construction**, achieving identical Top-1 accuracy to FlatCosine (+0.00% paired difference). Continuous Hopfield relaxation provides zero domain advantage to the temporal layer.

---

## 10. Multi-Hop Associative Memory Benchmark: Iterative Vector Mixing vs. Text Re-Embedding

### 10.1 Mathematical Formulation of Method D
Method D implements two-step vector-space query expansion with passage masking and max-cosine score fusion:
1. **Step 1 Retrieval**: Probe the memory matrix $X \in \mathbb{R}^{N \times d}$ with initial normalized query $q$:
   $$s^{(1)} = X q, \quad p_1 = \arg\max_i s_i^{(1)}$$
2. **Linear Query Mixing State Formation**:
   $$z = \frac{q + w x_{p_1}}{\|q + w x_{p_1}\|_2}$$
   where $w > 0$ is the mixing weight tuned on dev across the extended grid $w \in \{0.3, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0\}$ ($w=16.0$ selected on HotpotQA and MuSiQue; $w=4.0$ selected on 2Wiki).
3. **Step 2 Retrieval with Passage Masking**:
   $$s_i^{(2)} = \begin{cases} x_i^T z, & i \neq p_1 \\ -\infty, & i = p_1 \end{cases}$$
4. **Max-Cosine Score Union**:
   $$s_i^{(\text{combined})} = \begin{cases} s_{p_1}^{(1)}, & i = p_1 \\ \max(s_i^{(1)}, s_i^{(2)}), & i \neq p_1 \end{cases}$$
5. **Top-K Ranking**: Candidate passages are ordered by $s^{(\text{combined})}$.

### 10.2 Mathematical Formulation of Method D' (Reciprocal Rank Fusion k=60)
Method D' modifies Step 4 of Method D by replacing max raw cosine fusion with Reciprocal Rank Fusion ($k_0 = 60$):
1. **Step 1 Candidate List**: Let $L_1 = [d_1^{(1)}, \dots, d_K^{(1)}]$ be the top-$K$ passages from Step 1, with ranks $r_1(d) \in \{1, \dots, K\}$. Top-1 passage is $p_1 = d_1^{(1)}$ ($r_1(p_1) = 1$).
2. **Step 2 Candidate List with Masking**: Query state $z = \text{normalize}(q + w x_{p_1})$. Mask $p_1$ from Step 2, and retrieve top-$K$ passages: $L_2 = [d_1^{(2)}, \dots, d_K^{(2)}]$ with ranks $r_2(d) \in \{1, \dots, K\}$.
3. **Reciprocal Rank Fusion**: For every candidate passage $d \in L_1 \cup L_2$:
   $$\text{RRF}(d) = \sum_{m \in \{1, 2\} : d \in L_m} \frac{1}{60 + r_m(d)}$$
4. **Hyperparameter Selection**: Mixing weight $w$ is selected on dev across $w \in \{0.3, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0\}$:
   - HotpotQA Dev: $w=32.0$ (Dev All@10 = 67.00%)
   - MuSiQue Dev: $w=4.0$ (Dev All@10 = 26.00%)
   - 2Wiki Dev: $w=4.0$ (Dev All@10 = 48.00%)

### 10.3 Absence of Associative (Softmax-over-Memory) Dynamics in Method D and D'
> [!IMPORTANT]
> **Methods D and D' use NO associative (softmax-over-memory) dynamics.**
> In modern continuous Hopfield networks (Ramsauer et al. 2020), associative attractor dynamics require continuous relaxation over the full pattern set via an energy-minimization update:
> $$z^{(t+1)} = X^T \text{softmax}(\beta X z^{(t)})$$
> Methods D and D' compute no softmax distribution across memory patterns, contain no inverse temperature parameter $\beta$, and perform no relaxation over the energy landscape.
> Instead, they perform linear vector mixing with a single retrieved vector: $z = \text{normalize}(q + w \cdot x_{p_1})$.
> Method D is mathematically and numerically identical to classical **2-step Rocchio Pseudo-Relevance Feedback (PRF)** with $k_{\text{prf}} = 1$ and negative masking on $p_1$.

### 10.4 Ablation Verification
Evaluating `Method D Ablation: Rocchio k=1 + Masking` with $\alpha = w$ on all 300 test queries across HotpotQA, MuSiQue, and 2WikiMultiHopQA confirms **100.0% exact rank-for-rank numerical identity** with Method D:
$$\text{Rank}(d \mid \text{Method D}) \equiv \text{Rank}(d \mid \text{Rocchio } k=1 + \text{Masking}) \quad \forall d \in \mathcal{C}, \forall q \in \mathcal{Q}_{\text{test}}$$

### 10.5 Method C Ranking Dynamics & Distinction from FlatCosine
In `Method C: Hopfield Residual Continuous Dynamics`, the query evolves via 1-step unanchored relaxation:
$$z_0 = q, \quad z_1 = \text{normalize}(q + u), \quad u = \sum_j \text{softmax}(\beta X q)_j x_j$$
Candidate passages are ranked by projection onto the evolved state: $s_i^{(C)} = x_i^T z_1$.
- **Assertion vs Method A (FlatCosine)**: In Method A, scores are $s_i^{(A)} = x_i^T q$. Because $u$ is the attention-weighted centroid of memory patterns, $z_1 \neq q$ whenever the memory patterns are not strictly parallel to $q$.
- Across all 300 test queries in each dataset, **Method C ($n_{\text{iter}}=1$) produces 0 / 300 exact rank matches (0.00%) with Method A**, confirming that continuous Hopfield relaxation displaces the query into a distinct attractor basin.
- In contrast, Method B (Hopfield control) ranks by the initial dot-product energy before update, making $B \equiv A$ by construction.

### 10.6 Method H and Method H' Formulations & Exact Reconciliation
- **Method H (Max-Cosine)**: Supplies the true gold Hop-1 passage directly to Step 2 vector mixing: $z = \text{normalize}(q + w \cdot x_{\text{gold\_hop1}})$. It prepends gold $h_1$ at rank 1 (`[h1] + step2_order[:top_k-1]`), allocating exactly 9 candidate slots for Step 2.
- **Method H' (RRF k=60)**: Oracle hop-1 inside the exact same fused RRF pipeline as Method D'. Step 1 list has gold $h_1$ at rank 1: $L_1 = [h_1] + \text{top-9 of Step 1}$. Step 2 list $L_2$ has top-10 candidates from $z = \text{normalize}(q + w \cdot x_{h_1})$ with $h_1$ masked. RRF fuses $L_1$ and $L_2$.
- **Test Metrics on Full Split (N=300)**:
  - HotpotQA: Method H All@10 = **54.67%**, Hop-2@10 = **54.67%**; Method H' All@10 = **87.00%**, Hop-2@10 = **87.00%**.
  - MuSiQue: Method H All@10 = **17.33%**, Hop-2@10 = **26.67%**; Method H' All@10 = **33.00%**, Hop-2@10 = **44.67%**.
  - 2WikiMultiHopQA: Method H All@10 = **44.67%**, Hop-2@10 = **46.67%**; Method H' All@10 = **68.67%**, Hop-2@10 = **77.33%**.
- **Reconciliation on Step-1-Correct Subset**: On queries where Method D's Step 1 correctly retrieved $h_1$ ($p_1 == h_1$), $z_D \equiv z_H$. Comparing Method H's Hop-2 recall in `ranked[:10]` (Step 2 top-9) against Method D's Step 2 top-9 confirms **exact numerical identity**:
  - HotpotQA ($N=123$): Method H Hop-2 in top-9 = **53.66%**, Method D Step 2 in top-9 = **53.66%** (`exact_identity: True`).
  - MuSiQue ($N=128$): Method H Hop-2 in top-9 = **33.59%**, Method D Step 2 in top-9 = **33.59%** (`exact_identity: True`).
  - 2WikiMultiHopQA ($N=134$): Method H Hop-2 in top-9 = **47.01%**, Method D Step 2 in top-9 = **47.01%** (`exact_identity: True`).

### 10.7 Empirical Grounding: Token-Level Cross-Attention vs. Vector-Space Mixing
The performance advantage of Method E over Methods D and D' is grounded in how multi-token context is integrated into the query representation:
1. **Token-Level Cross-Attention (Method E - Text Re-Embedding)**:
   - When question text $q$ is concatenated with passage text $p_1$ (`"[question]\n[passage]"`), the concatenated sequence is processed jointly across all self-attention layers of the transformer encoder (`all-MiniLM-L6-v2`).
   - Self-attention enables **direct token-to-token interactions** between the question tokens and individual entity mentions in $p_1$.
   - For bridge questions, this allows the encoder to attend specifically to the novel bridge entity token (e.g., attending from `"Where was the director born?"` to the director's name mentioned inside the film passage) while contextually down-weighting generic tokens in $p_1$.
2. **Subspace Polarization in Comparison Questions (Methods D & D' - Vector Mixing)**:
   - In comparison queries involving two disjoint entities $p_A$ and $p_B$, the inter-passage similarity is low ($\cos(p_A, p_B) = 0.2456$ on HotpotQA, $0.1885$ on 2Wiki).
   - Adding a multiple $w$ of $e(p_A)$ directly to $q$ linearly forces the query vector $z = \text{normalize}(q + w x_{p_A})$ into $p_A$'s immediate subspace:
     - On HotpotQA ($w=16.0$): $\cos(z, p_A) = \mathbf{0.9989}$, while $\cos(z, p_B) = \mathbf{0.2636}$, producing a massive **polarization gap of $+0.7353$**.
     - On 2Wiki ($w=4.0$): $\cos(z, p_A) = \mathbf{0.9838}$, while $\cos(z, p_B) = \mathbf{0.2465}$, producing a **polarization gap of $+0.7373$**.
   - Because $z$ is pinned to $p_A$'s direction and $p_B$ is nearly orthogonal to $p_A$, Step 2 retrieval under $z$ is mathematically blinded to $p_B$.
3. **Centroid Blur in Bridge Questions**:
   - In bridge questions, passage embedding $e(p_1)$ represents the global topic centroid of $p_1$'s entire paragraph.
   - Vector addition $q + w e(p_1)$ displaces the query toward the broad topic of $p_1$ rather than the specific bridge entity name.
   - Consequently, when the bridge entity is named in $p_1$ text, Method E captures the specific name token, whereas vector mixing shifts $z$ into the topical neighborhood of $p_1$.

### 10.8 Pre-Registered Decision Rule Verdict
Under the pre-registered decision rule (a method wins only if its paired bootstrap difference vs Method E strictly excludes 0 on $\ge 2$ datasets with $B=20,000$ resamples):
- **Method D vs Method E**:
  - HotpotQA: Mean diff = $-4.00\%$, 95% CI: $[-7.00\%, -1.33\%]$ (Method E wins).
  - MuSiQue: Mean diff = $-1.33\%$, 95% CI: $[-3.67\%, +1.00\%]$ (Inconclusive / Tie).
  - 2WikiMultiHopQA: Mean diff = $-5.00\%$, 95% CI: $[-8.33\%, -2.00\%]$ (Method E wins).
  - **Verdict for Method D: `NEGATIVE / NO_WIN` (0 / 3 datasets won).**
- **Method D' vs Method E**:
  - HotpotQA: Mean diff = $-2.33\%$, 95% CI: $[-5.67\%, +1.00\%]$ (Inconclusive / Tie).
  - MuSiQue: Mean diff = $-0.33\%$, 95% CI: $[-3.00\%, +2.33\%]$ (Inconclusive / Tie).
  - 2WikiMultiHopQA: Mean diff = $-2.33\%$, 95% CI: $[-5.33\%, +0.67\%]$ (Inconclusive / Tie).
  - **Verdict for Method D': `NEGATIVE / NO_WIN` (0 / 3 datasets won).**



