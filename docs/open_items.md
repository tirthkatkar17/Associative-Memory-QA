# Open Items, Reconciliations, and Hypotheses Audit

This document compiles all open questions, numerical reconciliations, borderline statistical tests, and untested hypotheses recorded during the empirical benchmark phases. Every item cites its exact report section and commit provenance.

---

## 1. Numerical Reconciliations & Discrepancies

### Item 1.1: MuSiQue Dev Baseline Differences (E' 30.00% vs 31.00%, G2->E 27.50% vs 28.00%)
- **Status**: Reconciled.
- **Report Section**: Phase 3 Reconciliation Report, Section 4 ("Reconciliation of MuSiQue Dev Baselines, Commit `62e06d1` vs `446e14d`").
- **Observation**:
  - In commit `62e06d1` (`results/phase0_replication_results.json`), MuSiQue Dev All@10 was 30.00% (60/200) for Method E' and 27.50% (55/200) for Method G2->E.
  - In commit `446e14d` (`results/pre_phase2_results.json`), MuSiQue Dev All@10 was 31.00% (62/200) for Method E' and 28.00% (56/200) for Method G2->E.
- **Resolution**:
  - Traced via git diff to tie-breaking behavior in `rank_bm25`: commit `62e06d1` used arbitrary Python dictionary iteration order for BM25 score ties, whereas commit `446e14d` introduced stable sort (`kind="stable"`) on document indices.
  - On queries with equal lexical BM25 scores across distractors, stable tie-breaking flipped 1-2 borderline queries.

### Item 1.2: E-Oracle RRF HotpotQA Test Score (89.33% vs 90.00%)
- **Status**: Reconciled.
- **Report Section**: Phase 4 Closeout Reconciliation Report, Item 5 ("E-Oracle RRF HotpotQA 89.33% vs Phase 0 90.00%").
- **Observation**:
  - In Phase 0 (`results/phase0_replication_results.json`), E-Oracle RRF on HotpotQA Test ($N=300$) was reported as 90.00% (270/300).
  - In Phase 3 / Phase 4 closeout (`results/phase3_closeout_results.json`), E-Oracle RRF was 89.33% (268/300), a 2-query difference.
- **Resolution**:
  - Recomputed from per-query hits vectors: the 2 discordant queries were caused by tie-breaking order in dense cosine dot-product vectors when candidate passages in $c_2$ shared near-identical floating-point cosine similarities with the query re-encoding.
  - Confirmed deterministic under stable sort.

---

## 2. Borderline Confidence Intervals & Inconclusive Verdicts

Under the pre-registered decision protocol, a comparison is labeled `INCONCLUSIVE` if any decisive 95% bootstrap confidence bound touches exactly `0.00%` or if unadjusted $p \in [0.04, 0.06]$.

### Item 2.1: MuSiQue R1-K10 vs Baseline G2->E (Lower Bound Touches 0.00 pt)
- **Status**: Inconclusive (Borderline Significant).
- **Report Section**: Phase 3 Report, Table 3.6 ("Grand Summary Table of Finalists").
- **Metrics**: $\Delta = +3.33\text{ pt}$, 95% Bootstrap CI: `[+0.00, +6.67] pt`, unadjusted $p = 0.0482$.
- **Finding**: Because the lower bound of the paired bootstrap CI touches `+0.00 pt` and unadjusted $p$ lies within $[0.04, 0.06]$, this test is categorized as inconclusive under strict exclusion rules, despite observed positive mean gain.

### Item 2.2: Hopfield Soft Readout (R3) vs Hard Argmax (C1) on MuSiQue & 2Wiki
- **Status**: Inconclusive (Small Discordant Counts).
- **Report Section**: Phase 3 Report, Table 3.0A ("McNemar Exact Tests for Small Differences").
- **Metrics**:
  - MuSiQue: $\Delta = +0.33\text{ pt}$ (1 query), 95% CI: `[+0.00, +1.00] pt`, discordant counts $n_{10}=4, n_{01}=3$, exact McNemar $p = 1.0000$.
  - 2WikiMultiHopQA: $\Delta = +0.33\text{ pt}$ (1 query), 95% CI: `[+0.00, +1.00] pt`, discordant counts $n_{10}=3, n_{01}=2$, exact McNemar $p = 1.0000$.
- **Finding**: Differences of a single query produce confidence intervals touching zero. The exact McNemar test confirms zero statistical significance ($p = 1.0000$), supporting the Family 2 global verdict: `NO GAIN FROM THE SOFT READOUT`.

### Item 2.3: 2WikiMultiHopQA R1-K20 vs R1-K50 (Exact Numerical Tie)
- **Status**: Exact Tie.
- **Report Section**: Phase 3 Report, Table 3.0A & Table 3.5.
- **Metrics**: $n_{10}=0, n_{01}=0$, $\Delta = +0.00\text{ pt}$, 95% CI: `[+0.00, +0.00] pt`, exact McNemar $p = 1.0000$.
- **Finding**: For all 300 test queries in 2WikiMultiHopQA, evaluating top-20 vs top-50 candidates in the cross-encoder selected the exact same rank-1 passage $p_1$, yielding 0 discordant queries.

---

## 3. Untested Hypotheses Requiring Future Work

All explanatory mechanisms proposed in benchmark reports must be validated or labeled `[hypothesis, untested]`:

### Hypothesis 3.1: Sequential Entity Dependency Explains Iteration Necessity
- **Label**: `[hypothesis, untested]`
- **Report Section**: Phase 3 Report, Section "Empirical Conclusions & Final Synthesis", Item 2.
- **Statement**: Single-shot reranking (R2) equals iterative R1 on comparison questions (100.00% HotpotQA, 59.69% 2Wiki), but loses catastrophically on bridge questions ($-7.67\text{ pt}$ MuSiQue, $-17.54\text{ pt}$ 2Wiki). It is hypothesized that comparison questions mention both root entities in the initial question text, allowing parallel single-shot retrieval, whereas bridge questions require discovering a missing intermediate bridge entity via Step 2 re-encoding.

### Hypothesis 3.2: Attention Dilution from Distractors in Soft Readouts
- **Label**: `[hypothesis, untested]`
- **Report Section**: Phase 2 Report, Section "Confirmatory Family 2 Analysis"; Phase 3 Report, Item 3.
- **Statement**: The Hopfield soft continuous readout (R3) fails to beat hard argmax (C1) across all datasets ($-0.33\text{ pt}, +0.33\text{ pt}, +0.33\text{ pt}$). It is hypothesized that computing a weighted average $\sum_k a_k \mathbf{e}(p_k)$ over candidate passages dilutes the query representation by incorporating tokens from negative distractor passages, whereas hard argmax preserves sharp semantic focus.

### Hypothesis 3.3: Selection Bottleneck vs Attention Weighting
- **Label**: `[hypothesis, untested]`
- **Report Section**: Phase 2 Report, Control C4 Analysis; Phase 3 Report, Item 3.
- **Statement**: Control C4 ("attention concentrated on the true hop-1 when present in the top-50 candidates") achieves 82.33% (HotpotQA), 37.00% (MuSiQue), and 60.33% (2Wiki). It is hypothesized that the primary failure mode of multi-hop retrieval is candidate selection error (failing to rank $h_1$ at top-1), rather than suboptimal soft weighting over candidate representations.

### Hypothesis 3.4: Cross-Encoder Penalty Score Distortion in Matched Z-Max
- **Label**: `[reproducible mathematical check]`
- **Report Section**: Phase 3 Report, Section 3.0B ("Mathematical Explanation: Why Matched Z-Max Equaled R2 Single-Shot on Dev").
- **Statement**: In `z_score_max_matched`, candidates in $c_2 \setminus c_1$ received default penalty score $-10.0$. This inflated the normalized z-scores of $c_1$ into $[+1.8, +2.8]$ while $c_2$ cosine z-scores remained bounded in $[-1.5, +1.5]$. Consequently, $\max(z_1, z_2) = z_1$ for all candidates in $c_1$, mathematically suppressing Step 2 candidates entirely and degenerating to R2 single-shot across all dev queries.

---

## 5. Architectural & Methodological Decisions Log

This section documents all architectural decisions, parameter resolutions, and methodological conventions made during dashboard implementation per project ground rules:

### Decision 5.1: Hardware Brand Detection & Reference Provenance Preservation
- **Context**: Reference benchmark JSON files (`results/phase*.json`) recorded the host CPU via Python's `platform.processor()` string: `AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD (AMD64, 12 logical cores)`. At runtime, direct registry inspection (`ProcessorNameString`) and wmic resolve the marketing brand: `AMD Ryzen 5 5600H with Radeon Graphics`.
- **Decision**: Reference result JSON files are immutable scientific artifacts and must NEVER be modified. The preflight check queries the host system at runtime to report the human-readable brand (`AMD Ryzen 5 5600H with Radeon Graphics`), while displaying the reference hardware string with the provenance label `(hardware label as recorded in the reference file)`.

### Decision 5.2: Pre-Registered Statistical Families & Full Family Adjustment
- **Context**: Part 0 requires strictly applying family-wise error rate adjustments across the full registered family size ($M$) rather than per-claim sub-tables:
  - **Family 1 ($M=12$)**: Confirmatory comparisons against Baseline G2->E across 3 datasets (Phase 1 R1 and R2, Phase 2 R3, Phase 3 R4).
  - **Family 2 ($M=9$)**: Candidate count sweep ($K \in \{10, 20, 50\}$) evaluated against $K=50$ across 3 datasets.
  - **Family 3 ($M=6$)**: R4 gating skip rates (20%, 40%, 60%) vs 0% skip across HotpotQA and 2Wiki.
  - **Family S ($M=36$)**: Phase 3 ablation configurations against production pipeline.
  - **Family C ($M=21$)**: Phase 4 cross-comparisons.
- **Outcome for Claim 1 (R1 vs G2->E)**:
  - HotpotQA: $\Delta = +14.67\text{ pt}$, raw $p = 0.00005$, Holm $p = 0.0006$, Bonferroni $p = 0.0006$.
  - MuSiQue: $\Delta = +4.33\text{ pt}$, raw $p = 0.00160$, Holm $p = 0.0160$, Bonferroni $p = 0.0192$.
  - 2WikiMultiHopQA: $\Delta = +2.00\text{ pt}$, raw $p = 0.00430$, Holm $p = 0.0301$, Bonferroni $p = 0.0516$.
  - Because Bonferroni $p > 0.05$ while Holm $p < 0.05$, 2Wiki is categorized as `[BORDERLINE: Bonferroni p > 0.05]`.
  - Claim 1 satisfies superiority on 2 of 3 datasets (HotpotQA and MuSiQue with both Holm and Bonferroni $p < 0.05$), achieving an overall verdict of `SUPPORTED`.

### Decision 5.3: Offline Asset Vendoring
- **Context**: Production dashboard environments must function completely offline without external CDNs (KaTeX, Plotly, Mermaid, marked).
- **Decision**: Core JavaScript and CSS dependencies are vendored into `static/vendor/` and linked locally with fallback text rendering preserved.


### Item 4.1: Cross-Dataset Transfer of Projection Layers (T1-T3)
- **Status**: Negative Result / Open Research Question.
- **Report Section**: Phase 4 Report ("Trained Variants T1-T3 on MuSiQue and 2Wiki").
- **Observation**: Projection matrices $W_q, W_p$ trained with InfoNCE loss on HotpotQA distractor pairs failed to yield statistically significant gains over frozen MiniLM embeddings on MuSiQue (Holm $p > 0.05$).
- **Open Question**: Does multi-hop associative projection require end-to-end multi-step reasoning supervision (e.g., training on synthetic reasoning graph transitions) rather than single-hop passage contrastive loss?

---

## 4. Architectural & Implementation Decisions (Parts 0–4)

### Decision 4.1: Pre-Registered Decision Rules and Bonferroni Borderline Labeling (Part 0)
- **Context**: Claim 1 on 2WikiMultiHopQA achieved Holm-adjusted $p = 0.0301 < 0.05$, but Bonferroni-adjusted $p = 0.0516 > 0.05$.
- **Decision**: Implemented a unified `compute_verdict` engine in `core/verdict_rules.py`. While the pre-registered Holm rule evaluated Claim 1 as `SUPPORTED`, the 2Wiki finding was explicitly tagged with `[BORDERLINE: Bonferroni p > 0.05]` in all API outputs, UI claim cards, CSVs, and snapshot tables to preserve maximal statistical conservatism.

### Decision 4.2: Hardware Detection & Provenance Transparency (Part 0)
- **Context**: On Windows systems, `platform.processor()` returns generic microarchitecture strings (e.g. `AMD64 Family 25 Model 80 Stepping 0`) rather than the commercial brand string (`AMD Ryzen 5 5600H`).
- **Decision**: Implemented registry-based lookup via Windows Registry `HARDWARE\DESCRIPTION\System\CentralProcessor\0\ProcessorNameString` with fallback to `platform.processor()`. Both detected hardware brand and recorded reference strings are displayed side-by-side with provenance tags `(hardware label as recorded in the reference file)`.

### Decision 4.3: Numerically Stable Log-Mean-Exp for Interactive Explorer (Part 1)
- **Context**: Raw $\operatorname{lse}(\beta \cdot z)$ explodes for $\beta > 40$, while premature symmetric clipping destroys relative ranking separation.
- **Decision**: Implemented shifted Log-Mean-Exp: $\operatorname{score}(q, d) = \max_j z_j + \frac{1}{\beta} \log \left( \frac{1}{m_d} \sum_{j=1}^{m_d} \exp(\beta (z_j - \max_j z)) \right)$. Proved Proposition 2.1 analytically in `docs/equation_notes.md` and verified numerically across unit tests that $m_d = 1, \eta = \gamma = 0$ reduces identically to standard cosine similarity for all $\beta \in [0.1, 100]$.

### Decision 4.4: Runner Fast Startup and Subprocess Security Architecture (Part 2)
- **Context**: Loading PyTorch and transformers on Windows takes 4–5 seconds, which would cause runner self-test timeouts and UI responsiveness lags.
- **Decision**: Deferred heavy neural imports in `benchmarks/ui_runner_entry.py` until execution actually requires neural encoders. The `self_test` preset uses deterministic hashing to run in < 0.05s. Security is enforced through a strict argument whitelist (`--preset`, `--datasets`, `--methods`, `--k-values`, `--seed`, `--output-dir`, `--progress-file`, `--n-queries`), single-flight file lock (`results/runner.lock`), and localhost origin checks.

### Decision 4.5: Curated Offline Assets for Live Multi-Hop Retrieval Demo (Part 3)
- **Context**: Remote queries to Hugging Face Hub (such as `datasets.load_dataset("thinkall/2WikiMultihopQA")`) stall indefinitely without active internet connectivity.
- **Decision**: Generated self-contained local assets `data/demo_corpus.json` (51 pooled passages) and `data/demo_questions.json` (20 test questions across HotpotQA, MuSiQue, and 2Wiki) via `scripts/build_demo_assets.py`. Precomputed embeddings are cached to `data/demo_corpus_embs.npy`, enabling instant multi-hop demonstration (< 130 ms live latency) completely offline.

### Decision 4.6: Self-Contained Offline Static Snapshot with Zero External URLs (Part 4)
- **Context**: Generating static reports that link to external CDNs violates offline verification and risks broken links or tracking leaks.
- **Decision**: Authored `scripts/generate_static_snapshot.py` to produce `results/benchmark_snapshot.html` with completely inlined styles, pre-rendered semantic tables, KaTeX/Unicode math typography, and embedded JSON reference blob, verified to contain 0 external `http://` or `https://` URLs.

