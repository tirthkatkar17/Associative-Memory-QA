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
