# Mathematical Formulation, Hopfield Energy & Invariance Analysis

This document provides the formal mathematical derivations, energy functions, invariant ranking properties, and length-bias analysis for the multi-hop retrieval equations investigated in this research study.

---

## 1. Continuous Hopfield Energy & Update Equations

Modern continuous Hopfield networks (Ramsauer et al., 2020) define an associative memory over stored pattern vectors $\mathbf{X} = [\mathbf{x}_1, \dots, \mathbf{x}_N] \in \mathbb{R}^{d \times N}$. For a continuous state query vector $\boldsymbol{\xi} \in \mathbb{R}^d$, the energy function is defined as:

$$E(\boldsymbol{\xi}) = -\frac{1}{\beta} \operatorname{lse}\left(\beta \mathbf{X}^T \boldsymbol{\xi}\right) + \frac{1}{2} \|\boldsymbol{\xi}\|_2^2 + \frac{1}{2} M_{\text{max}}^2 + \frac{1}{\beta} \ln N$$

where $\operatorname{lse}(\mathbf{z}) = \ln \sum_{i=1}^N \exp(z_i)$ is the Log-Sum-Exp operator, and $M_{\text{max}} = \max_i \|\mathbf{x}_i\|_2$.

### 1.1 The Update Rule & Attention Mechanism
Minimizing this energy via Concave-Convex Procedure (CCCP) yields the discrete update rule:

$$\boldsymbol{\xi}^{(t+1)} = \mathbf{X} \operatorname{softmax}\left(\beta \mathbf{X}^T \boldsymbol{\xi}^{(t)}\right)$$

Letting $a_i^{(t)} = \operatorname{softmax}\left(\beta \mathbf{x}_i^T \boldsymbol{\xi}^{(t)}\right) = \frac{\exp\left(\beta \mathbf{x}_i^T \boldsymbol{\xi}^{(t)}\right)}{\sum_{j=1}^N \exp\left(\beta \mathbf{x}_j^T \boldsymbol{\xi}^{(t)}\right)}$, the update computes a weighted convex combination:

$$\boldsymbol{\xi}^{(t+1)} = \sum_{i=1}^N a_i^{(t)} \mathbf{x}_i$$

With a residual connection parameter $\alpha \in (0, 1]$, the damped update is:

$$\boldsymbol{\xi}^{(t+1)} = (1 - \alpha) \boldsymbol{\xi}^{(t)} + \alpha \sum_{i=1}^N a_i^{(t)} \mathbf{x}_i$$

---

## 2. Invariance Proof: One Step with Single Vector Ranks Identically to Cosine Similarity

### Proposition 2.1
Let each document $d \in \mathcal{D}$ be represented by a single unit-normalized embedding $\mathbf{v}_d \in \mathbb{R}^D$ ($m_d = 1$). Suppose $\eta = 0$ (no separate title embedding term) and $\gamma = 0$ (no lexical BM25 fusion). Then for any inverse temperature $\beta > 0$ and any positive scaling, the first retrieval step produces a document ranking that is mathematically identical to standard cosine similarity $\cos(\mathbf{q}, \mathbf{v}_d)$.

### Proof
1. Since all document vectors are unit-normalized ($\|\mathbf{v}_d\|_2 = 1$) and the query vector is unit-normalized ($\|\mathbf{q}\|_2 = 1$), the dot product equals the cosine similarity:
   $$\mathbf{q}^T \mathbf{v}_d = \cos(\mathbf{q}, \mathbf{v}_d)$$
2. For each document $d$ with $m_d = 1$, the internal candidate set contains exactly one vector $\mathbf{v}_d$. The softmax over a singleton set $\{1\}$ evaluates to:
   $$a_{d, 1} = \frac{\exp(\beta \mathbf{q}^T \mathbf{v}_d)}{\exp(\beta \mathbf{q}^T \mathbf{v}_d)} = 1.0, \quad \forall \beta > 0$$
3. The Hopfield aggregated representation for document $d$ is:
   $$\mathbf{r}_d = a_{d,1} \mathbf{v}_d = \mathbf{v}_d$$
4. The Log-Sum-Exp aggregation score for document $d$ evaluates to:
   $$\operatorname{Score}(d) = \frac{1}{\beta} \ln\left(\sum_{i=1}^1 \exp\left(\beta \mathbf{q}^T \mathbf{v}_d\right)\right) = \frac{1}{\beta} \ln\left(\exp\left(\beta \mathbf{q}^T \mathbf{v}_d\right)\right) = \mathbf{q}^T \mathbf{v}_d = \cos(\mathbf{q}, \mathbf{v}_d)$$
5. The Log-Mean-Exp aggregation score similarly evaluates to:
   $$\operatorname{Score}_{\text{LME}}(d) = \frac{1}{\beta} \ln\left(\frac{1}{1} \exp\left(\beta \mathbf{q}^T \mathbf{v}_d\right)\right) = \cos(\mathbf{q}, \mathbf{v}_d)$$
6. Ranking documents by $\operatorname{Score}(d)$ is identical to sorting by $\cos(\mathbf{q}, \mathbf{v}_d)$.
$\blacksquare$

---

## 3. Which Terms Can Change a Ranking?

In retrieval evaluation, the performance metric (e.g. All@10, Hits@10, MAP) depends exclusively on the permutation order of documents sorted descending by score. Any transformation $g: \mathbb{R} \to \mathbb{R}$ that is strictly monotonically increasing preserves the ranking order: $\operatorname{Rank}(g(s)) = \operatorname{Rank}(s)$.

| Mathematical Term / Operator | Affects Ranking Order? | Mathematical Reason |
| :--- | :--- | :--- |
| **Strictly Monotonic Scale** ($c \cdot s, c > 0$) | **NO** | Preserves order: $s_A > s_B \iff c \cdot s_A > c \cdot s_B$. |
| **Global Additive Constant** ($s + C$) | **NO** | Preserves order: $s_A + C > s_B + C \iff s_A > s_B$. |
| **Global Query Normalization** ($\frac{1}{\|\mathbf{q}\|}$) | **NO** | Constant factor across all candidate passages for a given query. |
| **Softmax Denominator over Fixed Single Doc** | **NO** | $\sum_{i=1}^1 \exp(\cdot)$ is identically 1 for singleton representations. |
| **Raw Log-Sum-Exp with Varying $m_d$** | **YES** | $\ln \sum_{i=1}^{m_d} \exp(\dots) \approx \ln(m_d) + \dots$. Depends on sentence count $m_d$. |
| **Log-Mean-Exp with Varying $m_d$** | **YES (at finite $\beta$)** | Evaluates $\frac{1}{\beta}\ln(\frac{1}{m_d}\sum \exp(\beta s_i))$. Normalizes out sentence count $m_d$. |
| **Inverse Temperature $\beta$ (Multi-Sentence)** | **YES** | Interpolates between mean pooling ($\beta \to 0$) and max pooling ($\beta \to \infty$). |
| **Title Embedding Term ($\eta \cdot \cos(\mathbf{q}, \mathbf{v}_{\text{title}})$)** | **YES** | Adds document-specific title semantic bonus with independent direction. |
| **Lexical BM25 Score Term ($\gamma \cdot z_{\text{BM25}}(d)$)** | **YES** | Introduces orthogonal lexical matching signals into dense geometry. |

---

## 4. Length Bias: Raw Log-Sum-Exp vs Log-Mean-Exp

### 4.1 The Mechanism of Document Length Bias
When passages are segmented into variable numbers of sentence vectors $m_d$ (e.g. $m_d \in [1, 10]$), raw Log-Sum-Exp exhibits an additive sentence-count bias:

$$\operatorname{Score}_{\text{LSE}}(d) = \frac{1}{\beta} \ln \sum_{i=1}^{m_d} \exp\left(\beta s_{d,i}\right)$$

In the regime of small $\beta$ ($\beta \to 0$), using the Taylor expansion $\exp(x) \approx 1 + x$:

$$\sum_{i=1}^{m_d} \exp\left(\beta s_{d,i}\right) \approx m_d + \beta \sum_{i=1}^{m_d} s_{d,i} = m_d \left(1 + \beta \bar{s}_d\right)$$

Taking the logarithm:

$$\operatorname{Score}_{\text{LSE}}(d) \approx \frac{1}{\beta} \left( \ln m_d + \ln(1 + \beta \bar{s}_d) \right) \approx \frac{\ln m_d}{\beta} + \bar{s}_d$$

The term $\frac{\ln m_d}{\beta}$ diverges as $\beta \to 0$ and dominates the semantic score $\bar{s}_d$. Consequently:
- Passages with 8-10 sentences receive an artificial bonus of $\frac{\ln 8}{\beta} \approx \frac{2.08}{\beta}$.
- Passages with 1-2 sentences receive only $\frac{\ln 2}{\beta} \approx \frac{0.69}{\beta}$.
- Long passages are systematically pushed to the top of the ranked list regardless of relevance.

### 4.2 How Log-Mean-Exp Resolves Length Bias
Log-Mean-Exp divides by the sentence count $m_d$ inside the logarithm:

$$\operatorname{Score}_{\text{LME}}(d) = \frac{1}{\beta} \ln \left( \frac{1}{m_d} \sum_{i=1}^{m_d} \exp\left(\beta s_{d,i}\right) \right)$$

As $\beta \to 0$:

$$\operatorname{Score}_{\text{LME}}(d) \approx \frac{1}{\beta} \ln\left(1 + \beta \bar{s}_d\right) \to \bar{s}_d = \frac{1}{m_d} \sum_{i=1}^{m_d} s_{d,i} \quad (\text{Exact Mean Pooling})$$

As $\beta \to \infty$:

$$\operatorname{Score}_{\text{LME}}(d) \to \max_{i=1..m_d} s_{d,i} \quad (\text{Exact Max Pooling})$$

Thus, Log-Mean-Exp strictly interpolates between mean pooling and max pooling without any additive sentence-count artifact.

### 4.3 Why the Phase 1 Dev Grid Was Flat Across $\beta \in [0.1, 10]$
In Phase 1, dev grid tuning over $\beta \in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]$ with Log-Mean-Exp produced score variations of $\le 0.5\text{ pt}$ All@10 across all datasets.
- For most relevant multi-hop paragraphs, the sentence containing the answer entity has a dominant cosine similarity over distractor sentences within the same passage ($s_{\text{gold}} \gg s_{\text{other}}$).
- For moderate $\beta \ge 1.0$, the softmax weight $a_{\text{gold}} \approx 1.0$, making the aggregation effectively equivalent to max-pooling.
- For smaller $\beta \approx 0.1$, the mean similarity remains highly correlated with the max similarity because non-relevant sentences inside the same Wikipedia paragraph share topic-level context.
- Therefore, varying $\beta$ within $[0.1, 10]$ rarely altered which passages crossed the top-10 retrieval cutoff.
