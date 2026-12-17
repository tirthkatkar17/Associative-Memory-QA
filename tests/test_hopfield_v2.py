"""
Unit Tests for Phase 1: HopfieldV2Backend Implementation and Identity Audits.

Verifies:
(a) All extra terms off, single vector: ranking == cosine on random data and on real queries.
(b) beta -> infinity: LSE pooling == max-pooling; beta -> 0: ordering == mean-pooling (with stated tolerance).
(c) Hybrid logit term: ranking == linear score fusion cosine + gamma * bm25_norm (rank-equivalence by construction).
(d) Changing beta / softmax / sparsemax with a single vector never changes ranking.
(e) Transforms are fitted on corpus only (fit does not read query matrices).
"""

import math
import numpy as np
import torch
import pytest

from core.memory.flat_cosine import FlatCosineBackend
from core.memory.hopfield_v2 import HopfieldV2Backend, sparsemax
from core.memory.hashing_embedder import HashingEmbedder


def test_v2_identity_all_extra_terms_off_single_vector_random_data():
    """
    Test (a) Part 1: All extra terms off, single vector per passage on random data.
    Ranking and scores must match FlatCosine exactly.
    """
    dim = 32
    n_docs = 40
    n_queries = 8
    np.random.seed(42)
    torch.manual_seed(42)

    embs = np.random.randn(n_docs, dim).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    metadata = [{"id": f"doc_{i}", "chunk_id": f"c_{i}", "text": f"Doc text {i}"} for i in range(n_docs)]

    # Standard FlatCosine
    flat = FlatCosineBackend()
    flat.add(embs, metadata)

    # Hopfield V2 with all extra terms off
    v2 = HopfieldV2Backend(
        beta=30.0,
        eta=0.0,
        gamma=0.0,
        transform=None,
        pooling="lse",
        two_step=False
    )
    v2.add(embs, metadata)

    for q_idx in range(n_queries):
        q = np.random.randn(dim).astype(np.float32)
        q /= np.linalg.norm(q)

        res_flat = flat.query(q, top_k=10)
        res_v2 = v2.query(q, top_k=10)

        assert len(res_flat) == len(res_v2) == 10
        for r_f, r_v in zip(res_flat, res_v2):
            assert r_f.id == r_v.id, f"Query {q_idx}: Rank {r_f.rank} mismatch ({r_f.id} vs {r_v.id})"
            assert r_f.rank == r_v.rank
            assert pytest.approx(r_f.score, abs=1e-5) == r_v.score


def test_v2_identity_all_extra_terms_off_single_vector_real_queries():
    """
    Test (a) Part 2: All extra terms off, single vector on realistic hashed text embeddings.
    Ranking and scores must match FlatCosine exactly.
    """
    embedder = HashingEmbedder(dim=48, seed=123)
    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Albert Einstein developed the general theory of relativity in 1915.",
        "Quantum mechanics describes physical properties of nature on an atomic scale.",
        "Photosynthesis converts light energy into chemical energy in plants.",
        "The capital of France is Paris, located along the Seine River.",
        "Turing machines provide a formal model of algorithmic computation.",
        "Superconductivity occurs in certain materials at low temperatures.",
        "The Apollo program succeeded in landing humans on the Moon."
    ]
    metadata = [{"id": f"real_doc_{i}", "title": f"Title {i}", "text": txt} for i, txt in enumerate(texts)]

    doc_embs = embedder.encode(texts, normalize_embeddings=True)

    flat = FlatCosineBackend()
    flat.add(doc_embs, metadata)

    v2 = HopfieldV2Backend(
        beta=16.0,
        eta=0.0,
        gamma=0.0,
        transform=None,
        pooling="lse",
        two_step=False
    )
    v2.add(doc_embs, metadata)

    real_queries = [
        "Who proposed the theory of relativity?",
        "What is the capital city of France?",
        "When did humans land on the moon?",
        "How does photosynthesis store energy?"
    ]

    for q_text in real_queries:
        q_emb = embedder.encode(q_text, normalize_embeddings=True)
        res_flat = flat.query(q_emb, top_k=5)
        res_v2 = v2.query(q_emb, top_k=5)

        assert len(res_flat) == len(res_v2) == 5
        for r_f, r_v in zip(res_flat, res_v2):
            assert r_f.id == r_v.id
            assert r_f.rank == r_v.rank
            assert pytest.approx(r_f.score, abs=1e-5) == r_v.score


def test_v2_lse_pooling_limits_infinity_and_zero():
    """
    Test (b):
    - beta -> infinity: LSE pooling strictly converges to max-pooling.
      Tolerance: |LSE - max| <= log(m) / beta. For m=4, beta=5000, error <= 0.00028.
    - beta -> 0: normalized LSE ordering strictly matches mean-pooling.
      Tolerance: |norm_LSE - mean| <= 0.001 at beta=1e-4.
    """
    dim = 16
    m_vectors = 4
    np.random.seed(999)
    q = np.random.randn(dim).astype(np.float32)
    q /= np.linalg.norm(q)

    # 1. Single multi-vector passage tests for mathematical limits
    passage_vectors = np.random.randn(m_vectors, dim).astype(np.float32)
    passage_vectors /= np.linalg.norm(passage_vectors, axis=1, keepdims=True)

    dots = passage_vectors @ q
    max_val = float(np.max(dots))
    mean_val = float(np.mean(dots))

    # Test beta -> infinity
    for beta_large in [500.0, 1000.0, 5000.0]:
        # LSE formula: max + (1/beta)*log(sum(exp(beta*(dots - max))))
        lse_large = max_val + (1.0 / beta_large) * math.log(float(np.sum(np.exp(beta_large * (dots - max_val)))))
        theoretical_bound = math.log(m_vectors) / beta_large
        abs_err = abs(lse_large - max_val)
        assert abs_err <= theoretical_bound + 1e-6
        if beta_large == 5000.0:
            assert abs_err < 0.0003, f"At beta=5000, error {abs_err} must be < 0.0003"

    # Test beta -> 0: normalized LSE = (1/beta)*log( (1/m)*sum(exp(beta*dots)) )
    beta_small = 1e-4
    m_shift = float(np.max(dots))
    norm_lse_small = m_shift + (1.0 / beta_small) * math.log(float(np.mean(np.exp(beta_small * (dots - m_shift)))))
    abs_mean_err = abs(norm_lse_small - mean_val)
    assert abs_mean_err < 0.001, f"At beta=1e-4, diff {abs_mean_err} must be < 0.001 (mean limit)"

    # 2. Ranking equivalence across N=20 multi-vector passages
    n_docs = 20
    doc_passages = []
    metadata = []
    for i in range(n_docs):
        p_vecs = np.random.randn(m_vectors, dim).astype(np.float32)
        p_vecs /= np.linalg.norm(p_vecs, axis=1, keepdims=True)
        doc_passages.append(p_vecs)
        metadata.append({"id": f"doc_{i}", "multi_vectors": p_vecs[1:], "text": f"Doc {i}"})

    # Passage embeddings (full passage = first vector)
    full_embs = np.array([p[0] for p in doc_passages])

    # Backend with pooling="max"
    v2_max = HopfieldV2Backend(pooling="max")
    v2_max.add(full_embs, metadata)
    res_max = v2_max.query(q, top_k=n_docs)

    # Backend with pooling="lse" and beta=5000.0
    v2_lse_inf = HopfieldV2Backend(beta=5000.0, pooling="lse")
    v2_lse_inf.add(full_embs, metadata)
    res_lse_inf = v2_lse_inf.query(q, top_k=n_docs)

    # Assert ranking is 100% identical between beta=5000 and max-pooling
    assert [r.id for r in res_lse_inf] == [r.id for r in res_max]
    for r_l, r_m in zip(res_lse_inf, res_max):
        assert pytest.approx(r_l.score, abs=5e-4) == r_m.score

    # Backend with pooling="mean"
    v2_mean = HopfieldV2Backend(pooling="mean")
    v2_mean.add(full_embs, metadata)
    res_mean = v2_mean.query(q, top_k=n_docs)

    # For equal m_vectors across all docs, LSE at small beta (beta=0.01) preserves mean ranking
    # avoiding float32 cancellation against (1/beta)*log(m)
    v2_lse_zero = HopfieldV2Backend(beta=0.01, pooling="lse")
    v2_lse_zero.add(full_embs, metadata)
    res_lse_zero = v2_lse_zero.query(q, top_k=n_docs)

    assert [r.id for r in res_lse_zero] == [r.id for r in res_mean]


def test_v2_hybrid_logit_is_rank_equivalent_to_linear_fusion_by_construction():
    """
    Test (c): Hybrid logit term is identical to linear score fusion:
        score(d | q) = cosine(q, p_d) + gamma * bm25_norm(d | q)
    Asserts exact score equality and identical ranking.
    """
    embedder = HashingEmbedder(dim=32, seed=777)
    corpus = [
        "Machine learning algorithms optimize mathematical objective functions.",
        "Deep convolutional neural networks are effective for image recognition.",
        "Recurrent networks and transformers excel at natural language translation.",
        "Hopfield networks store associative memories at energy local minima.",
        "Information retrieval systems combine lexical BM25 with dense vector search."
    ]
    meta = [{"id": f"p_{i}", "text": text} for i, text in enumerate(corpus)]

    gamma = 0.75
    v2 = HopfieldV2Backend(
        gamma=gamma,
        bm25_norm_method="minmax",
        pooling="lse",
        embedder=embedder
    )
    v2.add(corpus, meta)

    query_str = "associative memories in neural networks"
    q_vec = embedder.encode(query_str, normalize_embeddings=True)

    # Compute manual linear fusion
    corpus_embs = embedder.encode(corpus, normalize_embeddings=True)
    cos_scores = corpus_embs @ q_vec

    # BM25 scores
    bm25 = v2._bm25
    q_tokens = v2.tokenizer(query_str)
    raw_bm25 = np.array(bm25.get_scores(q_tokens), dtype=np.float32)
    s_min, s_max = float(np.min(raw_bm25)), float(np.max(raw_bm25))
    bm25_norm = (raw_bm25 - s_min) / (s_max - s_min + 1e-8) if s_max > s_min else np.zeros_like(raw_bm25)

    expected_scores = cos_scores + gamma * bm25_norm
    expected_order = np.argsort(expected_scores)[::-1]

    # Query v2
    res_v2 = v2.query(query_str, top_k=len(corpus))

    for rank_idx, r in enumerate(res_v2):
        doc_idx = int(r.id.split("_")[1])
        assert doc_idx == expected_order[rank_idx], f"Rank {rank_idx+1} mismatch"
        assert pytest.approx(r.score, abs=1e-5) == expected_scores[doc_idx]


def test_v2_single_vector_invariance_to_beta_softmax_sparsemax():
    """
    Test (d): With a single vector per passage, varying beta or applying
    softmax / sparsemax never changes the top candidate ordering.
    """
    dim = 24
    n_docs = 30
    np.random.seed(333)

    embs = np.random.randn(n_docs, dim).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    meta = [{"id": f"d_{i}", "text": f"Doc {i}"} for i in range(n_docs)]

    q = np.random.randn(dim).astype(np.float32)
    q /= np.linalg.norm(q)

    # Baseline cosine ordering
    ref_scores = embs @ q
    ref_top10 = [f"d_{idx}" for idx in np.argsort(ref_scores)[::-1][:10]]

    # 1. Varying beta with single vector
    for b in [1.0, 4.0, 16.0, 32.0, 64.0, 300.0]:
        v2_beta = HopfieldV2Backend(beta=b, pooling="lse")
        v2_beta.add(embs, meta)
        res = v2_beta.query(q, top_k=10)
        assert [r.id for r in res] == ref_top10, f"Beta={b} altered single-vector ranking"

    # 2. Testing softmax activation
    v2_sm = HopfieldV2Backend(activation="softmax")
    v2_sm.add(embs, meta)
    res_sm = v2_sm.query(q, top_k=10)
    assert [r.id for r in res_sm] == ref_top10, "Softmax altered single-vector ranking"

    # 3. Testing sparsemax activation on top candidates
    v2_sp = HopfieldV2Backend(activation="sparsemax")
    v2_sp.add(embs, meta)
    res_sp = v2_sp.query(q, top_k=5)
    # The top candidates with positive support in sparsemax must match top cosine candidates
    for i, r in enumerate(res_sp):
        if r.score > 0.0:
            assert r.id == ref_top10[i]


def test_v2_transforms_fitted_strictly_on_corpus_only():
    """
    Test (e): Transforms (PCA, ZCA, Hubness) are fitted strictly on corpus embeddings.
    Verify fit_corpus_transforms never takes query matrices, and transform parameters
    remain completely invariant regardless of what queries are queried.
    """
    dim = 16
    n_docs = 25
    np.random.seed(555)

    embs = np.random.randn(n_docs, dim).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    meta = [{"id": f"doc_{i}"} for i in range(n_docs)]

    # 1. PCA transform
    v2_pca = HopfieldV2Backend(transform="pca", pca_k=4)
    v2_pca.add(embs, meta)
    assert v2_pca._pca_components is not None
    pca_comp_before = v2_pca._pca_components.clone()
    mean_before = v2_pca._corpus_mean.clone()

    # Query with multiple arbitrary queries
    for _ in range(5):
        random_q = np.random.randn(dim).astype(np.float32)
        v2_pca.query(random_q, top_k=3)

    # Assert PCA components and mean have not changed at all
    torch.testing.assert_close(v2_pca._pca_components, pca_comp_before)
    torch.testing.assert_close(v2_pca._corpus_mean, mean_before)

    # 2. ZCA transform
    v2_zca = HopfieldV2Backend(transform="zca", zca_shrinkage=0.1)
    v2_zca.add(embs, meta)
    assert v2_zca._zca_matrix is not None
    zca_before = v2_zca._zca_matrix.clone()

    for _ in range(5):
        random_q = np.random.randn(dim).astype(np.float32)
        v2_zca.query(random_q, top_k=3)

    torch.testing.assert_close(v2_zca._zca_matrix, zca_before)

    # 3. Hubness penalty
    v2_hub = HopfieldV2Backend(transform="hubness", hubness_k=3)
    v2_hub.add(embs, meta)
    assert v2_hub._hubness_rd is not None
    hub_before = v2_hub._hubness_rd.clone()

    for _ in range(5):
        random_q = np.random.randn(dim).astype(np.float32)
        v2_hub.query(random_q, top_k=3)

    torch.testing.assert_close(v2_hub._hubness_rd, hub_before)


def test_v2_raw_lse_vs_length_normalized_log_mean_exp_with_varying_m():
    """
    Verifies Item 2:
    When passages have different vector counts m_d:
    - Raw LSE with beta -> 0 is NOT equal to mean pooling because (1/beta)*log(m_d)
      creates an artificial length-bias term favoring longer passages.
    - Length-normalized log-mean-exp with beta -> 0 subtracts (1/beta)*log(m_d)
      and strictly matches mean pooling ranking.
    """
    dim = 16
    q = np.zeros(dim, dtype=np.float32)
    q[0] = 1.0

    # Doc 0: m=2 vectors with high similarity (angle 0.2 rad -> dot ~ 0.98)
    v0 = np.zeros(dim, dtype=np.float32)
    v0[0] = np.cos(0.2)
    v0[1] = np.sin(0.2)
    p0 = np.tile(v0, (2, 1))

    # Doc 1: m=10 vectors with lower similarity (angle 1.0 rad -> dot ~ 0.54)
    v1 = np.zeros(dim, dtype=np.float32)
    v1[0] = np.cos(1.0)
    v1[1] = np.sin(1.0)
    p1 = np.tile(v1, (10, 1))

    metadata = [
        {"id": "doc_0", "multi_vectors": p0[1:], "text": "Short doc with high sim"},
        {"id": "doc_1", "multi_vectors": p1[1:], "text": "Long doc with low sim"}
    ]
    full_embs = np.array([p0[0], p1[0]])

    # 1. Ground truth Mean Pooling
    v2_mean = HopfieldV2Backend(pooling="mean")
    v2_mean.add(full_embs, metadata)
    res_mean = [r.id for r in v2_mean.query(q, top_k=2)]
    assert res_mean == ["doc_0", "doc_1"], "Mean pooling should rank doc_0 first"

    # 2. Raw LSE with small beta (beta=0.05)
    v2_raw = HopfieldV2Backend(beta=0.05, pooling="lse", length_normalized=False)
    v2_raw.add(full_embs, metadata)
    res_raw = [r.id for r in v2_raw.query(q, top_k=2)]

    # Raw LSE is corrupted by length bias: log(10)/beta >> log(2)/beta
    assert res_raw == ["doc_1", "doc_0"], "Raw LSE should suffer length bias and rank doc_1 first"
    assert res_raw != res_mean, "Raw LSE must NOT equal mean pooling when passages have different m"

    # 3. Length-Normalized Log-Mean-Exp with small beta (beta=0.05)
    v2_norm = HopfieldV2Backend(beta=0.05, pooling="lse", length_normalized=True)
    v2_norm.add(full_embs, metadata)
    res_norm = [r.id for r in v2_norm.query(q, top_k=2)]

    # Normalized log-mean-exp removes log(m)/beta and recovers true mean pooling ranking
    assert res_norm == ["doc_0", "doc_1"]
    assert res_norm == res_mean, "Length-normalized log-mean-exp MUST match mean pooling ranking"


def test_stable_tie_breaking_cpu():
    """
    Verifies that when multiple passages have exactly tied scores on CPU,
    all backends break ties deterministically by insertion index ascending
    (doc_0, doc_1, doc_2, ...) using torch.sort(descending=True, stable=True).
    """
    dim = 16
    n_docs = 10
    # Create identical vectors so dot products to query are exactly identical
    v = np.zeros(dim, dtype=np.float32)
    v[0] = 1.0
    embs = np.tile(v, (n_docs, 1))
    metadata = [{"id": f"doc_{i}", "text": f"Passage {i}"} for i in range(n_docs)]

    q = np.zeros(dim, dtype=np.float32)
    q[0] = 1.0

    # 1. FlatCosineBackend
    from core.memory.flat_cosine import FlatCosineBackend
    fc = FlatCosineBackend()
    fc.add(embs, metadata)
    res_fc = fc.query(q, top_k=n_docs)
    assert [r.id for r in res_fc] == [f"doc_{i}" for i in range(n_docs)], "FlatCosine must preserve insertion order on ties"

    # 2. HopfieldV2Backend
    v2 = HopfieldV2Backend()
    v2.add(embs, metadata)
    res_v2 = v2.query(q, top_k=n_docs)
    assert [r.id for r in res_v2] == [f"doc_{i}" for i in range(n_docs)], "HopfieldV2 must preserve insertion order on ties"

    # 3. MultiHopVectorMixingBackend (max_cosine: all combined scores are 1.0)
    from core.memory.multihop_vector_mixing import MultiHopVectorMixingBackend
    mh = MultiHopVectorMixingBackend(w=1.0, fusion="max_cosine")
    mh.add(embs, metadata)
    res_mh = mh.query(q, top_k=n_docs)
    assert [r.id for r in res_mh] == [f"doc_{i}" for i in range(n_docs)], "MultiHopVectorMixing must preserve insertion order on ties"

