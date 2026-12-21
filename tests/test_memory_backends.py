"""
Tests for Phase 2 Swappable Memory Interface and Backends.

Verifies:
- Abstract MemoryBackend compliance across all implementations
- FlatCosine exact ranking
- HopfieldBackend n_iter=1 equivalence to FlatCosine
- Consolidated update rules: 'residual' and 'momentum'
- BM25Backend sparse retrieval
- HybridRRFBackend reciprocal rank fusion
- LexicalBoostWrapper generic wrapping on any backend
- RerankerWrapper cross-encoder scoring
- Faiss graceful handling when uninstalled
"""

import numpy as np
import torch
import pytest

from core.memory.base import MemoryBackend, QueryResult
from core.memory.flat_cosine import FlatCosineBackend
from core.memory.bm25_backend import BM25Backend
from core.memory.hopfield_backend import HopfieldBackend
from core.memory.hybrid_rrf import HybridRRFBackend
from core.memory.lexical_boost import LexicalBoostWrapper, extract_salient_entities
from core.memory.reranker import RerankerWrapper
from core.memory.faiss_backend import FaissHNSWBackend, FaissIVFBackend, is_faiss_available


def test_flat_cosine_backend_lifecycle():
    dim = 16
    np.random.seed(42)
    embeddings = np.random.randn(5, dim).astype(np.float32)
    metadata = [{"text": f"Document {i}", "source": f"doc_{i}"} for i in range(5)]

    backend = FlatCosineBackend()
    assigned_ids = backend.add(embeddings, metadata)
    assert len(assigned_ids) == 5
    assert backend.size() == 5

    # Query with exact vector of document 0
    results = backend.query(embeddings[0], top_k=3)
    assert len(results) == 3
    assert results[0].id == assigned_ids[0]
    assert results[0].rank == 1
    assert pytest.approx(results[0].score, 1e-5) == 1.0

    # Delete 1 document
    del_count = backend.delete([assigned_ids[0]])
    assert del_count == 1
    assert backend.size() == 4

    # Stats
    st = backend.stats()
    assert st["backend"] == "FlatCosineBackend"
    assert st["size"] == 4
    assert st["dimension"] == dim


def test_hopfield_n_iter_1_equals_flat_cosine():
    """Mathematical verification: With n_iter=1, Hopfield attention ranking matches cosine similarity ranking exactly."""
    dim = 32
    n_docs = 20
    np.random.seed(123)
    embeddings = np.random.randn(n_docs, dim).astype(np.float32)
    metadata = [{"text": f"Doc {i}", "chunk_id": f"c_{i}"} for i in range(n_docs)]

    flat = FlatCosineBackend()
    flat.add(embeddings, metadata)

    hopfield = HopfieldBackend(beta=8.0, n_iter=1, embedding_dim=dim)
    hopfield.add(embeddings, metadata)

    # Random probe query
    query = np.random.randn(dim).astype(np.float32)

    res_flat = flat.query(query, top_k=10)
    res_hopfield = hopfield.query(query, top_k=10)

    assert len(res_flat) == len(res_hopfield) == 10
    for r_f, r_h in zip(res_flat, res_hopfield):
        assert r_f.id == r_h.id
        assert r_f.rank == r_h.rank
        np.testing.assert_allclose(r_f.score, r_h.score, rtol=1e-5, atol=1e-5)


def test_hopfield_consolidated_update_rules():
    """Verify HopfieldBackend executes both consolidated residual and momentum dynamics."""
    dim = 16
    np.random.seed(42)
    embeddings = np.random.randn(10, dim).astype(np.float32)
    metadata = [{"text": f"Chunk {i}"} for i in range(10)]
    query = np.random.randn(dim).astype(np.float32)

    # 1. Residual rule
    backend_res = HopfieldBackend(beta=5.0, n_iter=3, update_rule="residual", residual_weight=0.5)
    backend_res.add(embeddings, metadata)
    results_res = backend_res.query(query, top_k=5)
    assert len(results_res) == 5
    assert results_res[0].rank == 1
    assert "hopfield_energy" in results_res[0].metadata

    # 2. Momentum rule
    backend_mom = HopfieldBackend(beta=5.0, n_iter=3, update_rule="momentum", momentum_alpha=0.7)
    backend_mom.add(embeddings, metadata)
    results_mom = backend_mom.query(query, top_k=5)
    assert len(results_mom) == 5
    assert results_mom[0].rank == 1
    assert "hopfield_energy" in results_mom[0].metadata


def test_bm25_backend_lifecycle():
    corpus = [
        "The quick brown fox jumps over the lazy dog.",
        "Continuous Hopfield networks minimize energy on unit spheres.",
        "Apache Spark distributed streaming engine for big data."
    ]
    meta = [{"source": "animals"}, {"source": "ml"}, {"source": "systems"}]

    backend = BM25Backend()
    ids = backend.add(corpus, meta)
    assert backend.size() == 3

    # Query Hopfield
    res = backend.query("Hopfield energy minimization", top_k=2)
    assert len(res) >= 1
    assert res[0].id == ids[1]
    assert "Hopfield" in res[0].text

    # Delete
    del_cnt = backend.delete([ids[0]])
    assert del_cnt == 1
    assert backend.size() == 2


def test_hybrid_rrf_backend():
    dim = 8
    texts = [
        "Distributed machine learning with Spark and Hadoop",
        "Deep learning neural networks and transformers",
        "Database indexing with B-trees and LSM trees"
    ]
    # Simple deterministic embeddings
    embs = np.zeros((3, dim), dtype=np.float32)
    embs[0, 0] = 1.0  # Distributed
    embs[1, 1] = 1.0  # Neural
    embs[2, 2] = 1.0  # Database

    meta = [{"text": t, "source": f"doc_{i}"} for i, t in enumerate(texts)]

    dense = FlatCosineBackend()
    sparse = BM25Backend()

    dense.add(embs, meta)
    sparse.add(texts, meta)

    hybrid = HybridRRFBackend(dense_backend=dense, sparse_backend=sparse, k0=60)
    assert hybrid.size() == 3

    # Query dense matches doc 0, sparse matches doc 0
    q_emb = np.zeros(dim, dtype=np.float32)
    q_emb[0] = 1.0

    res = hybrid.query(q_emb, top_k=2, query_text="Spark distributed data")
    assert len(res) == 2
    assert res[0].id == "doc_0"
    assert res[0].rank == 1
    assert "rrf_score" in res[0].metadata


def test_lexical_boost_wrapper_on_any_backend():
    """Verify LexicalBoostWrapper can wrap FlatCosineBackend and boost entity matching documents."""
    dim = 8
    np.random.seed(99)
    # Target doc contains entity 'cybersecurity'
    texts = [
        "General overview of computer networks and internet protocols.",
        "Detailed framework for enterprise cybersecurity architecture and threats.",
        "Introduction to cloud storage mechanisms."
    ]
    # Craft embeddings where doc 0 has slightly higher cosine similarity to probe than doc 1
    embs = np.zeros((3, dim), dtype=np.float32)
    embs[0, 0] = 0.95
    embs[1, 0] = 0.85
    embs[2, 0] = 0.20

    meta = [{"text": t, "source": f"doc_{i}"} for i, t in enumerate(texts)]

    base_backend = FlatCosineBackend()
    base_backend.add(embs, meta)

    # Without lexical boost: doc 0 wins by raw cosine similarity
    raw_query_emb = np.zeros(dim, dtype=np.float32)
    raw_query_emb[0] = 1.0
    res_raw = base_backend.query(raw_query_emb, top_k=2)
    assert res_raw[0].id == "doc_0"

    # Wrap with LexicalBoostWrapper
    boosted_backend = LexicalBoostWrapper(base_backend=base_backend, entity_boost_multiplier=3.0)
    res_boosted = boosted_backend.query(raw_query_emb, top_k=2, query_text="What is cybersecurity?")
    # Doc 1 matches entity 'cybersecurity' and receives a 4x multiplier, flipping rank 1 to doc 1!
    assert res_boosted[0].id == "doc_1"
    assert "cybersecurity" in res_boosted[0].text
    assert res_boosted[0].metadata["entity_overlap_score"] > 0


def test_reranker_wrapper_with_scorer():
    """Verify RerankerWrapper overfetches and re-orders candidates using a custom/mock cross-encoder scorer."""
    dim = 4
    texts = ["Candidate A", "Candidate B", "Candidate C"]
    embs = np.eye(3, dim, dtype=np.float32)
    meta = [{"text": t} for t in texts]

    base = FlatCosineBackend()
    base.add(embs, meta)

    # Scorer that favors "Candidate C"
    def mock_cross_encoder(pairs):
        return [0.1 if "A" in p[1] else (0.2 if "B" in p[1] else 0.99) for p in pairs]

    reranker = RerankerWrapper(base_backend=base, model_name_or_scorer=mock_cross_encoder, overfetch_factor=3)
    res = reranker.query(embs[0], top_k=2, query_text="query for candidate")

    assert len(res) == 2
    assert res[0].text == "Candidate C"
    assert res[0].score == 0.99
    assert res[0].rank == 1


def test_faiss_optional_dependency_behavior():
    """Verify Faiss backend behavior: if not installed, raises helpful ImportError."""
    if not is_faiss_available():
        with pytest.raises(ImportError) as exc_hnsw:
            FaissHNSWBackend(dimension=64)
        assert "FAISS is not installed" in str(exc_hnsw.value)

        with pytest.raises(ImportError) as exc_ivf:
            FaissIVFBackend(dimension=64)
        assert "FAISS is not installed" in str(exc_ivf.value)


def test_every_backend_through_unified_interface():
    """
    Item 4 Verification:
    Runs every backend and wrapper through the exact same MemoryBackend.query polymorphic signature:
    query(query: Union[str, np.ndarray, torch.Tensor], top_k: int = 5, **kwargs) -> List[QueryResult]
    """
    dim = 8
    texts = [
        "Quantum computing harnesses superposition and entanglement.",
        "Deep convolutional networks recognize visual image patterns.",
        "Hopfield associative memory retrieves attractor representations."
    ]
    np.random.seed(42)
    embs = np.random.randn(len(texts), dim).astype(np.float32)
    embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
    metadata = [{"text": t, "id": f"doc_{i}", "category": "tech"} for i, t in enumerate(texts)]

    query_text = "quantum entanglement superposition"
    query_emb = embs[0:1].copy()

    # Create instances of every backend
    backends = {
        "BM25": BM25Backend(),
        "FlatCosine": FlatCosineBackend(normalize=True),
        "Hopfield": HopfieldBackend(beta=8.0, n_iter=2, embedding_dim=dim),
        "FaissHNSW": FaissHNSWBackend(dimension=dim, m=4, ef_construction=16, ef_search=16),
        "FaissIVF": FaissIVFBackend(dimension=dim, nlist=2, nprobe=2),
        "HybridRRF": HybridRRFBackend(
            dense_backend=FlatCosineBackend(normalize=True),
            sparse_backend=BM25Backend()
        ),
        "LexicalBoost": LexicalBoostWrapper(
            base_backend=FlatCosineBackend(normalize=True),
            entity_boost_multiplier=2.0
        ),
        "Reranker": RerankerWrapper(
            base_backend=FlatCosineBackend(normalize=True),
            model_name_or_scorer=lambda pairs: [float(len(p[1])) for p in pairs],
            overfetch_factor=2
        )
    }

    # Ingest data uniformly into all backends
    for name, backend in backends.items():
        if isinstance(backend, BM25Backend):
            ids = backend.add(texts, metadata=metadata)
        elif isinstance(backend, HybridRRFBackend):
            ids = backend.add(items=texts, metadata=metadata, embeddings=embs)
        else:
            ids = backend.add(embs, metadata=metadata)
        assert len(ids) == 3
        assert backend.size() == 3

    # Query all backends through the unified polymorphic interface
    for name, backend in backends.items():
        # Unified call: passing query text with optional query_embedding
        results = backend.query(
            query=query_text,
            query_embedding=query_emb,
            query_text=query_text,
            top_k=2
        )

        assert isinstance(results, list), f"{name} did not return a list"
        assert len(results) == 2, f"{name} expected 2 results, got {len(results)}"
        assert isinstance(results[0], QueryResult), f"{name} item is not QueryResult"
        assert results[0].rank == 1
        assert results[1].rank == 2
        assert isinstance(results[0].score, float)
        assert results[0].id in ["doc_0", "doc_1", "doc_2"]

        # Stats check
        st = backend.stats()
        assert isinstance(st, dict)
        assert "backend" in st or "name" in st

