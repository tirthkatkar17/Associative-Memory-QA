"""
Tests for Phase 1 Correctness Fixes:
- Deterministic inference (retriever.eval() disabling Dropout in QueryProjectionLayer)
- Contiguous rank assignment after similarity threshold filtering
- Standard information retrieval metrics on hits and misses
"""

import datetime
import numpy as np
import torch
import pytest

from core.hopfield_torch import PyTorchHopfieldMemory
from core.associative_engine import HopfieldAssociativeEngine
from core.hybrid_retriever import LegalHybridRetriever
from eval.benchmark_hopfield import (
    compute_recall_at_k,
    compute_reciprocal_rank,
    compute_ndcg_at_k,
    compute_dcg_at_k
)


def test_identical_queries_give_deterministic_results():
    """Verify that PyTorchHopfieldMemory with QueryProjectionLayer (Dropout) is in eval mode and strictly deterministic."""
    np.random.seed(42)
    torch.manual_seed(42)

    dim = 64
    n_docs = 20
    patterns = np.random.randn(n_docs, dim).astype(np.float32)
    metadata = [{"chunk_id": f"chunk_{i}", "text": f"Document text {i}"} for i in range(n_docs)]

    # Explicitly enable projection layer which contains nn.Dropout(0.1)
    memory = PyTorchHopfieldMemory(
        beta=8.0,
        n_iter=3,
        use_projection=True,
        embedding_dim=dim,
        similarity_threshold=-1.0
    )
    memory.store(patterns, metadata)

    query_emb = np.random.randn(dim).astype(np.float32)

    # Verify model and projection layer are in eval mode (Dropout disabled)
    assert memory.retriever.training is False
    assert memory.retriever.projection.training is False

    # Execute multiple retrieval passes in eval mode
    res1 = memory.retrieve(query_emb, top_k=5)
    res2 = memory.retrieve(query_emb, top_k=5)
    res3 = memory.retrieve(query_emb, top_k=5)

    assert len(res1) == 5
    assert len(res2) == 5
    assert len(res3) == 5

    # Check identical IDs, ranks, scores, and attention across runs
    for i in range(5):
        assert res1[i].chunk_id == res2[i].chunk_id == res3[i].chunk_id
        assert res1[i].rank == res2[i].rank == res3[i].rank == i + 1
        np.testing.assert_allclose(res1[i].similarity_score, res2[i].similarity_score, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(res1[i].similarity_score, res3[i].similarity_score, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(res1[i].hopfield_attention, res2[i].hopfield_attention, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(res1[i].hopfield_attention, res3[i].hopfield_attention, rtol=1e-6, atol=1e-6)

    # Counter-test: Switching to training mode enables Dropout(0.1) and breaks determinism
    memory.retriever.train()
    assert memory.retriever.training is True
    res_train1 = memory.retrieve(query_emb, top_k=5)
    res_train2 = memory.retrieve(query_emb, top_k=5)
    score_diffs = [abs(a.similarity_score - b.similarity_score) for a, b in zip(res_train1, res_train2)]
    assert max(score_diffs) > 1e-4, "In training mode with active Dropout, queries should not produce identical scores"


def test_ranks_are_contiguous_after_filtering():
    """Verify that ranks are assigned sequentially (1, 2, 3...) AFTER filtering by similarity_threshold."""
    dim = 32
    # Create 4 patterns with known cosine similarities to query [1, 0, 0...]:
    # p0: sim = 0.9, p1: sim = 0.1 (below threshold), p2: sim = 0.7, p3: sim = 0.05 (below threshold)
    patterns = np.zeros((4, dim), dtype=np.float32)
    patterns[0, 0] = 0.9
    patterns[0, 1] = np.sqrt(1 - 0.9**2)

    patterns[1, 0] = 0.1
    patterns[1, 1] = np.sqrt(1 - 0.1**2)

    patterns[2, 0] = 0.7
    patterns[2, 1] = np.sqrt(1 - 0.7**2)

    patterns[3, 0] = 0.05
    patterns[3, 1] = np.sqrt(1 - 0.05**2)

    metadata = [
        {"chunk_id": "c0", "text": "high 1"},
        {"chunk_id": "c1", "text": "low 1"},
        {"chunk_id": "c2", "text": "high 2"},
        {"chunk_id": "c3", "text": "low 2"},
    ]

    # Set threshold to 0.50 so c1 and c3 are filtered out
    memory = PyTorchHopfieldMemory(
        beta=1.0,
        n_iter=1,
        similarity_threshold=0.50,
        embedding_dim=dim
    )
    memory.store(patterns, metadata)

    query = np.zeros(dim, dtype=np.float32)
    query[0] = 1.0

    results = memory.retrieve(query, top_k=4)

    assert len(results) == 2
    assert results[0].chunk_id == "c0"
    assert results[0].rank == 1
    assert results[1].chunk_id == "c2"
    assert results[1].rank == 2  # NOT rank 3! No rank gap!


def test_ir_metrics_on_hits_and_misses():
    """Verify standard Information Retrieval metrics handle misses strictly with 0.0 and compute correct values on hits."""
    gold_ids = {"doc_target"}

    # Case 1: Miss (target not in retrieved)
    retrieved_miss = ["doc_other1", "doc_other2", "doc_other3"]
    assert compute_recall_at_k(retrieved_miss, gold_ids, 1) == 0.0
    assert compute_recall_at_k(retrieved_miss, gold_ids, 3) == 0.0
    assert compute_reciprocal_rank(retrieved_miss, gold_ids) == 0.0
    assert compute_ndcg_at_k(retrieved_miss, gold_ids, 3) == 0.0

    # Case 2: Hit at rank 1
    retrieved_r1 = ["doc_target", "doc_other1", "doc_other2"]
    assert compute_recall_at_k(retrieved_r1, gold_ids, 1) == 1.0
    assert compute_recall_at_k(retrieved_r1, gold_ids, 3) == 1.0
    assert compute_reciprocal_rank(retrieved_r1, gold_ids) == 1.0
    assert compute_ndcg_at_k(retrieved_r1, gold_ids, 1) == 1.0
    assert compute_ndcg_at_k(retrieved_r1, gold_ids, 3) == 1.0

    # Case 3: Hit at rank 2
    retrieved_r2 = ["doc_other1", "doc_target", "doc_other2"]
    assert compute_recall_at_k(retrieved_r2, gold_ids, 1) == 0.0
    assert compute_recall_at_k(retrieved_r2, gold_ids, 2) == 1.0
    assert compute_reciprocal_rank(retrieved_r2, gold_ids) == 0.5
    # DCG@3 = 1 / log2(3) ≈ 0.63092975; IDCG = 1 / log2(2) = 1.0; NDCG = 1 / log2(3)
    expected_ndcg = 1.0 / np.log2(3.0)
    np.testing.assert_allclose(compute_ndcg_at_k(retrieved_r2, gold_ids, 3), expected_ndcg, rtol=1e-5)

    # Case 4: Hit at rank 3
    retrieved_r3 = ["doc_other1", "doc_other2", "doc_target"]
    assert compute_recall_at_k(retrieved_r3, gold_ids, 1) == 0.0
    assert compute_recall_at_k(retrieved_r3, gold_ids, 2) == 0.0
    assert compute_recall_at_k(retrieved_r3, gold_ids, 3) == 1.0
    assert compute_reciprocal_rank(retrieved_r3, gold_ids) == pytest.approx(1.0 / 3.0)
    expected_ndcg_r3 = 1.0 / np.log2(4.0)  # = 1/2 = 0.5
    np.testing.assert_allclose(compute_ndcg_at_k(retrieved_r3, gold_ids, 3), 0.5, rtol=1e-5)


def test_calibrated_is_grounded_flag():
    """Verify that is_grounded is properly calibrated: True for in-domain queries, False for out-of-domain queries."""
    dim = 32
    n_docs = 10
    np.random.seed(42)
    torch.manual_seed(42)

    # Patterns lie strictly in the subspace spanned by the first 4 dimensions
    patterns = np.zeros((n_docs, dim), dtype=np.float32)
    for i in range(n_docs):
        v = np.random.randn(4).astype(np.float32)
        v = v / np.linalg.norm(v)
        patterns[i, :4] = v

    metadata = [{"chunk_id": f"c_{i}", "text": f"Document text {i}", "source": f"doc_{i}"} for i in range(n_docs)]

    memory = PyTorchHopfieldMemory(beta=8.0, n_iter=3, embedding_dim=dim)
    memory.store(patterns, metadata)

    engine = HopfieldAssociativeEngine(
        memory=memory,
        beta=8.0,
        max_hops=3,
        alpha=0.7,
        min_grounding_similarity=0.25
    )

    # 1. In-domain query: exactly aligned with pattern 0
    in_domain_query = patterns[0].copy()
    result_in = engine.retrieve_associative(
        query_embedding=in_domain_query,
        raw_query="document text 0",
        top_k=3
    )
    assert result_in.is_grounded is True
    assert result_in.energy_landscape_depth > 0.0

    # 2. Out-of-domain query: completely orthogonal to all patterns (lives in dims 10-20)
    ood_query = np.zeros(dim, dtype=np.float32)
    ood_query[15] = 1.0  # dot product with all patterns will be 0.0 < 0.25
    result_ood = engine.retrieve_associative(
        query_embedding=ood_query,
        raw_query="completely unrelated question about aliens in space",
        top_k=3
    )
    # Cosine similarity to all patterns is 0.0, which is below min_grounding_similarity (0.25)
    assert result_ood.is_grounded is False


def test_parse_temporal_intent_edge_cases():
    """Verify parse_temporal_intent handles 'in 2019', 'before the amendment', ISO dates, and word boundaries."""
    router = LegalHybridRetriever()

    # 1. "in 2019" -> calendar year mid-point snapshot
    is_temp, dt, intent = router.parse_temporal_intent("What were the financial terms in 2019?")
    assert is_temp is True
    assert dt == datetime.date(2019, 6, 30)
    assert intent == "year_2019"

    # 2. "before the amendment" -> historical baseline intent
    is_temp, dt, intent = router.parse_temporal_intent("What was the late delivery penalty before the amendment?")
    assert is_temp is True
    assert intent == "before_amendment"
    assert dt == datetime.date(2000, 1, 1)

    # 3. "prior to amendment" / "prior to the amendment"
    is_temp, dt, intent = router.parse_temporal_intent("clauses prior to the amendment")
    assert is_temp is True
    assert intent == "before_amendment"

    # 4. "during 2023" -> calendar year mid-point
    is_temp, dt, intent = router.parse_temporal_intent("Regulations during 2023")
    assert is_temp is True
    assert dt == datetime.date(2023, 6, 30)
    assert intent == "year_2023"

    # 5. "effective on 2021" -> beginning of effective year
    is_temp, dt, intent = router.parse_temporal_intent("Compliance rules effective on 2021")
    assert is_temp is True
    assert dt == datetime.date(2021, 1, 1)
    assert intent == "effective_2021"

    # 6. "as of 2022" -> end of specified year
    is_temp, dt, intent = router.parse_temporal_intent("What was the penalty as of 2022?")
    assert is_temp is True
    assert dt == datetime.date(2022, 12, 31)
    assert intent == "as_of_2022"

    # 7. ISO date YYYY-MM-DD
    is_temp, dt, intent = router.parse_temporal_intent("Status on 2020-05-15")
    assert is_temp is True
    assert dt == datetime.date(2020, 5, 15)
    assert intent == "date_2020-05-15"

    # 8. Untimed query containing non-temporal word "penalty" -> Not temporal
    is_temp, dt, intent = router.parse_temporal_intent("What is the penalty for late delivery?")
    assert is_temp is False
    assert dt is None
    assert intent is None

    # 9. Word-boundary isolation: substrings that contain keyword letters
    # 'knowledge' contains 'now', 'amendmental' contains 'amendment'
    is_temp, dt, intent = router.parse_temporal_intent("knowledge base search for amendmental procedures")
    assert is_temp is False
    assert dt is None
    assert intent is None




def test_original_equipment_manufacturer_not_triggering():
    """Verify that 'original equipment manufacturer' does not trigger temporal graph routing."""
    router = LegalHybridRetriever()
    intent = router.parse_temporal_intent("Who is the original equipment manufacturer?")
    assert intent.is_temporal is False
    assert intent.intent_label is None
    assert router.route_query("Who is the original equipment manufacturer?") == "hopfield"


def test_temporal_interval_overlap_mid_year_amendment():
    """Verify that a year query ('in 2023') matches both clauses when an amendment occurs mid-year."""
    from core.bitemporal_graph import BiTemporalGraph
    graph = BiTemporalGraph()
    dim = 16
    emb1 = np.ones(dim, dtype=np.float32)
    emb2 = np.ones(dim, dtype=np.float32)

    # Clause 1: in force Jan 1, 2023 to Jul 1, 2023
    n1 = graph.add_node("Clause A: Base service fee is $1,000/mo.", emb1, valid_from=datetime.date(2023, 1, 1))
    # Clause 2: in force Jul 1, 2023 onwards (amended mid-year)
    n2 = graph.amend_node(n1, "Clause A Amendment: Base service fee is $1,200/mo.", emb2, valid_from=datetime.date(2023, 7, 1))

    # Query for year 2023 interval: [2023-01-01, 2024-01-01)
    overlap_nodes = graph.retrieve_interval(emb1, start_date=datetime.date(2023, 1, 1), end_date=datetime.date(2024, 1, 1), top_k=2)
    assert len(overlap_nodes) == 2
    retrieved_ids = {n.id for n in overlap_nodes}
    assert n1 in retrieved_ids
    assert n2 in retrieved_ids

    # Point query before amendment: 2023-03-01 -> Clause 1
    pt_early = graph.retrieve_current(emb1, top_k=1, as_of_date=datetime.date(2023, 3, 1))
    assert len(pt_early) == 1
    assert pt_early[0].id == n1

    # Point query after amendment: 2023-09-01 -> Clause 2
    pt_late = graph.retrieve_current(emb1, top_k=1, as_of_date=datetime.date(2023, 9, 1))
    assert len(pt_late) == 1
    assert pt_late[0].id == n2


def test_multi_chain_graph_predecessor_resolution():
    """Verify 'before the amendment' resolves predecessor per supersession chain, not global earliest date."""
    from core.bitemporal_graph import BiTemporalGraph
    graph = BiTemporalGraph()
    dim = 8

    # Chain 1: Delivery Penalty (amended in 2024)
    emb_penalty = np.zeros(dim, dtype=np.float32)
    emb_penalty[0] = 1.0
    p_orig = graph.add_node("Late delivery penalty is $50,000.", emb_penalty, valid_from=datetime.date(2023, 1, 1))
    p_amend = graph.amend_node(p_orig, "Amendment: Late delivery penalty is $75,000.", emb_penalty, valid_from=datetime.date(2024, 6, 1))

    # Chain 2: SLA Guarantee (amended earlier, in 2021)
    emb_sla = np.zeros(dim, dtype=np.float32)
    emb_sla[1] = 1.0
    sla_orig = graph.add_node("SLA uptime guarantee is 99.0%.", emb_sla, valid_from=datetime.date(2020, 1, 1))
    sla_amend = graph.amend_node(sla_orig, "Amendment: SLA uptime guarantee is 99.9%.", emb_sla, valid_from=datetime.date(2021, 1, 1))

    # Query targeting penalty chain: "What was the late delivery penalty before the amendment?"
    pred_penalty = graph.retrieve_predecessor(emb_penalty, top_k=1)
    assert len(pred_penalty) == 1
    assert pred_penalty[0].id == p_orig
    assert "50,000" in pred_penalty[0].text
    # Ensure it did NOT grab sla_orig (which has earlier global date 2020-01-01)
    assert pred_penalty[0].id != sla_orig

    # Query targeting SLA chain: "What was SLA uptime before the amendment?"
    pred_sla = graph.retrieve_predecessor(emb_sla, top_k=1)
    assert len(pred_sla) == 1
    assert pred_sla[0].id == sla_orig
    assert "99.0%" in pred_sla[0].text


def test_before_amendment_routing_unit():
    """Verify before_amendment parsing and routing resolves predecessor of current node."""
    from core.bitemporal_graph import BiTemporalGraph
    from core.memory.flat_cosine import FlatCosineBackend

    graph = BiTemporalGraph()
    dim = 8
    emb = np.zeros(dim, dtype=np.float32)
    emb[0] = 1.0

    v1 = graph.add_node("Data retention period is 3 years.", emb, valid_from=datetime.date(2018, 1, 1))
    v2 = graph.amend_node(v1, "Data retention period is 5 years.", emb, valid_from=datetime.date(2021, 1, 1))
    v3 = graph.amend_node(v2, "Data retention period is 7 years.", emb, valid_from=datetime.date(2024, 1, 1))

    class MockEmbedder:
        def embed_query(self, q):
            return emb

    fc = FlatCosineBackend(device="cpu", normalize=True)
    fc.add(np.array([emb]), [{"id": v3, "text": "current"}])

    retriever = LegalHybridRetriever(
        hopfield=fc,
        graph=graph,
        embedder=MockEmbedder(),
        default_to_current=True,
        eval_date=datetime.date(2026, 1, 1)
    )

    query = "What was the data retention period before the amendment?"
    intent = retriever.parse_temporal_intent(query)
    assert intent.is_temporal is True
    assert intent.intent_label == "before_amendment"
    assert retriever.route_query(query) == "graph"

    res = retriever.retrieve(query, top_k=1)
    assert len(res["results"]) == 1
    assert res["results"][0]["source"] == v2
    assert "5 years" in res["results"][0]["text"]


def test_untimed_defaults_to_current_routing_unit():
    """Verify untimed queries default to current in force when default_to_current=True, or fallback when False."""
    from core.bitemporal_graph import BiTemporalGraph
    from core.memory.flat_cosine import FlatCosineBackend

    graph = BiTemporalGraph()
    dim = 8
    emb = np.zeros(dim, dtype=np.float32)
    emb[1] = 1.0

    v1 = graph.add_node("Old specification active in 2019.", emb, valid_from=datetime.date(2019, 1, 1))
    v2 = graph.amend_node(v1, "Current active specification in force.", emb, valid_from=datetime.date(2022, 1, 1))

    class MockEmbedder:
        def embed_query(self, q):
            return emb

    fc = FlatCosineBackend(device="cpu", normalize=True)
    fc.add(np.array([emb]), [{"id": "fallback_id", "text": "Fallback text"}])

    # Case A: default_to_current = True -> routes to graph retrieve_current
    retriever_default = LegalHybridRetriever(
        hopfield=fc,
        graph=graph,
        embedder=MockEmbedder(),
        default_to_current=True,
        eval_date=datetime.date(2026, 1, 1)
    )
    query = "General specifications and standard provisions regarding uptime"
    intent = retriever_default.parse_temporal_intent(query)
    assert intent.is_temporal is False
    assert retriever_default.route_query(query) == "graph"

    res = retriever_default.retrieve(query, top_k=1)
    assert len(res["results"]) == 1
    assert res["results"][0]["route"] == "graph"
    assert res["results"][0]["source"] == v2
    assert "Current active specification" in res["results"][0]["text"]

    # Case B: default_to_current = False -> routes to associative fallback
    retriever_fallback = LegalHybridRetriever(
        hopfield=fc,
        graph=graph,
        embedder=MockEmbedder(),
        default_to_current=False,
        eval_date=datetime.date(2026, 1, 1)
    )
    assert retriever_fallback.route_query(query) == "hopfield"
    res_fb = retriever_fallback.retrieve(query, top_k=1)
    assert res_fb["results"][0]["route"] == "hopfield"
    assert res_fb["results"][0]["source"] == "fallback_id"


def test_year_interval_routing_unit():
    """Verify year queries ('Across the entirety of 2024', 'in 2020') parse interval and route to graph."""
    retriever = LegalHybridRetriever(eval_date=datetime.date(2026, 1, 1))

    # Test variety of year interval phrasings
    q1 = "Across the entirety of 2024, what was the statutory policy for workplace safety?"
    intent1 = retriever.parse_temporal_intent(q1)
    assert intent1.is_temporal is True
    assert intent1.interval == (datetime.date(2024, 1, 1), datetime.date(2025, 1, 1))
    assert intent1.intent_label == "year_2024"

    q2 = "Throughout calendar year 2021, what rules applied?"
    intent2 = retriever.parse_temporal_intent(q2)
    assert intent2.is_temporal is True
    assert intent2.interval == (datetime.date(2021, 1, 1), datetime.date(2022, 1, 1))
    assert intent2.intent_label == "year_2021"

    q3 = "What was the standard in 2020?"
    intent3 = retriever.parse_temporal_intent(q3)
    assert intent3.is_temporal is True
    assert intent3.interval == (datetime.date(2020, 1, 1), datetime.date(2021, 1, 1))


def test_known_as_of_transaction_time_routing_unit():
    """Verify bitemporal transaction-time parsing ('as known on', 'recorded as of') and retrieval masking."""
    from core.bitemporal_graph import BiTemporalGraph

    graph = BiTemporalGraph()
    dim = 8
    emb = np.zeros(dim, dtype=np.float32)
    emb[2] = 1.0

    # v1 recorded 2023-01-01, valid 2023-01-01
    v1 = graph.add_node("Rule v1: fee is $100", emb, valid_from=datetime.date(2023, 1, 1), recorded_at=datetime.date(2023, 1, 1))
    # v2 enacted 2023-11-01, but ONLY recorded on 2024-01-15 (delayed gazette/registration)
    v2 = graph.add_node("Rule v2: fee is $150", emb, valid_from=datetime.date(2023, 11, 1), recorded_at=datetime.date(2024, 1, 15))
    graph.nodes[v1].superseded_by_id = v2
    graph.nodes[v2].supersedes_id = v1

    class MockEmbedder:
        def embed_query(self, q):
            return emb

    retriever = LegalHybridRetriever(
        hopfield=None,
        graph=graph,
        embedder=MockEmbedder(),
        eval_date=datetime.date(2026, 1, 1)
    )

    query = "Per records available on 2023-12-01, what was the active standard on 2023-11-15?"
    intent = retriever.parse_temporal_intent(query)
    assert intent.is_temporal is True
    assert intent.known_as_of == datetime.date(2023, 12, 1)
    assert intent.as_of_date == datetime.date(2023, 11, 15)

    res = retriever.retrieve(query, top_k=1)
    assert len(res["results"]) == 1
    # On 2023-11-15 from perspective of transaction time 2023-12-01, v2 was not yet recorded!
    assert res["results"][0]["source"] == v1
    assert "$100" in res["results"][0]["text"]

