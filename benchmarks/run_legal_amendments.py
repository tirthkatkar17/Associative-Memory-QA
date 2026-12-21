import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import datetime
import numpy as np
from core.embeddings import EmbeddingEngine
from core.hopfield_torch import PyTorchHopfieldMemory
from core.bitemporal_graph import BiTemporalGraph
from core.hybrid_retriever import LegalHybridRetriever

def main():
    print("Initializing Legal Hybrid Infrastructure...")
    embedder = EmbeddingEngine(model_name="all-MiniLM-L6-v2")
    hopfield = PyTorchHopfieldMemory(beta=8.0, n_iter=3)
    graph = BiTemporalGraph()

    # Create synthetic legal dataset
    doc1_text = "The penalty for late delivery is $50,000."
    doc2_text = "Amendment: The penalty for late delivery is increased to $75,000."
    doc3_text = "The governing law for this contract is the state of California."
    
    print("Embedding legal clauses...")
    emb1 = embedder.embed_query(doc1_text)
    emb2 = embedder.embed_query(doc2_text)
    emb3 = embedder.embed_query(doc3_text)

    print("Populating Bi-Temporal Graph & Hopfield Memory...")
    # Add to graph: doc1 valid 2023-01-01 to 2024-01-01, doc2 valid 2024-01-01 onwards
    node1_id = graph.add_node(doc1_text, emb1, valid_from=datetime.date(2023, 1, 1))
    node2_id = graph.amend_node(node1_id, doc2_text, emb2, valid_from=datetime.date(2024, 1, 1))
    node3_id = graph.add_node(doc3_text, emb3, valid_from=datetime.date(2023, 1, 1))
    
    # Add to Hopfield (which sees a flat array of all facts)
    patterns = np.array([emb1, emb2, emb3])
    metadata = [
        {"chunk_id": "doc1", "text": doc1_text},
        {"chunk_id": "doc2", "text": doc2_text},
        {"chunk_id": "doc3", "text": doc3_text}
    ]
    hopfield.store(patterns, metadata)

    hybrid = LegalHybridRetriever(hopfield, graph, embedder)

    print("\n" + "="*60)
    print("1. Untimed Query: 'penalty' does NOT falsely trigger graph")
    print("="*60)
    query_untimed = "What is the penalty for late delivery?"
    res_untimed = hybrid.retrieve(query_untimed, top_k=1)
    print(f"Query: '{query_untimed}'")
    print(f"Routed to: {res_untimed['route'].upper()}")
    assert res_untimed['route'] == "hopfield", f"Expected hopfield, got {res_untimed['route']}"
    print(f"Result: {res_untimed['results'][0]['text']}")

    print("\n" + "="*60)
    print("2. Temporal Query: 'current' routes to Graph (latest amendment)")
    print("="*60)
    query_current = "What is the current penalty for late delivery?"
    res_current = hybrid.retrieve(query_current, top_k=1)
    print(f"Query: '{query_current}'")
    print(f"Routed to: {res_current['route'].upper()}")
    assert res_current['route'] == "graph", f"Expected graph, got {res_current['route']}"
    print(f"Result: {res_current['results'][0]['text']}")
    assert "$75,000" in res_current['results'][0]['text'], "Expected $75,000 in current penalty"

    print("\n" + "="*60)
    print("3. As-Of Query: 'in 2023' routes to Graph with as_of_date")
    print("="*60)
    query_2023 = "What was the penalty for late delivery in 2023?"
    res_2023 = hybrid.retrieve(query_2023, top_k=1)
    print(f"Query: '{query_2023}'")
    print(f"Routed to: {res_2023['route'].upper()} (as_of_date: {res_2023['as_of_date']})")
    assert res_2023['route'] == "graph", f"Expected graph, got {res_2023['route']}"
    print(f"Result: {res_2023['results'][0]['text']}")
    assert "$50,000" in res_2023['results'][0]['text'], "Expected $50,000 in 2023 penalty"

    print("\n" + "="*60)
    print("4. Amendment Query: 'before the amendment' retrieves historical clause")
    print("="*60)
    query_before = "What was the late delivery penalty before the amendment?"
    res_before = hybrid.retrieve(query_before, top_k=1)
    print(f"Query: '{query_before}'")
    print(f"Routed to: {res_before['route'].upper()} (intent: {res_before['temporal_intent']})")
    assert res_before['route'] == "graph", f"Expected graph, got {res_before['route']}"
    print(f"Result: {res_before['results'][0]['text']}")
    assert "$50,000" in res_before['results'][0]['text'], "Expected $50,000 before amendment"

    print("\n" + "="*60)
    print("5. Non-temporal Vague Query routes to Hopfield")
    print("="*60)
    query_vague = "governing law state"
    res_vague = hybrid.retrieve(query_vague, top_k=1)
    print(f"Query: '{query_vague}'")
    print(f"Routed to: {res_vague['route'].upper()}")
    assert res_vague['route'] == "hopfield", f"Expected hopfield, got {res_vague['route']}"
    print(f"Result: {res_vague['results'][0]['text']}")

    print("\n" + "="*60)
    print("All legal hybrid routing tests passed with verified correctness!")
    print("="*60)

if __name__ == "__main__":
    main()
