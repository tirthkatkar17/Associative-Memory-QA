"""
Dataset Loaders for Retrieval Benchmark Harness.

Supports:
- BEIR SciFact (mteb/scifact)
- BEIR NFCorpus (mteb/nfcorpus)
- HotpotQA Multi-Hop (hotpot_qa distractor split into dev and test)

Standard data contract:
{
    "dataset_name": str,
    "is_multihop": bool,
    "corpus": List[Dict[str, Any]], # [{"id": str, "text": str}]
    "dev_queries": List[Dict[str, Any]], # [{"id": str, "text": str}]
    "dev_qrels": List[Dict[str, int]], # list of qrels dicts matching dev_queries
    "test_queries": List[Dict[str, Any]],
    "test_qrels": List[Dict[str, int]]
}
"""

from typing import Dict, List, Any, Tuple
from datasets import load_dataset


def load_scifact_benchmark(max_dev_queries: int = 300, max_test_queries: int = 300) -> Dict[str, Any]:
    """Loads BEIR SciFact corpus, dev split, and test split."""
    print("Loading BEIR SciFact dataset...")
    raw_corpus = load_dataset("mteb/scifact", "corpus", split="corpus")
    raw_queries = load_dataset("mteb/scifact", "queries", split="queries")
    raw_qrels_train = load_dataset("mteb/scifact", "default", split="train")
    raw_qrels_test = load_dataset("mteb/scifact", "default", split="test")

    corpus = []
    for item in raw_corpus:
        doc_id = str(item["_id"])
        title = item.get("title", "") or ""
        body = item.get("text", "") or ""
        full_text = f"{title}\n{body}".strip() if title else body
        corpus.append({"id": doc_id, "text": full_text})

    query_lookup = {str(item["_id"]): item["text"] for item in raw_queries}

    # Aggregate qrels by query
    dev_qrels_map = {}
    for row in raw_qrels_train:
        qid = str(row["query-id"])
        cid = str(row["corpus-id"])
        score = int(row["score"])
        if qid not in dev_qrels_map:
            dev_qrels_map[qid] = {}
        dev_qrels_map[qid][cid] = score

    test_qrels_map = {}
    for row in raw_qrels_test:
        qid = str(row["query-id"])
        cid = str(row["corpus-id"])
        score = int(row["score"])
        if qid not in test_qrels_map:
            test_qrels_map[qid] = {}
        test_qrels_map[qid][cid] = score

    # Build aligned query and qrels lists
    dev_queries = []
    dev_qrels = []
    for qid, qrels in dev_qrels_map.items():
        if qid in query_lookup and len(dev_queries) < max_dev_queries:
            dev_queries.append({"id": qid, "text": query_lookup[qid]})
            dev_qrels.append(qrels)

    test_queries = []
    test_qrels = []
    for qid, qrels in test_qrels_map.items():
        if qid in query_lookup and len(test_queries) < max_test_queries:
            test_queries.append({"id": qid, "text": query_lookup[qid]})
            test_qrels.append(qrels)

    print(f"Loaded SciFact: {len(corpus)} docs | {len(dev_queries)} dev queries | {len(test_queries)} test queries.")
    return {
        "dataset_name": "BEIR-SciFact",
        "is_multihop": False,
        "corpus": corpus,
        "dev_queries": dev_queries,
        "dev_qrels": dev_qrels,
        "test_queries": test_queries,
        "test_qrels": test_qrels
    }


def load_nfcorpus_benchmark(max_dev_queries: int = 300, max_test_queries: int = 300) -> Dict[str, Any]:
    """Loads BEIR NFCorpus corpus, dev split, and test split."""
    print("Loading BEIR NFCorpus dataset...")
    raw_corpus = load_dataset("mteb/nfcorpus", "corpus", split="corpus")
    raw_queries = load_dataset("mteb/nfcorpus", "queries", split="queries")
    raw_qrels_dev = load_dataset("mteb/nfcorpus", "default", split="dev")
    raw_qrels_test = load_dataset("mteb/nfcorpus", "default", split="test")

    corpus = []
    for item in raw_corpus:
        doc_id = str(item["_id"])
        title = item.get("title", "") or ""
        body = item.get("text", "") or ""
        full_text = f"{title}\n{body}".strip() if title else body
        corpus.append({"id": doc_id, "text": full_text})

    query_lookup = {str(item["_id"]): item["text"] for item in raw_queries}

    dev_qrels_map = {}
    for row in raw_qrels_dev:
        qid = str(row["query-id"])
        cid = str(row["corpus-id"])
        score = int(row["score"])
        if qid not in dev_qrels_map:
            dev_qrels_map[qid] = {}
        dev_qrels_map[qid][cid] = score

    test_qrels_map = {}
    for row in raw_qrels_test:
        qid = str(row["query-id"])
        cid = str(row["corpus-id"])
        score = int(row["score"])
        if qid not in test_qrels_map:
            test_qrels_map[qid] = {}
        test_qrels_map[qid][cid] = score

    dev_queries = []
    dev_qrels = []
    for qid, qrels in dev_qrels_map.items():
        if qid in query_lookup and len(dev_queries) < max_dev_queries:
            dev_queries.append({"id": qid, "text": query_lookup[qid]})
            dev_qrels.append(qrels)

    test_queries = []
    test_qrels = []
    for qid, qrels in test_qrels_map.items():
        if qid in query_lookup and len(test_queries) < max_test_queries:
            test_queries.append({"id": qid, "text": query_lookup[qid]})
            test_qrels.append(qrels)

    print(f"Loaded NFCorpus: {len(corpus)} docs | {len(dev_queries)} dev queries | {len(test_queries)} test queries.")
    return {
        "dataset_name": "BEIR-NFCorpus",
        "is_multihop": False,
        "corpus": corpus,
        "dev_queries": dev_queries,
        "dev_qrels": dev_qrels,
        "test_queries": test_queries,
        "test_qrels": test_qrels
    }


def load_hotpotqa_benchmark(num_dev: int = 300, num_test: int = 300, seed: int = 42) -> Dict[str, Any]:
    """Loads HotpotQA validation multi-hop queries and contexts, split into dev and test."""
    print("Loading HotpotQA validation dataset...")
    dataset = load_dataset("hotpot_qa", "distractor", split="validation")
    total_needed = num_dev + num_test
    shuffled = dataset.shuffle(seed=seed).select(range(min(total_needed, len(dataset))))

    seen_docs = {}
    corpus = []

    def get_or_add_doc(title: str, text: str) -> str:
        key = (title, text)
        if key not in seen_docs:
            doc_id = f"doc_{len(seen_docs)}"
            seen_docs[key] = doc_id
            full = f"{title}\n{text}".strip()
            corpus.append({"id": doc_id, "text": full, "title": title})
        return seen_docs[key]

    dev_queries = []
    dev_qrels = []
    test_queries = []
    test_qrels = []

    for i, item in enumerate(shuffled):
        qid = f"hotpot_{i}"
        q_text = item["question"]
        supporting_titles = set(item["supporting_facts"]["title"])

        item_qrels = {}
        for title, sentences in zip(item["context"]["title"], item["context"]["sentences"]):
            ctx_text = "".join(sentences)
            doc_id = get_or_add_doc(title, ctx_text)
            if title in supporting_titles:
                item_qrels[doc_id] = 1

        if i < num_dev:
            dev_queries.append({"id": qid, "text": q_text})
            dev_qrels.append(item_qrels)
        else:
            test_queries.append({"id": qid, "text": q_text})
            test_qrels.append(item_qrels)

    print(f"Loaded HotpotQA: {len(corpus)} docs | {len(dev_queries)} dev queries | {len(test_queries)} test queries.")
    return {
        "dataset_name": "HotpotQA",
        "is_multihop": True,
        "corpus": corpus,
        "dev_queries": dev_queries,
        "dev_qrels": dev_qrels,
        "test_queries": test_queries,
        "test_qrels": test_qrels
    }
