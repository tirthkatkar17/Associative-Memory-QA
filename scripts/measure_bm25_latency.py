import time
import math
from collections import defaultdict
import numpy as np
import json
from rank_bm25 import BM25Okapi
from core.memory.bm25_backend import regex_tokenizer
from benchmarks.run_phase0_replication import (
    load_hotpotqa_dataset,
    load_musique_dataset,
    load_2wikimultihop_dataset
)

datasets = [
    ("HotpotQA (Distractor)", load_hotpotqa_dataset),
    ("MuSiQue", load_musique_dataset),
    ("2WikiMultiHopQA", load_2wikimultihop_dataset)
]

results = {}

for name, loader in datasets:
    corpus, queries = loader()
    test_queries = queries[200:500]
    corpus_texts = [f"{doc.get('title', '')}\n{doc['text']}" for doc in corpus]
    N = len(corpus_texts)
    tok_corpus = [regex_tokenizer(t) for t in corpus_texts]

    # 1. Full scan rank_bm25
    bm25 = BM25Okapi(tok_corpus, k1=1.5, b=0.75, epsilon=0.25)
    t0 = time.perf_counter()
    for q in test_queries:
        toks = regex_tokenizer(q["question"])
        sc = np.array(bm25.get_scores(toks))
    t_full_scan = (time.perf_counter() - t0) / len(test_queries) * 1000.0

    # 2. Inverted Index BM25
    doc_lens = np.array([len(t) for t in tok_corpus], dtype=np.float32)
    avgdl = float(np.mean(doc_lens))
    inverted_index = defaultdict(list)
    for doc_id, toks in enumerate(tok_corpus):
        counts = defaultdict(int)
        for t in toks:
            counts[t] += 1
        for t, c in counts.items():
            inverted_index[t].append((doc_id, c))

    idf_dict = {
        term: math.log((N - len(postings) + 0.5) / (len(postings) + 0.5) + 1.0)
        for term, postings in inverted_index.items()
    }

    t0 = time.perf_counter()
    for q in test_queries:
        toks = regex_tokenizer(q["question"])
        scores = np.zeros(N, dtype=np.float32)
        for t in toks:
            if t in inverted_index:
                idf = idf_dict[t]
                for doc_id, tf in inverted_index[t]:
                    denom = tf + 1.5 * (1.0 - 0.75 + 0.75 * (doc_lens[doc_id] / avgdl))
                    scores[doc_id] += idf * (tf * 2.5) / denom
    t_inverted = (time.perf_counter() - t0) / len(test_queries) * 1000.0

    results[name] = {
        "corpus_size": N,
        "bm25_full_scan_ms": t_full_scan,
        "bm25_inverted_index_ms": t_inverted
    }
    print(f"{name:25s} (N={N}): Full-scan BM25 = {t_full_scan:6.2f} ms | Inverted Index BM25 = {t_inverted:6.2f} ms")

with open("scratch/bm25_latency_measured.json", "w") as f:
    json.dump(results, f, indent=2)
