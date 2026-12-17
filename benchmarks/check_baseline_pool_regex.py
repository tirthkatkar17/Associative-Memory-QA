"""
Check baseline pool performance with regex BM25 tokenizer on Dev and Test splits.
"""
import sys
import re
import json
import numpy as np
from rank_bm25 import BM25Okapi

from benchmarks.run_phase0_replication import (
    load_hotpotqa_dataset,
    load_musique_dataset,
    load_2wikimultihop_dataset,
    EmbeddingEngine,
    compute_paired_bootstrap_ci
)

embedder = EmbeddingEngine()

datasets = [
    ("HotpotQA (Distractor)", load_hotpotqa_dataset, "multihop_hotpotqa_distractor_corpus_4922.npy"),
    ("MuSiQue", load_musique_dataset, "multihop_musique_corpus_6950.npy"),
    ("2WikiMultiHopQA", load_2wikimultihop_dataset, "multihop_2wikimultihop_corpus_3196.npy")
]

for name, loader, corpus_cache in datasets:
    corpus, queries = loader()
    dev_q = queries[:200]
    test_q = queries[200:500]
    doc_id_to_idx = {c["id"]: i for i, c in enumerate(corpus)}
    texts = [c["text"] for c in corpus]
    corpus_embs = np.load(f"data/embedding_cache/{corpus_cache}")
    
    dev_q_embs = embedder.model.encode([q["question"] for q in dev_q], normalize_embeddings=True)
    test_q_embs = embedder.model.encode([q["question"] for q in test_q], normalize_embeddings=True)
    
    dev_mapped = [set(doc_id_to_idx[d] for d in q["gold_doc_ids"] if d in doc_id_to_idx) for q in dev_q]
    test_mapped = [set(doc_id_to_idx[d] for d in q["gold_doc_ids"] if d in doc_id_to_idx) for q in test_q]
    
    # BM25 with regex \w+ tokenizer
    tok_corpus = [re.findall(r'\w+', t.lower()) for t in texts]
    bm = BM25Okapi(tok_corpus)
    
    def get_g2_top1(q_text, q_emb):
        dense_s = corpus_embs @ q_emb
        dense_order = np.argsort(-dense_s, kind="stable")
        dense_ranks = {idx: r + 1 for r, idx in enumerate(dense_order)}
        sparse_s = np.array(bm.get_scores(re.findall(r'\w+', q_text.lower())))
        sparse_order = np.argsort(-sparse_s, kind="stable")
        sparse_ranks = {idx: r + 1 for r, idx in enumerate(sparse_order)}
        rrf = {idx: (1.0 / (60.0 + dense_ranks[idx])) + (1.0 / (60.0 + sparse_ranks[idx])) for idx in range(len(corpus))}
        top_list = sorted(rrf.keys(), key=lambda x: (-rrf[x], x))
        return top_list[0], top_list[:10]

    # --- DEV EVALUATION ---
    dev_s1 = dev_q_embs @ corpus_embs.T
    dev_p1_dense = np.argmax(dev_s1, axis=1)
    dev_q2_texts_e = [f"{dev_q[i]['question']}\n{texts[dev_p1_dense[i]]}" for i in range(len(dev_q))]
    dev_q2_embs_e = embedder.model.encode(dev_q2_texts_e, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    dev_s2_e = dev_q2_embs_e @ corpus_embs.T

    dev_g2_p1 = [get_g2_top1(dev_q[i]["question"], dev_q_embs[i])[0] for i in range(len(dev_q))]
    dev_q2_texts_g2 = [f"{dev_q[i]['question']}\n{texts[dev_g2_p1[i]]}" for i in range(len(dev_q))]
    dev_q2_embs_g2 = embedder.model.encode(dev_q2_texts_g2, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    dev_s2_g2 = dev_q2_embs_g2 @ corpus_embs.T

    dev_scores = {}
    dev_scores["Method A"] = float(np.mean([dev_mapped[i].issubset(set(np.argsort(-dev_s1[i], kind="stable")[:10])) for i in range(len(dev_q))]))
    dev_scores["Method G2"] = float(np.mean([dev_mapped[i].issubset(set(get_g2_top1(dev_q[i]["question"], dev_q_embs[i])[1])) for i in range(len(dev_q))]))
    
    dev_e_hits = []
    for i in range(len(dev_q)):
        p1 = dev_p1_dense[i]
        s2 = dev_s2_e[i].copy()
        s2[p1] = -1e9
        comb = np.maximum(dev_s1[i], s2)
        comb[p1] = dev_s1[i][p1]
        dev_e_hits.append(1.0 if dev_mapped[i].issubset(set(np.argsort(-comb, kind="stable")[:10])) else 0.0)
    dev_scores["Method E"] = float(np.mean(dev_e_hits))

    dev_ep_hits = []
    for i in range(len(dev_q)):
        p1 = dev_p1_dense[i]
        top_s1 = np.argsort(-dev_s1[i], kind="stable")[:10]
        s2 = dev_s2_e[i].copy()
        s2[p1] = -1e9
        top_s2 = np.argsort(-s2, kind="stable")[:10]
        rrf = {}
        for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
        for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
        dev_ep_hits.append(1.0 if dev_mapped[i].issubset(set(sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10])) else 0.0)
    dev_scores["Method E'"] = float(np.mean(dev_ep_hits))

    dev_g2e_hits = []
    for i in range(len(dev_q)):
        p1, top_s1 = get_g2_top1(dev_q[i]["question"], dev_q_embs[i])
        s2 = dev_s2_g2[i].copy()
        s2[p1] = -1e9
        top_s2 = np.argsort(-s2, kind="stable")[:10]
        rrf = {}
        for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
        for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
        dev_g2e_hits.append(1.0 if dev_mapped[i].issubset(set(sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10])) else 0.0)
    dev_scores["Baseline G2->E"] = float(np.mean(dev_g2e_hits))

    strongest_dev = max(dev_scores.keys(), key=lambda k: dev_scores[k])

    # --- TEST EVALUATION ---
    test_s1 = test_q_embs @ corpus_embs.T
    test_p1_dense = np.argmax(test_s1, axis=1)
    test_q2_texts_e = [f"{test_q[i]['question']}\n{texts[test_p1_dense[i]]}" for i in range(len(test_q))]
    test_q2_embs_e = embedder.model.encode(test_q2_texts_e, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    test_s2_e = test_q2_embs_e @ corpus_embs.T

    test_g2_p1 = [get_g2_top1(test_q[i]["question"], test_q_embs[i])[0] for i in range(len(test_q))]
    test_q2_texts_g2 = [f"{test_q[i]['question']}\n{texts[test_g2_p1[i]]}" for i in range(len(test_q))]
    test_q2_embs_g2 = embedder.model.encode(test_q2_texts_g2, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    test_s2_g2 = test_q2_embs_g2 @ corpus_embs.T

    test_hits_a = [1.0 if test_mapped[i].issubset(set(np.argsort(-test_s1[i], kind="stable")[:10])) else 0.0 for i in range(len(test_q))]
    test_hits_g2 = [1.0 if test_mapped[i].issubset(set(get_g2_top1(test_q[i]["question"], test_q_embs[i])[1])) else 0.0 for i in range(len(test_q))]
    
    test_hits_e = []
    for i in range(len(test_q)):
        p1 = test_p1_dense[i]
        s2 = test_s2_e[i].copy()
        s2[p1] = -1e9
        comb = np.maximum(test_s1[i], s2)
        comb[p1] = test_s1[i][p1]
        test_hits_e.append(1.0 if test_mapped[i].issubset(set(np.argsort(-comb, kind="stable")[:10])) else 0.0)

    test_hits_ep = []
    for i in range(len(test_q)):
        p1 = test_p1_dense[i]
        top_s1 = np.argsort(-test_s1[i], kind="stable")[:10]
        s2 = test_s2_e[i].copy()
        s2[p1] = -1e9
        top_s2 = np.argsort(-s2, kind="stable")[:10]
        rrf = {}
        for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
        for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
        test_hits_ep.append(1.0 if test_mapped[i].issubset(set(sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10])) else 0.0)

    test_hits_g2e = []
    for i in range(len(test_q)):
        p1, top_s1 = get_g2_top1(test_q[i]["question"], test_q_embs[i])
        s2 = test_s2_g2[i].copy()
        s2[p1] = -1e9
        top_s2 = np.argsort(-s2, kind="stable")[:10]
        rrf = {}
        for r, idx in enumerate(top_s1): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
        for r, idx in enumerate(top_s2): rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
        test_hits_g2e.append(1.0 if test_mapped[i].issubset(set(sorted(rrf.keys(), key=lambda x: (-rrf[x], x))[:10])) else 0.0)

    # Paired differences
    # G2->E vs E
    d_g2e_e = [g2e - e for g2e, e in zip(test_hits_g2e, test_hits_e)]
    m_g2e_e, l_g2e_e, h_g2e_e = compute_paired_bootstrap_ci(d_g2e_e)
    # G2->E vs A
    d_g2e_a = [g2e - a for g2e, a in zip(test_hits_g2e, test_hits_a)]
    m_g2e_a, l_g2e_a, h_g2e_a = compute_paired_bootstrap_ci(d_g2e_a)
    # E' vs E
    d_ep_e = [ep - e for ep, e in zip(test_hits_ep, test_hits_e)]
    m_ep_e, l_ep_e, h_ep_e = compute_paired_bootstrap_ci(d_ep_e)

    print(f"\n==================== {name} ====================")
    print("Dev Scores (N=200):", {k: f"{v*100:.2f}%" for k, v in dev_scores.items()})
    print(f"Strongest Non-Oracle Baseline (Dev): {strongest_dev}")
    print("Test All@10 (N=300):")
    print(f"  Method A   : {np.mean(test_hits_a)*100:.2f}%")
    print(f"  Method G2  : {np.mean(test_hits_g2)*100:.2f}%")
    print(f"  Method E   : {np.mean(test_hits_e)*100:.2f}%")
    print(f"  Method E'  : {np.mean(test_hits_ep)*100:.2f}%")
    print(f"  G2->E      : {np.mean(test_hits_g2e)*100:.2f}%")
    print(f"  Paired Diffs (95% CI, B=20,000):")
    print(f"    G2->E vs E : {m_g2e_e*100:+.2f} pts [{l_g2e_e*100:+.2f}%, {h_g2e_e*100:+.2f}%]")
    print(f"    G2->E vs A : {m_g2e_a*100:+.2f} pts [{l_g2e_a*100:+.2f}%, {h_g2e_a*100:+.2f}%]")
    print(f"    E' vs E    : {m_ep_e*100:+.2f} pts [{l_ep_e*100:+.2f}%, {h_ep_e*100:+.2f}%]")
