"""
Script: scripts/build_explorer_toy.py
Builds the deterministic 12-passage toy corpus and sample queries for the
Page B Interactive Explorer.
Features:
- Deterministic 16D unit vectors via QR decomposition for clean separation
- Sentence counts 1..6 across the 12 passages to demonstrate length-bias
- Title vectors (16D)
- BM25 token frequencies
- 3 multi-hop sample queries
"""

import json
import os
import numpy as np


def normalize(v):
    norm = np.linalg.norm(v)
    if norm < 1e-9:
        return v
    return v / norm


def main():
    np.random.seed(42)
    dim = 16

    # Generate 12 orthogonal base directions
    Q, _ = np.linalg.qr(np.random.randn(dim, dim))

    passage_templates = [
        ("doc_01", "Arthur's Magazine", 1, ["Arthur's Magazine was an American literary periodical published in Philadelphia."]),
        ("doc_02", "First for Women", 2, [
            "First for Women is a woman's magazine published by Bauer Media Group in Englewood Cliffs, New Jersey.",
            "It covers health, beauty, food, and human interest stories for adult women."
        ]),
        ("doc_03", "Philadelphia Publishing History", 4, [
            "Philadelphia was one of the earliest centers of American publishing.",
            "Magazines such as Graham's Magazine and Arthur's Magazine were founded there in the 1840s.",
            "The city's printing houses relied on steam presses imported from England.",
            "Many prominent 19th century authors published their initial works in Philadelphia journals."
        ]),
        ("doc_04", "Bauer Media Group Corporate Overview", 6, [
            "Bauer Media Group is a German multimedia conglomerate based in Hamburg.",
            "It was founded in 1875 by Ludolph Bauer as a small printing shop.",
            "Over decades it expanded internationally across Europe, the UK, and the United States.",
            "In the US market, Bauer publishes popular titles including First for Women and Woman's World.",
            "Its headquarters for North American publishing operations are in Englewood Cliffs, New Jersey.",
            "The company remains privately owned by the Bauer family."
        ]),
        ("doc_05", "Englewood Cliffs New Jersey", 2, [
            "Englewood Cliffs is a borough in Bergen County, New Jersey, situated atop the Palisades.",
            "It serves as the headquarters for several major corporations and media publishers."
        ]),
        ("doc_06", "American Literary Periodicals 1840-1860", 5, [
            "The antebellum era saw a rapid boom in American monthly periodicals.",
            "Publishers competed intensely for serialized fiction and poetry.",
            "Arthur's Magazine, edited by T.S. Arthur, targeted family readers with moral tales.",
            "Circulation rose rapidly across the mid-Atlantic states before merging with Godey's Lady's Book.",
            "This period established the commercial template for modern weekly lifestyle magazines."
        ]),
        ("doc_07", "Ludolph Bauer Biography", 1, [
            "Ludolph Bauer was a German printer and businessman who founded Bauer Media Group in 1875."
        ]),
        ("doc_08", "Godey's Lady's Book", 3, [
            "Godey's Lady's Book was a famous American women's magazine published in Philadelphia.",
            "It merged with Arthur's Magazine in May 1846.",
            "Sarah Josepha Hale served as its influential editor for four decades."
        ]),
        ("doc_09", "Printing Technology in 19th Century Media", 6, [
            "The invention of the rotary printing press revolutionized journalism.",
            "High-speed presses allowed daily runs exceeding twenty thousand copies.",
            "Publishers in Philadelphia and New York pioneered automated bookbinding.",
            "Steam power significantly reduced paper and ink overhead costs.",
            "Literary periodicals benefited from faster regional railway distribution networks.",
            "This technological transition lowered subscription prices nationwide."
        ]),
        ("doc_10", "Bergen County Media Industry", 2, [
            "Bergen County hosts significant media, logistics, and corporate headquarters in New Jersey.",
            "Its proximity to New York City makes it a favored hub for magazine publishing offices."
        ]),
        ("doc_11", "T. S. Arthur", 4, [
            "Timothy Shay Arthur was an American author and temperance activist.",
            "He founded Arthur's Magazine in 1844 in Philadelphia.",
            "His most famous novel was Ten Nights in a Bar-Room and What I Saw There.",
            "He actively supported early copyright reform in American publishing."
        ]),
        ("doc_12", "Woman's World Magazine", 3, [
            "Woman's World is an American weekly magazine published by Bauer Media Group.",
            "It features cooking recipes, weight-loss plans, and relationship advice.",
            "It shares editorial offices with First for Women in Englewood Cliffs, New Jersey."
        ]),
    ]

    passages = []
    for idx, (doc_id, title, m_d, sentences) in enumerate(passage_templates):
        base_v = Q[:, idx]
        v_doc = normalize(base_v)
        v_title = normalize(base_v * 0.8 + np.random.randn(dim) * 0.2)

        sent_vecs = []
        for s_idx in range(m_d):
            attenuation = 0.85 - (s_idx * 0.08)
            sv = normalize(base_v * attenuation + np.random.randn(dim) * (1.0 - attenuation))
            sent_vecs.append(sv.tolist())

        tokens = {}
        words = (" ".join([title] + sentences)).lower().replace(",", "").replace(".", "").split()
        for w in words:
            if len(w) > 3:
                tokens[w] = tokens.get(w, 0) + 1

        passages.append({
            "id": doc_id,
            "title": title,
            "m_d": m_d,
            "sentences": sentences,
            "title_vector": v_title.tolist(),
            "doc_vector": v_doc.tolist(),
            "sentence_vectors": sent_vecs,
            "bm25_tokens": tokens,
        })

    # Sample queries with asymmetric combination to prevent exact score ties
    q1_vec = normalize(np.array(passages[1]["doc_vector"]) * 0.75 + np.array(passages[3]["doc_vector"]) * 0.50 + np.random.randn(dim) * 0.1)
    q2_vec = normalize(np.array(passages[0]["doc_vector"]) * 0.80 + np.array(passages[7]["doc_vector"]) * 0.45 + np.random.randn(dim) * 0.1)
    q3_vec = normalize(np.array(passages[3]["doc_vector"]) * 0.40 + np.array(passages[6]["doc_vector"]) * 0.85 + np.random.randn(dim) * 0.1)

    queries = [
        {
            "id": "q1",
            "text": "Which company publishes First for Women and where is its headquarters?",
            "vector": q1_vec.tolist(),
            "bm25_terms": ["first", "women", "publishes", "company", "headquarters", "bauer"]
        },
        {
            "id": "q2",
            "text": "In what city was Arthur's Magazine published and what magazine did it merge with?",
            "vector": q2_vec.tolist(),
            "bm25_terms": ["arthur's", "magazine", "published", "city", "philadelphia", "merge", "godey's"]
        },
        {
            "id": "q3",
            "text": "Who founded Bauer Media Group and what year was it established?",
            "vector": q3_vec.tolist(),
            "bm25_terms": ["ludolph", "bauer", "media", "group", "founded", "year", "1875"]
        }
    ]

    out_data = {
        "corpus_name": "Explorer 12-Passage Toy Corpus",
        "dimension": dim,
        "seed": 42,
        "passages": passages,
        "queries": queries
    }

    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "explorer_toy_corpus.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)

    print(f"Successfully generated {out_path} with {len(passages)} passages and {len(queries)} queries.")


if __name__ == "__main__":
    main()
