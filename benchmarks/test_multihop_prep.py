import sys
sys.stdout.reconfigure(encoding="utf-8")
import json
import random
import datasets
from huggingface_hub import hf_hub_download

# Test data preparation for HotpotQA, MuSiQue, 2WikiMultiHopQA

def check_hotpot():
    hp = datasets.load_dataset("hotpot_qa", "distractor", split="validation")
    rng = random.Random(42)
    indices = list(range(len(hp)))
    rng.shuffle(indices)
    selected_indices = indices[:500]
    
    corpus_dict = {}
    queries = []
    
    for idx in selected_indices:
        ex = hp[idx]
        q_id = ex["id"]
        q_text = ex["question"]
        q_type = ex["type"]
        
        # Supporting facts: set of titles
        supp_titles = set(ex["supporting_facts"]["title"])
        
        # Context paragraphs
        doc_ids = []
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            text = f"{title}\n{' '.join(sents)}"
            # Stable unique doc key
            doc_key = f"hp_{title}"
            if doc_key not in corpus_dict:
                corpus_dict[doc_key] = {"id": doc_key, "title": title, "text": text}
            doc_ids.append(doc_key)
            
        gold_doc_ids = [f"hp_{t}" for t in supp_titles]
        
        # Identify Hop 1 vs Hop 2
        # For bridge: the title with higher lexical overlap with the question is Hop 1
        q_lower = q_text.lower()
        if len(gold_doc_ids) >= 2:
            scores = []
            for gid in gold_doc_ids:
                t = corpus_dict[gid]["title"].split("(")[0].strip().lower()
                overlap = len(set(t.split()) & set(q_lower.split()))
                in_q = 1 if t in q_lower else 0
                scores.append((in_q, overlap))
            # Highest score is hop 1
            if scores[1] > scores[0]:
                hop1_id = gold_doc_ids[1]
                hop2_id = gold_doc_ids[0]
            else:
                hop1_id = gold_doc_ids[0]
                hop2_id = gold_doc_ids[1]
        elif len(gold_doc_ids) == 1:
            hop1_id = gold_doc_ids[0]
            hop2_id = gold_doc_ids[0]
        else:
            hop1_id = None
            hop2_id = None
            
        queries.append({
            "id": q_id,
            "question": q_text,
            "type": q_type,
            "gold_doc_ids": gold_doc_ids,
            "hop1_id": hop1_id,
            "hop2_id": hop2_id
        })
        
    print(f"HotpotQA: 500 questions, {len(corpus_dict)} unique pooled passages.")
    print("Sample query 0:", queries[0])

def check_musique():
    mq = datasets.load_dataset("dgslibisey/MuSiQue", split="validation")
    rng = random.Random(42)
    indices = list(range(len(mq)))
    rng.shuffle(indices)
    selected_indices = indices[:500]
    
    corpus_dict = {}
    queries = []
    
    for idx in selected_indices:
        ex = mq[idx]
        q_id = ex["id"]
        q_text = ex["question"]
        decomp = ex.get("question_decomposition", [])
        
        q_doc_ids = []
        for p in ex["paragraphs"]:
            p_idx = p["idx"]
            p_title = p["title"]
            p_text = f"{p_title}\n{p['paragraph_text']}"
            doc_key = f"mq_{q_id}_{p_idx}"
            corpus_dict[doc_key] = {"id": doc_key, "title": p_title, "text": p_text}
            q_doc_ids.append(doc_key)
            
        gold_doc_ids = [f"mq_{q_id}_{p['idx']}" for p in ex["paragraphs"] if p["is_supporting"]]
        
        # Hop 1 and Hop 2 from decomposition
        hop1_id = None
        hop2_id = None
        if len(decomp) >= 2:
            hop1_idx = decomp[0]["paragraph_support_idx"]
            hop2_idx = decomp[1]["paragraph_support_idx"]
            hop1_id = f"mq_{q_id}_{hop1_idx}"
            hop2_id = f"mq_{q_id}_{hop2_idx}"
        elif len(gold_doc_ids) >= 2:
            hop1_id = gold_doc_ids[0]
            hop2_id = gold_doc_ids[1]
        elif len(gold_doc_ids) == 1:
            hop1_id = gold_doc_ids[0]
            hop2_id = gold_doc_ids[0]
            
        queries.append({
            "id": q_id,
            "question": q_text,
            "gold_doc_ids": gold_doc_ids,
            "hop1_id": hop1_id,
            "hop2_id": hop2_id
        })
        
    print(f"MuSiQue: 500 questions, {len(corpus_dict)} unique pooled passages.")
    print("Sample query 0:", queries[0])

def check_2wiki():
    path_2w = hf_hub_download(repo_id="voidful/2WikiMultihopQA", filename="dev.json", repo_type="dataset")
    with open(path_2w, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    rng = random.Random(42)
    indices = list(range(len(data)))
    rng.shuffle(indices)
    selected_indices = indices[:500]
    
    corpus_dict = {}
    queries = []
    
    for idx in selected_indices:
        ex = data[idx]
        q_id = ex["_id"]
        q_text = ex["question"]
        q_type = ex.get("type", "")
        
        # Supporting titles
        supp_titles = list(dict.fromkeys([s[0] for s in ex.get("supporting_facts", [])]))
        
        for c in ex.get("context", []):
            title = c[0]
            sents = c[1]
            text = f"{title}\n{' '.join(sents)}"
            doc_key = f"tw_{title}"
            if doc_key not in corpus_dict:
                corpus_dict[doc_key] = {"id": doc_key, "title": title, "text": text}
                
        gold_doc_ids = [f"tw_{t}" for t in supp_titles]
        
        # Hop 1 and Hop 2: from evidences or supporting facts order
        hop1_id = gold_doc_ids[0] if len(gold_doc_ids) > 0 else None
        hop2_id = gold_doc_ids[1] if len(gold_doc_ids) > 1 else hop1_id
        
        queries.append({
            "id": q_id,
            "question": q_text,
            "type": q_type,
            "gold_doc_ids": gold_doc_ids,
            "hop1_id": hop1_id,
            "hop2_id": hop2_id
        })
        
    print(f"2WikiMultiHopQA: 500 questions, {len(corpus_dict)} unique pooled passages.")
    print("Sample query 0:", queries[0])

if __name__ == "__main__":
    check_hotpot()
    check_musique()
    check_2wiki()
