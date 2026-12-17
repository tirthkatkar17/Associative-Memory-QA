import sys
sys.stdout.reconfigure(encoding="utf-8")
import json
import datasets
from huggingface_hub import hf_hub_download

print("=== HOTPOTQA (Distractor) ===")
hp = datasets.load_dataset("hotpot_qa", "distractor", split="validation")
for i in range(10):
    ex = hp[i]
    q = ex["question"]
    qtype = ex["type"]
    titles = list(dict.fromkeys(ex["supporting_facts"]["title"]))
    print(f"\nEx {i} [{qtype}]: {q}")
    for t in titles:
        in_q = t.lower() in q.lower()
        print(f"  Supporting: '{t}' -> In question: {in_q}")

print("\n=== MUSIQUE ===")
mq = datasets.load_dataset("dgslibisey/MuSiQue", split="validation")
for i in range(5):
    ex = mq[i]
    q = ex["question"]
    decomp = ex.get("question_decomposition", [])
    print(f"\nMuSiQue Ex {i}: {q}")
    print(f"  Decomposition steps: {len(decomp)}")
    for step_idx, step in enumerate(decomp):
        p_idx = step["paragraph_support_idx"]
        p_title = ex["paragraphs"][p_idx]["title"]
        print(f"    Hop {step_idx+1}: {step['question']} -> Para {p_idx} ('{p_title}')")

print("\n=== 2WIKIMULTIHOPQA ===")
path_2w = hf_hub_download(repo_id="voidful/2WikiMultihopQA", filename="dev.json", repo_type="dataset")
with open(path_2w, "r", encoding="utf-8") as f:
    tw_data = json.load(f)

for i in range(5):
    ex = tw_data[i]
    q = ex["question"]
    qtype = ex.get("type")
    evidences = ex.get("evidences", [])
    supp = list(dict.fromkeys([s[0] for s in ex.get("supporting_facts", [])]))
    print(f"\n2Wiki Ex {i} [{qtype}]: {q}")
    print(f"  Supporting titles: {supp}")
    print(f"  Evidences count: {len(evidences)}")
    for ev in evidences:
        print(f"    Evidence: {ev}")
