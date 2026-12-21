import sys
sys.stdout.reconfigure(encoding="utf-8")
import json
from huggingface_hub import hf_hub_download

path = hf_hub_download(repo_id="voidful/2WikiMultihopQA", filename="dev.json", repo_type="dataset")
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

for i in range(10):
    ex = data[i]
    qtype = ex.get("type")
    supp = list(dict.fromkeys([s[0] for s in ex.get("supporting_facts", [])]))
    evidences = ex.get("evidences", [])
    print(f"\nEx {i} [{qtype}] Q: {ex['question']}")
    print(f"  Supporting titles ({len(supp)}): {supp}")
    print(f"  Evidences ({len(evidences)}):")
    for ev in evidences:
        print(f"    {ev}")
