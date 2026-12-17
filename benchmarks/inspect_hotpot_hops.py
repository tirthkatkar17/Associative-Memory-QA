import sys
sys.stdout.reconfigure(encoding="utf-8")
import datasets

hp = datasets.load_dataset("hotpot_qa", "distractor", split="validation")
bridge_count = 0
for i in range(len(hp)):
    ex = hp[i]
    if ex["type"] != "bridge":
        continue
    bridge_count += 1
    q = ex["question"]
    supp = list(dict.fromkeys(ex["supporting_facts"]["title"]))
    if len(supp) != 2:
        continue
    
    t0_in_q = supp[0].lower() in q.lower()
    t1_in_q = supp[1].lower() in q.lower()
    print(f"Bridge {bridge_count} Q: {q}")
    print(f"  Supp 0: '{supp[0]}' (in Q: {t0_in_q})")
    print(f"  Supp 1: '{supp[1]}' (in Q: {t1_in_q})")
    if bridge_count >= 15:
        break
