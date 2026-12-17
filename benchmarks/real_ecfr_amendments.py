"""
Real-World Regulatory Amendment Corpus: eCFR Title 17 (SEC / Commodity Futures Trading Commission).

Constructed from the official Electronic Code of Federal Regulations (eCFR) Versioner API:
- Point-in-time statutory sections across Title 17
- Substantive multi-version amendment chains (2016 to 2025)
- Real valid time (amendment_date) and real transaction time (issue_date in Federal Register)
- Real statutory provisions without synthetic tokens or version hints
"""

import json
import random
import datetime
from pathlib import Path
from typing import Dict, Any, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_FILE = PROJECT_ROOT / "benchmarks" / "real_ecfr_corpus.json"


def load_real_ecfr_corpus(seed: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Loads the real eCFR statutory amendment corpus and generates gold temporal benchmark queries.
    Returns: (clauses, dev_queries, test_queries)
    """
    if not CACHE_FILE.is_file():
        raise FileNotFoundError(f"Real eCFR corpus cache not found at {CACHE_FILE}. Run scratch_build_ecfr_corpus.py first.")

    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    clauses = data["clauses"]
    chains = data["chains"]

    rng = random.Random(seed)
    all_queries = []
    q_counter = 0

    for topic_id, chain in chains.items():
        title = chain[0]["title"]
        sec = chain[0].get("section", "")

        # 1. Point Valid-Time Queries (dates when each version was active)
        for v_idx, c in enumerate(chain):
            v_from = datetime.date.fromisoformat(c["valid_from"])
            v_to = datetime.date.fromisoformat(c["valid_to"]) if c.get("valid_to") else None
            # Choose a target date inside this validity window
            if v_to:
                delta_days = (v_to - v_from).days
                mid_date = v_from + datetime.timedelta(days=max(1, delta_days // 2))
            else:
                mid_date = v_from + datetime.timedelta(days=30)

            dt_str = mid_date.isoformat()
            q_counter += 1
            is_held_out = (q_counter % 2 == 1)
            if is_held_out:
                q_text = f"Under Section {sec} rules effective on {dt_str}, what were the requirements for {title.lower()}?"
            else:
                q_text = f"What was the statutory requirement for {title.lower()} on {dt_str}?"

            all_queries.append({
                "query_id": f"q_ecfr_{q_counter}",
                "query": q_text,
                "topic_id": topic_id,
                "target_version": v_idx + 1,
                "gold_id": c["id"],
                "query_type": "point_valid_time",
                "phrasing_split": "held_out" if is_held_out else "seen",
                "valid_as_of": dt_str,
                "known_as_of": None,
            })

        # 2. Year Interval Queries
        years_present = set()
        for v_idx, c in enumerate(chain):
            v_from = datetime.date.fromisoformat(c["valid_from"])
            yr = v_from.year
            if yr not in years_present and yr >= 2017:
                years_present.add(yr)
                q_counter += 1
                is_held_out = (q_counter % 2 == 1)
                if is_held_out:
                    q_text = f"Throughout calendar year {yr}, what regulatory rule was active for Section {sec} ({title.lower()})?"
                else:
                    q_text = f"What was the regulatory standard for {title.lower()} in {yr}?"

                all_queries.append({
                    "query_id": f"q_ecfr_{q_counter}",
                    "query": q_text,
                    "topic_id": topic_id,
                    "target_version": v_idx + 1,
                    "gold_id": c["id"],
                    "query_type": "year_interval",
                    "phrasing_split": "held_out" if is_held_out else "seen",
                    "valid_as_of": f"{yr}-06-30",
                    "interval": [f"{yr}-01-01", f"{yr+1}-01-01"],
                    "known_as_of": None,
                })

        # 3. Current In-Force Queries
        q_counter += 1
        gold_curr = chain[-1]
        is_held_out = (q_counter % 2 == 1)
        if is_held_out:
            q_text = f"At present, which provisions under Section {sec} are currently enforceable for {title.lower()}?"
        else:
            q_text = f"What is the current statutory requirement for {title.lower()} today?"

        all_queries.append({
            "query_id": f"q_ecfr_{q_counter}",
            "query": q_text,
            "topic_id": topic_id,
            "target_version": len(chain),
            "gold_id": gold_curr["id"],
            "query_type": "current_in_force",
            "phrasing_split": "held_out" if is_held_out else "seen",
            "valid_as_of": datetime.date.today().isoformat(),
            "known_as_of": None,
        })

        # 4. Predecessor Queries ("before the amendment")
        if len(chain) >= 2:
            q_counter += 1
            gold_pred = chain[-2]
            is_held_out = (q_counter % 2 == 1)
            if is_held_out:
                q_text = f"Prior to the latest revision, what were the specifications for Section {sec} ({title.lower()})?"
            else:
                q_text = f"What was the regulatory rule for {title.lower()} before the amendment?"

            all_queries.append({
                "query_id": f"q_ecfr_{q_counter}",
                "query": q_text,
                "topic_id": topic_id,
                "target_version": len(chain) - 1,
                "gold_id": gold_pred["id"],
                "query_type": "before_amendment",
                "phrasing_split": "held_out" if is_held_out else "seen",
                "valid_as_of": None,
                "known_as_of": None,
            })

        # 5. Bitemporal "Known As Of" Queries (Transaction Time Auditing)
        # Find a version that had a publication delay (issue_date > amendment_date) or pick two successive versions
        if len(chain) >= 3:
            q_counter += 1
            # Query for state at v2 amendment date, but system knowledge cut off before v2 publication
            v1_clause = chain[0]
            v2_clause = chain[1]
            rec_cut = v1_clause["recorded_at"]
            v2_date = v2_clause["valid_from"]
            is_held_out = (q_counter % 2 == 1)
            if is_held_out:
                q_text = f"According to system records on {rec_cut}, what rule applied to {title.lower()} on {v2_date}?"
            else:
                q_text = f"As of system records on {rec_cut}, what was the rule for {title.lower()} in force on {v2_date}?"

            all_queries.append({
                "query_id": f"q_ecfr_{q_counter}",
                "query": q_text,
                "topic_id": topic_id,
                "target_version": 1,
                "gold_id": v1_clause["id"],
                "query_type": "bitemporal_known_as_of",
                "phrasing_split": "held_out" if is_held_out else "seen",
                "valid_as_of": v2_date,
                "known_as_of": rec_cut,
            })

        # 6. Untimed General Queries
        q_counter += 1
        gold_untimed = chain[-1]
        is_held_out = (q_counter % 2 == 1)
        if is_held_out:
            q_text = f"Statutory framework and regulatory guidelines concerning Section {sec} ({title.lower()})."
        else:
            q_text = f"{title.lower()} statutory rules and administrative guidelines"

        all_queries.append({
            "query_id": f"q_ecfr_{q_counter}",
            "query": q_text,
            "topic_id": topic_id,
            "target_version": len(chain),
            "gold_id": gold_untimed["id"],
            "query_type": "untimed_general",
            "phrasing_split": "held_out" if is_held_out else "seen",
            "valid_as_of": None,
            "known_as_of": None,
        })

    rng.shuffle(all_queries)
    dev_split_idx = int(len(all_queries) * 0.4)
    dev_queries = all_queries[:dev_split_idx]
    test_queries = all_queries[dev_split_idx:]

    return clauses, dev_queries, test_queries
