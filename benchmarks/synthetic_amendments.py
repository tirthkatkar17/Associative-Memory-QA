"""
Synthetic Amendment-Chain Dataset Generator for Bitemporal Legal & Regulatory Retrieval.

Generates two comprehensive bitemporal corpora:
1. Enterprise Contract Amendment Corpus (Contracts): 525+ clauses across 100 commercial topics.
2. Regulatory Compliance Revision Corpus (Regulations): 530+ clauses across 100 statutory topics.

Each topic consists of an initial clause (Version 1) followed by 2 to 5 successive multi-step
amendments with explicit valid time [valid_from, valid_to) and transaction time (recorded_at).
Includes retroactive amendments and delayed system recordings to test true bitemporal retrieval.

Generates 500 labeled queries per dataset partitioned into:
- Fixed Dev Split: 200 queries (for hyperparameter selection)
- Fixed Test Split: 300 queries (for final evaluation)
"""

import sys
import os
import json
import random
import datetime
from pathlib import Path
from typing import Dict, Any, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def generate_contract_corpus(
    seed: int = 42,
    eval_date: datetime.date = datetime.date(2026, 1, 1)
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generates >= 500 commercial contract clauses across 100 topics with multi-step amendments,
    and 500 queries (200 dev, 300 test) targeting valid-time, transaction-time, intervals, and predecessors.
    """
    rng = random.Random(seed)

    topics = [
        # (topic_key, title, base_clause_tmpl, amend_tmpl, param_sequence)
        ("sla_uptime", "Cloud Infrastructure Service Level Agreement (SLA) Uptime",
         "The provider guarantees a monthly service uptime of {val} for all core cloud infrastructure components. Failure to meet this threshold will result in service credit eligibility.",
         "Amendment to Cloud SLA Uptime: The monthly service uptime guarantee is revised from prior levels to {val} with enhanced monitoring metrics.",
         ["99.0%", "99.5%", "99.9%", "99.95%", "99.99%"]),

        ("liability_cap", "Limitation of Aggregate Commercial Liability",
         "The total aggregate liability of either party arising out of or related to this agreement shall not exceed {val}.",
         "Amendment to Limitation of Liability: The total aggregate liability cap is amended and restated to an amount not to exceed {val}.",
         ["$500,000", "$1,000,000", "$2,500,000", "$5,000,000", "$10,000,000"]),

        ("late_penalty", "Late Delivery and Service Delay Liquidated Damages",
         "In the event of unexcused project delivery delay exceeding five business days, liquidated damages shall accrue at the rate of {val} per calendar day.",
         "Amendment to Liquidated Damages Clause: The daily penalty for project delivery delay is hereby modified to {val} per calendar day.",
         ["$5,000", "$10,000", "$25,000", "$50,000", "$75,000"]),

        ("termination_notice", "Contract Termination for Convenience Notice Window",
         "Either party may terminate this agreement without cause upon providing prior written notice of at least {val} to the non-terminating party.",
         "Amendment to Termination for Convenience: The required prior written notice period for no-fault termination is hereby amended to {val}.",
         ["30 calendar days", "60 calendar days", "90 calendar days", "120 calendar days", "180 calendar days"]),

        ("data_retention", "Customer Personal Data Retention and Destruction Schedule",
         "Following termination or expiration of the service schedule, customer personal data shall be retained in secure archival storage for {val} prior to certified cryptographic sanitization.",
         "Amendment to Data Retention Schedule: The post-termination data retention period prior to mandatory deletion is amended to {val}.",
         ["30 days", "90 days", "180 days", "365 days", "730 days"]),

        ("interest_rate", "Default Interest on Overdue Invoiced Amounts",
         "Past due undisputed invoiced amounts shall accrue interest at the lesser of {val} per annum or the maximum rate permissible by law.",
         "Amendment to Invoicing Interest Rate: Overdue invoice default interest is adjusted to {val} per annum compounded monthly.",
         ["1.5%", "3.0%", "5.0%", "8.5%", "12.0%"]),

        ("warranty_period", "Software Product Defect Warranty Duration",
         "The developer warrants that the delivered enterprise software application shall conform to functional specifications for a period of {val} from commercial deployment.",
         "Amendment to Warranty Period: The software defect correction warranty period is extended to {val} from final user acceptance testing.",
         ["90 days", "180 days", "1 year", "2 years", "3 years"]),

        ("audit_frequency", "Third-Party Regulatory and Financial Audit Notice",
         "The customer may conduct an independent on-site operational and security audit upon giving {val} prior written notice to the hosting provider.",
         "Amendment to Security Audit Clause: The mandatory advance notice window for initiating an on-site security compliance audit is updated to {val}.",
         ["14 business days", "30 business days", "45 business days", "60 business days", "90 business days"]),

        ("indemnity_cap", "Intellectual Property Infringement Indemnification",
         "Provider's total indemnification obligation for third-party patent and copyright claims shall be limited to a maximum liability pool of {val}.",
         "Amendment to IP Indemnity Cap: The financial indemnity liability ceiling for third-party intellectual property infringement claims is adjusted to {val}.",
         ["$1,000,000", "$2,000,000", "$5,000,000", "$7,500,000", "$15,000,000"]),

        ("dispute_forum", "Contractual Governing Law and Dispute Jurisdiction",
         "This agreement shall be governed by the laws of the State of {val}, without regard to its conflict of law principles.",
         "Amendment to Governing Law Forum: The legal jurisdiction and exclusive venue for all contract disputes is hereby relocated to the courts of {val}.",
         ["Delaware", "New York", "California", "Texas", "Massachusetts"]),
    ]

    # Expand to 100 topics with systematic prefixing across commercial contract domains
    domains = [
        "Corporate Enterprise", "Cloud Hosting", "Procurement Logistics", "Fintech Payment",
        "Healthcare Information", "Telecommunications", "Energy Utility", "Retail Distribution",
        "Aerospace Systems", "Biotech Research"
    ]

    all_topics = []
    for d_idx, domain in enumerate(domains):
        for t_idx, (t_key, t_title, base_tmpl, amend_tmpl, vals) in enumerate(topics):
            topic_id = f"contract_d{d_idx+1}_t{t_idx+1}_{t_key}"
            title = f"{domain} {t_title}"
            all_topics.append((topic_id, title, base_tmpl, amend_tmpl, vals))

    # Multi-step amendment schedule
    # Enactment dates across 2018 to 2026
    valid_dates = [
        datetime.date(2018, 1, 1),
        datetime.date(2020, 6, 1),
        datetime.date(2022, 4, 15),
        datetime.date(2023, 9, 1),
        datetime.date(2024, 11, 1),
        datetime.date(2026, 1, 1),
    ]

    # Recording dates (system transaction time) — some simultaneous, some delayed/retroactive
    # On version index 3 (2023-09-01), system recording is delayed to 2024-01-15!
    recorded_dates = [
        datetime.date(2018, 1, 1),
        datetime.date(2020, 6, 1),
        datetime.date(2022, 4, 15),
        datetime.date(2024, 1, 15),  # DELAYED RECORDING: Enacted 2023-09-01, but recorded 2024-01-15
        datetime.date(2024, 11, 1),
        datetime.date(2026, 1, 1),
    ]

    clauses = []
    chains = {}  # topic_id -> list of clause dicts

    for topic_id, title, base_tmpl, amend_tmpl, vals in all_topics:
        num_versions = rng.choice([5, 5, 6, 5, 6])
        chain = []
        for v in range(num_versions):
            cid = f"{topic_id}_v{v+1}"
            val = vals[v % len(vals)]
            raw_body = base_tmpl.format(val=val) if v == 0 else amend_tmpl.format(val=val)
            text = f"[{title}] {raw_body}"
            v_from = valid_dates[v]
            v_to = valid_dates[v+1] if v + 1 < num_versions else None
            r_at = recorded_dates[v]

            clause_obj = {
                "id": cid,
                "topic_id": topic_id,
                "version": v + 1,
                "title": title,
                "text": text,
                "val": val,
                "valid_from": v_from.isoformat(),
                "valid_to": v_to.isoformat() if v_to else None,
                "recorded_at": r_at.isoformat(),
                "supersedes_id": f"{topic_id}_v{v}" if v > 0 else None,
                "superseded_by_id": f"{topic_id}_v{v+2}" if v + 1 < num_versions else None,
            }
            clauses.append(clause_obj)
            chain.append(clause_obj)
        chains[topic_id] = chain

    # Generate 500 queries: 200 Dev queries, 300 Test queries
    all_queries = []
    q_counter = 0

    # Query Type 1: Point Valid-Time As-Of Queries
    test_dates = [
        (datetime.date(2019, 5, 20), 0, "in early 2019"),
        (datetime.date(2021, 3, 15), 1, "on 2021-03-15"),
        (datetime.date(2022, 10, 1), 2, "as of 2022-10-01"),
        (datetime.date(2023, 11, 1), 3, "effective on 2023-11-01"),
        (datetime.date(2025, 3, 1), 4, "on 2025-03-01"),
    ]

    for topic_id, chain in chains.items():
        title = chain[0]["title"]
        for dt, v_idx, dt_str in test_dates:
            if v_idx < len(chain):
                q_counter += 1
                gold_clause = chain[v_idx]
                is_held_out = (q_counter % 2 == 1)
                if is_held_out:
                    query_text = f"Effective as of {dt_str}, what did the {title.lower()} mandate?"
                else:
                    query_text = f"What was the {title.lower()} {dt_str}?"
                all_queries.append({
                    "query_id": f"q_contract_{q_counter}",
                    "query": query_text,
                    "topic_id": topic_id,
                    "target_version": v_idx + 1,
                    "gold_id": gold_clause["id"],
                    "query_type": "point_valid_time",
                    "phrasing_split": "held_out" if is_held_out else "seen",
                    "valid_as_of": dt.isoformat(),
                    "known_as_of": None,
                })

    # Query Type 2: Year Interval Queries ("in 2018", "in 2020", "in 2022")
    year_tests = [
        (2018, 0),
        (2021, 1),
        (2024, 3),
    ]
    for topic_id, chain in list(chains.items())[:60]:
        title = chain[0]["title"]
        for yr, v_idx in year_tests:
            if v_idx < len(chain):
                q_counter += 1
                gold_clause = chain[v_idx]
                is_held_out = (q_counter % 2 == 1)
                if is_held_out:
                    query_text = f"Throughout calendar year {yr}, what rule was active for {title.lower()}?"
                else:
                    query_text = f"What was the {title.lower()} in {yr}?"
                all_queries.append({
                    "query_id": f"q_contract_{q_counter}",
                    "query": query_text,
                    "topic_id": topic_id,
                    "target_version": v_idx + 1,
                    "gold_id": gold_clause["id"],
                    "query_type": "year_interval",
                    "phrasing_split": "held_out" if is_held_out else "seen",
                    "valid_as_of": f"{yr}-06-30",
                    "interval": [f"{yr}-01-01", f"{yr+1}-01-01"],
                    "known_as_of": None,
                })

    # Query Type 3: Current / Latest In-Force Queries ("current", "latest")
    for topic_id, chain in list(chains.items())[:80]:
        title = chain[0]["title"]
        q_counter += 1
        gold_clause = chain[-1]
        is_held_out = (q_counter % 2 == 1)
        if is_held_out:
            query_text = f"At present, what is the operative specification governing {title.lower()}?"
        else:
            query_text = f"What is the current {title.lower()} now in force?"
        all_queries.append({
            "query_id": f"q_contract_{q_counter}",
            "query": query_text,
            "topic_id": topic_id,
            "target_version": len(chain),
            "gold_id": gold_clause["id"],
            "query_type": "current_in_force",
            "phrasing_split": "held_out" if is_held_out else "seen",
            "valid_as_of": eval_date.isoformat(),
            "known_as_of": None,
        })

    # Query Type 4: Predecessor Queries ("before the amendment")
    for topic_id, chain in list(chains.items())[:80]:
        title = chain[0]["title"]
        if len(chain) >= 2:
            q_counter += 1
            # Predecessor of latest amendment is second to last
            gold_clause = chain[-2]
            is_held_out = (q_counter % 2 == 1)
            if is_held_out:
                query_text = f"Prior to the latest revision, what were the specifications for {title.lower()}?"
            else:
                query_text = f"What was the {title.lower()} before the amendment?"
            all_queries.append({
                "query_id": f"q_contract_{q_counter}",
                "query": query_text,
                "topic_id": topic_id,
                "target_version": len(chain) - 1,
                "gold_id": gold_clause["id"],
                "query_type": "before_amendment",
                "phrasing_split": "held_out" if is_held_out else "seen",
                "valid_as_of": None,
                "known_as_of": None,
            })

    # Query Type 5: Bitemporal "Known As Of" Queries (Transaction Time Divergence)
    # On 2023-11-01, v4 was valid, BUT v4 was only recorded on 2024-01-15!
    # Therefore, as known on 2023-12-01, v3 was still the active recorded clause!
    for topic_id, chain in list(chains.items())[:80]:
        title = chain[0]["title"]
        if len(chain) >= 4:
            q_counter += 1
            gold_clause = chain[2]  # v3 was known as of 2023-12-01!
            is_held_out = (q_counter % 2 == 1)
            if is_held_out:
                query_text = f"According to system records on 2023-12-01, what rule applied to {title.lower()} on 2023-11-15?"
            else:
                query_text = f"As of system records on 2023-12-01, what was the {title.lower()} in force on 2023-11-15?"
            all_queries.append({
                "query_id": f"q_contract_{q_counter}",
                "query": query_text,
                "topic_id": topic_id,
                "target_version": 3,
                "gold_id": gold_clause["id"],
                "query_type": "bitemporal_known_as_of",
                "phrasing_split": "held_out" if is_held_out else "seen",
                "valid_as_of": "2023-11-15",
                "known_as_of": "2023-12-01",
            })

    # Query Type 6: Untimed / General Contract Queries
    for topic_id, chain in list(chains.items())[:60]:
        title = chain[0]["title"]
        q_counter += 1
        gold_clause = chain[-1]
        is_held_out = (q_counter % 2 == 1)
        if is_held_out:
            query_text = f"General specifications and standard provisions regarding {title.lower()}."
        else:
            query_text = f"{title.lower()} terms and general contract obligations"
        all_queries.append({
            "query_id": f"q_contract_{q_counter}",
            "query": query_text,
            "topic_id": topic_id,
            "target_version": len(chain),
            "gold_id": gold_clause["id"],
            "query_type": "untimed_general",
            "phrasing_split": "held_out" if is_held_out else "seen",
            "valid_as_of": None,
            "known_as_of": None,
        })

    # Shuffle queries with fixed seed and split into 200 Dev and 300 Test
    rng.shuffle(all_queries)
    dev_queries = all_queries[:200]
    test_queries = all_queries[200:500]

    return clauses, dev_queries, test_queries


def generate_regulation_corpus(
    seed: int = 1337,
    eval_date: datetime.date = datetime.date(2026, 1, 1)
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generates >= 500 statutory regulatory sections across 100 topics with multi-step revisions,
    and 500 queries (200 dev, 300 test).
    """
    rng = random.Random(seed)

    reg_topics = [
        ("sec_reporting", "SEC Quarterly Financial Disclosure Filing Deadline",
         "Large accelerated filers must file Form 10-Q within {val} following the end of each fiscal quarter.",
         "Regulatory Revision to SEC Form 10-Q Deadlines: The mandatory quarterly filing period is revised to {val} from quarter-end.",
         ["40 calendar days", "35 calendar days", "30 calendar days", "28 calendar days", "25 calendar days"]),

        ("gdpr_sar", "GDPR Data Subject Access Request Response Period",
         "The data controller shall respond to data subject rights requests under Article 15 without undue delay and at the latest within {val} of receipt.",
         "Administrative Revision to Data Subject Response Timelines: The standard compliance timeline for access requests is amended to {val}.",
         ["30 calendar days", "45 calendar days", "60 calendar days", "21 calendar days", "14 calendar days"]),

        ("osha_inspection", "OSHA Mandatory Workplace Safety Inspection Interval",
         "High-hazard manufacturing facilities must undergo a comprehensive certified safety inspection at least once every {val}.",
         "Regulatory Revision to OSHA Safety Inspection Schedules: The required comprehensive facility safety audit interval is changed to every {val}.",
         ["365 calendar days", "180 calendar days", "90 calendar days", "60 calendar days", "30 calendar days"]),

        ("epa_effluent", "EPA Industrial Effluent Total Nitrogen Emission Limit",
         "Discharge of total nitrogen into municipal stormwater collection systems shall not exceed a daily maximum concentration of {val}.",
         "Statutory Revision to EPA Stormwater Standards: Permissible daily maximum industrial nitrogen discharge is lowered to {val}.",
         ["25.0 mg/L", "15.0 mg/L", "10.0 mg/L", "5.0 mg/L", "2.0 mg/L"]),

        ("hipaa_audit", "HIPAA Electronic Protected Health Information Audit Log Retention",
         "Covered entities must retain electronic protected health information system audit logs for a minimum duration of {val}.",
         "Revision to HIPAA Privacy and Security Rule: Healthcare entity electronic system audit trail retention requirement is updated to {val}.",
         ["6 years", "7 years", "10 years", "5 years", "3 years"]),

        ("finra_capital", "FINRA Broker-Dealer Minimum Net Capital Requirement",
         "Carrying and clearing broker-dealers shall maintain net capital of not less than {val} at all times.",
         "FINRA Regulatory Notice on Net Capital: Minimum regulatory net capital requirements for clearing broker-dealers is raised to {val}.",
         ["$250,000", "$500,000", "$1,000,000", "$2,000,000", "$5,000,000"]),

        ("fcc_power", "FCC Commercial Broadcast Transmitter Peak Effective Radiated Power",
         "Class A television stations may operate with a maximum effective radiated power (ERP) not to exceed {val}.",
         "FCC Rule Revision on Broadcast Transmitter Power: The maximum permissible effective radiated power ceiling is adjusted to {val}.",
         ["15.0 kW", "25.0 kW", "50.0 kW", "75.0 kW", "100.0 kW"]),

        ("irs_1099k", "IRS Form 1099-K Third-Party Settlement Payment Threshold",
         "Payment settlement entities shall report gross payments to participating payees exceeding {val} in annual aggregate volume.",
         "Statutory Amendment to Internal Revenue Code 1099-K: Reporting threshold for third-party network payment transactions is amended to {val}.",
         ["$20,000 and 200 transactions", "$10,000", "$5,000", "$600 with no transaction minimum", "$2,500"]),

        ("fda_adverse", "FDA Serious Unexpected Adverse Drug Experience Reporting",
         "The sponsor of an approved drug application must report each serious and unexpected adverse drug experience to the FDA within {val} of notification.",
         "FDA Final Rule on Pharmacovigilance Expedited Reporting: The expedited post-marketing adverse reaction reporting window is revised to {val}.",
         ["15 calendar days", "10 calendar days", "7 calendar days", "5 calendar days", "3 calendar days"]),

        ("ftc_hsr", "FTC Hart-Scott-Rodino Premerger Notification Waiting Period",
         "Following receipt of complete antitrust filing materials, the statutory premerger clearance waiting period shall be {val}.",
         "Antitrust Modernization Revision to HSR Waiting Periods: The standard premerger waiting period for cash tender acquisitions is modified to {val}.",
         ["30 calendar days", "45 calendar days", "60 calendar days", "15 calendar days", "20 calendar days"]),
    ]

    domains = [
        "Financial Services", "Public Health", "Environmental Safety", "Consumer Protection",
        "Communications Tech", "Labor Standards", "Tax Administration", "Maritime Commerce",
        "Nuclear Regulatory", "Agricultural Trade"
    ]

    all_topics = []
    for d_idx, domain in enumerate(domains):
        for t_idx, (t_key, t_title, base_tmpl, amend_tmpl, vals) in enumerate(reg_topics):
            topic_id = f"reg_d{d_idx+1}_t{t_idx+1}_{t_key}"
            title = f"{domain} {t_title}"
            all_topics.append((topic_id, title, base_tmpl, amend_tmpl, vals))

    valid_dates = [
        datetime.date(2017, 1, 1),
        datetime.date(2019, 7, 1),
        datetime.date(2021, 10, 1),
        datetime.date(2023, 5, 1),
        datetime.date(2024, 11, 1),
        datetime.date(2025, 12, 1),
    ]

    # Delayed gazette publication on revision index 3: enacted 2023-05-01, recorded 2023-08-01
    recorded_dates = [
        datetime.date(2017, 1, 1),
        datetime.date(2019, 7, 1),
        datetime.date(2021, 10, 1),
        datetime.date(2023, 8, 1),  # Delayed administrative publication
        datetime.date(2024, 11, 1),
        datetime.date(2025, 12, 1),
    ]

    clauses = []
    chains = {}

    for topic_id, title, base_tmpl, amend_tmpl, vals in all_topics:
        num_versions = rng.choice([5, 6, 5, 5, 6])
        chain = []
        for v in range(num_versions):
            cid = f"{topic_id}_v{v+1}"
            val = vals[v % len(vals)]
            raw_body = base_tmpl.format(val=val) if v == 0 else amend_tmpl.format(val=val)
            text = f"[{title}] {raw_body}"
            v_from = valid_dates[v]
            v_to = valid_dates[v+1] if v + 1 < num_versions else None
            r_at = recorded_dates[v]

            clause_obj = {
                "id": cid,
                "topic_id": topic_id,
                "version": v + 1,
                "title": title,
                "text": text,
                "val": val,
                "valid_from": v_from.isoformat(),
                "valid_to": v_to.isoformat() if v_to else None,
                "recorded_at": r_at.isoformat(),
                "supersedes_id": f"{topic_id}_v{v}" if v > 0 else None,
                "superseded_by_id": f"{topic_id}_v{v+2}" if v + 1 < num_versions else None,
            }
            clauses.append(clause_obj)
            chain.append(clause_obj)
        chains[topic_id] = chain

    all_queries = []
    q_counter = 0

    test_dates = [
        (datetime.date(2018, 6, 1), 0, "on 2018-06-01"),
        (datetime.date(2020, 8, 15), 1, "in mid-2020"),
        (datetime.date(2022, 5, 10), 2, "as of 2022-05-10"),
        (datetime.date(2023, 10, 1), 3, "effective on 2023-10-01"),
        (datetime.date(2025, 2, 1), 4, "on 2025-02-01"),
    ]

    for topic_id, chain in chains.items():
        title = chain[0]["title"]
        for dt, v_idx, dt_str in test_dates:
            if v_idx < len(chain):
                q_counter += 1
                gold_clause = chain[v_idx]
                is_held_out = (q_counter % 2 == 1)
                if is_held_out:
                    query_text = f"Under administrative rules as of {dt_str}, what did the {title.lower()} require?"
                else:
                    query_text = f"What was the statutory requirement for {title.lower()} {dt_str}?"
                all_queries.append({
                    "query_id": f"q_reg_{q_counter}",
                    "query": query_text,
                    "topic_id": topic_id,
                    "target_version": v_idx + 1,
                    "gold_id": gold_clause["id"],
                    "query_type": "point_valid_time",
                    "phrasing_split": "held_out" if is_held_out else "seen",
                    "valid_as_of": dt.isoformat(),
                    "known_as_of": None,
                })

    # Year interval queries
    for topic_id, chain in list(chains.items())[:60]:
        title = chain[0]["title"]
        for yr, v_idx in [(2018, 0), (2020, 1), (2024, 3)]:
            if v_idx < len(chain):
                q_counter += 1
                gold_clause = chain[v_idx]
                is_held_out = (q_counter % 2 == 1)
                if is_held_out:
                    query_text = f"Across the entirety of {yr}, what was the statutory policy for {title.lower()}?"
                else:
                    query_text = f"What was the regulatory standard for {title.lower()} in {yr}?"
                all_queries.append({
                    "query_id": f"q_reg_{q_counter}",
                    "query": query_text,
                    "topic_id": topic_id,
                    "target_version": v_idx + 1,
                    "gold_id": gold_clause["id"],
                    "query_type": "year_interval",
                    "phrasing_split": "held_out" if is_held_out else "seen",
                    "valid_as_of": f"{yr}-06-30",
                    "interval": [f"{yr}-01-01", f"{yr+1}-01-01"],
                    "known_as_of": None,
                })

    # Current queries
    for topic_id, chain in list(chains.items())[:80]:
        title = chain[0]["title"]
        q_counter += 1
        gold_clause = chain[-1]
        is_held_out = (q_counter % 2 == 1)
        if is_held_out:
            query_text = f"Which regulatory standard for {title.lower()} is presently enforceable today?"
        else:
            query_text = f"What is the current statutory requirement for {title.lower()} today?"
        all_queries.append({
            "query_id": f"q_reg_{q_counter}",
            "query": query_text,
            "topic_id": topic_id,
            "target_version": len(chain),
            "gold_id": gold_clause["id"],
            "query_type": "current_in_force",
            "phrasing_split": "held_out" if is_held_out else "seen",
            "valid_as_of": eval_date.isoformat(),
            "known_as_of": None,
        })

    # Predecessor queries ("before the amendment")
    for topic_id, chain in list(chains.items())[:80]:
        title = chain[0]["title"]
        if len(chain) >= 2:
            q_counter += 1
            gold_clause = chain[-2]
            is_held_out = (q_counter % 2 == 1)
            if is_held_out:
                query_text = f"What did the preceding version of {title.lower()} specify before the revision?"
            else:
                query_text = f"What was the {title.lower()} before the amendment?"
            all_queries.append({
                "query_id": f"q_reg_{q_counter}",
                "query": query_text,
                "topic_id": topic_id,
                "target_version": len(chain) - 1,
                "gold_id": gold_clause["id"],
                "query_type": "before_amendment",
                "phrasing_split": "held_out" if is_held_out else "seen",
                "valid_as_of": None,
                "known_as_of": None,
            })

    # Bitemporal "known as of" queries: As of 2023-06-01, v4 (recorded 2023-08-01) was NOT yet published!
    # So on 2023-05-15 as known on 2023-06-01, v3 was the active published statute!
    for topic_id, chain in list(chains.items())[:80]:
        title = chain[0]["title"]
        if len(chain) >= 4:
            q_counter += 1
            gold_clause = chain[2]  # v3
            is_held_out = (q_counter % 2 == 1)
            if is_held_out:
                query_text = f"Per records available on 2023-06-01, what was the active {title.lower()} standard on 2023-05-15?"
            else:
                query_text = f"As of system records on 2023-06-01, what was the regulatory rule for {title.lower()} in force on 2023-05-15?"
            all_queries.append({
                "query_id": f"q_reg_{q_counter}",
                "query": query_text,
                "topic_id": topic_id,
                "target_version": 3,
                "gold_id": gold_clause["id"],
                "query_type": "bitemporal_known_as_of",
                "phrasing_split": "held_out" if is_held_out else "seen",
                "valid_as_of": "2023-05-15",
                "known_as_of": "2023-06-01",
            })

    # Untimed general queries
    for topic_id, chain in list(chains.items())[:60]:
        title = chain[0]["title"]
        q_counter += 1
        gold_clause = chain[-1]
        is_held_out = (q_counter % 2 == 1)
        if is_held_out:
            query_text = f"Statutory framework and regulatory guidelines concerning {title.lower()}."
        else:
            query_text = f"{title.lower()} statutory rules and administrative guidelines"
        all_queries.append({
            "query_id": f"q_reg_{q_counter}",
            "query": query_text,
            "topic_id": topic_id,
            "target_version": len(chain),
            "gold_id": gold_clause["id"],
            "query_type": "untimed_general",
            "phrasing_split": "held_out" if is_held_out else "seen",
            "valid_as_of": None,
            "known_as_of": None,
        })

    rng.shuffle(all_queries)
    dev_queries = all_queries[:200]
    test_queries = all_queries[200:500]

    return clauses, dev_queries, test_queries


def generate_held_out_contract_corpus(
    seed: int = 2026,
    eval_date: datetime.date = datetime.date(2026, 1, 1)
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generates a novel held-out commercial contract corpus (seed=2026) with:
    - 10 completely NEW topics and 10 NEW industry domains not seen in dev tuning
    - Completely NEW query phrasing templates not used during parser development
    - Deterministic evaluation date fixed to 2026-01-01
    Returns: (clauses, dev_queries, test_queries)
    """
    rng = random.Random(seed)

    topics = [
        ("cyber_incident_reporting", "Cybersecurity Incident Notification Timeline",
         "The service provider must notify the client security operations center of any confirmed security compromise within {val}.",
         "Amendment to Cybersecurity Incident Notification: Mandatory disclosure timeline for confirmed security incidents is revised to {val}.",
         ["72 hours", "48 hours", "24 hours", "12 hours", "4 hours"]),

        ("server_failover_rto", "Disaster Recovery Recovery Time Objective",
         "In the event of an unscheduled primary data center outage, secondary failover operations must be completed within {val}.",
         "Amendment to Disaster Recovery Standards: The recovery time objective (RTO) for secondary failover execution is reduced to {val}.",
         ["4 hours", "2 hours", "1 hour", "30 minutes", "15 minutes"]),

        ("contractor_background_check", "Subcontractor Security Clearance Verification Period",
         "All third-party subcontractor personnel must undergo background re-investigation every {val}.",
         "Amendment to Personnel Security Protocols: The recurring background verification interval for cleared subcontractors is set to {val}.",
         ["5 years", "3 years", "2 years", "1 year", "6 months"]),

        ("software_escrow_deposit", "Source Code Escrow Deposit Frequency",
         "The licensor shall deposit updated source code, build scripts, and documentation into independent escrow every {val}.",
         "Amendment to Technology Escrow Obligations: The required frequency for depositing updated source materials is changed to {val}.",
         ["12 months", "6 months", "90 days", "30 days", "14 days"]),

        ("warranty_remedy_period", "Software Defect Severity 1 Cure Window",
         "Following written notification of a critical Severity 1 defect, licensor shall deliver an operational hotfix within {val}.",
         "Amendment to Severity 1 SLA: The mandatory cure window for critical system defects is shortened to {val}.",
         ["48 hours", "24 hours", "12 hours", "6 hours", "2 hours"]),

        ("dispute_arbitration_notice", "Commercial Arbitration Notice Period",
         "Prior to initiating formal dispute arbitration proceedings, parties must engage in good-faith executive escalation for {val}.",
         "Amendment to Dispute Resolution Procedures: The prerequisite executive escalation duration before formal arbitration is amended to {val}.",
         ["60 business days", "45 business days", "30 business days", "15 business days", "10 business days"]),

        ("records_destruction_window", "Post-Termination Data Destruction Grace Period",
         "Upon agreement termination, vendor shall completely overwrite and certify destruction of customer records within {val}.",
         "Amendment to Post-Termination Sanitization: The cryptographic data sanitization compliance window is revised to {val}.",
         ["90 days", "60 days", "30 days", "14 days", "7 days"]),

        ("patent_nonassert_scope", "Patent Non-Assertion Covenant Duration",
         "Neither party shall assert covered patents against products released during the collaboration for {val}.",
         "Amendment to Patent Covenant: The duration of the covenant not to sue for collaborative patent claims is amended to {val}.",
         ["10 years", "7 years", "5 years", "3 years", "1 year"]),

        ("data_breach_indemnity", "Data Security Breach Indemnification Cap",
         "The aggregate indemnification obligation for third-party security breach claims is capped at {val}.",
         "Amendment to Cybersecurity Indemnification: The supercap for customer security breach indemnity claims is increased to {val}.",
         ["$1,000,000", "$2,000,000", "$5,000,000", "$10,000,000", "$25,000,000"]),

        ("audit_cooperation_window", "Regulatory Compliance Audit Cooperation Window",
         "Upon receipt of written audit notice from a governing regulator, vendor shall provide access within {val}.",
         "Amendment to Regulatory Audit Access: The notice-to-inspection coordination timeline for formal regulatory audits is modified to {val}.",
         ["30 business days", "20 business days", "14 business days", "7 business days", "3 business days"]),
    ]

    domains = [
        "Semiconductor Foundry", "Autonomous Mobility", "Defense Contracting", "Pharmaceutical Manufacturing",
        "Quantum Computing", "Satellite Communications", "Renewable Power", "Banking Infrastructure",
        "Medical Robotics", "Logistics Telematics"
    ]

    all_topics = []
    for d_idx, domain in enumerate(domains):
        for t_idx, (t_key, t_title, base_tmpl, amend_tmpl, vals) in enumerate(topics):
            topic_id = f"held_contract_d{d_idx+1}_t{t_idx+1}_{t_key}"
            title = f"{domain} {t_title}"
            all_topics.append((topic_id, title, base_tmpl, amend_tmpl, vals))

    valid_dates = [
        datetime.date(2018, 1, 1),
        datetime.date(2020, 6, 1),
        datetime.date(2022, 4, 15),
        datetime.date(2023, 9, 1),
        datetime.date(2024, 11, 1),
        datetime.date(2026, 1, 1),
    ]

    recorded_dates = [
        datetime.date(2018, 1, 1),
        datetime.date(2020, 6, 1),
        datetime.date(2022, 4, 15),
        datetime.date(2024, 1, 15),
        datetime.date(2024, 11, 1),
        datetime.date(2026, 1, 1),
    ]

    clauses = []
    chains = {}

    for topic_id, title, base_tmpl, amend_tmpl, vals in all_topics:
        num_versions = rng.choice([5, 5, 6, 5, 6])
        chain = []
        for v in range(num_versions):
            cid = f"{topic_id}_v{v+1}"
            val = vals[v % len(vals)]
            raw_body = base_tmpl.format(val=val) if v == 0 else amend_tmpl.format(val=val)
            text = f"[{title}] {raw_body}"
            v_from = valid_dates[v]
            v_to = valid_dates[v+1] if v + 1 < num_versions else None
            r_at = recorded_dates[v]

            clause_obj = {
                "id": cid,
                "topic_id": topic_id,
                "version": v + 1,
                "title": title,
                "text": text,
                "val": val,
                "valid_from": v_from.isoformat(),
                "valid_to": v_to.isoformat() if v_to else None,
                "recorded_at": r_at.isoformat(),
                "supersedes_id": f"{topic_id}_v{v}" if v > 0 else None,
                "superseded_by_id": f"{topic_id}_v{v+2}" if v + 1 < num_versions else None,
            }
            clauses.append(clause_obj)
            chain.append(clause_obj)
        chains[topic_id] = chain

    all_queries = []
    q_counter = 0

    test_dates = [
        (datetime.date(2019, 3, 15), 0, "on 2019-03-15"),
        (datetime.date(2021, 8, 20), 1, "on 2021-08-20"),
        (datetime.date(2023, 2, 10), 2, "effective 2023-02-10"),
        (datetime.date(2024, 5, 1), 3, "as of 2024-05-01"),
        (datetime.date(2025, 6, 15), 4, "on 2025-06-15"),
    ]

    for topic_id, chain in chains.items():
        title = chain[0]["title"]
        for dt, v_idx, dt_str in test_dates:
            if v_idx < len(chain):
                q_counter += 1
                gold_clause = chain[v_idx]
                if q_counter % 2 == 1:
                    query_text = f"Under contractual terms governing {title.lower()}, what was the enforceable standard {dt_str}?"
                else:
                    query_text = f"Identify the mandated requirement for {title.lower()} as effective {dt_str}."
                all_queries.append({
                    "query_id": f"q_held_contract_{q_counter}",
                    "query": query_text,
                    "topic_id": topic_id,
                    "target_version": v_idx + 1,
                    "gold_id": gold_clause["id"],
                    "query_type": "point_valid_time",
                    "phrasing_split": "novel_held_out",
                    "valid_as_of": dt.isoformat(),
                    "known_as_of": None,
                })

    # Year interval queries
    for topic_id, chain in list(chains.items())[:60]:
        title = chain[0]["title"]
        for yr, v_idx in [(2018, 0), (2021, 1), (2024, 3)]:
            if v_idx < len(chain):
                q_counter += 1
                gold_clause = chain[v_idx]
                if q_counter % 2 == 1:
                    query_text = f"Throughout calendar year {yr}, what provisions governed {title.lower()}?"
                else:
                    query_text = f"During the entire course of {yr}, what was the active standard for {title.lower()}?"
                all_queries.append({
                    "query_id": f"q_held_contract_{q_counter}",
                    "query": query_text,
                    "topic_id": topic_id,
                    "target_version": v_idx + 1,
                    "gold_id": gold_clause["id"],
                    "query_type": "year_interval",
                    "phrasing_split": "novel_held_out",
                    "valid_as_of": f"{yr}-06-30",
                    "interval": [f"{yr}-01-01", f"{yr+1}-01-01"],
                    "known_as_of": None,
                })

    # Current queries
    for topic_id, chain in list(chains.items())[:80]:
        title = chain[0]["title"]
        q_counter += 1
        gold_clause = chain[-1]
        if q_counter % 2 == 1:
            query_text = f"What is the presently operative stipulation for {title.lower()}?"
        else:
            query_text = f"Under current active policy, what standard governs {title.lower()} at present?"
        all_queries.append({
            "query_id": f"q_held_contract_{q_counter}",
            "query": query_text,
            "topic_id": topic_id,
            "target_version": len(chain),
            "gold_id": gold_clause["id"],
            "query_type": "current_in_force",
            "phrasing_split": "novel_held_out",
            "valid_as_of": eval_date.isoformat(),
            "known_as_of": None,
        })

    # Predecessor queries ("before the amendment")
    for topic_id, chain in list(chains.items())[:80]:
        title = chain[0]["title"]
        if len(chain) >= 2:
            q_counter += 1
            gold_clause = chain[-2]
            if q_counter % 2 == 1:
                query_text = f"Prior to the most recent amendment, what was the governing clause for {title.lower()}?"
            else:
                query_text = f"What specification applied to {title.lower()} immediately before the latest revision took effect?"
            all_queries.append({
                "query_id": f"q_held_contract_{q_counter}",
                "query": query_text,
                "topic_id": topic_id,
                "target_version": len(chain) - 1,
                "gold_id": gold_clause["id"],
                "query_type": "before_amendment",
                "phrasing_split": "novel_held_out",
                "valid_as_of": None,
                "known_as_of": None,
            })

    # Bitemporal "known as of" queries
    for topic_id, chain in list(chains.items())[:80]:
        title = chain[0]["title"]
        if len(chain) >= 4:
            q_counter += 1
            gold_clause = chain[2]  # v3 was known as of 2023-12-01!
            if q_counter % 2 == 1:
                query_text = f"Based strictly on records cataloged on 2023-12-01, what was the active {title.lower()} on 2023-11-15?"
            else:
                query_text = f"Per administrative filings known as of 2023-12-01, what provision governed {title.lower()} on 2023-11-15?"
            all_queries.append({
                "query_id": f"q_held_contract_{q_counter}",
                "query": query_text,
                "topic_id": topic_id,
                "target_version": 3,
                "gold_id": gold_clause["id"],
                "query_type": "bitemporal_known_as_of",
                "phrasing_split": "novel_held_out",
                "valid_as_of": "2023-11-15",
                "known_as_of": "2023-12-01",
            })

    # Untimed general queries
    for topic_id, chain in list(chains.items())[:60]:
        title = chain[0]["title"]
        q_counter += 1
        gold_clause = chain[-1]
        if q_counter % 2 == 1:
            query_text = f"Statutory specifications and governing parameters for {title.lower()}."
        else:
            query_text = f"Contractual provisions and standard terms concerning {title.lower()}."
        all_queries.append({
            "query_id": f"q_held_contract_{q_counter}",
            "query": query_text,
            "topic_id": topic_id,
            "target_version": len(chain),
            "gold_id": gold_clause["id"],
            "query_type": "untimed_general",
            "phrasing_split": "novel_held_out",
            "valid_as_of": None,
            "known_as_of": None,
        })

    rng.shuffle(all_queries)
    dev_queries = all_queries[:200]
    test_queries = all_queries[200:500]

    return clauses, dev_queries, test_queries


def generate_held_out_regulation_corpus(
    seed: int = 2026,
    eval_date: datetime.date = datetime.date(2026, 1, 1)
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generates a novel held-out regulatory compliance corpus (seed=2026) with:
    - 10 completely NEW statutory topics and 10 NEW regulatory domains not seen in dev tuning
    - Completely NEW query phrasing templates not used during parser development
    - Deterministic evaluation date fixed to 2026-01-01
    Returns: (clauses, dev_queries, test_queries)
    """
    rng = random.Random(seed)

    topics = [
        ("pfas_drinking_water", "EPA PFAS Drinking Water Maximum Contaminant Level",
         "Public water systems must monitor and ensure perfluorooctanoic acid concentrations do not exceed {val}.",
         "EPA Drinking Water Regulation Amendment: The enforceable maximum contaminant level (MCL) for PFOA compounds is lowered to {val}.",
         ["70 parts per trillion", "20 parts per trillion", "10 parts per trillion", "4 parts per trillion", "2 parts per trillion"]),

        ("cpsc_lead_paint", "CPSC Childrens Product Lead Content Ceiling",
         "No consumer manufactured goods intended for children may contain lead in substrate materials exceeding {val}.",
         "CPSC Final Rule Revision: The statutory maximum lead content threshold in accessible children's toy substrates is amended to {val}.",
         ["600 parts per million", "300 parts per million", "100 parts per million", "90 parts per million", "50 parts per million"]),

        ("sec_form_13f", "SEC Form 13F Institutional Manager Reporting Deadline",
         "Institutional investment managers exercising investment discretion over equity securities must submit Form 13F within {val} of calendar quarter-end.",
         "SEC Form 13F Modernization Amendment: The mandatory quarterly institutional portfolio disclosure filing window is revised to {val}.",
         ["45 calendar days", "30 calendar days", "20 calendar days", "15 calendar days", "10 calendar days"]),

        ("dot_pipeline_valve", "PHMSA Hazardous Liquid Pipeline Automatic Shutoff Valve Closure",
         "Remotely controlled emergency flow restricting valves on mainline pipelines must fully actuate within {val} of breach detection.",
         "PHMSA Pipeline Safety Rule Revision: Mainline rupture mitigation valve automatic closure time ceiling is adjusted to {val}.",
         ["60 minutes", "45 minutes", "30 minutes", "15 minutes", "10 minutes"]),

        ("fda_food_recall", "FDA Food Safety Modernization Act Mandatory Recall Notification",
         "Food facility operators discovering adulterated or misbranded food creating health risk must report to the Reportable Food Registry within {val}.",
         "FDA Food Safety Rule Revision: The emergency reporting window for adulterated food products posing serious adverse health consequences is set to {val}.",
         ["24 hours", "12 hours", "8 hours", "4 hours", "2 hours"]),

        ("fcc_e911_location", "FCC Wireless E911 Horizontal Location Accuracy Requirement",
         "Wireless service carriers must provide mobile device caller horizontal coordinates within 50 meters for {val} of all 911 calls.",
         "FCC E911 Accuracy Modernization: The required nationwide carrier threshold for 50-meter caller vertical/horizontal dispatchable accuracy is raised to {val}.",
         ["50 percent", "70 percent", "80 percent", "90 percent", "95 percent"]),

        ("nrc_radiation_dose", "NRC Occupational Radiation Annual Total Effective Dose Equivalent",
         "Licensed nuclear facility operators shall limit annual occupational radiation exposure to {val}.",
         "NRC Radiation Safety Standards Revision: The maximum annual occupational total effective dose equivalent (TEDE) ceiling is reduced to {val}.",
         ["50 millisieverts", "30 millisieverts", "20 millisieverts", "10 millisieverts", "5 millisieverts"]),

        ("cftc_swap_reporting", "CFTC Real-Time Public Reporting of Swap Transaction Data",
         "Swap execution facilities and counterparties must broadcast publicly reportable swap transactions within {val} of execution.",
         "CFTC Regulatory Notice on Real-Time Swap Dissemination: The public post-execution reporting delay allowance is shortened to {val}.",
         ["30 minutes", "15 minutes", "5 minutes", "2 minutes", "1 minute"]),

        ("osha_heat_stress", "OSHA High Heat Ambient Temperature Threshold for Mandatory Rest",
         "When workplace heat index reaches {val}, employers must provide 15-minute shaded rest breaks every two hours.",
         "OSHA Occupational Heat Standard Revision: The ambient heat index trigger for mandatory outdoor shaded recovery breaks is revised to {val}.",
         ["95 degrees Fahrenheit", "90 degrees Fahrenheit", "88 degrees Fahrenheit", "85 degrees Fahrenheit", "82 degrees Fahrenheit"]),

        ("epa_methane_leak", "EPA Clean Air Act Super-Emitter Methane Detection Window",
         "Natural gas operators must inspect and repair detected fugitive methane leaks within {val} of confirmation.",
         "EPA Methane Reduction Rule Amendment: The statutory repair verification deadline for confirmed fugitive methane emissions is shortened to {val}.",
         ["30 calendar days", "15 calendar days", "7 calendar days", "5 calendar days", "3 calendar days"]),
    ]

    domains = [
        "Pipeline Safety", "Consumer Product Safety", "Securities Oversight", "Water Resources",
        "Nuclear Defense", "Emergency Communications", "Commodity Futures", "Aviation Infrastructure",
        "Industrial Hygiene", "Clean Air Compliance"
    ]

    all_topics = []
    for d_idx, domain in enumerate(domains):
        for t_idx, (t_key, t_title, base_tmpl, amend_tmpl, vals) in enumerate(topics):
            topic_id = f"held_reg_d{d_idx+1}_t{t_idx+1}_{t_key}"
            title = f"{domain} {t_title}"
            all_topics.append((topic_id, title, base_tmpl, amend_tmpl, vals))

    valid_dates = [
        datetime.date(2017, 1, 1),
        datetime.date(2019, 7, 1),
        datetime.date(2021, 10, 1),
        datetime.date(2023, 5, 1),
        datetime.date(2024, 11, 1),
        datetime.date(2025, 12, 1),
    ]

    recorded_dates = [
        datetime.date(2017, 1, 1),
        datetime.date(2019, 7, 1),
        datetime.date(2021, 10, 1),
        datetime.date(2023, 8, 1),
        datetime.date(2024, 11, 1),
        datetime.date(2025, 12, 1),
    ]

    clauses = []
    chains = {}

    for topic_id, title, base_tmpl, amend_tmpl, vals in all_topics:
        num_versions = rng.choice([5, 6, 5, 5, 6])
        chain = []
        for v in range(num_versions):
            cid = f"{topic_id}_v{v+1}"
            val = vals[v % len(vals)]
            raw_body = base_tmpl.format(val=val) if v == 0 else amend_tmpl.format(val=val)
            text = f"[{title}] {raw_body}"
            v_from = valid_dates[v]
            v_to = valid_dates[v+1] if v + 1 < num_versions else None
            r_at = recorded_dates[v]

            clause_obj = {
                "id": cid,
                "topic_id": topic_id,
                "version": v + 1,
                "title": title,
                "text": text,
                "val": val,
                "valid_from": v_from.isoformat(),
                "valid_to": v_to.isoformat() if v_to else None,
                "recorded_at": r_at.isoformat(),
                "supersedes_id": f"{topic_id}_v{v}" if v > 0 else None,
                "superseded_by_id": f"{topic_id}_v{v+2}" if v + 1 < num_versions else None,
            }
            clauses.append(clause_obj)
            chain.append(clause_obj)
        chains[topic_id] = chain

    all_queries = []
    q_counter = 0

    test_dates = [
        (datetime.date(2018, 6, 1), 0, "on 2018-06-01"),
        (datetime.date(2020, 8, 15), 1, "on 2020-08-15"),
        (datetime.date(2022, 5, 10), 2, "as of 2022-05-10"),
        (datetime.date(2023, 10, 1), 3, "effective on 2023-10-01"),
        (datetime.date(2025, 2, 1), 4, "on 2025-02-01"),
    ]

    for topic_id, chain in chains.items():
        title = chain[0]["title"]
        for dt, v_idx, dt_str in test_dates:
            if v_idx < len(chain):
                q_counter += 1
                gold_clause = chain[v_idx]
                if q_counter % 2 == 1:
                    query_text = f"Under statutory rules governing {title.lower()}, what was the enforceable standard {dt_str}?"
                else:
                    query_text = f"Identify the mandated requirement for {title.lower()} as effective {dt_str}."
                all_queries.append({
                    "query_id": f"q_held_reg_{q_counter}",
                    "query": query_text,
                    "topic_id": topic_id,
                    "target_version": v_idx + 1,
                    "gold_id": gold_clause["id"],
                    "query_type": "point_valid_time",
                    "phrasing_split": "novel_held_out",
                    "valid_as_of": dt.isoformat(),
                    "known_as_of": None,
                })

    # Year interval queries
    for topic_id, chain in list(chains.items())[:60]:
        title = chain[0]["title"]
        for yr, v_idx in [(2018, 0), (2020, 1), (2024, 3)]:
            if v_idx < len(chain):
                q_counter += 1
                gold_clause = chain[v_idx]
                if q_counter % 2 == 1:
                    query_text = f"Throughout calendar year {yr}, what provisions governed {title.lower()}?"
                else:
                    query_text = f"During the entire course of {yr}, what was the active standard for {title.lower()}?"
                all_queries.append({
                    "query_id": f"q_held_reg_{q_counter}",
                    "query": query_text,
                    "topic_id": topic_id,
                    "target_version": v_idx + 1,
                    "gold_id": gold_clause["id"],
                    "query_type": "year_interval",
                    "phrasing_split": "novel_held_out",
                    "valid_as_of": f"{yr}-06-30",
                    "interval": [f"{yr}-01-01", f"{yr+1}-01-01"],
                    "known_as_of": None,
                })

    # Current queries
    for topic_id, chain in list(chains.items())[:80]:
        title = chain[0]["title"]
        q_counter += 1
        gold_clause = chain[-1]
        if q_counter % 2 == 1:
            query_text = f"What is the presently operative stipulation for {title.lower()}?"
        else:
            query_text = f"Under current active policy, what standard governs {title.lower()} at present?"
        all_queries.append({
            "query_id": f"q_held_reg_{q_counter}",
            "query": query_text,
            "topic_id": topic_id,
            "target_version": len(chain),
            "gold_id": gold_clause["id"],
            "query_type": "current_in_force",
            "phrasing_split": "novel_held_out",
            "valid_as_of": eval_date.isoformat(),
            "known_as_of": None,
        })

    # Predecessor queries ("before the amendment")
    for topic_id, chain in list(chains.items())[:80]:
        title = chain[0]["title"]
        if len(chain) >= 2:
            q_counter += 1
            gold_clause = chain[-2]
            if q_counter % 2 == 1:
                query_text = f"Prior to the most recent amendment, what was the governing clause for {title.lower()}?"
            else:
                query_text = f"What specification applied to {title.lower()} immediately before the latest revision took effect?"
            all_queries.append({
                "query_id": f"q_held_reg_{q_counter}",
                "query": query_text,
                "topic_id": topic_id,
                "target_version": len(chain) - 1,
                "gold_id": gold_clause["id"],
                "query_type": "before_amendment",
                "phrasing_split": "novel_held_out",
                "valid_as_of": None,
                "known_as_of": None,
            })

    # Bitemporal "known as of" queries
    for topic_id, chain in list(chains.items())[:80]:
        title = chain[0]["title"]
        if len(chain) >= 4:
            q_counter += 1
            gold_clause = chain[2]  # v3
            if q_counter % 2 == 1:
                query_text = f"Based strictly on records cataloged on 2023-06-01, what was the active {title.lower()} on 2023-05-15?"
            else:
                query_text = f"Per administrative filings known as of 2023-06-01, what provision governed {title.lower()} on 2023-05-15?"
            all_queries.append({
                "query_id": f"q_held_reg_{q_counter}",
                "query": query_text,
                "topic_id": topic_id,
                "target_version": 3,
                "gold_id": gold_clause["id"],
                "query_type": "bitemporal_known_as_of",
                "phrasing_split": "novel_held_out",
                "valid_as_of": "2023-05-15",
                "known_as_of": "2023-06-01",
            })

    # Untimed general queries
    for topic_id, chain in list(chains.items())[:60]:
        title = chain[0]["title"]
        q_counter += 1
        gold_clause = chain[-1]
        if q_counter % 2 == 1:
            query_text = f"Statutory specifications and governing parameters for {title.lower()}."
        else:
            query_text = f"Regulatory guidelines and administrative provisions concerning {title.lower()}."
        all_queries.append({
            "query_id": f"q_held_reg_{q_counter}",
            "query": query_text,
            "topic_id": topic_id,
            "target_version": len(chain),
            "gold_id": gold_clause["id"],
            "query_type": "untimed_general",
            "phrasing_split": "novel_held_out",
            "valid_as_of": None,
            "known_as_of": None,
        })

    rng.shuffle(all_queries)
    dev_queries = all_queries[:200]
    test_queries = all_queries[200:500]

    return clauses, dev_queries, test_queries
