"""
Question-Type Router for Multi-Hop Retrieval.

Implements:
1. Heuristic regex router classifying questions into "comparison" vs "bridge".
2. Oracle router utilizing ground-truth dataset question type annotations.
"""

from typing import Dict, Any, List, Optional
import re


COMPARISON_PATTERNS = [
    r"\bwhich\b.*\bor\b",
    r"\bwho\b.*\bor\b",
    r"\bare\b.*\bboth\b",
    r"\bboth\b",
    r"\bolder\b",
    r"\byounger\b",
    r"\bborn (?:first|earlier|later)\b",
    r"\blived longer\b",
    r"\bmore (?:recent|popular|successful|expensive)\b",
    r"\bearlier\b.*\bor\b",
    r"\bfirst\b.*\bor\b",
    r"\bbetween\b.*\band\b",
    r"\bdifference between\b",
    r"\bcompare\b",
    r"\bsame\b",
]

COMPILED_COMPARISON_PATTERNS = [re.compile(p, re.IGNORECASE) for p in COMPARISON_PATTERNS]


def classify_question_heuristic(question: str) -> str:
    """
    Heuristic rule: if question text matches comparison patterns, route to 'comparison', else 'bridge'.
    """
    q_str = str(question).strip()
    for cp in COMPILED_COMPARISON_PATTERNS:
        if cp.search(q_str):
            return "comparison"
    return "bridge"


def classify_question_oracle(metadata: Dict[str, Any]) -> str:
    """
    Oracle router: reads ground-truth dataset annotation if available.
    """
    raw_type = metadata.get("type", "bridge")
    if raw_type in ["comparison", "bridge_comparison"]:
        return "comparison"
    return "bridge"
