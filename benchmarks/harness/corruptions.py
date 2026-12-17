"""
Deterministic Query Corruption Generator for Retrieval Robustness Sweeps.

Supports:
- Typos (character swaps, deletions, insertions)
- Truncation (cutting query length)
- Word masking (replacing words with [MASK] or omitting them)
- Fully deterministic per-query seeding using MD5 hashing (never Python hash()).
"""

import hashlib
from typing import List
import numpy as np


def get_query_seed(query: str, base_seed: int = 42) -> int:
    """Generates a deterministic 32-bit integer seed from query text using MD5."""
    digest = hashlib.md5(f"{base_seed}_{query}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def corrupt_typos(query: str, rate: float, rng: np.random.RandomState) -> str:
    """Applies character-level typos (transpositions, deletions, replacements)."""
    if rate <= 0.0 or len(query) <= 3:
        return query

    chars = list(query)
    n = len(chars)
    num_edits = max(1, int(round(n * rate)))

    keyboard_neighbors = {
        'a': 'qwsz', 'b': 'vghn', 'c': 'xdfv', 'd': 'serfcx', 'e': 'wsdr',
        'f': 'drtgvc', 'g': 'ftyhbv', 'h': 'gyujnb', 'i': 'ujko', 'j': 'hsuikn',
        'k': 'jiolm', 'l': 'kop', 'm': 'njk', 'n': 'bhjm', 'o': 'iklp',
        'p': 'ol', 'q': 'wa', 'r': 'edft', 's': 'wedxza', 't': 'rfgy',
        'u': 'yhji', 'v': 'cfgb', 'w': 'qase', 'x': 'zsdc', 'y': 'tghu', 'z': 'asx'
    }

    for _ in range(num_edits):
        edit_type = rng.choice(["swap", "replace", "delete"])
        pos = rng.randint(0, n - 1)
        c = chars[pos].lower()

        if edit_type == "swap" and pos < n - 1:
            chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
        elif edit_type == "replace" and c in keyboard_neighbors:
            sub = rng.choice(list(keyboard_neighbors[c]))
            chars[pos] = sub.upper() if chars[pos].isupper() else sub
        elif edit_type == "delete" and len(chars) > 3:
            chars.pop(pos)
            n -= 1

    return "".join(chars)


def corrupt_truncation(query: str, rate: float, rng: np.random.RandomState) -> str:
    """Truncates the end of the query according to the given corruption rate."""
    if rate <= 0.0:
        return query

    words = query.split()
    if len(words) <= 2:
        return query

    keep_fraction = max(0.2, 1.0 - rate)
    keep_count = max(1, int(round(len(words) * keep_fraction)))

    # Truncate either prefix or suffix
    if rng.rand() < 0.8:
        return " ".join(words[:keep_count])
    else:
        return " ".join(words[-keep_count:])


def corrupt_masking(query: str, rate: float, rng: np.random.RandomState) -> str:
    """Masks or drops words from the query according to rate."""
    if rate <= 0.0:
        return query

    words = query.split()
    if len(words) <= 1:
        return query

    result = []
    for word in words:
        if rng.rand() < rate:
            if rng.rand() < 0.5:
                result.append("[MASK]")
            # else omit word entirely
        else:
            result.append(word)

    if not result:
        return words[0]
    return " ".join(result)


def corrupt_query(
    query: str,
    corruption_rate: float,
    corruption_type: str = "mixed",
    base_seed: int = 42
) -> str:
    """
    Applies deterministic corruption to a query.
    corruption_rate in {0.0, 0.1, 0.3, 0.5}
    corruption_type in {'typo', 'truncation', 'masking', 'mixed'}
    """
    if corruption_rate <= 0.0:
        return query

    seed = get_query_seed(query, base_seed=base_seed)
    rng = np.random.RandomState(seed)

    if corruption_type == "typo":
        return corrupt_typos(query, corruption_rate, rng)
    elif corruption_type == "truncation":
        return corrupt_truncation(query, corruption_rate, rng)
    elif corruption_type == "masking":
        return corrupt_masking(query, corruption_rate, rng)
    elif corruption_type == "mixed":
        # Multi-modal corruption
        q = corrupt_masking(query, corruption_rate * 0.5, rng)
        q = corrupt_typos(q, corruption_rate * 0.5, rng)
        if rng.rand() < corruption_rate:
            q = corrupt_truncation(q, corruption_rate * 0.5, rng)
        return q
    else:
        raise ValueError(f"Unknown corruption_type: {corruption_type}")
