"""
LexicalBoost Wrapper for Memory Backends.

Extracts entity and keyword tokens from the query, detects compound terms,
and applies entity-hit and source-coherence boosts to candidate results from ANY backend.
"""

from typing import List, Dict, Any, Optional, Union, Set
import re
import numpy as np
import torch

from core.memory.base import MemoryBackend, QueryResult

DEFAULT_STOP_TOKENS: Set[str] = {
    'the', 'and', 'what', 'which', 'between', 'with', 'for', 'from', 'into',
    'this', 'that', 'these', 'those', 'how', 'why', 'who', 'when', 'where',
    'can', 'could', 'should', 'would', 'does', 'did', 'have', 'has', 'had',
    'about', 'through', 'during', 'before', 'after', 'some', 'more', 'most',
    'are', 'is', 'was', 'were', 'been', 'being', 'used', 'use', 'using',
    'also', 'than', 'then', 'just', 'very', 'much', 'such', 'only', 'other',
    'explain', 'overview', 'detail', 'detailed', 'their', 'responsibilities',
    'component', 'components', 'responsibility', 'work', 'works', 'working',
    'workload', 'workloads', 'architecture', 'process', 'processes', 'role',
    'roles', 'purpose', 'purposes', 'feature', 'features', 'aspect', 'aspects',
    'function', 'functions', 'mechanism', 'mechanisms', 'part', 'parts',
    'element', 'elements', 'tool', 'tools', 'type', 'types', 'system', 'systems',
    'example', 'examples', 'advantage', 'advantages', 'benefit', 'benefits'
}

COMPOUND_PREFIXES = ("cyber", "micro", "multi", "meta", "hyper", "infra", "auto", "inter", "data")


def extract_salient_entities(
    query: str,
    stop_tokens: Optional[Set[str]] = None,
    compound_prefixes = COMPOUND_PREFIXES
) -> List[str]:
    """Extracts informative entity and sub-token keywords from query."""
    stops = stop_tokens or DEFAULT_STOP_TOKENS
    tokens = [w.lower() for w in re.findall(r'\b[a-zA-Z0-9_\-]{3,}\b', query) if w.lower() not in stops]
    entities_set = set(tokens)

    for tok in list(entities_set):
        # Sub-token split on hyphen/underscore
        sub_parts = re.split(r'[-_]', tok)
        if len(sub_parts) > 1:
            for sp in sub_parts:
                if len(sp) >= 3 and sp not in stops:
                    entities_set.add(sp)
        # Prefix splitting
        for pfx in compound_prefixes:
            if tok.startswith(pfx) and len(tok) > len(pfx) + 3:
                remainder = tok[len(pfx):]
                if remainder not in stops and len(remainder) >= 3:
                    entities_set.add(pfx)
                    entities_set.add(remainder)

    return list(entities_set)


class LexicalBoostWrapper(MemoryBackend):
    """
    Wraps any MemoryBackend and reweights candidates using query entity overlap
    and document source coherence.
    """

    def __init__(
        self,
        base_backend: MemoryBackend,
        entity_boost_multiplier: float = 3.0,
        source_penalty_weight: float = 0.005,
        overfetch_factor: int = 3,
        stop_tokens: Optional[Set[str]] = None
    ):
        self.base_backend = base_backend
        self.entity_boost_multiplier = entity_boost_multiplier
        self.source_penalty_weight = source_penalty_weight
        self.overfetch_factor = max(1, overfetch_factor)
        self.stop_tokens = stop_tokens or DEFAULT_STOP_TOKENS

    def add(
        self,
        items: Union[List[str], np.ndarray, torch.Tensor],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        return self.base_backend.add(items, metadata)

    def query(
        self,
        query: Union[str, np.ndarray, torch.Tensor],
        top_k: int = 5,
        query_text: Optional[str] = None,
        **kwargs
    ) -> List[QueryResult]:
        # Overfetch candidates from base backend
        fetch_k = top_k * self.overfetch_factor
        candidates = self.base_backend.query(query, top_k=fetch_k, **kwargs)

        if not candidates:
            return []

        raw_query = query if isinstance(query, str) else (query_text or "")
        if not raw_query:
            return candidates[:top_k]

        entities = extract_salient_entities(raw_query, self.stop_tokens)
        if not entities:
            return candidates[:top_k]

        # Compute entity hit ratio per candidate
        entity_scores: List[float] = []
        for c in candidates:
            c_text = (c.text or c.metadata.get("text", "")).lower()
            hits = sum(1 for e in entities if re.search(r'\b' + re.escape(e) + r'\b', c_text))
            entity_scores.append(hits / len(entities))

        max_entity_score = max(entity_scores) if entity_scores else 0.0

        target_sources = set()
        if max_entity_score > 0.0:
            for c, es in zip(candidates, entity_scores):
                if es > 0:
                    src = c.metadata.get("source")
                    if src:
                        target_sources.add(src)

        boosted_results: List[QueryResult] = []
        for c, es in zip(candidates, entity_scores):
            src = c.metadata.get("source")
            if max_entity_score > 0.0:
                src_weight = 1.0 if (src in target_sources) else self.source_penalty_weight
                # Boost if entity hit, penalty if off-source
                multiplier = (1.0 + self.entity_boost_multiplier * es) if es > 0 else (0.3 * src_weight)
            else:
                multiplier = 1.0

            boosted_score = float(c.score * multiplier)
            meta = dict(c.metadata)
            meta["original_score"] = c.score
            meta["lexical_boost_multiplier"] = multiplier
            meta["entity_overlap_score"] = es

            boosted_results.append(QueryResult(
                id=c.id,
                score=boosted_score,
                rank=1,
                text=c.text,
                metadata=meta
            ))

        # Re-sort descending by boosted score
        boosted_results.sort(key=lambda x: x.score, reverse=True)

        for rank, item in enumerate(boosted_results[:top_k], start=1):
            item.rank = rank

        return boosted_results[:top_k]

    def delete(self, ids: List[str]) -> int:
        return self.base_backend.delete(ids)

    def size(self) -> int:
        return self.base_backend.size()

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "LexicalBoostWrapper",
            "entity_boost_multiplier": self.entity_boost_multiplier,
            "source_penalty_weight": self.source_penalty_weight,
            "base_backend": self.base_backend.stats()
        }
