"""
Cross-Encoder Reranker Wrapper for Memory Backends.

Wraps any MemoryBackend, overfetches top candidates, and re-scores them
using a high-precision Cross-Encoder model.
"""

from typing import List, Dict, Any, Optional, Union, Callable
import numpy as np
import torch

from core.memory.base import MemoryBackend, QueryResult

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CrossEncoder = None
    CROSS_ENCODER_AVAILABLE = False


class RerankerWrapper(MemoryBackend):
    """
    Two-stage retrieval wrapper: 1st stage backend -> 2nd stage cross-encoder re-ranking.
    """

    def __init__(
        self,
        base_backend: MemoryBackend,
        model_name_or_scorer: Union[str, Callable] = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        overfetch_factor: int = 3,
        device: str = "cpu"
    ):
        self.base_backend = base_backend
        self.overfetch_factor = max(1, overfetch_factor)
        self.device = device

        if callable(model_name_or_scorer):
            self.scorer = model_name_or_scorer
            self.model = None
        else:
            if not CROSS_ENCODER_AVAILABLE:
                raise ImportError(
                    "sentence_transformers.CrossEncoder is not installed. Install sentence-transformers to use RerankerWrapper."
                )
            self.model = CrossEncoder(model_name_or_scorer, device=device)
            self.scorer = None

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
        query_embedding: Optional[Union[np.ndarray, torch.Tensor]] = None,
        **kwargs
    ) -> List[QueryResult]:
        # Overfetch from 1st stage
        fetch_k = top_k * self.overfetch_factor
        
        # Route embedding to base_backend if query is text but query_embedding is provided
        if isinstance(query, str) and query_embedding is not None:
            backend_query = query_embedding
        else:
            backend_query = query

        candidates = self.base_backend.query(backend_query, top_k=fetch_k)

        if not candidates:
            return []

        # Determine query string for cross-encoder text scoring
        q_str = query if isinstance(query, str) else (query_text or "")
        if not q_str:
            # Cannot run cross-encoder without query text string, return 1st stage candidates
            return candidates[:top_k]

        pairs = [(q_str, c.text) for c in candidates]

        if self.scorer is not None:
            scores = self.scorer(pairs)
        else:
            scores = self.model.predict(pairs)

        # Pair candidates with cross-encoder scores
        scored_candidates = []
        for c, score in zip(candidates, scores):
            meta = dict(c.metadata)
            meta["first_stage_score"] = c.score
            meta["cross_encoder_score"] = float(score)
            scored_candidates.append(QueryResult(
                id=c.id,
                score=float(score),
                rank=1,
                text=c.text,
                metadata=meta
            ))

        # Re-sort descending by cross-encoder score
        scored_candidates.sort(key=lambda x: x.score, reverse=True)

        # Assign final ranks
        for rank, item in enumerate(scored_candidates[:top_k], start=1):
            item.rank = rank

        return scored_candidates[:top_k]

    def delete(self, ids: List[str]) -> int:
        return self.base_backend.delete(ids)

    def size(self) -> int:
        return self.base_backend.size()

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "RerankerWrapper",
            "overfetch_factor": self.overfetch_factor,
            "base_backend": self.base_backend.stats()
        }
