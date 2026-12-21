"""
Hybrid Reciprocal Rank Fusion (RRF) Memory Backend.

Fuses dense retrieval (FlatCosine or Hopfield) with sparse lexical retrieval (BM25)
using parameter-free reciprocal rank score combination:
  RRF(d) = sum_m [ w_m / (k_0 + rank_m(d)) ]
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
import torch

from core.memory.base import MemoryBackend, QueryResult


class HybridRRFBackend(MemoryBackend):
    """
    Hybrid retriever combining dense vector search and sparse BM25 lexical search via RRF.
    """

    def __init__(
        self,
        dense_backend: MemoryBackend,
        sparse_backend: MemoryBackend,
        k0: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        embedder: Optional[Any] = None,
        pool_size: Optional[int] = None
    ):
        self.dense_backend = dense_backend
        self.sparse_backend = sparse_backend
        self.k0 = k0
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.embedder = embedder
        self.pool_size = pool_size

    def add(
        self,
        items: Union[List[str], np.ndarray, torch.Tensor],
        metadata: Optional[List[Dict[str, Any]]] = None,
        embeddings: Optional[Union[np.ndarray, torch.Tensor]] = None
    ) -> List[str]:
        """
        Adds documents or embeddings to both backends.
        If items are text strings:
          - adds texts to sparse backend.
          - adds provided embeddings or uses self.embedder to compute embeddings for dense backend.
        If items are embeddings:
          - adds embeddings to dense backend.
          - extracts 'text' from metadata for sparse backend.
        """
        if isinstance(items, list) and len(items) > 0 and isinstance(items[0], str):
            texts = items
            ids = self.sparse_backend.add(texts, metadata)
            if embeddings is not None:
                self.dense_backend.add(embeddings, metadata)
            elif self.embedder is not None:
                embs = self.embedder.embed_texts(texts, show_progress=False)
                self.dense_backend.add(embs, metadata)
            return ids
        else:
            # Items are vector embeddings
            ids = self.dense_backend.add(items, metadata)
            # Add to sparse backend from metadata text
            if metadata is not None and any("text" in m for m in metadata):
                texts = [m.get("text", "") for m in metadata]
                self.sparse_backend.add(texts, metadata)
            return ids

    def query(
        self,
        query: Union[str, np.ndarray, torch.Tensor],
        top_k: int = 5,
        query_text: Optional[str] = None,
        query_embedding: Optional[Union[np.ndarray, torch.Tensor]] = None,
        **kwargs
    ) -> List[QueryResult]:
        # Resolve query inputs
        if isinstance(query, str):
            raw_text = query
            if query_embedding is not None:
                q_emb = query_embedding
            elif self.embedder is not None:
                q_emb = self.embedder.embed_query(raw_text)
            else:
                q_emb = None
        else:
            q_emb = query
            raw_text = query_text

        dense_results: List[QueryResult] = []
        sparse_results: List[QueryResult] = []

        query_k = max(self.dense_backend.size(), self.sparse_backend.size()) if self.pool_size is None else max(top_k, self.pool_size)

        # Query dense backend
        if q_emb is not None and self.dense_backend.size() > 0:
            dense_results = self.dense_backend.query(q_emb, top_k=query_k)

        # Query sparse backend
        if raw_text is not None and self.sparse_backend.size() > 0:
            sparse_results = self.sparse_backend.query(raw_text, top_k=query_k)

        # If only one backend produced results, return it directly
        if not sparse_results and dense_results:
            return dense_results[:top_k]
        if not dense_results and sparse_results:
            return sparse_results[:top_k]
        if not dense_results and not sparse_results:
            return []

        # Reciprocal Rank Fusion
        rrf_scores: Dict[str, float] = {}
        item_data: Dict[str, QueryResult] = {}

        for r in dense_results:
            rrf_scores[r.id] = rrf_scores.get(r.id, 0.0) + (self.dense_weight / (self.k0 + r.rank))
            item_data[r.id] = r

        for r in sparse_results:
            rrf_scores[r.id] = rrf_scores.get(r.id, 0.0) + (self.sparse_weight / (self.k0 + r.rank))
            if r.id not in item_data:
                item_data[r.id] = r

        # Sort by descending RRF score with stable tie-breaking
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: (-rrf_scores[x], x))[:top_k]

        fused_results = []
        for rank, cid in enumerate(sorted_ids, start=1):
            orig_item = item_data[cid]
            meta = dict(orig_item.metadata)
            meta["rrf_score"] = float(rrf_scores[cid])
            fused_results.append(QueryResult(
                id=cid,
                score=float(rrf_scores[cid]),
                rank=rank,
                text=orig_item.text,
                metadata=meta
            ))

        return fused_results

    def delete(self, ids: List[str]) -> int:
        del_dense = self.dense_backend.delete(ids)
        del_sparse = self.sparse_backend.delete(ids)
        return max(del_dense, del_sparse)

    def size(self) -> int:
        return max(self.dense_backend.size(), self.sparse_backend.size())

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "HybridRRFBackend",
            "k0": self.k0,
            "dense_weight": self.dense_weight,
            "sparse_weight": self.sparse_weight,
            "dense_backend": self.dense_backend.stats(),
            "sparse_backend": self.sparse_backend.stats()
        }
