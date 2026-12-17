"""
Flat Cosine Similarity Memory Backend.

Exact k-NN baseline computing brute-force dot products over L2-normalized vectors.
Supports both NumPy and PyTorch implementations.
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
import torch

from core.memory.base import MemoryBackend, QueryResult


class FlatCosineBackend(MemoryBackend):
    """
    Exhaustive brute-force cosine similarity retriever.
    """

    def __init__(self, device: str = "cpu", normalize: bool = True, embedder: Optional[Any] = None):
        self.device = torch.device(device if torch.cuda.is_available() and "cuda" in device else "cpu")
        self.normalize = normalize
        self.embedder = embedder
        self._embeddings: Optional[torch.Tensor] = None  # (N, d)
        self._ids: List[str] = []
        self._metadata: List[Dict[str, Any]] = []

    def _ensure_tensor(self, x: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        if isinstance(x, np.ndarray):
            t = torch.from_numpy(x).float()
        elif isinstance(x, torch.Tensor):
            t = x.float()
        else:
            raise TypeError(f"Expected numpy.ndarray or torch.Tensor, got {type(x)}")
        if self.normalize:
            norm = torch.norm(t, p=2, dim=-1, keepdim=True)
            norm = torch.where(norm < 1e-8, torch.ones_like(norm), norm)
            t = t / norm
        return t.to(self.device)

    def add(
        self,
        items: Union[List[str], np.ndarray, torch.Tensor],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        if isinstance(items, list) and len(items) > 0 and isinstance(items[0], str):
            raise ValueError("FlatCosineBackend requires vector embeddings. Embed text before calling add().")

        t = self._ensure_tensor(items)
        n_new = t.shape[0]

        if metadata is None:
            metadata = [{} for _ in range(n_new)]
        elif len(metadata) != n_new:
            raise ValueError(f"Metadata length ({len(metadata)}) does not match embedding count ({n_new})")

        assigned_ids = []
        curr_offset = len(self._ids)
        for i, m in enumerate(metadata):
            cid = str(m.get("id") or m.get("chunk_id") or f"doc_{curr_offset + i}")
            assigned_ids.append(cid)
            m_copy = dict(m)
            m_copy["id"] = cid
            self._metadata.append(m_copy)

        self._ids.extend(assigned_ids)

        if self._embeddings is None:
            self._embeddings = t
        else:
            self._embeddings = torch.cat([self._embeddings, t], dim=0)

        return assigned_ids

    def query(
        self,
        query: Union[str, np.ndarray, torch.Tensor],
        top_k: int = 5,
        query_embedding: Optional[Union[np.ndarray, torch.Tensor]] = None,
        **kwargs
    ) -> List[QueryResult]:
        if isinstance(query, str):
            if query_embedding is not None:
                query = query_embedding
            elif self.embedder is not None:
                query = self.embedder.embed_query(query)
            else:
                raise ValueError("FlatCosineBackend requires a vector embedding query, not raw text.")

        if self._embeddings is None or len(self._ids) == 0:
            return []

        q_t = self._ensure_tensor(query)
        if q_t.ndim == 1:
            q_t = q_t.unsqueeze(0)

        # Dot product with normalized patterns gives exact cosine similarity
        scores = torch.matmul(self._embeddings, q_t.t()).squeeze(-1)  # (N,)

        k = min(top_k, len(self._ids))
        sorted_scores, sorted_indices = torch.sort(scores, descending=True, stable=True)
        top_scores = sorted_scores[:k]
        top_indices = sorted_indices[:k]

        results = []
        for rank, (score_val, idx_val) in enumerate(zip(top_scores.cpu().tolist(), top_indices.cpu().tolist()), start=1):
            cid = self._ids[idx_val]
            meta = self._metadata[idx_val]
            text = meta.get("text", "")
            results.append(QueryResult(
                id=cid,
                score=float(score_val),
                rank=rank,
                text=text,
                metadata=meta
            ))

        return results

    def delete(self, ids: List[str]) -> int:
        if not ids or self._embeddings is None or len(self._ids) == 0:
            return 0

        ids_to_del = set(ids)
        keep_indices = [i for i, cid in enumerate(self._ids) if cid not in ids_to_del]
        deleted_count = len(self._ids) - len(keep_indices)

        if deleted_count == 0:
            return 0

        if len(keep_indices) == 0:
            self._embeddings = None
            self._ids = []
            self._metadata = []
        else:
            self._embeddings = self._embeddings[keep_indices]
            self._ids = [self._ids[i] for i in keep_indices]
            self._metadata = [self._metadata[i] for i in keep_indices]

        return deleted_count

    def size(self) -> int:
        return len(self._ids)

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "FlatCosineBackend",
            "size": self.size(),
            "dimension": int(self._embeddings.shape[1]) if self._embeddings is not None else 0,
            "device": str(self.device),
            "normalized": self.normalize
        }
