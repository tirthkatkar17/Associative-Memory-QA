"""
Rocchio Pseudo-Relevance Feedback Baseline Backend.

Formulation:
q' = normalize(q + alpha * mean(top_k_docs))
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
import torch
import torch.nn.functional as F

from core.memory.base import MemoryBackend, QueryResult


class RocchioBackend(MemoryBackend):
    def __init__(
        self,
        alpha: float = 0.5,
        k_feedback: int = 3,
        device: str = "cpu"
    ):
        self.alpha = alpha
        self.k_feedback = k_feedback
        self.device = torch.device(device if torch.cuda.is_available() and "cuda" in device else "cpu")
        self._patterns: Optional[torch.Tensor] = None
        self._ids: List[str] = []
        self._metadata: List[Dict[str, Any]] = []

    def add(
        self,
        items: Union[List[str], np.ndarray, torch.Tensor],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        if isinstance(items, np.ndarray):
            t = torch.from_numpy(items).float()
        elif isinstance(items, torch.Tensor):
            t = items.float()
        else:
            raise TypeError(f"Expected numpy.ndarray or torch.Tensor, got {type(items)}")

        norm = torch.norm(t, p=2, dim=-1, keepdim=True)
        norm = torch.where(norm < 1e-8, torch.ones_like(norm), norm)
        t = (t / norm).to(self.device)

        n_new = t.shape[0]
        if metadata is None:
            metadata = [{} for _ in range(n_new)]
        elif len(metadata) != n_new:
            raise ValueError("Metadata length mismatch")

        assigned_ids = []
        curr_offset = len(self._ids)
        for i, m in enumerate(metadata):
            cid = str(m.get("id") or m.get("chunk_id") or f"doc_{curr_offset + i}")
            assigned_ids.append(cid)
            m_copy = dict(m)
            m_copy["id"] = cid
            self._metadata.append(m_copy)

        self._ids.extend(assigned_ids)
        if self._patterns is None:
            self._patterns = t
        else:
            self._patterns = torch.cat([self._patterns, t], dim=0)

        return assigned_ids

    def query(
        self,
        query: Union[str, np.ndarray, torch.Tensor],
        top_k: int = 10,
        query_embedding: Optional[Union[np.ndarray, torch.Tensor]] = None,
        **kwargs
    ) -> List[QueryResult]:
        if isinstance(query, str):
            if query_embedding is not None:
                query = query_embedding
            else:
                raise ValueError("RocchioBackend requires query embedding")

        if self._patterns is None or len(self._ids) == 0:
            return []

        if isinstance(query, np.ndarray):
            q_t = torch.from_numpy(query).float()
        elif isinstance(query, torch.Tensor):
            q_t = query.float()
        else:
            raise TypeError(f"Expected numpy.ndarray or torch.Tensor, got {type(query)}")

        if q_t.ndim == 1:
            q_t = q_t.unsqueeze(0)
        q_t = q_t.to(self.device)
        q_t = F.normalize(q_t, p=2, dim=-1)

        patterns = self._patterns  # (N, d)

        # Step 1: Initial cosine retrieval
        sims = torch.matmul(patterns, q_t.t()).squeeze(-1)  # (N,)
        k_fb = min(self.k_feedback, len(self._ids))
        top_fb_indices = torch.sort(sims, descending=True, stable=True).indices[:k_fb]

        # Step 2: Compute centroid of top pseudo-relevant documents
        top_docs = patterns[top_fb_indices]  # (k_fb, d)
        centroid = torch.mean(top_docs, dim=0, keepdim=True)  # (1, d)

        # Step 3: Expand query representation: q' = normalize(q + alpha * centroid)
        expanded_q = q_t + self.alpha * centroid
        expanded_q = F.normalize(expanded_q, p=2, dim=-1)

        # Step 4: Final retrieval with expanded query
        final_sims = torch.matmul(patterns, expanded_q.t()).squeeze(-1)  # (N,)
        k = min(top_k, len(self._ids))
        sorted_scores, sorted_indices = torch.sort(final_sims, descending=True, stable=True)
        top_scores = sorted_scores[:k]
        top_indices = sorted_indices[:k]

        results = []
        for rank, (score, idx) in enumerate(zip(top_scores.cpu().tolist(), top_indices.cpu().tolist()), start=1):
            meta = self._metadata[idx]
            cid = self._ids[idx]
            text = meta.get("text", "")
            results.append(QueryResult(
                id=cid,
                score=float(score),
                rank=rank,
                text=text,
                metadata=meta
            ))
        return results

    def delete(self, ids: List[str]) -> int:
        return 0

    def size(self) -> int:
        return len(self._ids)

    def stats(self) -> Dict[str, Any]:
        return {"backend": "RocchioBackend", "size": len(self._ids)}
