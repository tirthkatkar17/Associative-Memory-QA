"""
Continuous Hopfield Residual Relaxation Backend.

Implements Method C: Unanchored continuous relaxation dynamics where
state z_{t+1} = normalize(z_t + u_t), u_t = softmax(beta * X^T z_t) * X.
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
import torch
import torch.nn.functional as F

from core.memory.base import MemoryBackend, QueryResult


class HopfieldResidualBackend(MemoryBackend):
    """
    Method C: Continuous Hopfield Residual Memory Backend.
    Performs unanchored iterative associative relaxation in vector space.
    """

    def __init__(
        self,
        beta: float = 30.0,
        n_iter: int = 1,
        device: str = "cpu",
        embedder: Optional[Any] = None
    ):
        self.beta = beta
        self.n_iter = max(1, n_iter)
        self.device = torch.device(device if torch.cuda.is_available() and "cuda" in device else "cpu")
        self.embedder = embedder
        self._embeddings: Optional[torch.Tensor] = None  # (N, d)
        self._ids: List[str] = []
        self._texts: List[str] = []
        self._metadata: List[Dict[str, Any]] = []

    def _ensure_tensor(self, x: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        if isinstance(x, np.ndarray):
            t = torch.from_numpy(x).float()
        elif isinstance(x, torch.Tensor):
            t = x.float()
        else:
            raise TypeError(f"Expected numpy.ndarray or torch.Tensor, got {type(x)}")
        norm = torch.norm(t, p=2, dim=-1, keepdim=True)
        norm = torch.where(norm < 1e-8, torch.ones_like(norm), norm)
        return (t / norm).to(self.device)

    def add(
        self,
        items: Union[List[str], np.ndarray, torch.Tensor],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        if isinstance(items, list) and len(items) > 0 and isinstance(items[0], str):
            if self.embedder is None:
                raise ValueError("HopfieldResidualBackend requires an embedder to ingest raw text.")
            self._texts.extend(items)
            t = self.embedder.encode(items, normalize_embeddings=True)
            t = self._ensure_tensor(t)
        else:
            t = self._ensure_tensor(items)

        n_new = t.shape[0]
        if metadata is None:
            metadata = [{} for _ in range(n_new)]
        elif len(metadata) != n_new:
            raise ValueError(f"Metadata length ({len(metadata)}) does not match item count ({n_new})")

        assigned_ids = []
        curr_offset = len(self._ids)
        for i, m in enumerate(metadata):
            cid = str(m.get("id") or m.get("chunk_id") or f"doc_{curr_offset + i}")
            assigned_ids.append(cid)
            m_copy = dict(m)
            m_copy["id"] = cid
            self._metadata.append(m_copy)
            if "text" in m and (len(self._texts) <= curr_offset + i):
                self._texts.append(m["text"])

        self._ids.extend(assigned_ids)
        if self._embeddings is None:
            self._embeddings = t
        else:
            self._embeddings = torch.cat([self._embeddings, t], dim=0)

        return assigned_ids

    def query(
        self,
        query: Union[str, np.ndarray, torch.Tensor],
        top_k: int = 10,
        beta: Optional[float] = None,
        n_iter: Optional[int] = None
    ) -> List[QueryResult]:
        if self._embeddings is None or self._embeddings.shape[0] == 0:
            return []

        eff_beta = self.beta if beta is None else beta
        eff_iter = self.n_iter if n_iter is None else n_iter

        if isinstance(query, str):
            if self.embedder is None:
                raise ValueError("Cannot query with string text without an embedder.")
            q_emb = self.embedder.encode([query], normalize_embeddings=True)[0]
            q_t = self._ensure_tensor(q_emb)
        else:
            q_t = self._ensure_tensor(query)

        if q_t.dim() == 1:
            z = q_t.clone()
        else:
            z = q_t[0].clone()

        # Continuous unanchored relaxation
        for _ in range(eff_iter):
            dots = torch.matmul(self._embeddings, z)
            attn = F.softmax(eff_beta * (dots - torch.max(dots)), dim=-1)
            u = torch.matmul(attn, self._embeddings)
            z = z + u
            norm = torch.norm(z, p=2, dim=-1, keepdim=True)
            norm = torch.where(norm < 1e-8, torch.ones_like(norm), norm)
            z = z / norm

        final_sims = torch.matmul(self._embeddings, z)
        k_val = min(top_k, self._embeddings.shape[0])
        sorted_scores, sorted_indices = torch.sort(final_sims, descending=True, stable=True)
        top_scores = sorted_scores[:k_val]
        top_indices = sorted_indices[:k_val]

        results = []
        for rank, (score, idx) in enumerate(zip(top_scores.tolist(), top_indices.tolist())):
            cid = self._ids[idx]
            txt = self._texts[idx] if idx < len(self._texts) else ""
            results.append(QueryResult(
                id=cid,
                score=float(score),
                rank=rank + 1,
                text=txt,
                metadata=self._metadata[idx]
            ))
        return results

    def delete(self, ids: List[str]) -> int:
        if not ids or self._embeddings is None:
            return 0
        ids_to_del = set(ids)
        keep_indices = [i for i, cid in enumerate(self._ids) if cid not in ids_to_del]
        n_del = len(self._ids) - len(keep_indices)
        if n_del == 0:
            return 0
        self._ids = [self._ids[i] for i in keep_indices]
        self._metadata = [self._metadata[i] for i in keep_indices]
        if self._texts:
            self._texts = [self._texts[i] for i in keep_indices]
        self._embeddings = self._embeddings[keep_indices]
        return n_del

    def size(self) -> int:
        return len(self._ids)

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "HopfieldResidualBackend",
            "size": self.size(),
            "dimension": self._embeddings.shape[1] if self._embeddings is not None else 0,
            "beta": self.beta,
            "n_iter": self.n_iter,
            "device": str(self.device)
        }
