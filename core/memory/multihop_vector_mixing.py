"""
Multi-Hop Vector Mixing Backend.

Encapsulates vector-space query mixing and state formation:
- Method D: Designed Multi-Hop Hopfield (vector mixing z = norm(q + w*x_p1) with max-cosine fusion).
- Method D': Designed Multi-Hop Hopfield (vector mixing with RRF k=60 fusion).
- Method D Ablation: Rocchio k=1 + masking (pure cosine query mixing; mathematically identical to D).
- Method H: Oracle hop-1 for vector mixing (max-cosine, prepending h1 at rank 1).
- Method H': Oracle hop-1 inside RRF k=60 pipeline.
"""

from typing import List, Dict, Any, Optional, Union, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from core.memory.base import MemoryBackend, QueryResult


class MultiHopVectorMixingBackend(MemoryBackend):
    """
    Method D / D' / D-Ablation / H / H': Vector-space iterative query mixing backend.
    """

    def __init__(
        self,
        w: float = 4.0,
        fusion: str = "max_cosine",  # "max_cosine" or "rrf"
        rrf_k: float = 60.0,
        device: str = "cpu",
        embedder: Optional[Any] = None
    ):
        self.w = w
        self.fusion = fusion.lower().strip()
        self.rrf_k = rrf_k
        self.device = torch.device(device if torch.cuda.is_available() and "cuda" in device else "cpu")
        self.embedder = embedder

        self._embeddings: Optional[torch.Tensor] = None  # (N, d)
        self._ids: List[str] = []
        self._id_to_idx: Dict[str, int] = {}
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
                raise ValueError("MultiHopVectorMixingBackend requires an embedder to ingest raw text.")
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
            self._id_to_idx[cid] = curr_offset + i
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
        w: Optional[float] = None,
        fusion: Optional[str] = None,
        oracle_hop1_id: Optional[str] = None
    ) -> List[QueryResult]:
        if self._embeddings is None or self._embeddings.shape[0] == 0:
            return []

        eff_w = self.w if w is None else w
        eff_fusion = self.fusion if fusion is None else fusion.lower().strip()

        if isinstance(query, str):
            if self.embedder is None:
                raise ValueError("Cannot query with string text without an embedder.")
            q_emb = self.embedder.encode([query], normalize_embeddings=True)[0]
            q_t = self._ensure_tensor(q_emb)
        else:
            q_t = self._ensure_tensor(query)

        if q_t.dim() > 1:
            q_t = q_t[0]

        # Step 1: Initial retrieval
        sims1 = torch.matmul(self._embeddings, q_t)

        if oracle_hop1_id is not None and oracle_hop1_id in self._id_to_idx:
            p1_idx = self._id_to_idx[oracle_hop1_id]
            is_oracle = True
        else:
            sorted_step1_indices = torch.sort(sims1, descending=True, stable=True).indices
            p1_idx = int(sorted_step1_indices[0].item())
            is_oracle = False

        p1_score = float(sims1[p1_idx].item())

        # Step 2: Linear vector state mixing z = norm(q + w * e(p1))
        z = q_t + eff_w * self._embeddings[p1_idx]
        norm = torch.norm(z, p=2, dim=-1, keepdim=True)
        norm = torch.where(norm < 1e-8, torch.ones_like(norm), norm)
        z = z / norm

        # Step 2 candidate scoring with p1 masked
        sims2 = torch.matmul(self._embeddings, z)
        sims2_masked = sims2.clone()
        sims2_masked[p1_idx] = -1e9

        N = self._embeddings.shape[0]
        k_val = min(top_k, N)

        if eff_fusion == "max_cosine":
            if is_oracle:
                # Prepend oracle hop-1 as rank 1, then top k-1 from step 2
                step2_order = torch.sort(sims2_masked, descending=True, stable=True).indices[:min(top_k, N)].cpu().tolist()
                ranked_indices = [p1_idx] + [idx for idx in step2_order if idx != p1_idx]
                ranked_indices = ranked_indices[:k_val]
                combined_scores = {idx: (p1_score if idx == p1_idx else float(sims2_masked[idx].item())) for idx in ranked_indices}
            else:
                combined_scores_tensor = torch.maximum(sims1, sims2_masked)
                combined_scores_tensor[p1_idx] = p1_score
                sorted_scores, sorted_indices = torch.sort(combined_scores_tensor, descending=True, stable=True)
                top_scores = sorted_scores[:k_val]
                top_indices = sorted_indices[:k_val]
                ranked_indices = top_indices.cpu().tolist()
                combined_scores = {idx: float(combined_scores_tensor[idx].item()) for idx in ranked_indices}
        elif eff_fusion == "rrf":
            # Reciprocal rank fusion between step 1 and step 2
            if is_oracle:
                order1 = [idx for idx in torch.sort(sims1, descending=True, stable=True).indices[:min(top_k + 1, N)].cpu().tolist() if idx != p1_idx]
                top_s1 = [p1_idx] + order1[:k_val - 1]
            else:
                top_s1 = torch.sort(sims1, descending=True, stable=True).indices[:k_val].cpu().tolist()

            top_s2 = torch.sort(sims2_masked, descending=True, stable=True).indices[:k_val].cpu().tolist()

            rrf_scores: Dict[int, float] = {}
            for rank, idx in enumerate(top_s1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank + 1)
            for rank, idx in enumerate(top_s2):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank + 1)

            ranked_indices = sorted(rrf_scores.keys(), key=lambda x: (-rrf_scores[x], x))[:k_val]
            combined_scores = rrf_scores
        else:
            raise ValueError(f"Unknown fusion mode: {eff_fusion}")

        results = []
        for rank, idx in enumerate(ranked_indices):
            cid = self._ids[idx]
            txt = self._texts[idx] if idx < len(self._texts) else ""
            results.append(QueryResult(
                id=cid,
                score=combined_scores.get(idx, 0.0),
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
        self._id_to_idx = {cid: i for i, cid in enumerate(self._ids)}
        self._metadata = [self._metadata[i] for i in keep_indices]
        if self._texts:
            self._texts = [self._texts[i] for i in keep_indices]
        self._embeddings = self._embeddings[keep_indices]
        return n_del

    def size(self) -> int:
        return len(self._ids)

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "MultiHopVectorMixingBackend",
            "size": self.size(),
            "dimension": self._embeddings.shape[1] if self._embeddings is not None else 0,
            "w": self.w,
            "fusion": self.fusion,
            "rrf_k": self.rrf_k,
            "device": str(self.device)
        }
