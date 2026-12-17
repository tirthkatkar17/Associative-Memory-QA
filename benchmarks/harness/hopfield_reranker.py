"""
Hopfield-as-Reranker over First-Stage Candidates (e.g., HNSW top-100).

Addresses the O(N) scaling limitation of global continuous Hopfield networks:
1. Fast sub-millisecond graph candidate filtering (HNSW) from N documents to top-K candidates (e.g., K = 100).
2. Iterative continuous Modern Hopfield attractor dynamics over the local K candidates.
3. Reranks candidates by converged Hopfield attention weights.
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
import torch
import torch.nn.functional as F

from core.memory.base import MemoryBackend, QueryResult


class HopfieldReranker(MemoryBackend):
    """
    Reranks first-stage candidate documents using Modern Hopfield attractor dynamics.
    """

    def __init__(
        self,
        candidate_retriever: MemoryBackend,
        beta: float = 8.0,
        n_iter: int = 3,
        candidate_pool_size: int = 100,
        update_rule: str = "residual",
        residual_weight: float = 1.0,
        momentum_alpha: float = 0.7,
        device: str = "cpu"
    ):
        self.candidate_retriever = candidate_retriever
        self.beta = beta
        self.n_iter = max(1, n_iter)
        self.candidate_pool_size = candidate_pool_size
        self.update_rule = update_rule.lower().strip()
        self.residual_weight = residual_weight
        self.momentum_alpha = momentum_alpha
        self.device = torch.device(device if torch.cuda.is_available() and "cuda" in device else "cpu")

        # Stored corpus embeddings lookup
        self._doc_embeddings: Dict[str, np.ndarray] = {}
        self._doc_metadata: Dict[str, Dict[str, Any]] = {}

    def delete(self, ids: List[str]) -> int:
        for cid in ids:
            self._doc_embeddings.pop(cid, None)
            self._doc_metadata.pop(cid, None)
        return self.candidate_retriever.delete(ids)

    def size(self) -> int:
        return self.candidate_retriever.size()

    def stats(self) -> Dict[str, Any]:
        s = self.candidate_retriever.stats()
        s["reranker"] = "HopfieldReranker"
        s["beta"] = self.beta
        s["n_iter"] = self.n_iter
        return s

    def add(
        self,
        items: Union[List[str], np.ndarray, torch.Tensor],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        # Delegate storage to candidate retriever
        assigned_ids = self.candidate_retriever.add(items, metadata)

        # Retain normalized vector lookup for candidates
        if isinstance(items, np.ndarray):
            embs = items
        elif isinstance(items, torch.Tensor):
            embs = items.cpu().numpy()
        else:
            raise ValueError("HopfieldReranker requires vector embeddings in add().")

        norms = np.linalg.norm(embs, axis=-1, keepdims=True)
        norms = np.where(norms < 1e-8, 1.0, norms)
        embs_norm = embs / norms

        for cid, vec, meta in zip(assigned_ids, embs_norm, metadata or [{}] * len(assigned_ids)):
            self._doc_embeddings[cid] = vec
            self._doc_metadata[cid] = dict(meta)

        return assigned_ids

    def query(
        self,
        query: Union[str, np.ndarray, torch.Tensor],
        top_k: int = 10,
        query_embedding: Optional[Union[np.ndarray, torch.Tensor]] = None,
        **kwargs
    ) -> List[QueryResult]:
        # 1. First-stage candidate retrieval
        first_stage_results = self.candidate_retriever.query(
            query=query,
            top_k=self.candidate_pool_size,
            query_embedding=query_embedding,
            **kwargs
        )

        if not first_stage_results:
            return []

        # 2. Extract candidate vectors
        cand_ids = [r.id for r in first_stage_results if r.id in self._doc_embeddings]
        if not cand_ids:
            return first_stage_results[:top_k]

        cand_vecs = np.array([self._doc_embeddings[cid] for cid in cand_ids], dtype=np.float32)
        cand_tensor = torch.from_numpy(cand_vecs).to(self.device)  # (K, d)

        # 3. Query tensor setup
        if query_embedding is not None:
            q_vec = query_embedding
        elif isinstance(query, (np.ndarray, torch.Tensor)):
            q_vec = query
        else:
            raise ValueError("HopfieldReranker requires query_embedding.")

        if isinstance(q_vec, np.ndarray):
            q_t = torch.from_numpy(q_vec).float()
        else:
            q_t = q_vec.float()

        if q_t.ndim == 1:
            q_t = q_t.unsqueeze(0)
        q_t = q_t.to(self.device)
        state = F.normalize(q_t, p=2, dim=-1)

        # 4. Modern Hopfield iterative dynamics on candidates
        for step in range(self.n_iter):
            projections = torch.matmul(cand_tensor, state.t()).squeeze(-1)  # (K,)
            scaled = self.beta * projections
            attn = F.softmax(scaled - torch.max(scaled), dim=-1)  # (K,)

            if step < self.n_iter - 1:
                readout = torch.matmul(attn.unsqueeze(0), cand_tensor)  # (1, d)
                if self.update_rule in ("residual", "legacy_residual"):
                    state = state + self.residual_weight * readout
                    state = F.normalize(state, p=2, dim=-1)
                elif self.update_rule in ("momentum", "legacy_momentum"):
                    state = (1.0 - self.momentum_alpha) * state + self.momentum_alpha * readout
                    state = F.normalize(state, p=2, dim=-1)

        # Final ranking by Hopfield attention weights
        k = min(top_k, len(cand_ids))
        top_attn_vals, top_indices = torch.topk(attn, k=k)

        reranked_results = []
        for rank_idx, (attn_val, idx_val) in enumerate(zip(top_attn_vals.cpu().tolist(), top_indices.cpu().tolist()), start=1):
            cid = cand_ids[idx_val]
            meta = dict(self._doc_metadata.get(cid, {}))
            meta["hopfield_attention"] = float(attn_val)
            meta["first_stage_rank"] = idx_val + 1

            reranked_results.append(QueryResult(
                id=cid,
                text=meta.get("text", ""),
                score=float(attn_val),
                rank=rank_idx,
                metadata=meta
            ))

        return reranked_results
