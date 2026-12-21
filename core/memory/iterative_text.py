"""
Iterative Text Re-Embedding Backend.

Encapsulates:
- Method E: Iterative Text Baseline with max-cosine fusion (dense first stage, concatenate question + p1 text, re-embed, max-fusion).
- Method E': Iterative Text Baseline with RRF k=60 fusion.
- Baseline G2->E: Hybrid dense+BM25 first stage picks p1, then iterative text step 2 (RRF or max-fusion).
- Baseline E-oracle: Iterative text with the TRUE gold hop-1 passage (oracle baseline for fair comparison with H').
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
import torch
import torch.nn.functional as F

from core.memory.base import MemoryBackend, QueryResult
from core.memory.bm25_backend import BM25Backend


class IterativeTextBackend(MemoryBackend):
    """
    Method E / E' / G2->E / E-Oracle: Iterative Text Re-Embedding Backend.
    """

    def __init__(
        self,
        embedder: Any,
        first_stage: str = "dense",  # "dense", "hybrid" (G2->E), or "oracle"
        fusion: str = "max_cosine",  # "max_cosine" or "rrf"
        rrf_k: float = 60.0,
        device: str = "cpu"
    ):
        self.embedder = embedder
        self.first_stage = first_stage.lower().strip()
        self.fusion = fusion.lower().strip()
        self.rrf_k = rrf_k
        self.device = torch.device(device if torch.cuda.is_available() and "cuda" in device else "cpu")

        self._embeddings: Optional[torch.Tensor] = None  # (N, d)
        self._ids: List[str] = []
        self._id_to_idx: Dict[str, int] = {}
        self._texts: List[str] = []
        self._metadata: List[Dict[str, Any]] = []

        self._bm25: Optional[BM25Backend] = None
        if self.first_stage == "hybrid":
            self._bm25 = BM25Backend()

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
        metadata: Optional[List[Dict[str, Any]]] = None,
        texts: Optional[List[str]] = None
    ) -> List[str]:
        if isinstance(items, list) and len(items) > 0 and isinstance(items[0], str):
            corpus_texts = items
            t = self.embedder.encode(corpus_texts, normalize_embeddings=True)
            t = self._ensure_tensor(t)
        else:
            t = self._ensure_tensor(items)
            if texts is not None:
                corpus_texts = texts
            elif metadata is not None and all("text" in m for m in metadata):
                corpus_texts = [m["text"] for m in metadata]
            else:
                raise ValueError("IterativeTextBackend requires passage texts for step-2 concatenation.")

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
            m_copy["text"] = corpus_texts[i]
            self._metadata.append(m_copy)
            self._id_to_idx[cid] = curr_offset + i
            self._texts.append(corpus_texts[i])

        self._ids.extend(assigned_ids)
        if self._embeddings is None:
            self._embeddings = t
        else:
            self._embeddings = torch.cat([self._embeddings, t], dim=0)

        # Update BM25 if hybrid first stage is used
        if self._bm25 is not None:
            self._bm25.add(corpus_texts, metadata=self._metadata[-n_new:])

        return assigned_ids

    def query(
        self,
        query: Union[str, Dict[str, Any]],
        top_k: int = 10,
        first_stage: Optional[str] = None,
        fusion: Optional[str] = None,
        oracle_hop1_id: Optional[str] = None
    ) -> List[QueryResult]:
        if self._embeddings is None or self._embeddings.shape[0] == 0:
            return []

        eff_stage = self.first_stage if first_stage is None else first_stage.lower().strip()
        eff_fusion = self.fusion if fusion is None else fusion.lower().strip()

        if isinstance(query, dict):
            q_text = str(query.get("question") or query.get("text") or "")
            q_emb = query.get("emb")
            if q_emb is None and q_text:
                q_emb = self.embedder.encode([q_text], normalize_embeddings=True)[0]
        elif isinstance(query, str):
            q_text = query
            q_emb = self.embedder.encode([q_text], normalize_embeddings=True)[0]
        else:
            raise TypeError("IterativeTextBackend requires query to be str or dict with 'question' text.")

        q_t = self._ensure_tensor(q_emb)
        if q_t.dim() > 1:
            q_t = q_t[0]

        N = self._embeddings.shape[0]
        k_val = min(top_k, N)

        # Step 1: Initial retrieval
        sims1 = torch.matmul(self._embeddings, q_t)
        dense_order = torch.sort(sims1, descending=True, stable=True).indices[:k_val].cpu().tolist()

        is_oracle = False
        if oracle_hop1_id is not None and oracle_hop1_id in self._id_to_idx:
            p1_idx = self._id_to_idx[oracle_hop1_id]
            is_oracle = True
        elif eff_stage == "hybrid" and self._bm25 is not None:
            # Hybrid RRF first stage (G2)
            dense_all_order = torch.sort(sims1, descending=True, stable=True).indices.cpu().tolist()
            dense_ranks = {idx: rank + 1 for rank, idx in enumerate(dense_all_order)}

            sparse_scores = self._bm25.bm25.get_scores(q_text.lower().split())
            sparse_all_order = np.argsort(-np.array(sparse_scores), kind="stable").tolist()
            sparse_ranks = {idx: rank + 1 for rank, idx in enumerate(sparse_all_order)}

            rrf_s1: Dict[int, float] = {}
            for idx in range(N):
                rrf_s1[idx] = (1.0 / (self.rrf_k + dense_ranks[idx])) + (1.0 / (self.rrf_k + sparse_ranks[idx]))

            hybrid_order = sorted(rrf_s1.keys(), key=lambda x: (-rrf_s1[x], x))
            p1_idx = hybrid_order[0]
            top_s1 = hybrid_order[:k_val]
        else:
            p1_idx = dense_order[0]
            top_s1 = dense_order

        p1_score = float(sims1[p1_idx].item())

        # Step 2: Form augmented text: [question; text(p1)]
        p1_text = self._texts[p1_idx]
        combined_text = f"{q_text}\n{p1_text}"

        q2_emb = self.embedder.encode([combined_text], normalize_embeddings=True)[0]
        q2_t = self._ensure_tensor(q2_emb)
        if q2_t.dim() > 1:
            q2_t = q2_t[0]

        # Step 2 dense cosine retrieval with p1 masked
        sims2 = torch.matmul(self._embeddings, q2_t)
        sims2_masked = sims2.clone()
        sims2_masked[p1_idx] = -1e9

        top_s2 = torch.sort(sims2_masked, descending=True, stable=True).indices[:k_val].cpu().tolist()

        if eff_fusion == "max_cosine":
            if is_oracle:
                # Oracle max-cosine prepends oracle hop-1 as rank 1
                ranked_indices = [p1_idx] + [idx for idx in top_s2 if idx != p1_idx]
                ranked_indices = ranked_indices[:k_val]
                combined_scores = {idx: (p1_score if idx == p1_idx else float(sims2_masked[idx].item())) for idx in ranked_indices}
            else:
                combined_scores_tensor = torch.maximum(sims1, sims2_masked)
                combined_scores_tensor[p1_idx] = p1_score
                sorted_comb_scores, sorted_comb_indices = torch.sort(combined_scores_tensor, descending=True, stable=True)
                top_scores = sorted_comb_scores[:k_val]
                top_indices = sorted_comb_indices[:k_val]
                ranked_indices = top_indices.cpu().tolist()
                combined_scores = {idx: float(combined_scores_tensor[idx].item()) for idx in ranked_indices}
        elif eff_fusion == "rrf":
            if is_oracle:
                order1 = [idx for idx in dense_order if idx != p1_idx]
                step1_list = [p1_idx] + order1[:k_val - 1]
            else:
                step1_list = top_s1

            rrf_scores: Dict[int, float] = {}
            for rank, idx in enumerate(step1_list):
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
            txt = self._texts[idx]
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
        self._texts = [self._texts[i] for i in keep_indices]
        self._embeddings = self._embeddings[keep_indices]
        if self._bm25 is not None:
            self._bm25 = BM25Backend()
            self._bm25.add(self._texts, metadata=self._metadata)
        return n_del

    def size(self) -> int:
        return len(self._ids)

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "IterativeTextBackend",
            "size": self.size(),
            "dimension": self._embeddings.shape[1] if self._embeddings is not None else 0,
            "first_stage": self.first_stage,
            "fusion": self.fusion,
            "rrf_k": self.rrf_k,
            "device": str(self.device)
        }
