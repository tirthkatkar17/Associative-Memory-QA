"""
FAISS Vector Memory Backends: FaissHNSWBackend and FaissIVFBackend.

Provides approximate nearest neighbor search using FAISS (HNSW and IVF).
Faiss is an optional dependency; these classes gracefully check availability.
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
import torch

from core.memory.base import MemoryBackend, QueryResult

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    faiss = None
    FAISS_AVAILABLE = False


def is_faiss_available() -> bool:
    return FAISS_AVAILABLE


class FaissHNSWBackend(MemoryBackend):
    """
    HNSW (Hierarchical Navigable Small World) graph-based ANN search via FAISS.
    """

    def __init__(
        self,
        dimension: int = 384,
        m: int = 32,
        ef_construction: int = 64,
        ef_search: int = 32,
        metric: str = "cosine",
        embedder: Optional[Any] = None
    ):
        if not FAISS_AVAILABLE:
            raise ImportError(
                "FAISS is not installed. To use FaissHNSWBackend, install faiss-cpu or faiss-gpu:\n"
                "  pip install faiss-cpu"
            )

        self.dimension = dimension
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.metric = metric
        self.embedder = embedder

        # Use inner product metric over L2-normalized vectors for cosine similarity
        faiss_metric = faiss.METRIC_INNER_PRODUCT if metric == "cosine" else faiss.METRIC_L2
        self.index = faiss.IndexHNSWFlat(dimension, m, faiss_metric)
        self.index.hnsw.efConstruction = ef_construction
        self.index.hnsw.efSearch = ef_search

        self._ids: List[str] = []
        self._metadata: List[Dict[str, Any]] = []

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        if self.metric == "cosine":
            norms = np.linalg.norm(x, axis=-1, keepdims=True)
            norms = np.where(norms < 1e-8, 1.0, norms)
            return (x / norms).astype(np.float32)
        return x.astype(np.float32)

    def add(
        self,
        items: Union[List[str], np.ndarray, torch.Tensor],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        if isinstance(items, torch.Tensor):
            arr = items.detach().cpu().numpy()
        elif isinstance(items, np.ndarray):
            arr = items
        else:
            raise TypeError("FaissHNSWBackend requires numerical vector embeddings.")

        arr = self._normalize(arr)
        n_new = arr.shape[0]

        if metadata is None:
            metadata = [{} for _ in range(n_new)]

        assigned_ids = []
        curr_offset = len(self._ids)
        for i, m in enumerate(metadata):
            cid = str(m.get("id") or m.get("chunk_id") or f"doc_{curr_offset + i}")
            assigned_ids.append(cid)
            m_copy = dict(m)
            m_copy["id"] = cid
            self._metadata.append(m_copy)

        self._ids.extend(assigned_ids)
        self.index.add(arr)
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
                raise ValueError("FaissHNSWBackend requires vector embedding, not raw text.")

        if isinstance(query, torch.Tensor):
            q_arr = query.detach().cpu().numpy()
        else:
            q_arr = np.array(query)

        if q_arr.ndim == 1:
            q_arr = q_arr.reshape(1, -1)

        q_arr = self._normalize(q_arr)

        k = min(top_k, self.index.ntotal)
        if k == 0:
            return []

        distances, indices = self.index.search(q_arr, k)

        results = []
        for rank, (score_val, idx_val) in enumerate(zip(distances[0], indices[0]), start=1):
            if idx_val < 0 or idx_val >= len(self._ids):
                continue
            cid = self._ids[idx_val]
            meta = self._metadata[idx_val]
            results.append(QueryResult(
                id=cid,
                score=float(score_val),
                rank=rank,
                text=meta.get("text", ""),
                metadata=meta
            ))

        return results

    def delete(self, ids: List[str]) -> int:
        # FAISS HNSW does not support arbitrary ID deletion natively in Flat indices.
        # Rebuilding index from remaining vectors:
        raise NotImplementedError("Dynamic deletion on FaissHNSWFlat requires index rebuild.")

    def size(self) -> int:
        return self.index.ntotal

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "FaissHNSWBackend",
            "size": self.size(),
            "dimension": self.dimension,
            "m": self.m,
            "ef_search": self.ef_search
        }


class FaissIVFBackend(MemoryBackend):
    """
    Inverted File (IVF) vector index via FAISS for scalable clustered search.
    """

    def __init__(
        self,
        dimension: int = 384,
        nlist: int = 100,
        nprobe: int = 10,
        metric: str = "cosine",
        embedder: Optional[Any] = None
    ):
        if not FAISS_AVAILABLE:
            raise ImportError(
                "FAISS is not installed. To use FaissIVFBackend, install faiss-cpu or faiss-gpu:\n"
                "  pip install faiss-cpu"
            )

        self.dimension = dimension
        self.nlist = nlist
        self.nprobe = nprobe
        self.metric = metric
        self.embedder = embedder

        faiss_metric = faiss.METRIC_INNER_PRODUCT if metric == "cosine" else faiss.METRIC_L2
        self.quantizer = faiss.IndexFlatIP(dimension) if metric == "cosine" else faiss.IndexFlatL2(dimension)
        self.index = faiss.IndexIVFFlat(self.quantizer, dimension, nlist, faiss_metric)
        self.index.nprobe = nprobe

        self._ids: List[str] = []
        self._metadata: List[Dict[str, Any]] = []

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        if self.metric == "cosine":
            norms = np.linalg.norm(x, axis=-1, keepdims=True)
            norms = np.where(norms < 1e-8, 1.0, norms)
            return (x / norms).astype(np.float32)
        return x.astype(np.float32)

    def add(
        self,
        items: Union[List[str], np.ndarray, torch.Tensor],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        if isinstance(items, torch.Tensor):
            arr = items.detach().cpu().numpy()
        elif isinstance(items, np.ndarray):
            arr = items
        else:
            raise TypeError("FaissIVFBackend requires numerical vector embeddings.")

        arr = self._normalize(arr)
        n_new = arr.shape[0]

        if metadata is None:
            metadata = [{} for _ in range(n_new)]

        # Train quantizer if not yet trained
        if not self.index.is_trained:
            self.index.train(arr)

        assigned_ids = []
        curr_offset = len(self._ids)
        for i, m in enumerate(metadata):
            cid = str(m.get("id") or m.get("chunk_id") or f"doc_{curr_offset + i}")
            assigned_ids.append(cid)
            m_copy = dict(m)
            m_copy["id"] = cid
            self._metadata.append(m_copy)

        self._ids.extend(assigned_ids)
        self.index.add(arr)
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
                raise ValueError("FaissIVFBackend requires vector embedding, not raw text.")

        if isinstance(query, torch.Tensor):
            q_arr = query.detach().cpu().numpy()
        else:
            q_arr = np.array(query)

        if q_arr.ndim == 1:
            q_arr = q_arr.reshape(1, -1)

        q_arr = self._normalize(q_arr)

        k = min(top_k, self.index.ntotal)
        if k == 0 or not self.index.is_trained:
            return []

        distances, indices = self.index.search(q_arr, k)

        results = []
        for rank, (score_val, idx_val) in enumerate(zip(distances[0], indices[0]), start=1):
            if idx_val < 0 or idx_val >= len(self._ids):
                continue
            cid = self._ids[idx_val]
            meta = self._metadata[idx_val]
            results.append(QueryResult(
                id=cid,
                score=float(score_val),
                rank=rank,
                text=meta.get("text", ""),
                metadata=meta
            ))

        return results

    def delete(self, ids: List[str]) -> int:
        raise NotImplementedError("Dynamic deletion on FaissIVFFlat requires index rebuild.")

    def size(self) -> int:
        return self.index.ntotal

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "FaissIVFBackend",
            "size": self.size(),
            "dimension": self.dimension,
            "nlist": self.nlist,
            "nprobe": self.nprobe,
            "is_trained": self.index.is_trained
        }
