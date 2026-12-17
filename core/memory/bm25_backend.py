"""
BM25 Sparse Retrieval Memory Backend.

Implements lexical keyword search using BM25Okapi.
"""

from typing import List, Dict, Any, Optional, Union
import re
import numpy as np
import torch
from rank_bm25 import BM25Okapi

from core.memory.base import MemoryBackend, QueryResult


def regex_tokenizer(text: str) -> List[str]:
    """Lowercase alphanumeric regex word tokenizer."""
    return re.findall(r'\w+', text.lower())


def whitespace_tokenizer(text: str) -> List[str]:
    """Lowercase whitespace-split tokenizer."""
    return text.lower().split()


def resolve_tokenizer(tokenizer: Optional[Union[str, callable]]) -> tuple:
    """
    Resolves tokenizer from string ('regex' or 'whitespace') or custom callable.
    Returns (tokenizer_func, tokenizer_name).
    """
    if tokenizer is None or tokenizer == "regex":
        return regex_tokenizer, "regex"
    elif tokenizer == "whitespace":
        return whitespace_tokenizer, "whitespace"
    elif callable(tokenizer):
        return tokenizer, getattr(tokenizer, "__name__", "custom")
    else:
        raise ValueError(f"Unknown tokenizer '{tokenizer}'. Expected 'regex', 'whitespace', or callable.")


class BM25Backend(MemoryBackend):
    """
    Lexical BM25 retrieval backend using Rank-BM25.
    """

    def __init__(
        self,
        tokenizer: Optional[Union[str, callable]] = "regex",
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25
    ):
        self.tokenizer, self.tokenizer_name = resolve_tokenizer(tokenizer)
        self.k1 = float(k1)
        self.b = float(b)
        self.epsilon = float(epsilon)
        self._corpus_texts: List[str] = []
        self._tokenized_corpus: List[List[str]] = []
        self._ids: List[str] = []
        self._metadata: List[Dict[str, Any]] = []
        self._bm25: Optional[BM25Okapi] = None

    def add(
        self,
        items: Union[List[str], np.ndarray, torch.Tensor],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        if isinstance(items, (np.ndarray, torch.Tensor)):
            # If embeddings passed, try to extract text from metadata
            if metadata is None:
                raise ValueError("BM25Backend received embeddings without metadata containing 'text'.")
            texts = [str(m.get("text", "")) for m in metadata]
        elif isinstance(items, list):
            texts = [str(x) for x in items]
        else:
            raise TypeError(f"Unsupported items type for BM25Backend: {type(items)}")

        n_new = len(texts)
        if metadata is None:
            metadata = [{} for _ in range(n_new)]
        elif len(metadata) != n_new:
            raise ValueError(f"Metadata length ({len(metadata)}) does not match text count ({n_new})")

        assigned_ids = []
        curr_offset = len(self._ids)
        for i, (text, m) in enumerate(zip(texts, metadata)):
            cid = str(m.get("id") or m.get("chunk_id") or f"doc_{curr_offset + i}")
            assigned_ids.append(cid)
            m_copy = dict(m)
            m_copy["id"] = cid
            m_copy["text"] = text
            self._metadata.append(m_copy)
            self._corpus_texts.append(text)
            self._tokenized_corpus.append(self.tokenizer(text))

        self._ids.extend(assigned_ids)

        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b, epsilon=self.epsilon)

        return assigned_ids

    def query(
        self,
        query: Union[str, np.ndarray, torch.Tensor],
        top_k: int = 5,
        query_text: Optional[str] = None,
        **kwargs
    ) -> List[QueryResult]:
        if not isinstance(query, str):
            if query_text is not None and isinstance(query_text, str):
                query = query_text
            else:
                raise ValueError("BM25Backend expects a text query string, not an embedding.")

        if self._bm25 is None or len(self._ids) == 0:
            return []

        tokens = self.tokenizer(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)  # (N,)
        k = min(top_k, len(self._ids))
        top_indices = np.argsort(-scores, kind="stable")[:k]

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            score_val = float(scores[idx])
            results.append(QueryResult(
                id=self._ids[idx],
                score=score_val,
                rank=rank,
                text=self._corpus_texts[idx],
                metadata=self._metadata[idx]
            ))

        return results

    def delete(self, ids: List[str]) -> int:
        if not ids or len(self._ids) == 0:
            return 0

        ids_to_del = set(ids)
        keep_indices = [i for i, cid in enumerate(self._ids) if cid not in ids_to_del]
        deleted_count = len(self._ids) - len(keep_indices)

        if deleted_count == 0:
            return 0

        self._ids = [self._ids[i] for i in keep_indices]
        self._corpus_texts = [self._corpus_texts[i] for i in keep_indices]
        self._tokenized_corpus = [self._tokenized_corpus[i] for i in keep_indices]
        self._metadata = [self._metadata[i] for i in keep_indices]

        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b, epsilon=self.epsilon)
        else:
            self._bm25 = None

        return deleted_count

    def size(self) -> int:
        return len(self._ids)

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "BM25Backend",
            "size": self.size(),
            "tokenizer": self.tokenizer_name,
            "k1": self.k1,
            "b": self.b,
            "epsilon": self.epsilon,
            "indexed_tokens": sum(len(doc) for doc in self._tokenized_corpus)
        }
