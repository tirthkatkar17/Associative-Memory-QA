"""
Deterministic Offline Hashing Embedder.

Provides a standalone, offline feature-hashing embedder requiring zero network access
or pretrained neural model weights. Maps arbitrary text tokens and subwords into
a fixed-dimensional L2-normalized vector via Murmur/MD5 hashing.
"""

from typing import List, Union, Optional
import hashlib
import re
import numpy as np
import torch


class HashingEmbedder:
    """
    Deterministic pseudo-random hashing embedder for offline self-test and verification.
    """

    def __init__(self, dim: int = 64, seed: int = 42):
        self.dim = dim
        self.seed = seed

    def _hash_token(self, token: str) -> tuple[int, float]:
        h = int(hashlib.md5(f"{self.seed}_{token}".encode("utf-8")).hexdigest(), 16)
        idx = h % self.dim
        sign = 1.0 if ((h >> 31) & 1) == 0 else -1.0
        return idx, sign

    def encode(
        self,
        texts: Union[str, List[str]],
        normalize_embeddings: bool = True,
        **kwargs
    ) -> np.ndarray:
        single = isinstance(texts, str)
        if single:
            texts = [texts]

        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            clean_text = str(text).lower()
            tokens = re.findall(r"\b\w+\b", clean_text)
            if not tokens:
                vecs[i, 0] = 1.0
                continue

            for tok in tokens:
                idx, sign = self._hash_token(tok)
                vecs[i, idx] += sign
                # Subword trigrams
                for j in range(len(tok) - 2):
                    t_idx, t_sign = self._hash_token(tok[j:j+3])
                    vecs[i, t_idx] += 0.5 * t_sign

            if normalize_embeddings:
                norm = np.linalg.norm(vecs[i])
                if norm > 1e-8:
                    vecs[i] /= norm
                else:
                    vecs[i, 0] = 1.0

        return vecs[0] if single else vecs
