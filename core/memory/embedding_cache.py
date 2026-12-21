"""
Persistent Embedding Cache.

Provides deterministic disk caching (.npy + .json) keyed by:
dataset + split + embedder + model_version.

Used across benchmark harness runs to avoid redundant embedding recomputation.
"""

import os
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Callable
import numpy as np


class EmbeddingCache:
    """
    Disk-backed embedding cache using NumPy (.npy) for vectors and JSON for ID/metadata.
    """

    def __init__(self, cache_dir: Optional[str] = None):
        if cache_dir is None:
            # Default to data/embedding_cache inside project root
            base_dir = Path(__file__).resolve().parent.parent.parent
            self.cache_dir = base_dir / "data" / "embedding_cache"
        else:
            self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def build_key(
        dataset: str,
        embedder: str,
        model_version: str = "1.0",
        split: Optional[str] = None,
        extra: Optional[str] = None
    ) -> str:
        """
        Builds a safe filename-compatible cache key.
        Format: {dataset}_{split}_{embedder_clean}_{model_version}
        """
        clean_dataset = str(dataset).replace("/", "_").replace("\\", "_").replace(" ", "_")
        clean_embedder = str(embedder).replace("/", "_").replace("\\", "_").replace(" ", "_")
        clean_version = str(model_version).replace("/", "_").replace(" ", "_")
        split_part = f"_{split}" if split else ""
        extra_part = f"_{extra}" if extra else ""
        return f"{clean_dataset}{split_part}_{clean_embedder}_{clean_version}{extra_part}"

    def get_paths(self, key: str) -> Tuple[Path, Path]:
        """Returns the .npy embedding path and .meta.json metadata path."""
        npy_path = self.cache_dir / f"{key}.npy"
        meta_path = self.cache_dir / f"{key}.meta.json"
        return npy_path, meta_path

    def exists(self, key: str) -> bool:
        """Checks whether both the embeddings .npy and metadata .json exist."""
        npy_path, meta_path = self.get_paths(key)
        return npy_path.is_file() and meta_path.is_file()

    def get(self, key: str) -> Optional[Tuple[np.ndarray, List[str], List[Dict[str, Any]]]]:
        """
        Loads cached embeddings and metadata if present.
        Returns: (embeddings (N, D), ids (N,), metadata (N,)) or None if not cached.
        """
        npy_path, meta_path = self.get_paths(key)
        if not (npy_path.is_file() and meta_path.is_file()):
            return None

        try:
            embeddings = np.load(str(npy_path))
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            ids = meta.get("ids", [])
            metadata_list = meta.get("metadata", [])
            return embeddings, ids, metadata_list
        except Exception:
            return None

    def put(
        self,
        key: str,
        embeddings: np.ndarray,
        ids: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
        extra_info: Optional[Dict[str, Any]] = None
    ) -> Tuple[Path, Path]:
        """
        Saves embeddings to .npy and associated IDs/metadata to .meta.json.
        """
        npy_path, meta_path = self.get_paths(key)

        # Convert to numpy float32 if needed
        if not isinstance(embeddings, np.ndarray):
            embeddings = np.asarray(embeddings, dtype=np.float32)
        elif embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)

        # Atomic write for .npy
        tmp_npy = npy_path.with_suffix(".tmp.npy")
        np.save(str(tmp_npy), embeddings)
        if npy_path.exists():
            npy_path.unlink()
        tmp_npy.rename(npy_path)

        # Metadata payload
        meta_payload = {
            "key": key,
            "count": int(embeddings.shape[0]),
            "dim": int(embeddings.shape[1]) if embeddings.ndim > 1 else 0,
            "ids": ids,
            "metadata": metadata or [{} for _ in ids],
            "extra_info": extra_info or {}
        }

        tmp_meta = meta_path.with_suffix(".tmp.json")
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta_payload, f, indent=2)
        if meta_path.exists():
            meta_path.unlink()
        tmp_meta.rename(meta_path)

        return npy_path, meta_path

    def get_or_compute(
        self,
        key: str,
        compute_fn: Callable[[], Tuple[np.ndarray, List[str], Optional[List[Dict[str, Any]]]]]
    ) -> Tuple[np.ndarray, List[str], List[Dict[str, Any]]]:
        """
        Returns cached embeddings or computes them using compute_fn, caches, and returns.
        """
        cached = self.get(key)
        if cached is not None:
            return cached

        embeddings, ids, metadata = compute_fn()
        self.put(key, embeddings, ids, metadata)
        return embeddings, ids, metadata or [{} for _ in ids]
