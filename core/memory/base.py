"""
Abstract MemoryBackend Interface.

Provides a unified, swappable interface across all retrieval layers:
FlatCosine, FaissHNSW, FaissIVF, BM25, Hopfield, HybridRRF, and Wrappers.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Union
import numpy as np
import torch


@dataclass
class QueryResult:
    """Represents a single ranked retrieved item."""
    id: str
    score: float
    rank: int = 1
    text: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class MemoryBackend(ABC):
    """
    Abstract Base Class for swappable memory and retrieval backends.
    """

    @abstractmethod
    def add(
        self,
        items: Union[List[str], np.ndarray, torch.Tensor],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """
        Ingests items (raw text documents or numerical embeddings) with optional metadata.
        Returns a list of assigned or extracted item IDs.
        """
        pass

    @abstractmethod
    def query(
        self,
        query: Union[str, np.ndarray, torch.Tensor],
        top_k: int = 5
    ) -> List[QueryResult]:
        """
        Executes retrieval for the query (raw text or dense vector) and returns top_k ranked results.
        """
        pass

    @abstractmethod
    def delete(self, ids: List[str]) -> int:
        """
        Deletes items with the specified IDs.
        Returns the number of deleted items.
        """
        pass

    @abstractmethod
    def size(self) -> int:
        """
        Returns the current number of stored items in memory.
        """
        pass

    @abstractmethod
    def stats(self) -> Dict[str, Any]:
        """
        Returns diagnostic statistics (backend name, capacity, dimension, etc.).
        """
        pass
