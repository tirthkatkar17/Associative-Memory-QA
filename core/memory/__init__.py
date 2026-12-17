"""
Core Memory Package: Swappable Memory Interfaces and Backends.
"""

from core.memory.base import MemoryBackend, QueryResult
from core.memory.flat_cosine import FlatCosineBackend
from core.memory.bm25_backend import BM25Backend
from core.memory.hopfield_backend import HopfieldBackend
from core.memory.hopfield_residual import HopfieldResidualBackend
from core.memory.multihop_vector_mixing import MultiHopVectorMixingBackend
from core.memory.iterative_text import IterativeTextBackend
from core.memory.hopfield_v2 import HopfieldV2Backend
from core.memory.hashing_embedder import HashingEmbedder
from core.memory.hybrid_rrf import HybridRRFBackend
from core.memory.reranker import RerankerWrapper
from core.memory.lexical_boost import LexicalBoostWrapper, extract_salient_entities
from core.memory.faiss_backend import FaissHNSWBackend, FaissIVFBackend, is_faiss_available
from core.memory.embedding_cache import EmbeddingCache

__all__ = [
    "MemoryBackend",
    "QueryResult",
    "FlatCosineBackend",
    "BM25Backend",
    "HopfieldBackend",
    "HopfieldResidualBackend",
    "MultiHopVectorMixingBackend",
    "IterativeTextBackend",
    "HopfieldV2Backend",
    "HashingEmbedder",
    "HybridRRFBackend",
    "RerankerWrapper",
    "LexicalBoostWrapper",
    "extract_salient_entities",
    "FaissHNSWBackend",
    "FaissIVFBackend",
    "is_faiss_available",
    "EmbeddingCache",
]
