"""
HopfieldV2Backend: Multi-Vector Modern Hopfield Memory Backend with Revised Score Formulation.

The Revised Score:
    score(d | q) = (1 / beta) * log SUM_{p in P(d)} exp( beta * cos(Wq, Wp) )
                 + eta * cos(Wq, W t_d)
                 + gamma * bm25_norm(d | q)

Key Components:
1. P(d): Multi-vector set containing sentence/window vectors of passage d plus full-passage vector.
2. t_d: Title vector of passage d.
3. bm25_norm(d | q): Per-query normalized lexical score (min-max or z-score).
4. W: Corpus-only fitted linear transform (PCA-removal, ZCA-whitening, or identity).
5. Hubness penalty: score'(d) = 2 * score(d) - r_d.
6. Two-step retrieval: z' = normalize(q + w * x_p1) with p1 masked, fused via RRF (k=60) or max-cosine.
7. MMR diversity re-ranking (lambda in {0.5, 0.7, 0.9}).
"""

from typing import List, Dict, Any, Optional, Union, Tuple
import time
import re
import numpy as np
import torch
import torch.nn.functional as F
from rank_bm25 import BM25Okapi

from core.memory.base import MemoryBackend, QueryResult


def default_tokenizer(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric words."""
    return [w for w in re.findall(r'\b\w+\b', text.lower()) if len(w) > 0]


def sparsemax(z: torch.Tensor) -> torch.Tensor:
    """
    Exact Sparsemax activation (Martins & Astudillo, ICML 2016).
    Projects vector z onto probability simplex Delta^{K-1}.
    """
    if z.dim() == 1:
        z_sorted, _ = torch.sort(z, descending=True)
        k = torch.arange(1, len(z) + 1, dtype=z.dtype, device=z.device)
        z_cumsum = torch.cumsum(z_sorted, dim=-1)
        condition = 1 + k * z_sorted > z_cumsum
        k_indices = k[condition]
        if len(k_indices) == 0:
            k_max = torch.tensor(1, device=z.device)
        else:
            k_max = torch.max(k_indices)
        tau = (z_cumsum[int(k_max.item()) - 1] - 1.0) / k_max
        return torch.clamp(z - tau, min=0.0)
    else:
        # Batched 2D sparsemax
        z_sorted, _ = torch.sort(z, descending=True, dim=-1)
        k = torch.arange(1, z.size(-1) + 1, dtype=z.dtype, device=z.device).expand_as(z)
        z_cumsum = torch.cumsum(z_sorted, dim=-1)
        condition = (1 + k * z_sorted > z_cumsum).to(z.dtype)
        k_max = torch.sum(condition, dim=-1, keepdim=True)
        k_max = torch.clamp(k_max, min=1.0)
        tau = (torch.gather(z_cumsum, -1, (k_max - 1).long()) - 1.0) / k_max
        return torch.clamp(z - tau, min=0.0)


class HopfieldV2Backend(MemoryBackend):
    """
    Modern Hopfield V2 Memory Backend with multi-vector pooling, title prior,
    lexical logits, corpus-only transforms, and optional two-step iterative vector mixing.
    """

    def __init__(
        self,
        beta: float = 30.0,
        eta: float = 0.0,
        gamma: float = 0.0,
        bm25_norm_method: str = "minmax",
        pooling: str = "lse",              # "lse", "max", "mean"
        length_normalized: bool = False,   # If True, computes log-MEAN-exp: (1/beta)*log((1/m)*sum(exp(beta*s)))
        lse_mode: str = "raw",             # "raw" or "log_mean_exp" / "normalized"
        activation: str = "identity",       # "identity", "softmax", "sparsemax"
        transform: Optional[str] = None,   # None, "pca", "zca", "hubness"
        pca_k: int = 3,
        zca_shrinkage: float = 0.1,
        hubness_k: int = 5,
        window_size: Optional[int] = None, # None (individual sentences) or int (e.g. 3)
        window_stride: int = 1,
        two_step: bool = False,
        w: float = 4.0,
        step2_fusion: str = "rrf",          # "rrf" or "max_cosine"
        rrf_k: float = 60.0,
        mmr_lambda: Optional[float] = None, # None or float in [0.0, 1.0]
        embedder: Optional[Any] = None,
        device: str = "cpu"
    ):
        self.beta = float(beta)
        self.eta = float(eta)
        self.gamma = float(gamma)
        self.bm25_norm_method = bm25_norm_method.lower().strip()
        self.pooling = pooling.lower().strip()
        self.length_normalized = bool(length_normalized)
        self.lse_mode = lse_mode.lower().strip()
        self.activation = activation.lower().strip()
        self.transform = transform.lower().strip() if transform else None
        self.pca_k = int(pca_k)
        self.zca_shrinkage = float(zca_shrinkage)
        self.hubness_k = int(hubness_k)
        self.window_size = window_size
        self.window_stride = int(window_stride)
        self.two_step = bool(two_step)
        self.w = float(w)
        self.step2_fusion = step2_fusion.lower().strip()
        self.rrf_k = float(rrf_k)
        self.mmr_lambda = float(mmr_lambda) if mmr_lambda is not None else None
        self.embedder = embedder
        self.device = torch.device(device if torch.cuda.is_available() and "cuda" in device else "cpu")

        # Storage
        self._ids: List[str] = []
        self._id_to_idx: Dict[str, int] = {}
        self._metadata: List[Dict[str, Any]] = []
        self._corpus_texts: List[str] = []

        # Tensors
        self._passage_embeddings: Optional[torch.Tensor] = None   # (N, d)
        self._title_embeddings: Optional[torch.Tensor] = None     # (N, d)
        self._has_titles: bool = False

        # Multi-vector representations: all_p (M, d) and mapping to doc_idx (M,)
        self._multi_vectors: Optional[torch.Tensor] = None       # (M, d)
        self._doc_indices: Optional[torch.Tensor] = None         # (M,)
        self._doc_vector_counts: Optional[torch.Tensor] = None   # (N,)

        # BM25 Index
        self._bm25: Optional[BM25Okapi] = None
        self.tokenizer = default_tokenizer

        # Corpus-only transform parameters
        self._corpus_mean: Optional[torch.Tensor] = None         # (d,)
        self._pca_components: Optional[torch.Tensor] = None      # (k, d)
        self._zca_matrix: Optional[torch.Tensor] = None          # (d, d)
        self._hubness_rd: Optional[torch.Tensor] = None          # (N,)

        # Diagnostics
        self._build_time_sec: float = 0.0
        self._total_vectors: int = 0
        self._index_bytes: int = 0

    def _ensure_tensor(self, x: Union[np.ndarray, torch.Tensor], normalize: bool = True) -> torch.Tensor:
        if isinstance(x, np.ndarray):
            t = torch.from_numpy(x).float()
        elif isinstance(x, torch.Tensor):
            t = x.float()
        else:
            raise TypeError(f"Expected numpy.ndarray or torch.Tensor, got {type(x)}")
        if normalize:
            norm = torch.norm(t, p=2, dim=-1, keepdim=True)
            norm = torch.where(norm < 1e-8, torch.ones_like(norm), norm)
            t = t / norm
        return t.to(self.device)

    def _split_sentences(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[str]:
        """Extract sentence strings using dataset boundaries if available, else regex."""
        if metadata and "sentences" in metadata and isinstance(metadata["sentences"], list):
            s_list = [str(s).strip() for s in metadata["sentences"] if str(s).strip()]
            if s_list:
                return s_list
        raw_s = re.split(r'(?<=[.!?])\s+', text.strip())
        clean_s = [s.strip() for s in raw_s if len(s.strip()) > 0]
        return clean_s if clean_s else [text.strip()]

    def _build_sliding_windows(self, sentences: List[str]) -> List[str]:
        """Form sliding window strings from a sentence list."""
        if not self.window_size or self.window_size <= 1 or len(sentences) <= self.window_size:
            return sentences
        windows = []
        w = self.window_size
        stride = max(1, self.window_stride)
        for i in range(0, len(sentences), stride):
            win_s = sentences[i : i + w]
            if win_s:
                windows.append(" ".join(win_s))
            if i + w >= len(sentences):
                break
        return windows

    def add(
        self,
        items: Union[List[str], np.ndarray, torch.Tensor],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """
        Ingests passages (raw text or precomputed embeddings) and builds multi-vector index.
        """
        start_time = time.perf_counter()

        is_text = isinstance(items, list) and len(items) > 0 and isinstance(items[0], str)
        n_items = len(items) if is_text or isinstance(items, list) else items.shape[0]

        if metadata is None:
            metadata = [{} for _ in range(n_items)]
        elif len(metadata) != n_items:
            raise ValueError(f"Metadata length ({len(metadata)}) != items count ({n_items})")

        assigned_ids = []
        curr_offset = len(self._ids)
        for i, m in enumerate(metadata):
            cid = str(m.get("id") or m.get("chunk_id") or f"doc_{curr_offset + i}")
            assigned_ids.append(cid)
            m_copy = dict(m)
            m_copy["id"] = cid
            self._metadata.append(m_copy)
            self._id_to_idx[cid] = curr_offset + i
        self._ids.extend(assigned_ids)

        if is_text:
            self._corpus_texts.extend(items)
            # Tokenize for BM25
            tokenized = [self.tokenizer(txt) for txt in items]
            self._bm25 = BM25Okapi(tokenized)

            if self.embedder is None:
                raise ValueError("HopfieldV2Backend requires embedder to ingest raw text documents.")

            # 1. Full passage embeddings
            full_embs = self.embedder.encode(items, normalize_embeddings=True, batch_size=128)
            self._passage_embeddings = self._ensure_tensor(full_embs, normalize=True)

            # 2. Multi-vector chunking
            multi_v_list: List[torch.Tensor] = []
            doc_idx_list: List[int] = []
            doc_v_counts: List[int] = []

            # 3. Titles
            title_texts = [m.get("title", "") for m in metadata]
            has_titles = any(len(t.strip()) > 0 for t in title_texts)
            if has_titles:
                title_embs = self.embedder.encode(title_texts, normalize_embeddings=True, batch_size=128)
                self._title_embeddings = self._ensure_tensor(title_embs, normalize=True)
                self._has_titles = True

            # Process each passage
            all_sub_texts: List[str] = []
            sub_doc_map: List[int] = []

            for d_idx, (txt, m) in enumerate(zip(items, metadata)):
                sents = self._split_sentences(txt, m)
                chunks = self._build_sliding_windows(sents)
                for chk in chunks:
                    if chk.strip() != txt.strip():
                        all_sub_texts.append(chk)
                        sub_doc_map.append(d_idx)

            if all_sub_texts:
                sub_embs = self.embedder.encode(all_sub_texts, normalize_embeddings=True, batch_size=128)
                sub_t = self._ensure_tensor(sub_embs, normalize=True)
            else:
                sub_t = torch.empty((0, self._passage_embeddings.shape[1]), device=self.device)

            # Combine: each doc gets its sub-vectors PLUS its full passage vector
            full_t = self._passage_embeddings
            full_doc_map = list(range(n_items))

            # Concatenate multi-vectors
            if sub_t.shape[0] > 0:
                combined_v = torch.cat([full_t, sub_t], dim=0)
                combined_map = full_doc_map + sub_doc_map
            else:
                combined_v = full_t
                combined_map = full_doc_map

            self._multi_vectors = combined_v
            self._doc_indices = torch.tensor(combined_map, dtype=torch.long, device=self.device)

            # Precompute vector counts per doc
            counts = torch.zeros(n_items, dtype=torch.float32, device=self.device)
            counts.scatter_reduce_(0, self._doc_indices, torch.ones_like(self._doc_indices, dtype=torch.float32), reduce='sum', include_self=False)
            self._doc_vector_counts = counts

        else:
            # Precomputed embeddings input
            p_t = self._ensure_tensor(items, normalize=True)
            self._passage_embeddings = p_t

            # Check if metadata provides title embeddings or multi vectors
            title_embs_list = [m.get("title_embedding") for m in metadata if "title_embedding" in m]
            if len(title_embs_list) == n_items:
                self._title_embeddings = self._ensure_tensor(np.array(title_embs_list), normalize=True)
                self._has_titles = True

            # Check for multi-vectors in metadata
            multi_v_tensors: List[torch.Tensor] = []
            doc_idx_map: List[int] = []
            for d_idx, m in enumerate(metadata):
                # Always add full passage vector
                multi_v_tensors.append(p_t[d_idx : d_idx + 1])
                doc_idx_map.append(d_idx)
                if "multi_vectors" in m and m["multi_vectors"] is not None:
                    mv = self._ensure_tensor(m["multi_vectors"], normalize=True)
                    multi_v_tensors.append(mv)
                    doc_idx_map.extend([d_idx] * mv.shape[0])

            self._multi_vectors = torch.cat(multi_v_tensors, dim=0)
            self._doc_indices = torch.tensor(doc_idx_map, dtype=torch.long, device=self.device)
            counts = torch.zeros(n_items, dtype=torch.float32, device=self.device)
            counts.scatter_reduce_(0, self._doc_indices, torch.ones_like(self._doc_indices, dtype=torch.float32), reduce='sum', include_self=False)
            self._doc_vector_counts = counts

            # If metadata has texts, build BM25
            texts = [m.get("text", "") for m in metadata]
            if any(len(t) > 0 for t in texts):
                self._corpus_texts = texts
                tokenized = [self.tokenizer(t) for t in texts]
                self._bm25 = BM25Okapi(tokenized)

        # Fit corpus-only transforms
        self.fit_corpus_transforms()

        # Update diagnostic counters
        self._total_vectors = self._multi_vectors.shape[0] if self._multi_vectors is not None else 0
        total_bytes = 0
        for tensor_obj in [self._passage_embeddings, self._title_embeddings, self._multi_vectors, self._doc_indices]:
            if tensor_obj is not None:
                total_bytes += tensor_obj.element_size() * tensor_obj.nelement()
        self._index_bytes = total_bytes
        self._build_time_sec = time.perf_counter() - start_time

        return assigned_ids

    def fit_corpus_transforms(self, corpus_tensor: Optional[torch.Tensor] = None) -> None:
        """
        Fits linear transforms strictly on CORPUS embeddings (never accepts or reads queries).
        """
        X = corpus_tensor if corpus_tensor is not None else self._passage_embeddings
        if X is None or X.shape[0] == 0:
            return

        N, d = X.shape
        self._corpus_mean = torch.mean(X, dim=0, keepdim=True)  # (1, d)

        if self.transform == "pca":
            # PCA removal of top-k principal components
            k = min(self.pca_k, d, N)
            Xc = X - self._corpus_mean
            # SVD of Xc
            _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)
            # Top-k components are first k rows of Vh: shape (k, d)
            self._pca_components = Vh[:k].clone()

        elif self.transform == "zca":
            # ZCA whitening with shrinkage alpha
            Xc = X - self._corpus_mean
            cov = (Xc.T @ Xc) / max(1, N)
            alpha = self.zca_shrinkage
            trace_avg = torch.trace(cov) / float(d)
            cov_reg = (1.0 - alpha) * cov + alpha * trace_avg * torch.eye(d, device=self.device)
            eigenvals, eigenvecs = torch.linalg.eigh(cov_reg)
            eigenvals = torch.clamp(eigenvals, min=1e-8)
            inv_sqrt = torch.diag(torch.rsqrt(eigenvals))
            self._zca_matrix = eigenvecs @ inv_sqrt @ eigenvecs.T  # (d, d)

        elif self.transform == "hubness":
            # Precompute mean similarity to k nearest neighbors in corpus
            # Dot products over corpus passages
            sim_matrix = X @ X.T  # (N, N)
            sim_matrix.fill_diagonal_(-1e9)  # exclude self
            k_hub = min(self.hubness_k, N - 1)
            if k_hub > 0:
                sorted_sim, _ = torch.sort(sim_matrix, dim=-1, descending=True, stable=True)
                top_k_sim = sorted_sim[..., :k_hub]
                self._hubness_rd = torch.mean(top_k_sim, dim=-1)  # (N,)
            else:
                self._hubness_rd = torch.zeros(N, device=self.device)

    def apply_transform(self, t: torch.Tensor) -> torch.Tensor:
        """Applies fitted corpus transform to an L2-normalized vector or matrix t."""
        if self.transform is None:
            return t

        if self.transform == "pca" and self._pca_components is not None:
            tc = t - self._corpus_mean
            # Project onto top-k components and subtract
            # tc: (*, d), components: (k, d)
            proj = (tc @ self._pca_components.T) @ self._pca_components
            t_out = tc - proj
            norm = torch.norm(t_out, p=2, dim=-1, keepdim=True)
            norm = torch.where(norm < 1e-8, torch.ones_like(norm), norm)
            return t_out / norm

        elif self.transform == "zca" and self._zca_matrix is not None:
            tc = t - self._corpus_mean
            t_out = tc @ self._zca_matrix
            norm = torch.norm(t_out, p=2, dim=-1, keepdim=True)
            norm = torch.where(norm < 1e-8, torch.ones_like(norm), norm)
            return t_out / norm

        return t

    def _compute_bm25_scores(self, query_str: str) -> np.ndarray:
        """Computes normalized BM25 score vector across corpus for query_str."""
        if self._bm25 is None or not query_str.strip():
            return np.zeros(len(self._ids), dtype=np.float32)

        q_tokens = self.tokenizer(query_str)
        if not q_tokens:
            return np.zeros(len(self._ids), dtype=np.float32)

        raw_scores = np.array(self._bm25.get_scores(q_tokens), dtype=np.float32)
        if self.bm25_norm_method == "minmax":
            s_min = float(np.min(raw_scores))
            s_max = float(np.max(raw_scores))
            denom = s_max - s_min
            if denom > 1e-8:
                return (raw_scores - s_min) / denom
            return np.zeros_like(raw_scores)
        elif self.bm25_norm_method == "zscore":
            mu = float(np.mean(raw_scores))
            sigma = float(np.std(raw_scores))
            if sigma > 1e-8:
                return (raw_scores - mu) / sigma
            return np.zeros_like(raw_scores)
        return raw_scores

    def _score_candidates(
        self,
        q_vec: torch.Tensor,
        query_text: Optional[str] = None
    ) -> torch.Tensor:
        """
        Computes composite Hopfield V2 score vector across all documents for query vector q_vec.
        """
        N = len(self._ids)
        if N == 0:
            return torch.empty(0, device=self.device)

        # Apply transform W to query vector
        q_t = self.apply_transform(q_vec)  # (1, d)

        # 1. Multi-vector pooling term
        M = self._multi_vectors.shape[0]
        # Multi-vectors dot product
        mv_t = self.apply_transform(self._multi_vectors)
        # Dots: (M,)
        dots = (mv_t @ q_t.T).squeeze(-1)

        # If single vector per passage (M == N) and pooling is LSE:
        if M == N:
            pool_scores = dots
        else:
            if self.pooling == "max":
                m = torch.full((N,), -1e9, device=self.device)
                m.scatter_reduce_(0, self._doc_indices, dots, reduce='amax', include_self=False)
                pool_scores = m
            elif self.pooling == "mean":
                sum_dots = torch.zeros(N, device=self.device)
                sum_dots.scatter_reduce_(0, self._doc_indices, dots, reduce='sum', include_self=False)
                pool_scores = sum_dots / torch.clamp(self._doc_vector_counts, min=1.0)
            else:
                # Default: Log-Sum-Exp multi-vector pooling
                m = torch.full((N,), -1e9, device=self.device)
                m.scatter_reduce_(0, self._doc_indices, dots, reduce='amax', include_self=False)
                # exp( beta * (dots - m[doc_indices]) )
                exp_dots = torch.exp(self.beta * (dots - m[self._doc_indices]))
                sum_exp = torch.zeros(N, device=self.device)
                sum_exp.scatter_reduce_(0, self._doc_indices, exp_dots, reduce='sum', include_self=False)
                if self.length_normalized or self.lse_mode in ["normalized", "log_mean_exp"]:
                    # Length-normalized log-mean-exp: (1/beta) * log( (1/m_d) * sum(exp(beta*s)) )
                    counts = torch.clamp(self._doc_vector_counts, min=1.0)
                    pool_scores = m + (1.0 / self.beta) * torch.log(torch.clamp(sum_exp / counts, min=1e-12))
                else:
                    # Raw LSE: (1/beta) * log( sum(exp(beta*s)) )
                    pool_scores = m + (1.0 / self.beta) * torch.log(torch.clamp(sum_exp, min=1e-12))

        scores = pool_scores

        # 2. Title term: eta * cos(Wq, W t_d)
        if self.eta > 0.0 and self._has_titles and self._title_embeddings is not None:
            title_t = self.apply_transform(self._title_embeddings)
            title_sims = (title_t @ q_t.T).squeeze(-1)
            scores = scores + self.eta * title_sims

        # 3. Lexical term: gamma * bm25_norm(d | q)
        if self.gamma > 0.0 and query_text is not None and self._bm25 is not None:
            bm25_s = self._compute_bm25_scores(query_text)
            bm25_t = torch.from_numpy(bm25_s).to(self.device)
            scores = scores + self.gamma * bm25_t

        # 4. Hubness penalty: 2 * score(d) - r_d
        if self.transform == "hubness" and self._hubness_rd is not None:
            scores = 2.0 * scores - self._hubness_rd

        # 5. Activation (if sparsemax or softmax applied)
        if self.activation == "sparsemax":
            scores = sparsemax(scores)
        elif self.activation == "softmax":
            scores = F.softmax(scores, dim=-1)

        return scores

    def query(
        self,
        query: Union[str, np.ndarray, torch.Tensor],
        top_k: int = 10,
        query_text: Optional[str] = None,
        oracle_p1_idx: Optional[int] = None,
        **kwargs
    ) -> List[QueryResult]:
        """
        Executes query retrieval returning top_k QueryResults.
        Supports single-step and two-step retrieval with MMR diversity.
        """
        N = len(self._ids)
        if N == 0:
            return []

        # Extract text and vector
        if isinstance(query, str):
            q_str = query
            if self.embedder is None:
                raise ValueError("HopfieldV2Backend requires embedder to query with raw text string.")
            q_emb = self.embedder.encode([q_str], normalize_embeddings=True)
            q_tensor = self._ensure_tensor(q_emb, normalize=True)
        else:
            q_tensor = self._ensure_tensor(query, normalize=True)
            if q_tensor.dim() == 1:
                q_tensor = q_tensor.unsqueeze(0)
            q_str = query_text or kwargs.get("text", "")

        # --- STEP 1 ---
        step1_scores = self._score_candidates(q_tensor, query_text=q_str)

        if not self.two_step:
            # Single-step retrieval
            return self._finalize_ranked_list(step1_scores, top_k)

        # --- STEP 2 (Iterative Vector Mixing V2-iter) ---
        step1_ranked_indices = torch.argsort(step1_scores, descending=True).cpu().numpy().tolist()
        if oracle_p1_idx is not None and 0 <= oracle_p1_idx < N:
            p1_idx = oracle_p1_idx
        else:
            p1_idx = step1_ranked_indices[0]

        # Vector mixing: z' = normalize(q + w * x_p1)
        p1_vec = self._passage_embeddings[p1_idx : p1_idx + 1]  # (1, d)
        z_unnorm = q_tensor + self.w * p1_vec
        z_norm = torch.norm(z_unnorm, p=2, dim=-1, keepdim=True)
        z_prime = z_unnorm / torch.clamp(z_norm, min=1e-8)

        # Step 2 scoring with p1 masked
        step2_scores = self._score_candidates(z_prime, query_text=q_str)
        step2_scores_masked = step2_scores.clone()
        step2_scores_masked[p1_idx] = -1e9  # Mask hop-1

        # Fusion
        if self.step2_fusion == "rrf":
            # RRF k=60 fusion between Step 1 and Step 2
            step2_ranked_indices = torch.argsort(step2_scores_masked, descending=True).cpu().numpy().tolist()

            s1_rank_map = {idx: r + 1 for r, idx in enumerate(step1_ranked_indices)}
            s2_rank_map = {idx: r + 1 for r, idx in enumerate(step2_ranked_indices)}

            fused_scores = torch.zeros(N, device=self.device)
            k_rrf = self.rrf_k
            for idx in range(N):
                r1 = s1_rank_map.get(idx, 10000)
                r2 = s2_rank_map.get(idx, 10000)
                # If p1 was top-1 in step 1, preserve its high rank
                fused_scores[idx] = (1.0 / (k_rrf + r1)) + (1.0 / (k_rrf + r2))

            return self._finalize_ranked_list(fused_scores, top_k)

        else:
            # Max cosine fusion: max(step1_scores, step2_scores_masked)
            fused_scores = torch.maximum(step1_scores, step2_scores_masked)
            return self._finalize_ranked_list(fused_scores, top_k)

    def _finalize_ranked_list(self, scores: torch.Tensor, top_k: int) -> List[QueryResult]:
        """Applies optional MMR diversity and formats top_k QueryResult objects."""
        N = len(self._ids)
        scores_cpu = scores.cpu().numpy()

        k = min(top_k, N)
        if self.mmr_lambda is not None and 0.0 <= self.mmr_lambda < 1.0:
            # Maximal Marginal Relevance re-ranking
            # Candidate pool: top min(100, N) by raw score
            sorted_scores, sorted_indices = torch.sort(scores, descending=True, stable=True)
            pool_indices = sorted_indices[:min(100, N)]
            initial_top = pool_indices.cpu().tolist()
            selected: List[int] = []
            lam = self.mmr_lambda

            while len(selected) < min(k, len(initial_top)):
                if not selected:
                    selected.append(initial_top[0])
                else:
                    sel_vecs = self._passage_embeddings[selected].cpu().numpy()  # (S, d)
                    best_idx = None
                    best_mmr = -1e9
                    for idx in initial_top:
                        if idx in selected:
                            continue
                        doc_v = self._passage_embeddings[idx : idx + 1].cpu().numpy()  # (1, d)
                        max_sim = float(np.max(doc_v @ sel_vecs.T))
                        mmr_val = lam * scores_cpu[idx] - (1.0 - lam) * max_sim
                        if mmr_val > best_mmr:
                            best_mmr = mmr_val
                            best_idx = idx
                    if best_idx is not None:
                        selected.append(best_idx)
                    else:
                        break
            ranked_indices = selected
            ranked_scores = [float(scores_cpu[idx]) for idx in ranked_indices]
        else:
            sorted_scores, sorted_indices = torch.sort(scores, descending=True, stable=True)
            top_scores = sorted_scores[:k]
            top_indices = sorted_indices[:k]
            ranked_indices = top_indices.cpu().tolist()
            ranked_scores = top_scores.cpu().tolist()

        results = []
        for rank, (idx, score_val) in enumerate(zip(ranked_indices, ranked_scores), start=1):
            doc_id = self._ids[idx]
            meta = self._metadata[idx]
            txt = self._corpus_texts[idx] if idx < len(self._corpus_texts) else meta.get("text", "")
            results.append(
                QueryResult(
                    id=doc_id,
                    score=float(score_val),
                    rank=rank,
                    text=txt,
                    metadata=meta
                )
            )
        return results

    def delete(self, ids: List[str]) -> int:
        del_set = set(ids)
        keep_indices = [i for i, cid in enumerate(self._ids) if cid not in del_set]
        num_deleted = len(self._ids) - len(keep_indices)
        if num_deleted == 0:
            return 0

        self._ids = [self._ids[i] for i in keep_indices]
        self._id_to_idx = {cid: i for i, cid in enumerate(self._ids)}
        self._metadata = [self._metadata[i] for i in keep_indices]
        if self._corpus_texts:
            self._corpus_texts = [self._corpus_texts[i] for i in keep_indices]
            self._bm25 = BM25Okapi([self.tokenizer(t) for t in self._corpus_texts])

        if self._passage_embeddings is not None:
            self._passage_embeddings = self._passage_embeddings[keep_indices]
        if self._title_embeddings is not None:
            self._title_embeddings = self._title_embeddings[keep_indices]

        # Rebuild multi-vectors
        if self._doc_indices is not None and self._multi_vectors is not None:
            keep_map = set(keep_indices)
            mv_keep = [i for i, d in enumerate(self._doc_indices.cpu().numpy().tolist()) if d in keep_map]
            old_to_new = {old: new for new, old in enumerate(keep_indices)}
            new_doc_indices = [old_to_new[d] for d in self._doc_indices.cpu().numpy()[mv_keep].tolist()]
            self._multi_vectors = self._multi_vectors[mv_keep]
            self._doc_indices = torch.tensor(new_doc_indices, dtype=torch.long, device=self.device)

        self.fit_corpus_transforms()
        return num_deleted

    def size(self) -> int:
        return len(self._ids)

    def stats(self) -> Dict[str, Any]:
        n_passages = len(self._ids)
        total_v = self._total_vectors
        v_per_p = float(total_v / n_passages) if n_passages > 0 else 0.0
        b_per_p = float(self._index_bytes / n_passages) if n_passages > 0 else 0.0

        return {
            "backend": "HopfieldV2Backend",
            "size": n_passages,
            "total_vectors": total_v,
            "vectors_per_passage": v_per_p,
            "index_bytes": self._index_bytes,
            "index_bytes_per_passage": b_per_p,
            "build_time_sec": self._build_time_sec,
            "beta": self.beta,
            "eta": self.eta,
            "gamma": self.gamma,
            "pooling": self.pooling,
            "length_normalized": self.length_normalized,
            "lse_mode": self.lse_mode,
            "activation": self.activation,
            "transform": self.transform,
            "two_step": self.two_step,
            "step2_fusion": self.step2_fusion,
            "mmr_lambda": self.mmr_lambda
        }
