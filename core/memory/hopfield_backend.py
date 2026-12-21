"""
Modern Hopfield Memory Backend.

Implements continuous associative memory with unified update dynamics:
- Consolidated update rules: 'residual' and 'momentum'
- Parameterized inverse temperature (beta)
- Configurable activation: 'softmax', 'sparsemax', 'relu'
- Optional learned query projection layer (eval mode)
- Energy tracking: E(z) = - (1/beta) * logsumexp(beta * X^T z) + 0.5 * ||z||^2
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.memory.base import MemoryBackend, QueryResult


class HopfieldBackend(MemoryBackend):
    """
    Continuous Modern Hopfield Associative Memory Backend.
    """

    def __init__(
        self,
        beta: float = 8.0,
        n_iter: int = 1,
        update_rule: str = "residual",
        residual_weight: float = 1.0,
        momentum_alpha: float = 0.7,
        anchor_lambda: float = 0.3,
        normalize_readout: bool = False,
        energy_type: str = "softmax",
        use_projection: bool = False,
        projection_layer: Optional[nn.Module] = None,
        embedding_dim: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        device: str = "cpu",
        embedder: Optional[Any] = None
    ):
        self.beta = beta
        self.n_iter = max(1, n_iter)
        self.update_rule = update_rule.lower().strip()
        valid_rules = ("residual", "momentum", "legacy_residual", "legacy_momentum", "anchored")
        if self.update_rule not in valid_rules:
            raise ValueError(f"update_rule must be one of {valid_rules}, got '{update_rule}'")

        self.residual_weight = 1.0 if self.update_rule == "legacy_residual" else residual_weight
        self.momentum_alpha = momentum_alpha
        self.anchor_lambda = anchor_lambda
        self.normalize_readout = False if self.update_rule == "legacy_momentum" else normalize_readout
        self.energy_type = energy_type.lower().strip()
        self.use_projection = use_projection
        self.similarity_threshold = similarity_threshold
        self.device = torch.device(device if torch.cuda.is_available() and "cuda" in device else "cpu")
        self.embedder = embedder

        self.projection = projection_layer
        if self.use_projection and self.projection is None:
            dim = embedding_dim or 384
            self.projection = nn.Sequential(
                nn.Linear(dim, dim),
                nn.LayerNorm(dim),
                nn.Dropout(0.1)
            )

        if self.projection is not None:
            self.projection.to(self.device)
            # Crucial: Disable dropout at inference for strict determinism
            self.projection.eval()

        self._patterns: Optional[torch.Tensor] = None  # (N, d)
        self._ids: List[str] = []
        self._metadata: List[Dict[str, Any]] = []

    def compute_energy(self, state: torch.Tensor, patterns: torch.Tensor) -> float:
        """
        Computes Modern Hopfield continuous energy:
        E(z) = - (1/beta) * logsumexp(beta * patterns @ z) + 0.5 * ||z||^2
        """
        dots = torch.matmul(patterns, state.t()).squeeze(-1)  # (N,)
        lse = torch.logsumexp(self.beta * dots, dim=0)
        norm_sq = torch.sum(state ** 2).item()
        energy = -(1.0 / self.beta) * lse.item() + 0.5 * norm_sq
        return float(energy)

    def _activate(self, projections: torch.Tensor) -> torch.Tensor:
        """Computes pattern attention weights according to energy_type."""
        scaled = self.beta * projections
        if self.energy_type == "softmax":
            return F.softmax(scaled - torch.max(scaled), dim=-1)
        elif self.energy_type == "relu":
            relu_scores = F.relu(scaled)
            total = torch.sum(relu_scores) + 1e-8
            return relu_scores / total
        elif self.energy_type == "sparsemax":
            # 1D sparsemax projection
            sorted_v, _ = torch.sort(scaled, descending=True)
            k_indices = torch.arange(1, len(scaled) + 1, device=scaled.device, dtype=scaled.dtype)
            cumsum = torch.cumsum(sorted_v, dim=0)
            condition = 1.0 + k_indices * sorted_v > cumsum
            k_hat = torch.max(torch.where(condition, k_indices, torch.zeros_like(k_indices)))
            tau = (cumsum[int(k_hat.item()) - 1] - 1.0) / k_hat
            return torch.clamp(scaled - tau, min=0.0)
        else:
            raise ValueError(f"Unknown energy_type: {self.energy_type}")

    def add(
        self,
        items: Union[List[str], np.ndarray, torch.Tensor],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        if isinstance(items, list) and len(items) > 0 and isinstance(items[0], str):
            raise ValueError("HopfieldBackend requires vector embeddings. Embed texts before calling add().")

        if isinstance(items, np.ndarray):
            t = torch.from_numpy(items).float()
        elif isinstance(items, torch.Tensor):
            t = items.float()
        else:
            raise TypeError(f"Expected numpy.ndarray or torch.Tensor, got {type(items)}")

        # Pattern normalization to unit sphere
        norm = torch.norm(t, p=2, dim=-1, keepdim=True)
        norm = torch.where(norm < 1e-8, torch.ones_like(norm), norm)
        t = (t / norm).to(self.device)

        n_new = t.shape[0]
        if metadata is None:
            metadata = [{} for _ in range(n_new)]
        elif len(metadata) != n_new:
            raise ValueError(f"Metadata length ({len(metadata)}) does not match embedding count ({n_new})")

        assigned_ids = []
        curr_offset = len(self._ids)
        for i, m in enumerate(metadata):
            cid = str(m.get("id") or m.get("chunk_id") or f"doc_{curr_offset + i}")
            assigned_ids.append(cid)
            m_copy = dict(m)
            m_copy["id"] = cid
            self._metadata.append(m_copy)

        self._ids.extend(assigned_ids)

        if self._patterns is None:
            self._patterns = t
        else:
            self._patterns = torch.cat([self._patterns, t], dim=0)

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
                raise ValueError("HopfieldBackend requires vector embedding, not raw text.")

        if self._patterns is None or len(self._ids) == 0:
            return []

        if isinstance(query, np.ndarray):
            q_t = torch.from_numpy(query).float()
        elif isinstance(query, torch.Tensor):
            q_t = query.float()
        else:
            raise TypeError(f"Expected numpy.ndarray or torch.Tensor query, got {type(query)}")

        if q_t.ndim == 1:
            q_t = q_t.unsqueeze(0)
        q_t = q_t.to(self.device)

        # Apply projection if enabled
        if self.use_projection and self.projection is not None:
            with torch.no_grad():
                q_t = self.projection(q_t)

        # Normalize probe state
        state = F.normalize(q_t, p=2, dim=-1)
        patterns = self._patterns  # (N, d)
        z_0 = state.clone()

        # Iterative attractor dynamics
        for step in range(self.n_iter):
            projections = torch.matmul(patterns, state.t()).squeeze(-1)  # (N,)
            attn = self._activate(projections)  # (N,)

            # Perform state update for intermediate steps
            if step < self.n_iter - 1:
                readout = torch.matmul(attn.unsqueeze(0), patterns)  # (1, d)
                if self.update_rule in ("residual", "legacy_residual"):
                    # Residual Rule: z_{t+1} = normalize(z_t + gamma * readout)
                    state = state + self.residual_weight * readout
                    state = F.normalize(state, p=2, dim=-1)
                elif self.update_rule in ("momentum", "legacy_momentum"):
                    # Momentum Rule: z_{t+1} = normalize((1 - alpha) * z_t + alpha * u)
                    eff_readout = F.normalize(readout, p=2, dim=-1) if self.normalize_readout else readout
                    state = (1.0 - self.momentum_alpha) * state + self.momentum_alpha * eff_readout
                    state = F.normalize(state, p=2, dim=-1)
                elif self.update_rule == "anchored":
                    # Anchored Rule: z_{t+1} = normalize((1 - lambda) * z_0 + lambda * u_t)
                    eff_readout = F.normalize(readout, p=2, dim=-1) if self.normalize_readout else readout
                    state = (1.0 - self.anchor_lambda) * z_0 + self.anchor_lambda * eff_readout
                    state = F.normalize(state, p=2, dim=-1)

        # Final projection and attention distribution at convergence
        final_projections = projections
        final_attn = attn
        final_energy = self.compute_energy(state, patterns)

        # Rank items by final Hopfield attention weight
        k = min(top_k, len(self._ids))
        sorted_attn, sorted_indices = torch.sort(final_attn, descending=True, stable=True)
        top_attn_vals = sorted_attn[:k]
        top_indices = sorted_indices[:k]

        results = []
        current_rank = 1
        for attn_val, idx_val in zip(top_attn_vals.cpu().tolist(), top_indices.cpu().tolist()):
            sim_score = float(final_projections[idx_val].item())
            if self.similarity_threshold is not None and sim_score < self.similarity_threshold:
                continue

            cid = self._ids[idx_val]
            meta = dict(self._metadata[idx_val])
            meta["hopfield_energy"] = final_energy
            meta["hopfield_attention"] = float(attn_val)

            results.append(QueryResult(
                id=cid,
                score=sim_score,
                rank=current_rank,
                text=meta.get("text", ""),
                metadata=meta
            ))
            current_rank += 1

        return results

    def delete(self, ids: List[str]) -> int:
        if not ids or self._patterns is None or len(self._ids) == 0:
            return 0

        ids_to_del = set(ids)
        keep_indices = [i for i, cid in enumerate(self._ids) if cid not in ids_to_del]
        deleted_count = len(self._ids) - len(keep_indices)

        if deleted_count == 0:
            return 0

        if len(keep_indices) == 0:
            self._patterns = None
            self._ids = []
            self._metadata = []
        else:
            self._patterns = self._patterns[keep_indices]
            self._ids = [self._ids[i] for i in keep_indices]
            self._metadata = [self._metadata[i] for i in keep_indices]

        return deleted_count

    def size(self) -> int:
        return len(self._ids)

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "HopfieldBackend",
            "size": self.size(),
            "dimension": int(self._patterns.shape[1]) if self._patterns is not None else 0,
            "beta": self.beta,
            "n_iter": self.n_iter,
            "update_rule": self.update_rule,
            "residual_weight": self.residual_weight,
            "momentum_alpha": self.momentum_alpha,
            "normalize_readout": self.normalize_readout,
            "energy_type": self.energy_type,
            "use_projection": self.use_projection,
            "device": str(self.device)
        }
