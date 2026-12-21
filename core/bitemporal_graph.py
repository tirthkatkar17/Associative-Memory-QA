from dataclasses import dataclass, field
import datetime
from typing import List, Dict, Optional, Tuple
import numpy as np


DEFAULT_EVAL_DATE = datetime.date(2026, 1, 1)


@dataclass
class GraphNode:
    id: str
    text: str
    embedding: np.ndarray
    valid_from: datetime.date
    valid_to: Optional[datetime.date] = None
    recorded_at: datetime.date = field(default_factory=datetime.date.today)
    metadata: Dict = field(default_factory=dict)
    supersedes_id: Optional[str] = None
    superseded_by_id: Optional[str] = None


class BiTemporalGraph:
    """
    An in-memory True Bi-Temporal Knowledge Graph for legal documents and statutory clauses.
    Tracks two orthogonal time dimensions:
    1. Valid Time: [valid_from, valid_to) — when a clause was in force in the real world.
    2. Transaction Time: recorded_at — when a clause was stored into system knowledge.
    
    Supports:
    - As-of valid time queries (what was in force on date T_V).
    - Known-as-of transaction time queries (what was recorded in system knowledge on date T_R).
    - Bitemporal queries (what did the system believe was in force on T_V as of record date T_R).
    - Interval overlap queries (what was in force across [T_1, T_2)).
    - Supersession predecessor queries ('before the amendment' chain traversal).
    """

    def __init__(self, interval_duration_weight: float = 0.05):
        self.nodes: Dict[str, GraphNode] = {}
        self.node_counter = 0
        self.interval_duration_weight = interval_duration_weight

    def add_node(
        self,
        text: str,
        embedding: np.ndarray,
        valid_from: datetime.date,
        valid_to: Optional[datetime.date] = None,
        recorded_at: Optional[datetime.date] = None,
        metadata: Optional[Dict] = None,
        node_id: Optional[str] = None,
    ) -> str:
        """Adds a new fact node to the graph."""
        self.node_counter += 1
        nid = node_id or f"fact_{self.node_counter}"
        rec_at = recorded_at if recorded_at is not None else valid_from
        self.nodes[nid] = GraphNode(
            id=nid,
            text=text,
            embedding=embedding,
            valid_from=valid_from,
            valid_to=valid_to,
            recorded_at=rec_at,
            metadata=metadata or {},
        )
        return nid

    def amend_node(
        self,
        old_id: str,
        new_text: str,
        new_embedding: np.ndarray,
        valid_from: datetime.date,
        recorded_at: Optional[datetime.date] = None,
        metadata: Optional[Dict] = None,
        new_node_id: Optional[str] = None,
    ) -> str:
        """Adds a new node that supersedes an existing node."""
        if old_id not in self.nodes:
            raise ValueError(f"Node {old_id} does not exist.")

        old_node = self.nodes[old_id]
        old_node.valid_to = valid_from

        rec_at = recorded_at if recorded_at is not None else valid_from
        new_id = self.add_node(
            text=new_text,
            embedding=new_embedding,
            valid_from=valid_from,
            valid_to=None,
            recorded_at=rec_at,
            metadata=metadata,
            node_id=new_node_id,
        )
        new_node = self.nodes[new_id]

        old_node.superseded_by_id = new_id
        new_node.supersedes_id = old_id

        return new_id

    def _effective_valid_to(
        self,
        node: GraphNode,
        known_as_of: Optional[datetime.date] = None,
    ) -> Optional[datetime.date]:
        """
        Determines the effective valid_to date for a node from the perspective
        of transaction time `known_as_of`.
        If the superseding amendment was recorded AFTER `known_as_of`, the supersession
        was unknown at that transaction time, so the node is treated as not yet superseded.
        """
        if node.superseded_by_id and node.superseded_by_id in self.nodes:
            superseding_node = self.nodes[node.superseded_by_id]
            if known_as_of is not None and superseding_node.recorded_at > known_as_of:
                # The amendment was recorded in the future relative to known_as_of
                return None
            return node.valid_to
        return node.valid_to

    def _is_node_valid_at(
        self,
        node: GraphNode,
        as_of_valid: datetime.date,
        known_as_of: Optional[datetime.date] = None,
    ) -> bool:
        """
        Evaluates whether a node was in force at valid date `as_of_valid`,
        as known in system records as of `known_as_of`.
        """
        # 1. Transaction time check: Was this node recorded on or before known_as_of?
        if known_as_of is not None and node.recorded_at > known_as_of:
            return False

        # 2. Valid from check: Had the clause become effective?
        if node.valid_from > as_of_valid:
            return False

        # 3. Valid to check: Had the clause expired or been superseded as of known_as_of?
        effective_valid_to = self._effective_valid_to(node, known_as_of)
        if effective_valid_to is not None and effective_valid_to <= as_of_valid:
            return False

        return True

    def _rank_nodes(
        self,
        candidate_nodes: List[GraphNode],
        query_embedding: np.ndarray,
        top_k: int = 1,
    ) -> List[GraphNode]:
        """Ranks candidate nodes by cosine similarity against query embedding."""
        if not candidate_nodes:
            return []
        patterns = np.array([n.embedding for n in candidate_nodes])
        norms = np.linalg.norm(patterns, axis=1, keepdims=True)
        norms = np.where(norms < 1e-8, 1.0, norms)
        patterns = patterns / norms

        q = query_embedding.copy()
        n = np.linalg.norm(q)
        if n > 1e-8:
            q = q / n

        similarities = patterns @ q
        top_k = min(top_k, len(candidate_nodes))
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [candidate_nodes[idx] for idx in top_indices]

    def retrieve_bitemporal(
        self,
        query_embedding: np.ndarray,
        as_of_valid: Optional[datetime.date] = None,
        known_as_of: Optional[datetime.date] = None,
        top_k: int = 1,
    ) -> List[GraphNode]:
        """
        True bitemporal retrieval:
        - as_of_valid: valid time point when clause was in force (default: known_as_of or DEFAULT_EVAL_DATE).
        - known_as_of: transaction time point when records were known to system.
        """
        if as_of_valid is None:
            as_of_valid = known_as_of if known_as_of is not None else DEFAULT_EVAL_DATE

        valid_nodes = [
            node for node in self.nodes.values()
            if self._is_node_valid_at(node, as_of_valid, known_as_of)
        ]
        return self._rank_nodes(valid_nodes, query_embedding, top_k)

    def retrieve_current(
        self,
        query_embedding: np.ndarray,
        top_k: int = 1,
        as_of_date: Optional[datetime.date] = None,
        known_as_of: Optional[datetime.date] = None,
    ) -> List[GraphNode]:
        """
        Traverses the graph to find nodes valid as of the given point date (default: DEFAULT_EVAL_DATE),
        using consistent [valid_from, valid_to) interval semantics and optional transaction time.
        """
        if as_of_date is None:
            as_of_date = DEFAULT_EVAL_DATE
        return self.retrieve_bitemporal(
            query_embedding=query_embedding,
            as_of_valid=as_of_date,
            known_as_of=known_as_of,
            top_k=top_k,
        )

    def retrieve_interval(
        self,
        query_embedding: np.ndarray,
        start_date: datetime.date,
        end_date: datetime.date,
        top_k: int = 1,
        known_as_of: Optional[datetime.date] = None,
    ) -> List[GraphNode]:
        """
        Retrieves nodes whose validity interval [valid_from, effective_valid_to) overlaps
        the query interval [start_date, end_date), as known as of `known_as_of`.
        Overlap condition: node.valid_from < end_date and (effective_valid_to is None or effective_valid_to > start_date).
        Weights candidates by overlap duration ratio so that if an amendment occurred mid-interval,
        the version governing the majority of the interval is prioritized.
        """
        overlapping_nodes = []
        node_overlaps = {}
        total_interval_days = max(1, (end_date - start_date).days)

        for node in self.nodes.values():
            if known_as_of is not None and node.recorded_at > known_as_of:
                continue

            eff_valid_to = self._effective_valid_to(node, known_as_of)
            if node.valid_from < end_date and (eff_valid_to is None or eff_valid_to > start_date):
                n_start = max(node.valid_from, start_date)
                n_end = min(eff_valid_to, end_date) if eff_valid_to is not None else end_date
                overlap_days = max(0, (n_end - n_start).days)
                overlapping_nodes.append(node)
                node_overlaps[node.id] = overlap_days / total_interval_days

        if not overlapping_nodes:
            return []

        patterns = np.array([n.embedding for n in overlapping_nodes])
        norms = np.linalg.norm(patterns, axis=1, keepdims=True)
        norms = np.where(norms < 1e-8, 1.0, norms)
        patterns = patterns / norms

        q = query_embedding.copy()
        n = np.linalg.norm(q)
        if n > 1e-8:
            q = q / n

        similarities = patterns @ q

        # Rank topics by max cosine first (zero cross-topic bonus)
        # Then choose among that topic's valid versions by overlap duration
        topics: Dict[str, List[Tuple[int, GraphNode, float]]] = {}
        for idx, node in enumerate(overlapping_nodes):
            t_id = node.metadata.get("topic_id", node.metadata.get("section", node.id))
            topics.setdefault(t_id, []).append((idx, node, float(similarities[idx])))

        ranked_topics = sorted(topics.items(), key=lambda item: max(x[2] for x in item[1]), reverse=True)

        ranked_nodes = []
        for t_id, node_list in ranked_topics:
            sorted_v = sorted(
                node_list,
                key=lambda x: x[2] + self.interval_duration_weight * node_overlaps[x[1].id],
                reverse=True
            )
            for idx, node, sim in sorted_v:
                ranked_nodes.append(node)

        top_k = min(top_k, len(ranked_nodes))
        return ranked_nodes[:top_k]

    def retrieve_predecessor(
        self,
        query_embedding: np.ndarray,
        top_k: int = 1,
        known_as_of: Optional[datetime.date] = None,
        as_of_date: Optional[datetime.date] = None,
    ) -> List[GraphNode]:
        """
        Resolves 'before the amendment' per supersession chain, as known as of `known_as_of`.
        Returns the predecessor of the version currently in force as of `as_of_date` (default: DEFAULT_EVAL_DATE).
        """
        if as_of_date is None:
            as_of_date = DEFAULT_EVAL_DATE
        current_nodes = self.retrieve_current(
            query_embedding=query_embedding,
            top_k=top_k,
            as_of_date=as_of_date,
            known_as_of=known_as_of,
        )
        if not current_nodes:
            return []

        predecessors = []
        for curr in current_nodes:
            pred_id = curr.supersedes_id
            if pred_id and pred_id in self.nodes:
                pred_node = self.nodes[pred_id]
                if known_as_of is None or pred_node.recorded_at <= known_as_of:
                    predecessors.append(pred_node)
                else:
                    predecessors.append(curr)
            else:
                predecessors.append(curr)

        return predecessors
