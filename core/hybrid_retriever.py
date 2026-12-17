from dataclasses import dataclass
import re
import datetime
from typing import List, Dict, Union, Optional, Tuple, Any

from core.hopfield_torch import PyTorchHopfieldMemory
from core.bitemporal_graph import BiTemporalGraph
from core.embeddings import EmbeddingEngine


DEFAULT_EVAL_DATE = datetime.date(2026, 1, 1)


@dataclass
class TemporalIntent:
    """Represents parsed temporal query intent."""
    is_temporal: bool
    as_of_date: Optional[datetime.date] = None
    interval: Optional[Tuple[datetime.date, datetime.date]] = None
    known_as_of: Optional[datetime.date] = None  # Transaction time
    intent_label: Optional[str] = None

    def __iter__(self):
        # Backward-compatible unpacking as (is_temporal, as_of_date, intent_label)
        return iter((self.is_temporal, self.as_of_date, self.intent_label))


class LegalHybridRetriever:
    """
    Routes queries between continuous associative memory (Hopfield / MemoryBackend)
    and a discrete temporal graph based on temporal intent, point valid-time,
    and transaction-time constraints.
    """

    # Pure temporal markers (word-boundary matched, strictly no domain words like 'penalty'
    # and no ambiguous adjectives like 'original' or 'historical' without clause context)
    TEMPORAL_KEYWORDS = [
        "current", "currently",
        "amended", "amendment",
        "updated", "update", "revision", "revised",
        "latest", "newest",
        "now", "present", "presently", "today", "operative",
        "superseded", "supersedes",
        "in force", "effective", "valid",
        "known as of", "as known on", "recorded as of"
    ]

    def __init__(
        self,
        hopfield: Optional[Any] = None,
        graph: Optional[BiTemporalGraph] = None,
        embedder: Optional[EmbeddingEngine] = None,
        default_to_current: bool = True,
        eval_date: datetime.date = DEFAULT_EVAL_DATE,
    ):
        self.hopfield = hopfield
        self.graph = graph
        self.embedder = embedder
        self.default_to_current = default_to_current
        self.eval_date = eval_date
        self._keyword_regex = re.compile(
            r'\b(' + '|'.join(re.escape(kw) for kw in self.TEMPORAL_KEYWORDS) + r')\b',
            re.IGNORECASE
        )

    def parse_temporal_intent(self, query: str) -> TemporalIntent:
        """
        Parses temporal intent, point as-of dates, time intervals, or transaction times from the query.
        Returns TemporalIntent which unpacks as (is_temporal, as_of_date, intent_label).
        """
        q_lower = query.lower().strip()

        # 0. Parse transaction time "known as of / as known on / recorded as of / system records on <date/year>"
        known_as_of = None
        known_match = re.search(
            r'\b(?:known\s+as\s+of|as\s+known\s+on|recorded\s+as\s+of|system\s+records?\s+on|system\s+date|according\s+to\s+system\s+records?\s+on|per\s+records\s+available\s+on)\s+(\d{4}-\d{2}-\d{2}|\d{4})\b',
            q_lower
        )
        if known_match:
            val = known_match.group(1)
            try:
                if len(val) == 4:
                    known_as_of = datetime.date(int(val), 12, 31)
                else:
                    parts = [int(p) for p in val.split("-")]
                    known_as_of = datetime.date(parts[0], parts[1], parts[2])
            except ValueError:
                pass

        # 1. Parse explicit ISO or standard date: YYYY-MM-DD for valid time
        # Exclude the date already captured by known_match if any
        iso_matches = list(re.finditer(r'\b(19\d\d|20\d\d)-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b', q_lower))
        for iso_match in iso_matches:
            try:
                d = datetime.date(int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3)))
                if known_as_of is not None and d == known_as_of:
                    continue
                return TemporalIntent(
                    is_temporal=True,
                    as_of_date=d,
                    interval=None,
                    known_as_of=known_as_of,
                    intent_label=f"date_{d.isoformat()}"
                )
            except ValueError:
                pass

        # 2. Parse "in YYYY" or "during YYYY" or "since YYYY" (with optional early/mid/late) -> Interval overlap [YYYY-01-01, (YYYY+1)-01-01)
        year_match = re.search(
            r'\b(?:in|during|since|through|for|throughout|across)\s+(?:the\s+(?:entirety|course|duration)\s+of\s+|calendar\s+year\s+|the\s+year\s+|early\s+|mid(?:-|\s+)|late\s+)?(19\d\d|20\d\d)\b',
            q_lower
        )
        if year_match:
            year = int(year_match.group(1))
            interval = (datetime.date(year, 1, 1), datetime.date(year + 1, 1, 1))
            return TemporalIntent(
                is_temporal=True,
                as_of_date=datetime.date(year, 6, 30),  # mid-year representation for point date fallback
                interval=interval,
                known_as_of=known_as_of,
                intent_label=f"year_{year}"
            )

        # 3. Parse "as of <date/year>" -> Point date at end of specified year
        as_of_match = re.search(r'\bas\s+of\s+(?:the\s+year\s+)?(19\d\d|20\d\d)\b', q_lower)
        if as_of_match:
            year = int(as_of_match.group(1))
            d = datetime.date(year, 12, 31)
            return TemporalIntent(
                is_temporal=True,
                as_of_date=d,
                interval=None,
                known_as_of=known_as_of,
                intent_label=f"as_of_{year}"
            )

        # 4. Parse "effective on/from/as of <date/year>" -> Point date at start of effective year
        eff_match = re.search(r'\beffective\s+(?:on|from|as\s+of)?\s*(19\d\d|20\d\d)\b', q_lower)
        if eff_match:
            year = int(eff_match.group(1))
            d = datetime.date(year, 1, 1)
            return TemporalIntent(
                is_temporal=True,
                as_of_date=d,
                interval=None,
                known_as_of=known_as_of,
                intent_label=f"effective_{year}"
            )

        # 5. Parse "before the amendment" / "prior to latest revision" / "preceding version"
        if re.search(r'\b(?:before|prior\s+to)\s+(?:the\s+)?(?:latest\s+|most\s+recent\s+)?(?:amendment|revision|update)\b', q_lower) or \
           re.search(r'\b(?:preceding|previous)\s+version\b', q_lower) or \
           re.search(r'\bsuperseded\s+by\s+(?:the\s+)?current\b', q_lower) or \
           re.search(r'\b(?:original|historical|formerly|superseded)\s+(?:the\s+)?(?:amendment|clause|contract|terms|version|rule|provision|policy|statute)\b', q_lower):
            return TemporalIntent(
                is_temporal=True,
                as_of_date=datetime.date(2000, 1, 1),  # fallback historical baseline
                interval=None,
                known_as_of=known_as_of,
                intent_label="before_amendment"
            )

        # 6. Word-boundary temporal keywords (e.g. "current", "latest", "now", "operative", "presently")
        if re.search(r'\b(?:at\s+present|presently|currently|today|now\s+in\s+force|operative|in\s+force\s+today)\b', q_lower):
            return TemporalIntent(
                is_temporal=True,
                as_of_date=self.eval_date,
                interval=None,
                known_as_of=known_as_of,
                intent_label="current"
            )
        if known_as_of is not None:
            return TemporalIntent(
                is_temporal=True,
                as_of_date=None,
                interval=None,
                known_as_of=known_as_of,
                intent_label=f"known_as_of_{known_as_of.isoformat()}"
            )

        if self._keyword_regex.search(q_lower):
            return TemporalIntent(
                is_temporal=True,
                as_of_date=None,
                interval=None,
                known_as_of=None,
                intent_label="temporal_keyword"
            )

        return TemporalIntent(is_temporal=False, as_of_date=None, interval=None, known_as_of=None, intent_label=None)

    def route_query(self, query: str) -> str:
        """Determine whether to use 'graph' or 'hopfield' based on temporal intent."""
        intent = self.parse_temporal_intent(query)
        if not intent.is_temporal and (self.graph is None or not self.default_to_current):
            return "hopfield"
        return "graph"

    def retrieve(self, query: str, top_k: int = 1) -> Dict[str, Any]:
        """Routes query to temporal graph or associative memory and retrieves matching results."""
        intent = self.parse_temporal_intent(query)
        route = self.route_query(query)
        query_emb = self.embedder.embed_query(query)

        results = []
        if route == "graph":
            if intent.intent_label == "before_amendment":
                # Resolve predecessor per supersession chain
                graph_nodes = self.graph.retrieve_predecessor(
                    query_emb,
                    top_k=top_k,
                    known_as_of=intent.known_as_of,
                    as_of_date=self.eval_date
                )
            elif intent.interval is not None:
                # Interval overlap retrieval
                graph_nodes = self.graph.retrieve_interval(
                    query_emb,
                    start_date=intent.interval[0],
                    end_date=intent.interval[1],
                    top_k=top_k,
                    known_as_of=intent.known_as_of
                )
            elif intent.as_of_date is not None or intent.known_as_of is not None:
                # Point date or bitemporal transaction-time retrieval
                graph_nodes = self.graph.retrieve_bitemporal(
                    query_emb,
                    as_of_valid=intent.as_of_date,
                    known_as_of=intent.known_as_of,
                    top_k=top_k
                )
            else:
                # Latest / current facts in force as of fixed evaluation date
                graph_nodes = self.graph.retrieve_current(
                    query_emb,
                    top_k=top_k,
                    as_of_date=self.eval_date,
                    known_as_of=intent.known_as_of
                )

            results = [
                {
                    "text": n.text,
                    "source": n.id,
                    "route": "graph",
                    "valid_from": n.valid_from.isoformat() if n.valid_from else None,
                    "valid_to": n.valid_to.isoformat() if n.valid_to else None,
                    "recorded_at": n.recorded_at.isoformat() if n.recorded_at else None,
                }
                for n in graph_nodes
            ]
        else:
            # Associative pattern completion over flat memory or MemoryBackend
            if hasattr(self.hopfield, "query"):
                # MemoryBackend instance
                q_arr = query_emb.reshape(1, -1) if len(query_emb.shape) == 1 else query_emb
                mem_nodes = self.hopfield.query(q_arr, top_k=top_k)
                results = [
                    {
                        "text": n.text,
                        "source": n.id,
                        "route": "hopfield",
                        "similarity": n.score,
                        "rank": n.rank,
                    }
                    for n in mem_nodes
                ]
            elif hasattr(self.hopfield, "retrieve"):
                hop_nodes = self.hopfield.retrieve(query_emb, top_k=top_k)
                results = [
                    {
                        "text": n.text,
                        "source": n.chunk_id,
                        "route": "hopfield",
                        "similarity": n.similarity_score,
                        "attention": n.hopfield_attention,
                        "rank": n.rank
                    }
                    for n in hop_nodes
                ]

        return {
            "route": route,
            "as_of_date": intent.as_of_date.isoformat() if intent.as_of_date else None,
            "known_as_of": intent.known_as_of.isoformat() if intent.known_as_of else None,
            "temporal_intent": intent.intent_label,
            "results": results
        }
