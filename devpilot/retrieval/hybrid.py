from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Optional

from ..ingestion.models import CodeChunk
from ..store.vectorstore import CodeStore, SearchHit
from .keyword_search import STOPWORDS, KeywordIndex
from .reranker import Reranker
from .symbol_index import SymbolIndex
from .vector_search import Retriever, VectorSearch

RRF_K = 60   # the usual constant: how quickly the value of a rank fades
DEFAULT_WEIGHTS = {"vector": 1.0, "keyword": 1.0, "symbol": 2.0}   # a name the person typed is a strong signal
MAX_SYMBOL_CANDIDATES = 10

_DOTTED = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")


@dataclass(frozen=True)
class HybridHit(SearchHit):
    """A search result with its fused score and which retrievers found it (and at what rank)."""

    ranks: tuple[tuple[str, int], ...] = ()

    @property
    def found_by(self) -> str:
        """e.g. 'vector#1 keyword#3 symbol#1'"""
        return " ".join(f"{name}#{rank}" for name, rank in self.ranks)


def fuse(
    rankings: Mapping[str, list[CodeChunk]],
    weights: Optional[Mapping[str, float]] = None,
    rrf_k: int = RRF_K,
) -> list[HybridHit]:
    """Reciprocal Rank Fusion: merge several ranked lists into one.

    Each retriever gives a chunk  weight / (rrf_k + rank)  points; points add up.
    Only ranks are used, never raw scores, because cosine similarity and BM25 are on
    different scales. A chunk found by several retrievers rises to the top.
    """
    weights = weights or {}
    scores: dict[str, float] = {}
    found: dict[str, list[tuple[str, int]]] = {}
    chunks: dict[str, CodeChunk] = {}
    for name, ranked in rankings.items():
        weight = weights.get(name, 1.0)
        for rank, chunk in enumerate(ranked, 1):
            cid = chunk.chunk_id
            if any(n == name for n, _ in found.get(cid, [])):
                continue   # the same retriever listed a chunk twice: count its best rank only
            chunks[cid] = chunk
            scores[cid] = scores.get(cid, 0.0) + weight / (rrf_k + rank)
            found.setdefault(cid, []).append((name, rank))

    def order(cid: str):
        c = chunks[cid]
        best_rank = min(r for _, r in found[cid])
        return (-scores[cid], best_rank, c.file_path, c.start_line)

    return [HybridHit(chunks[cid], scores[cid], tuple(found[cid])) for cid in sorted(scores, key=order)]


def _identifier_like(word: str) -> bool:
    return "_" in word or "." in word or any(ch.isupper() for ch in word[1:])


class HybridSearch:
    """Vector + keyword + symbol search, fused into one ranking.

    - vector: code that means the same thing as the question
    - keyword: code containing the question's exact words, names and error text
    - symbol: definitions of functions/classes the question names (e.g. "how does ensure_index ...")

    An optional reranker then reorders the best candidates (see reranker.py).
    """

    def __init__(
        self,
        vector: Retriever,
        keyword: KeywordIndex,
        symbols: SymbolIndex,
        weights: Optional[Mapping[str, float]] = None,
        candidates: int = 30,
        reranker: Optional[Reranker] = None,
        rerank_pool: int = 20,    # how many fused results the reranker gets to reorder
    ):
        self.vector, self.keyword, self.symbols = vector, keyword, symbols
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.candidates = candidates
        self.reranker = reranker
        self.rerank_pool = rerank_pool

    @classmethod
    def from_store(cls, store: CodeStore, **kwargs) -> "HybridSearch":
        chunks = store.all_chunks()   # read once, shared by the keyword and symbol indexes
        return cls(VectorSearch(store), KeywordIndex(chunks), SymbolIndex(chunks), **kwargs)

    def symbol_candidates(self, query: str) -> list[CodeChunk]:
        """Definitions of the functions/classes that the query names.

        Exact name matches always count. A match that only differs in case or underscores
        (validateToken ~ validate_token) counts when the word looks like a code name.
        Partial matches never count here, they are too loose for a question in plain words.
        """
        found: list[CodeChunk] = []
        seen: set[str] = set()
        for word in dict.fromkeys(_DOTTED.findall(query)):
            if len(word) < 3 or word.lower() in STOPWORDS:
                continue
            for d in self.symbols.find_definitions(word):
                if d.match == "partial" or (d.match == "normalized" and not _identifier_like(word)):
                    continue
                if d.chunk.chunk_id not in seen:
                    seen.add(d.chunk.chunk_id)
                    found.append(d.chunk)
        return found[:MAX_SYMBOL_CANDIDATES]

    def search(self, query: str, k: int = 8) -> list[HybridHit]:
        if not query.strip():
            return []
        n = max(self.candidates, 3 * k)
        rankings = {
            "vector": [h.chunk for h in self.vector.search(query, k=n)],
            "keyword": [h.chunk for h in self.keyword.search(query, k=n)],
            "symbol": self.symbol_candidates(query),
        }
        fused = fuse(rankings, self.weights)
        if self.reranker is None:
            return fused[:k]
        # Rerank a wider pool than k, so a good result ranked 9th by fusion can still reach the top k
        return self.reranker.rerank(query, fused[: max(self.rerank_pool, k)], k)