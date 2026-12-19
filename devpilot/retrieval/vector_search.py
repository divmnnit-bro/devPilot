from __future__ import annotations

from typing import Optional, Protocol

from ..store.vectorstore import CodeStore, SearchHit


class Retriever(Protocol):
    """Anything that can answer "which chunks are relevant to this query?"."""

    def search(self, query: str, k: int = 8) -> list[SearchHit]: ...


class VectorSearch:
    """Meaning-based search: finds code that is *about* the query, even with different words.

    Thin wrapper over the vector store, so it can be swapped with (or combined with)
    the other retrievers. min_score drops weak matches (cosine similarity, 0 to 1).
    """

    def __init__(self, store: CodeStore, min_score: Optional[float] = None):
        self.store = store
        self.min_score = min_score

    def search(self, query: str, k: int = 8) -> list[SearchHit]:
        hits = self.store.search(query, k=k)
        if self.min_score is not None:
            hits = [h for h in hits if h.score >= self.min_score]
        return hits