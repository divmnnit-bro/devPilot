from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

from ..ingestion.models import CodeChunk
from ..store.vectorstore import CodeStore, SearchHit

# An identifier/word, or a number
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
# Pieces of a camelCase name: "getHTTPResponse2" -> get, HTTP, Response, 2
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def tokenize(text: str) -> list[str]:
    """Split code or a question into lowercase search tokens.

    Identifiers are kept whole AND split into their parts, so both exact names and
    loose words match:  "ensure_index" -> ensure_index, ensure, index
                        "getHTTPResponse" -> gethttpresponse, get, http, response
    Single characters are dropped (a, b, i ... are noise).
    """
    tokens: list[str] = []
    for word in _WORD.findall(text):
        whole = word.lower().strip("_")
        parts = [p.lower() for piece in word.split("_") for p in _CAMEL.findall(piece)]
        if whole:
            tokens.append(whole)
        if len(parts) > 1 or (parts and parts[0] != whole):
            tokens.extend(parts)
    return [t for t in tokens if len(t) >= 2]


# Question filler. Dropped from the QUERY only (code still keeps every word, and BM25 already
# gives common words little weight, but "where is the ..." should not match anything).
STOPWORDS = frozenset(
    "a an the is are was were be been do does did how what which who whom whose where when why "
    "this that these those it its of to in on at by for with from and or can could should would "
    "will i me my we our you your there here about into as so if then than".split()
)

SYMBOL_BOOST = 3.0   # a chunk whose own name is in the query beats chunks that merely mention it


def query_tokens(query: str) -> list[str]:
    """Search tokens for a question: like tokenize(), minus filler words, without duplicates."""
    return [t for t in dict.fromkeys(tokenize(query)) if t not in STOPWORDS]


class KeywordIndex:
    """BM25 keyword search over code chunks. In memory, built in milliseconds, no API calls.

    Use it for exact identifiers, error messages and file names, where meaning-based
    (vector) search is weak. BM25 scores are not comparable to vector scores, so the
    hybrid step combines results by rank, not by score.
    """

    def __init__(self, chunks: Iterable[CodeChunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        # The header (file path, class, function name) is searchable too, like in embeddings
        self._tf = [Counter(tokenize(c.embedding_text)) for c in self.chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        n = len(self.chunks)
        self._avg_len = (sum(self._len) / n) if n else 0.0

        self._postings: dict[str, list[int]] = {}
        for i, tf in enumerate(self._tf):
            for term in tf:
                self._postings.setdefault(term, []).append(i)
        self._idf = {
            term: math.log(1 + (n - len(docs) + 0.5) / (len(docs) + 0.5))
            for term, docs in self._postings.items()
        }

    @classmethod
    def from_store(cls, store: CodeStore) -> "KeywordIndex":
        return cls(store.all_chunks())

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, k: int = 8) -> list[SearchHit]:
        """Best-matching chunks for the query, highest BM25 score first. Chunks matching nothing are left out."""
        terms = query_tokens(query)
        # whole identifiers the person typed, e.g. "staleness_reason" (used for the name boost)
        named = {w.lower().strip("_") for w in _WORD.findall(query)} - STOPWORDS
        scores: dict[int, float] = {}
        for term in terms:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i in self._postings[term]:
                tf = self._tf[i][term]
                norm = 1 - self.b + self.b * self._len[i] / self._avg_len
                scores[i] = scores.get(i, 0.0) + idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        for i in scores:
            name = self.chunks[i].symbol_name
            if name and name.lower().strip("_") in named:
                scores[i] *= SYMBOL_BOOST
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))   # ties: stored order
        return [SearchHit(self.chunks[i], score) for i, score in ranked[:k]]