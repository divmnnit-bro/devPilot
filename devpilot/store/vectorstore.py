from __future__ import annotations

import random
import re
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from langchain_core.embeddings import Embeddings

from ..ingestion.models import CodeChunk
from .manifest import repo_key

BATCH_SIZE = 64   # chunks embedded and stored per call (keeps API requests a sensible size)
MAX_RETRIES = 6   # for rate limits / temporary outages
MAX_WAIT = 120    # never sleep longer than this for one retry (seconds)
DELETE_BATCH = 500

# Providers raise different exception types, so we recognise "try again later" by its message
_RETRYABLE = ("429", "resource_exhausted", "rate limit", "ratelimit", "quota", "503", "unavailable", "overloaded")

# Google tells us how long to wait: "Please retry in 34.5s" and "'retryDelay': '34s'"
_RETRY_HINTS = (
    re.compile(r"retry in ([0-9.]+)\s*s", re.IGNORECASE),
    re.compile(r"retrydelay['\"]?\s*:\s*['\"]?([0-9.]+)\s*s", re.IGNORECASE),
)


def _suggested_delay(message: str) -> Optional[float]:
    """Seconds the server asked us to wait, if the error message says so."""
    for pattern in _RETRY_HINTS:
        m = pattern.search(message)
        if m:
            return float(m.group(1))
    return None


def _with_retry(fn: Callable, arg, sleep: Callable[[float], None] = time.sleep):
    """Call fn(arg); on a rate-limit or temporary error, wait and retry."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            return fn(arg)
        except Exception as exc:   # provider-specific types, so we inspect the message instead
            message = str(exc)
            retryable = any(token in message.lower() for token in _RETRYABLE)
            if not retryable or attempt == MAX_RETRIES:
                raise
            hint = _suggested_delay(message)
            # Obey the server's own hint (plus a second of margin); otherwise back off 1, 2, 4, 8... s
            delay = hint + 1 if hint is not None else min(60, 2 ** attempt)
            sleep(min(delay, MAX_WAIT) + random.random())


class _Throttle:
    """Keeps the texts sent per minute under a limit, using a sliding 60-second window."""

    def __init__(self, max_per_minute: Optional[int], clock=time.monotonic, sleep=time.sleep):
        self.max = max_per_minute
        self.clock = clock
        self.sleep = sleep
        self._events: deque[tuple[float, int]] = deque()   # (time sent, how many texts)

    def wait(self, n: int) -> None:
        """Block until sending n more texts would stay within the limit, then record them."""
        if not self.max:
            return   # no limit configured
        n = min(n, self.max)
        while True:
            now = self.clock()
            while self._events and now - self._events[0][0] >= 60:
                self._events.popleft()
            if sum(count for _, count in self._events) + n <= self.max:
                break
            self.sleep(60 - (now - self._events[0][0]) + 0.1)   # until the oldest send leaves the window
        self._events.append((self.clock(), n))


@dataclass(frozen=True)
class SearchHit:
    chunk: CodeChunk
    score: float   # cosine similarity: 1.0 = identical direction, higher = more relevant


@dataclass(frozen=True)
class SyncResult:
    total: int     # chunks in the index afterwards
    added: int     # chunks embedded in this run (new or changed)
    removed: int   # stored chunks deleted because they no longer exist in the code

    @property
    def unchanged(self) -> int:
        return self.total - self.added


class CodeStore:
    """One Chroma collection per repo, holding that repo's chunks."""

    def __init__(
        self,
        repo_name: str,
        embeddings: Embeddings,
        data_dir: Path,
        max_per_minute: Optional[int] = None,   # cap on texts embedded per minute (None = no cap)
        embedding_id: str = "default",          # e.g. "google/gemini-embedding-001"
    ):
        self.name = repo_key(repo_name)
        self._embeddings = embeddings
        self._embedding_id = embedding_id
        self._max_per_minute = max_per_minute
        self._sleep = time.sleep   # replaceable in tests so they don't really wait
        # the lambda looks up self._sleep at call time, so replacing it later also affects the throttle
        self._throttle = _Throttle(max_per_minute, sleep=lambda s: self._sleep(s))
        self._client = chromadb.PersistentClient(
            path=str(Path(data_dir) / "chroma"),
            settings=Settings(anonymized_telemetry=False),
        )

    def _collection(self):
        # The collection remembers which embedding model filled it (metadata is set on creation only)
        return self._client.get_or_create_collection(
            self.name,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedding": self._embedding_id},
        )

    def _delete_collection(self) -> None:
        try:
            self._client.delete_collection(self.name)
        except NotFoundError:
            pass   # nothing to delete

    def count(self) -> int:
        return self._collection().count()

    def all_chunks(self) -> list[CodeChunk]:
        """Every stored chunk, ordered by file and line (used to build keyword and symbol indexes)."""
        col = self._collection()
        if col.count() == 0:
            return []
        res = col.get(include=["documents", "metadatas"])
        chunks = [CodeChunk.from_metadata(m, d) for d, m in zip(res["documents"], res["metadatas"])]
        chunks.sort(key=lambda c: (c.file_path, c.start_line))
        return chunks

    def sync(
        self,
        chunks: list[CodeChunk],
        on_progress: Optional[Callable[[int, int], None]] = None,
        wipe: bool = False,
    ) -> SyncResult:
        """Make the stored index match `chunks`, embedding only what is not stored yet.

        A chunk's id contains a hash of its text and its location, so:
        - an unchanged chunk keeps its id and is skipped (no API call),
        - an edited or moved chunk gets a new id and is embedded again,
        - a chunk that no longer exists is deleted.
        If the run stops half way (rate limit, Ctrl+C), the next run continues where it stopped.
        """
        col = self._collection()
        # Vectors from different embedding models can't be mixed (even their sizes differ)
        if wipe or (col.metadata or {}).get("embedding") != self._embedding_id:
            self._delete_collection()
            col = self._collection()

        wanted = {c.chunk_id: c for c in chunks}   # ids must be unique within an add
        existing = set(col.get(include=[])["ids"])

        stale = list(existing - wanted.keys())
        for i in range(0, len(stale), DELETE_BATCH):
            col.delete(ids=stale[i:i + DELETE_BATCH])

        new = [c for cid, c in wanted.items() if cid not in existing]
        # Under a cap, use small batches (a third of the cap) so several fit in one minute.
        # With a cap of 90, batches of 64 would send only one batch per minute (64 < 90 < 128).
        batch_size = max(1, min(BATCH_SIZE, self._max_per_minute // 3)) if self._max_per_minute else BATCH_SIZE
        for i in range(0, len(new), batch_size):
            batch = new[i:i + batch_size]
            self._throttle.wait(len(batch))
            col.add(
                ids=[c.chunk_id for c in batch],
                # embed header + code, but store only the raw code as the document
                embeddings=_with_retry(
                    self._embeddings.embed_documents, [c.embedding_text for c in batch], self._sleep
                ),
                documents=[c.text for c in batch],
                metadatas=[c.to_metadata() for c in batch],
            )
            if on_progress:
                on_progress(min(i + batch_size, len(new)), len(new))
        return SyncResult(total=len(wanted), added=len(new), removed=len(stale))

    def rebuild(
        self,
        chunks: list[CodeChunk],
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> int:
        """Wipe this repo's index and embed everything again. Returns how many chunks are stored."""
        return self.sync(chunks, on_progress, wipe=True).total

    def search(self, query: str, k: int = 8) -> list[SearchHit]:
        col = self._collection()
        total = col.count()
        if total == 0:
            return []
        self._throttle.wait(1)   # a question uses the same per-minute quota as indexing
        res = col.query(
            query_embeddings=[_with_retry(self._embeddings.embed_query, query, self._sleep)],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchHit(CodeChunk.from_metadata(meta, doc), 1.0 - dist)
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]