from __future__ import annotations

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


@dataclass(frozen=True)
class SearchHit:
    chunk: CodeChunk
    score: float   # cosine similarity: 1.0 = identical direction, higher = more relevant


class CodeStore:
    """One Chroma collection per repo, holding that repo's chunks."""

    def __init__(self, repo_name: str, embeddings: Embeddings, data_dir: Path):
        self.name = repo_key(repo_name)
        self._embeddings = embeddings
        self._client = chromadb.PersistentClient(
            path=str(Path(data_dir) / "chroma"),
            settings=Settings(anonymized_telemetry=False),
        )

    def _collection(self):
        return self._client.get_or_create_collection(
            self.name, configuration={"hnsw": {"space": "cosine"}}
        )

    def count(self) -> int:
        return self._collection().count()

    def rebuild(
        self,
        chunks: list[CodeChunk],
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> int:
        """Throw away the old index for this repo and store these chunks. Returns how many."""
        try:
            self._client.delete_collection(self.name)
        except NotFoundError:
            pass   # first time: nothing to delete

        unique = list({c.chunk_id: c for c in chunks}.values())   # ids must be unique within an add
        col = self._collection()
        for i in range(0, len(unique), BATCH_SIZE):
            batch = unique[i:i + BATCH_SIZE]
            col.add(
                ids=[c.chunk_id for c in batch],
                # embed header + code, but store only the raw code as the document
                embeddings=self._embeddings.embed_documents([c.embedding_text for c in batch]),
                documents=[c.text for c in batch],
                metadatas=[c.to_metadata() for c in batch],
            )
            if on_progress:
                on_progress(min(i + BATCH_SIZE, len(unique)), len(unique))
        return len(unique)

    def search(self, query: str, k: int = 8) -> list[SearchHit]:
        col = self._collection()
        total = col.count()
        if total == 0:
            return []
        res = col.query(
            query_embeddings=[self._embeddings.embed_query(query)],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchHit(CodeChunk.from_metadata(meta, doc), 1.0 - dist)
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]