from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .chunker import chunk_file
from .filters import DEFAULT_MAX_FILE_BYTES, detect_language, iter_repo_files
from .models import CodeChunk
from .repo import RepoInfo


@dataclass
class IngestResult:
    chunks: list[CodeChunk] = field(default_factory=list)
    files_indexed: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)   # (file, reason)
    chunks_by_language: Counter = field(default_factory=Counter)


def ingest_repo(repo: RepoInfo, max_file_bytes: int = DEFAULT_MAX_FILE_BYTES) -> IngestResult:
    """Walk a repo, filter files, chunk each one. Reads files; writes nothing."""
    result = IngestResult()

    for rel in iter_repo_files(repo.path, max_file_bytes):
        language = detect_language(rel)
        try:
            # utf-8-sig strips a BOM if the file has one
            text = (repo.path / rel).read_text(encoding="utf-8-sig")
            chunks = chunk_file(text, rel, language, repo.name, repo.commit_sha)
        except Exception as exc:  # one bad file must never kill the whole run
            result.failed.append((rel, f"{type(exc).__name__}: {exc}"))
            continue

        result.files_indexed += 1
        result.chunks.extend(chunks)
        result.chunks_by_language[language] += len(chunks)

    return result