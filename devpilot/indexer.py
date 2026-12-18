from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import config
from .ingestion.pipeline import IngestResult, ingest_repo
from .ingestion.repo import RepoInfo, clone_or_open
from .store import embeddings as emb
from .store.manifest import Manifest, load_manifest, new_manifest, save_manifest, staleness_reason
from .store.vectorstore import CodeStore


@dataclass
class IndexHandle:
    store: CodeStore
    repo: RepoInfo
    manifest: Manifest
    reindexed_because: Optional[str]          # None = the existing index was fresh and reused
    ingest: Optional[IngestResult] = None     # only set when we re-indexed (has failed files etc.)


def ensure_index(
    source: str,
    data_dir: Path = config.DATA_DIR,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    force: bool = False,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> IndexHandle:
    """Get a repo ready to be searched: clone/open it, and (re)index only if the index is stale."""
    data_dir = Path(data_dir)
    provider, model = emb.resolve(provider, model)
    repo = clone_or_open(source, data_dir)
    embeddings = emb.build(provider, model)
    store = CodeStore(repo.name, embeddings, data_dir)

    manifest = load_manifest(data_dir, repo.name)
    reason = "forced re-index" if force else staleness_reason(manifest, repo, provider, model)
    if reason is None and manifest is not None and store.count() != manifest.chunks:
        reason = "index data is missing"   # e.g. the data/chroma folder was deleted

    if reason is None:
        return IndexHandle(store, repo, manifest, None)

    result = ingest_repo(repo, config.MAX_FILE_BYTES)
    n = store.rebuild(result.chunks, on_progress)
    manifest = new_manifest(repo, provider, model, result.files_indexed, n)
    save_manifest(manifest, data_dir)
    return IndexHandle(store, repo, manifest, reason, result)