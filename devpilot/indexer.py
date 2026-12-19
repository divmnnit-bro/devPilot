from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import config
from .ingestion.pipeline import IngestResult, ingest_repo
from .ingestion.repo import RepoInfo, clone_or_open
from .store import embeddings as emb
from .store.manifest import Manifest, load_manifest, new_manifest, save_manifest, staleness_reason
from .store.vectorstore import CodeStore, SyncResult


@dataclass
class IndexHandle:
    store: CodeStore
    repo: RepoInfo
    manifest: Manifest
    reindexed_because: Optional[str]          # None = the existing index was fresh and reused
    ingest: Optional[IngestResult] = None     # only set when we re-indexed (has failed files etc.)
    sync: Optional[SyncResult] = None         # only set when we re-indexed (how much was embedded)


def ensure_index(
    source: str,
    data_dir: Path = config.DATA_DIR,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    force: bool = False,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> IndexHandle:
    """Get a repo ready to be searched: clone/open it, and update the index only if it is stale."""
    data_dir = Path(data_dir)
    provider, model = emb.resolve(provider, model)
    repo = clone_or_open(source, data_dir)
    embeddings = emb.build(provider, model)
    store = CodeStore(
        repo.name, embeddings, data_dir,
        max_per_minute=config.EMBED_MAX_PER_MINUTE,
        embedding_id=f"{provider}/{model}",
    )

    manifest = load_manifest(data_dir, repo.name)
    reason = "forced re-index" if force else staleness_reason(manifest, repo, provider, model)
    if reason is None and manifest is not None and store.count() != manifest.chunks:
        reason = "index data is missing"   # e.g. the data/chroma folder was deleted

    if reason is None:
        return IndexHandle(store, repo, manifest, None)

    result = ingest_repo(repo, config.MAX_FILE_BYTES)
    # Only a forced re-index starts from zero. Otherwise unchanged chunks are kept and not re-embedded.
    synced = store.sync(result.chunks, on_progress, wipe=force)
    manifest = new_manifest(repo, provider, model, result.files_indexed, synced.total)
    save_manifest(manifest, data_dir)
    return IndexHandle(store, repo, manifest, reason, result, synced)