from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ..ingestion.repo import RepoInfo


def repo_key(repo_name: str) -> str:
    """A safe, unique name for a repo, usable as a file name and a Chroma collection name."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", repo_name).strip("_")[:40] or "repo"
    short_hash = hashlib.sha1(repo_name.encode("utf-8")).hexdigest()[:8]   # 'a/b' and 'a_b' must differ
    return f"{slug}-{short_hash}"


@dataclass
class Manifest:
    """A receipt for one finished index: what it was built from."""
    repo: str
    commit_sha: str
    dirty: bool              # was the folder carrying uncommitted changes when indexed?
    embedding_provider: str
    embedding_model: str
    files_indexed: int
    chunks: int
    indexed_at: str          # ISO time, UTC


def new_manifest(repo: RepoInfo, provider: str, model: str, files_indexed: int, chunks: int) -> Manifest:
    return Manifest(
        repo=repo.name,
        commit_sha=repo.commit_sha,
        dirty=repo.dirty,
        embedding_provider=provider,
        embedding_model=model,
        files_indexed=files_indexed,
        chunks=chunks,
        indexed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def _path(data_dir: Path, repo_name: str) -> Path:
    return Path(data_dir) / "manifests" / f"{repo_key(repo_name)}.json"


def save_manifest(manifest: Manifest, data_dir: Path) -> None:
    p = _path(data_dir, manifest.repo)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")


def load_manifest(data_dir: Path, repo_name: str) -> Optional[Manifest]:
    p = _path(data_dir, repo_name)
    if not p.is_file():
        return None
    try:
        return Manifest(**json.loads(p.read_text(encoding="utf-8")))
    except (ValueError, TypeError):
        return None   # corrupt or from an older format: treat as "no index"


def staleness_reason(manifest: Optional[Manifest], repo: RepoInfo, provider: str, model: str) -> Optional[str]:
    """Why the index can't be trusted for the repo as it is NOW. None means it is fresh."""
    if manifest is None:
        return "not indexed yet"
    if (manifest.embedding_provider, manifest.embedding_model) != (provider, model):
        return (f"embedding model changed ({manifest.embedding_provider}/{manifest.embedding_model}"
                f" -> {provider}/{model})")
    if repo.commit_sha == "local":
        return "folder is not a git repo, so freshness can't be verified"
    if repo.dirty:
        return "uncommitted changes in the working folder"
    if manifest.dirty:
        return "last index included uncommitted changes"
    if manifest.commit_sha != repo.commit_sha:
        return f"repo moved from {manifest.commit_sha[:8]} to {repo.commit_sha[:8]}"
    return None