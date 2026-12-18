from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Only these two shapes are accepted as GitHub sources
_GITHUB_URL = re.compile(r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$")
_GITHUB_SHORT = re.compile(r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)$")


class RepoError(Exception):
    """Raised when a repo can't be found, cloned or read."""


@dataclass(frozen=True)
class RepoInfo:
    name: str          # "pallets/flask" for GitHub repos, folder name for local ones
    path: Path         # absolute path to the working copy
    commit_sha: str    # HEAD commit, or "local" if the folder is not a git repo
    source: str        # where it came from (URL or path)
    dirty: bool = False  # True if the working folder has uncommitted changes


def _git(args: list[str], cwd: Optional[Path] = None, timeout: int = 600) -> str:
    # Argument list (never shell=True) + no interactive password prompts
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        result = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env
        )
    except subprocess.TimeoutExpired:
        raise RepoError(f"git {args[0]} timed out after {timeout}s")
    if result.returncode != 0:
        raise RepoError(f"git {args[0]} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def _head_sha(path: Path) -> str:
    try:
        return _git(["rev-parse", "HEAD"], cwd=path, timeout=30)
    except RepoError:
        return "local"  # not a git repo, or no commits yet


def _is_dirty(path: Path) -> bool:
    """True if there are uncommitted or untracked changes (ignored files don't count)."""
    try:
        return bool(_git(["status", "--porcelain"], cwd=path, timeout=60))
    except RepoError:
        return False  # not a git repo; "local" SHA already tells the caller it can't verify


def parse_github(source: str) -> Optional[tuple[str, str]]:
    """'https://github.com/o/r(.git)' or 'o/r' -> ('o', 'r'). Anything else -> None."""
    source = source.strip()
    for pattern in (_GITHUB_URL, _GITHUB_SHORT):
        m = pattern.match(source)
        if m:
            return m.group(1), m.group(2)
    return None


def clone_or_open(source: str, data_dir: str | Path = "data") -> RepoInfo:
    """Open a local folder as-is, or shallow-clone (or update) a GitHub repo under data_dir/repos/."""
    if shutil.which("git") is None:
        raise RepoError("git is not installed or not on PATH")

    local = Path(source).expanduser()
    if local.is_dir():
        path = local.resolve()
        return RepoInfo(path.name, path, _head_sha(path), str(path), dirty=_is_dirty(path))

    parsed = parse_github(source)
    if parsed is None:
        raise RepoError(
            f"{source!r} is not an existing folder, a GitHub URL, or an 'owner/name' shorthand"
        )
    owner, name = parsed
    url = f"https://github.com/{owner}/{name}.git"
    dest = Path(data_dir) / "repos" / f"{owner}__{name}"

    if (dest / ".git").is_dir():
        _git(["pull", "--ff-only"], cwd=dest)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        _git(["clone", "--depth", "1", "--", url, str(dest)])

    dest = dest.resolve()
    return RepoInfo(f"{owner}/{name}", dest, _head_sha(dest), url)