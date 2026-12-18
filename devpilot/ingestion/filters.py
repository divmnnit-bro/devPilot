from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator, Optional

import pathspec

DEFAULT_MAX_FILE_BYTES = 200_000  # files bigger than this are usually data or generated

# Folders we never enter (this prunes whole subtrees, so it's also fast)
SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "env", "__pycache__",
    "dist", "build", "out", "target", "vendor", "coverage",
    ".next", ".nuxt", ".tox", ".mypy_cache", ".pytest_cache",
    ".idea", ".vscode",
}

# Lockfiles: huge, machine-written, useless for Q&A
SKIP_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "Pipfile.lock", "uv.lock", "Cargo.lock", "composer.lock", "go.sum",
}

# Minified / generated code
SKIP_SUFFIXES = (".min.js", ".min.css", ".bundle.js", ".d.ts", "_pb2.py")

# Only files whose extension is listed here are indexed
LANGUAGE_BY_EXT = {
    ".py": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java", ".go": "go", ".rs": "rust", ".c": "c", ".h": "c",
    ".cpp": "cpp", ".cs": "csharp", ".rb": "ruby", ".php": "php",
    ".sh": "shell", ".sql": "sql", ".html": "html", ".css": "css",
    ".md": "markdown", ".rst": "text", ".txt": "text",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".ini": "ini", ".cfg": "ini",
}

# Files with no useful extension
LANGUAGE_BY_NAME = {"Dockerfile": "dockerfile", "Makefile": "makefile"}


def detect_language(path: str | Path) -> Optional[str]:
    """Return the language name for a path, or None if we don't index that kind of file."""
    p = Path(path)
    if p.name in LANGUAGE_BY_NAME:
        return LANGUAGE_BY_NAME[p.name]
    return LANGUAGE_BY_EXT.get(p.suffix.lower())


def is_binary(path: str | Path, sample_size: int = 8192) -> bool:
    """Heuristic used by git itself: a NUL byte in the first few KB means binary."""
    try:
        with open(path, "rb") as f:
            return b"\0" in f.read(sample_size)
    except OSError:
        return True  # unreadable -> treat as not indexable


def load_gitignore(root: Path) -> Optional[pathspec.GitIgnoreSpec]:
    """Load the repo's root .gitignore (nested .gitignore files are not handled yet)."""
    gi = root / ".gitignore"
    if not gi.is_file():
        return None
    lines = gi.read_text(encoding="utf-8", errors="ignore").splitlines()
    return pathspec.GitIgnoreSpec.from_lines(lines)


def should_index(
    rel_path: str,
    abs_path: Path,
    spec: Optional[pathspec.GitIgnoreSpec] = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> bool:
    """Decide whether one file is worth indexing. Cheap checks first, disk reads last."""
    name = Path(rel_path).name

    if name in SKIP_FILES or name.endswith(SKIP_SUFFIXES):
        return False
    if detect_language(rel_path) is None:
        return False
    if spec is not None and spec.match_file(rel_path):
        return False
    if abs_path.is_symlink():  # a symlink in an untrusted repo could point outside it
        return False
    try:
        size = abs_path.stat().st_size
    except OSError:
        return False
    if size == 0 or size > max_file_bytes:
        return False
    return not is_binary(abs_path)


def iter_repo_files(
    root: str | Path, max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
) -> Iterator[str]:
    """Yield repo-relative POSIX paths (e.g. 'src/auth/session.py') worth indexing."""
    root = Path(root).resolve()
    spec = load_gitignore(root)

    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        rel_dir = "" if rel_dir == "." else rel_dir

        # Prune in place: os.walk will not descend into anything we remove here
        kept = []
        for d in sorted(dirnames):
            if d in SKIP_DIRS:
                continue
            rel = f"{rel_dir}/{d}" if rel_dir else d
            if spec is not None and spec.match_file(rel + "/"):  # trailing / = directory
                continue
            kept.append(d)
        dirnames[:] = kept

        for name in sorted(filenames):
            rel = f"{rel_dir}/{name}" if rel_dir else name
            if should_index(rel, Path(dirpath) / name, spec, max_file_bytes):
                yield rel