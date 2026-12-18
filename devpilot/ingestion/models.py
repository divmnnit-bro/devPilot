from __future__ import annotations

import hashlib
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ChunkKind = Literal["function", "method", "class", "module", "other"]

class CodeChunk(BaseModel):
    """One piece of source code, plus everything needed to find, embed and cite it."""

    model_config = ConfigDict(frozen=True) 
 # chunks never change after creation

    # Provenance
    repo: str
    commit_sha: str

    # Location (lines are 1-based and inclusive, like an editor shows them)
    file_path: str  # repo-relative, always forward slashes
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)

    # Identity
    language: str
    kind: ChunkKind
    symbol_name: Optional[str] = None
    parent_symbol: Optional[str] = None  # e.g. the class a method lives in

    # Content
    text: str

    # ---------- validation ----------

    @field_validator("file_path")
    @classmethod
    def _normalize_path(cls, v: str) -> str:
        v = v.replace("\\", "/")  # Windows -> portable
        while v.startswith("./"):
            v = v[2:]
        return v.lstrip("/")

    @model_validator(mode="after")
    def _check_lines(self) -> "CodeChunk":
        if self.end_line < self.start_line:
            raise ValueError(
                f"end_line ({self.end_line}) is before start_line ({self.start_line})"
            )
        return self

    # ---------- derived values (computed, never stored, so they can't go stale) ----------

    @property
    def header(self) -> str:
        """Context line placed before the code when embedding.
        Example: 'File: src/auth/session.py | In: SessionManager | Method: refresh'
        """
        parts = [f"File: {self.file_path}"]
        if self.parent_symbol:
            parts.append(f"In: {self.parent_symbol}")
        if self.symbol_name:
            parts.append(f"{self.kind.capitalize()}: {self.symbol_name}")
        return " | ".join(parts)

    @property
    def embedding_text(self) -> str:
        """What actually gets embedded: header + code."""
        return f"{self.header}\n{self.text}"

    @property
    def chunk_id(self) -> str:
        """Stable ID: same location + same content => same ID.
        - Location is included so identical code in two files doesn't collide.
        - Content is included so an edited chunk gets a NEW id, which lets
          incremental indexing spot and replace stale chunks.
        """
        content_hash = hashlib.sha1(self.text.encode("utf-8")).hexdigest()
        key = f"{self.file_path}:{self.start_line}:{self.end_line}:{content_hash}"
        return hashlib.sha1(key.encode("utf-8")).hexdigest()

    def citation(self) -> str:
        """Human-readable location, e.g. 'src/auth/session.py:42-58'."""
        if self.start_line == self.end_line:
            return f"{self.file_path}:{self.start_line}"
        return f"{self.file_path}:{self.start_line}-{self.end_line}"

    # ---------- Chroma conversion (Chroma metadata: str/int/float/bool only, no None) ----------

    def to_metadata(self) -> dict[str, str | int]:
        return {
            "repo": self.repo,
            "commit_sha": self.commit_sha,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "language": self.language,
            "kind": self.kind,
            "symbol_name": self.symbol_name or "",      # None -> ""
            "parent_symbol": self.parent_symbol or "",  # None -> ""
        }

    @classmethod
    def from_metadata(cls, metadata: dict, text: str) -> "CodeChunk":
        return cls(
            repo=metadata["repo"],
            commit_sha=metadata["commit_sha"],
            file_path=metadata["file_path"],
            start_line=int(metadata["start_line"]),
            end_line=int(metadata["end_line"]),
            language=metadata["language"],
            kind=metadata["kind"],
            symbol_name=metadata.get("symbol_name") or None,    # "" -> None
            parent_symbol=metadata.get("parent_symbol") or None,
            text=text,
        )