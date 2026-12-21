from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from ..ingestion.models import CodeChunk

# [path/to/file.py:12-30] or [path/to/file.py:12]  (a hyphen or an en dash between the numbers)
_CITATION = re.compile(r"\[([^\[\]\n:]+?):(\d+)(?:\s*[-\u2013]\s*(\d+))?\]")


@dataclass(frozen=True)
class Citation:
    file_path: str
    start: int
    end: int

    @property
    def text(self) -> str:
        return f"{self.file_path}:{self.start}" if self.start == self.end else f"{self.file_path}:{self.start}-{self.end}"


@dataclass(frozen=True)
class CitationCheck:
    valid: list[Citation]     # point at code the agent really retrieved
    invalid: list[Citation]   # point at a file or lines it never saw (likely invented)


def _clean_path(path: str) -> str:
    path = path.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_citations(text: str) -> list[Citation]:
    """Every [file:lines] citation in the text, without duplicates, in order of appearance."""
    found: dict[Citation, None] = {}
    for m in _CITATION.finditer(text):
        start = int(m.group(2))
        end = int(m.group(3)) if m.group(3) else start
        if end < start:
            start, end = end, start
        found[Citation(_clean_path(m.group(1)), start, end)] = None
    return list(found)


def check_citations(text: str, retrieved: Iterable[CodeChunk]) -> CitationCheck:
    """Split the citations in `text` into those backed by retrieved code and those that are not.

    A citation is valid if the same file was retrieved and the cited lines overlap a retrieved
    chunk. (Overlap, not containment: a model that saw lines 12-28 may reasonably cite 10-30.)
    """
    spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for c in retrieved:
        spans[c.file_path].append((c.start_line, c.end_line))

    valid, invalid = [], []
    for cit in parse_citations(text):
        backed = any(s <= cit.end and e >= cit.start for s, e in spans.get(cit.file_path, ()))
        (valid if backed else invalid).append(cit)
    return CitationCheck(valid, invalid)