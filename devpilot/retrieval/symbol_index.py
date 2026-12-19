from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Iterable, Optional

from ..ingestion.models import CodeChunk
from ..store.vectorstore import CodeStore

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Words that introduce a definition in the languages devpilot chunks
_DEF_WORDS = r"(?:def|class|function|func|fn|interface|struct|enum|trait|type)"


def _normalize(name: str) -> str:
    """'validate_token', 'validateToken' and 'ValidateToken' all become 'validatetoken'."""
    return name.replace("_", "").lower()


def _is_comment(stripped: str) -> bool:
    return stripped.startswith(("#", "//", "/*", "* ", "*/")) or stripped == "*"


def _clean_path(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


@dataclass(frozen=True)
class Definition:
    """Where a function, method or class is defined."""

    name: str
    kind: str
    file_path: str
    start_line: int
    end_line: int
    parent: Optional[str]    # the class a method lives in
    match: str               # how the name matched: exact | normalized | partial
    chunk: CodeChunk         # the first chunk of the definition (its code)

    @property
    def qualified_name(self) -> str:
        return f"{self.parent}.{self.name}" if self.parent else self.name

    @property
    def citation(self) -> str:
        return f"{self.file_path}:{self.start_line}-{self.end_line}"


@dataclass(frozen=True)
class Reference:
    """One line of code that uses a name (a call, an import, an argument ...)."""

    file_path: str
    line: int
    text: str                  # the line, stripped
    container: Optional[str]   # the function/method/class this line is inside, if any
    is_call: bool              # looks like `name(`
    chunk: CodeChunk

    @property
    def citation(self) -> str:
        return f"{self.file_path}:{self.line}"


class SymbolIndex:
    """Find where things are defined and where they are used. In memory, no API calls.

    Meaning-based search is weak at "where is X called?" and "where is X defined?".
    This answers them exactly: definitions come from the chunks' symbol names,
    references come from an index of every identifier on every line of code.
    """

    def __init__(self, chunks: Iterable[CodeChunk]):
        self.chunks = list(chunks)
        self._lines = [c.text.splitlines() for c in self.chunks]
        self._defs = self._build_definitions()
        # identifier -> [(chunk index, line offset inside the chunk)]
        self._occurrences: dict[str, list[tuple[int, int]]] = {}
        seen: set[tuple[str, int]] = set()    # overlapping chunks must not count a line twice
        for ci, chunk in enumerate(self.chunks):
            for offset, line in enumerate(self._lines[ci]):
                key = (chunk.file_path, chunk.start_line + offset)
                if key in seen or _is_comment(line.strip()):
                    continue
                seen.add(key)
                for ident in set(_IDENT.findall(line)):
                    self._occurrences.setdefault(ident, []).append((ci, offset))

    @classmethod
    def from_store(cls, store: CodeStore) -> "SymbolIndex":
        return cls(store.all_chunks())

    # ---------- definitions ----------

    def _build_definitions(self) -> list[Definition]:
        """One Definition per function/class. A long one is stored as several chunks: merge them."""
        named = [c for c in self.chunks if c.symbol_name]
        named.sort(key=lambda c: (c.file_path, c.parent_symbol or "", c.symbol_name or "", c.kind, c.start_line))
        defs: list[Definition] = []
        for c in named:
            last = defs[-1] if defs else None
            if (last and (last.file_path, last.parent, last.name, last.kind)
                    == (c.file_path, c.parent_symbol, c.symbol_name, c.kind)
                    and c.start_line <= last.end_line + 1):
                defs[-1] = replace(last, end_line=max(last.end_line, c.end_line))
            else:
                defs.append(Definition(c.symbol_name, c.kind, c.file_path, c.start_line,
                                       c.end_line, c.parent_symbol, "exact", c))
        defs.sort(key=lambda d: (d.file_path, d.start_line))
        return defs

    def find_definitions(self, name: str, limit: int = 10) -> list[Definition]:
        """Where `name` is defined. Accepts 'func', 'Class.method', or a rough spelling.

        Tries an exact name first, then the same name ignoring case and underscores
        (validateToken ~ validate_token), then names that merely contain it. Only the
        first level that finds anything is returned; each result says which level matched.
        """
        parent, _, short = name.strip().rpartition(".")
        if not short:
            return []

        def parent_ok(d: Definition) -> bool:
            return not parent or (d.parent is not None and _normalize(d.parent) == _normalize(parent))

        want = _normalize(short)
        levels = [
            ("exact", lambda d: d.name == short),
            ("normalized", lambda d: _normalize(d.name) == want),
            ("partial", lambda d: len(want) >= 3 and want in _normalize(d.name)),
        ]
        for match, test in levels:
            found = [replace(d, match=match) for d in self._defs if parent_ok(d) and test(d)]
            if found:
                return found[:limit]
        return []

    def outline(self, file_path: str) -> list[Definition]:
        """Everything defined in one file, in order."""
        path = _clean_path(file_path)
        return [d for d in self._defs if d.file_path == path]

    # ---------- references ----------

    def find_references(self, name: str) -> list[Reference]:
        """Every line that uses `name` as a whole word (definition lines and comments excluded)."""
        short = name.strip().rpartition(".")[2]
        if not short:
            return []
        is_def_line = re.compile(rf"\b{_DEF_WORDS}\s+{re.escape(short)}\b")
        is_call = re.compile(rf"\b{re.escape(short)}\s*\(")
        refs: list[Reference] = []
        for ci, offset in self._occurrences.get(short, []):
            chunk, line = self.chunks[ci], self._lines[ci][offset]
            if is_def_line.search(line):
                continue
            container = None
            if chunk.symbol_name:
                container = f"{chunk.parent_symbol}.{chunk.symbol_name}" if chunk.parent_symbol else chunk.symbol_name
            refs.append(Reference(chunk.file_path, chunk.start_line + offset, line.strip(),
                                  container, bool(is_call.search(line)), chunk))
        refs.sort(key=lambda r: (r.file_path, r.line))
        return refs