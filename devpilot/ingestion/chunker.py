from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from .models import ChunkKind, CodeChunk

MAX_CHUNK_CHARS = 3000   # chunks bigger than this get split
WINDOW_LINES = 60        # fallback splitter: lines per window
WINDOW_OVERLAP = 10      # fallback splitter: lines shared between windows


# --------------------------------------------------------------------------
# Language configuration: which tree-sitter node types mean what
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class LangSpec:
    functions: frozenset      # top-level function definitions
    classes: frozenset        # class definitions
    methods: frozenset        # what counts as a method inside a class body
    other_defs: frozenset     # interfaces, type aliases, enums...
    var_decls: frozenset      # `const f = () => ...` style declarations
    wrappers: dict = field(default_factory=dict)  # wrapper node type -> field holding the real definition


PYTHON = LangSpec(
    functions=frozenset({"function_definition"}),
    classes=frozenset({"class_definition"}),
    methods=frozenset({"function_definition"}),
    other_defs=frozenset(),
    var_decls=frozenset(),
    wrappers={"decorated_definition": "definition"},
)

JAVASCRIPT = LangSpec(
    functions=frozenset({"function_declaration", "generator_function_declaration"}),
    classes=frozenset({"class_declaration"}),
    methods=frozenset({"method_definition"}),
    other_defs=frozenset(),
    var_decls=frozenset({"lexical_declaration", "variable_declaration"}),
    wrappers={"export_statement": "declaration"},
)

TYPESCRIPT = LangSpec(
    functions=JAVASCRIPT.functions,
    classes=frozenset({"class_declaration", "abstract_class_declaration"}),
    methods=JAVASCRIPT.methods,
    other_defs=frozenset({"interface_declaration", "type_alias_declaration", "enum_declaration"}),
    var_decls=JAVASCRIPT.var_decls,
    wrappers=JAVASCRIPT.wrappers,
)

SPECS = {
    "python": PYTHON,
    "javascript": JAVASCRIPT,
    "typescript": TYPESCRIPT,
    "tsx": TYPESCRIPT,
}

FUNCTION_VALUE_TYPES = {"arrow_function", "function_expression", "function"}


@lru_cache(maxsize=None)
def _get_parser(language: str) -> Parser:
    if language == "python":
        lang = Language(tree_sitter_python.language())
    elif language == "javascript":
        lang = Language(tree_sitter_javascript.language())
    elif language == "typescript":
        lang = Language(tree_sitter_typescript.language_typescript())
    elif language == "tsx":
        lang = Language(tree_sitter_typescript.language_tsx())
    else:
        raise ValueError(f"No parser for language: {language}")
    return Parser(lang)


# --------------------------------------------------------------------------
# Per-file context + low-level helpers (all row numbers here are 0-based)
# --------------------------------------------------------------------------

@dataclass
class _Ctx:
    lines: list
    file_path: str
    language: str
    repo: str
    commit_sha: str

    def make_chunk(self, start: int, end: int, kind: ChunkKind,
                   name: Optional[str], parent: Optional[str]) -> CodeChunk:
        return CodeChunk(
            repo=self.repo,
            commit_sha=self.commit_sha,
            file_path=self.file_path,
            start_line=start + 1,   # the ONE place 0-based rows become 1-based lines
            end_line=end + 1,
            language=self.language,
            kind=kind,
            symbol_name=name,
            parent_symbol=parent,
            text="\n".join(self.lines[start:end + 1]),
        )


def _rows(node: Node) -> tuple[int, int]:
    """First and last row (0-based, inclusive) that a node occupies."""
    start = node.start_point[0]
    end = node.end_point[0]
    # A node that ends at column 0 really ended on the previous line
    if node.end_point[1] == 0 and end > start:
        end -= 1
    return start, end


def _size(ctx: _Ctx, start: int, end: int) -> int:
    return sum(len(line) + 1 for line in ctx.lines[start:end + 1])


def _name_of(node: Node) -> Optional[str]:
    name_node = node.child_by_field_name("name")
    return name_node.text.decode("utf-8") if name_node is not None else None


def _split_rows(ctx: _Ctx, start: int, end: int) -> list[tuple[int, int]]:
    """Cut rows [start, end] into pieces of at most MAX_CHUNK_CHARS, on line boundaries."""
    pieces = []
    piece_start, size = start, 0
    for row in range(start, end + 1):
        line_len = len(ctx.lines[row]) + 1
        if size + line_len > MAX_CHUNK_CHARS and row > piece_start:
            pieces.append((piece_start, row - 1))
            piece_start, size = row, 0
        size += line_len
    pieces.append((piece_start, end))
    return pieces


def _make(ctx: _Ctx, start: int, end: int, kind: ChunkKind,
          name: Optional[str], parent: Optional[str]) -> list[CodeChunk]:
    """Turn a row range into one or more chunks: trims blank edges, splits if too big."""
    while start <= end and not ctx.lines[start].strip():
        start += 1
    while end >= start and not ctx.lines[end].strip():
        end -= 1
    if start > end:
        return []
    return [ctx.make_chunk(a, b, kind, name, parent) for a, b in _split_rows(ctx, start, end)]


def _emit_uncovered(ctx: _Ctx, start: int, end: int, covered: list[tuple[int, int]],
                    kind: ChunkKind, name: Optional[str], parent: Optional[str]) -> list[CodeChunk]:
    """Chunk every run of lines in [start, end] that no definition already covers."""
    covered_rows = set()
    for a, b in covered:
        covered_rows.update(range(a, b + 1))

    chunks, run_start = [], None
    for row in range(start, end + 2):          # end + 1 acts as a sentinel
        is_covered = row > end or row in covered_rows
        if not is_covered and run_start is None:
            run_start = row
        elif is_covered and run_start is not None:
            chunks += _make(ctx, run_start, row - 1, kind, name, parent)
            run_start = None
    return chunks


# --------------------------------------------------------------------------
# AST chunking
# --------------------------------------------------------------------------

def _unwrap(node: Node, spec: LangSpec) -> Node:
    """Python's decorated_definition / JS's export_statement wrap the real definition."""
    field_name = spec.wrappers.get(node.type)
    if field_name:
        inner = node.child_by_field_name(field_name)
        if inner is not None:
            return inner
    return node


def _classify(inner: Node, spec: LangSpec) -> Optional[tuple[ChunkKind, Optional[str]]]:
    """Is this node a top-level definition we chunk on? Returns (kind, name) or None."""
    t = inner.type
    if t in spec.functions:
        return "function", _name_of(inner)
    if t in spec.classes:
        return "class", _name_of(inner)
    if t in spec.other_defs:
        return "other", _name_of(inner)
    if t in spec.var_decls:  # const handler = () => { ... }
        for declarator in inner.children:
            if declarator.type != "variable_declarator":
                continue
            value = declarator.child_by_field_name("value")
            if value is not None and value.type in FUNCTION_VALUE_TYPES:
                return "function", _name_of(declarator)
    return None


def _emit_class(ctx: _Ctx, spec: LangSpec, outer: Node, inner: Node, name: Optional[str]) -> list[CodeChunk]:
    start, end = _rows(outer)
    if _size(ctx, start, end) <= MAX_CHUNK_CHARS:
        return _make(ctx, start, end, "class", name, None)

    # Big class: one chunk per method, plus chunks for the header / class-level code
    body = inner.child_by_field_name("body")
    method_ranges, chunks = [], []
    if body is not None:
        for child in body.children:
            real = _unwrap(child, spec)
            if real.type in spec.methods:
                m_start, m_end = _rows(child)   # `child` keeps the decorators in range
                method_ranges.append((m_start, m_end))
                chunks += _make(ctx, m_start, m_end, "method", _name_of(real), name)

    if not method_ranges:  # nothing to split on: fall back to size-based splitting
        return _make(ctx, start, end, "class", name, None)

    chunks += _emit_uncovered(ctx, start, end, method_ranges, "class", name, None)
    return chunks


def _chunk_with_ast(ctx: _Ctx, text: str) -> list[CodeChunk]:
    spec = SPECS[ctx.language]
    root = _get_parser(ctx.language).parse(text.encode("utf-8")).root_node

    chunks, covered = [], []
    for node in root.children:
        inner = _unwrap(node, spec)
        info = _classify(inner, spec)
        if info is None:
            continue
        kind, name = info
        start, end = _rows(node)
        covered.append((start, end))
        if kind == "class":
            chunks += _emit_class(ctx, spec, node, inner, name)
        else:
            chunks += _make(ctx, start, end, kind, name, None)

    # imports, constants, top-level statements: everything not inside a definition
    chunks += _emit_uncovered(ctx, 0, len(ctx.lines) - 1, covered, "module", None, None)
    return chunks


# --------------------------------------------------------------------------
# Fallback chunking (markdown, json, yaml, unsupported languages)
# --------------------------------------------------------------------------

def _chunk_by_windows(ctx: _Ctx) -> list[CodeChunk]:
    n = len(ctx.lines)
    step = WINDOW_LINES - WINDOW_OVERLAP
    chunks, start = [], 0
    while start < n:
        end = min(start + WINDOW_LINES, n) - 1
        chunks += _make(ctx, start, end, "other", None, None)
        if end >= n - 1:
            break
        start += step
    return chunks


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def chunk_file(text: str, file_path: str, language: str, repo: str, commit_sha: str) -> list[CodeChunk]:
    """Split one file's text into CodeChunks, sorted by position."""
    text = text.replace("\r\n", "\n")   # keeps our row numbers identical to tree-sitter's
    if not text.strip():
        return []

    # split("\n"), NOT splitlines(): splitlines also breaks on characters tree-sitter
    # does not treat as line ends, which would shift every row number after them
    ctx = _Ctx(text.split("\n"), file_path, language, repo, commit_sha)

    if language in SPECS:
        chunks = _chunk_with_ast(ctx, text)
    else:
        chunks = _chunk_by_windows(ctx)

    return sorted(chunks, key=lambda c: (c.start_line, c.end_line))