from __future__ import annotations

from collections import defaultdict
from typing import Callable, Optional, Sequence

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..ingestion.models import CodeChunk
from ..store.vectorstore import CodeStore
from .hybrid import HybridSearch
from .keyword_search import KeywordIndex
from .reranker import HeuristicReranker, Reranker
from .symbol_index import SymbolIndex, _clean_path
from .vector_search import Retriever, VectorSearch

MAX_OUTPUT_CHARS = 6000     # one tool result never exceeds this (it goes into the model's context)
MAX_SNIPPET_CHARS = 1500    # one code excerpt inside a result
MAX_READ_LINES = 150
MAX_RESULTS = 10


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "\n... (truncated)"


def _label(c: CodeChunk) -> str:
    kind = f" ({c.kind} {c.parent_symbol + '.' if c.parent_symbol else ''}{c.symbol_name})" if c.symbol_name else ""
    return f"{c.citation()}{kind}"


def _excerpt(n: int, c: CodeChunk) -> str:
    return f"[{n}] {_label(c)}\n```{c.language}\n{_clip(c.text, MAX_SNIPPET_CHARS)}\n```"


def _fit(header: str, parts: list[str], limit: int = MAX_OUTPUT_CHARS) -> str:
    """Join parts under a character budget and say how many did not fit."""
    out, used = [header], len(header)
    for i, part in enumerate(parts):
        if used + len(part) + 2 > limit and i > 0:
            out.append(f"... {len(parts) - i} more not shown (output limit). Narrow the request to see them.")
            break
        out.append(part)
        used += len(part) + 2
    return "\n\n".join(out)


def _safe(fn: Callable[..., str]) -> Callable[..., str]:
    """A tool never raises into the agent: it returns the problem as text so the agent can adapt."""
    def wrapper(*args, **kwargs) -> str:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            return f"Tool error ({type(exc).__name__}): {exc}"
    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


class CodeToolkit:
    """Search and read tools over one indexed repo, for an agent to call.

    Everything comes from the index (no disk or network access), results are size-limited,
    and every chunk handed to the agent is remembered in `retrieved`, so the final answer's
    citations can be checked against what the agent really saw.
    The code in results is DATA from the repo; it must never be treated as instructions.
    """

    def __init__(self, search: Retriever, symbols: SymbolIndex, chunks: Sequence[CodeChunk]):
        self.search = search
        self.symbols = symbols
        self._by_file: dict[str, list[CodeChunk]] = defaultdict(list)
        for c in chunks:
            self._by_file[c.file_path].append(c)
        for file_chunks in self._by_file.values():
            file_chunks.sort(key=lambda c: c.start_line)
        self._retrieved: dict[str, CodeChunk] = {}

    @classmethod
    def from_store(cls, store: CodeStore, reranker: Optional[Reranker] = None) -> "CodeToolkit":
        chunks = store.all_chunks()
        symbols = SymbolIndex(chunks)
        hybrid = HybridSearch(VectorSearch(store), KeywordIndex(chunks), symbols,
                              reranker=reranker if reranker is not None else HeuristicReranker())
        return cls(hybrid, symbols, chunks)

    # ---------- memory of what the agent has seen ----------

    @property
    def retrieved(self) -> list[CodeChunk]:
        """Every chunk any tool has returned so far (for verifying citations)."""
        return list(self._retrieved.values())

    def _remember(self, *chunks: CodeChunk) -> None:
        for c in chunks:
            self._retrieved[c.chunk_id] = c

    def reset(self) -> None:
        """Forget what was retrieved. Call it before each new question, so citations are checked per question."""
        self._retrieved.clear()

    def _similar_files(self, path: str) -> list[str]:
        base = path.rsplit("/", 1)[-1]
        found = [f for f in self._by_file if f == base or f.endswith("/" + base)]
        found += [f for f in self._by_file if base and base in f and f not in found]
        return sorted(found)[:5]

    # ---------- the tools ----------

    @_safe
    def search_code(self, query: str, k: int = 6) -> str:
        """Find the code most relevant to a question or keywords (meaning + exact words + names)."""
        if not query.strip():
            return "Give a question or some keywords to search for."
        hits = self.search.search(query, k=max(1, min(int(k), MAX_RESULTS)))
        if not hits:
            return f"No code found for {query!r}. Try different words, or a function or class name."
        self._remember(*(h.chunk for h in hits))
        parts = [_excerpt(i, h.chunk) for i, h in enumerate(hits, 1)]
        return _fit(f"{len(hits)} result(s) for {query!r}, best first:", parts)

    @_safe
    def find_definition(self, name: str) -> str:
        """Where a function, method or class is defined, with its code. Accepts 'name' or 'Class.method'."""
        defs = self.symbols.find_definitions(name, limit=5)
        if not defs:
            return f"No definition named {name!r}. Try search_code to find it by meaning."
        self._remember(*(d.chunk for d in defs))
        parts = []
        for i, d in enumerate(defs, 1):
            note = "" if d.match == "exact" else f"  [{d.match} match for {name!r}]"
            span = d.citation if d.end_line == d.chunk.end_line else f"{d.citation} (long: first part shown, use read_lines for the rest)"
            parts.append(f"[{i}] {span}  {d.kind} {d.qualified_name}{note}\n"
                         f"```{d.chunk.language}\n{_clip(d.chunk.text, MAX_SNIPPET_CHARS)}\n```")
        return _fit(f"{len(defs)} definition(s) of {name!r}:", parts)

    @_safe
    def find_references(self, name: str, limit: int = 15) -> str:
        """Every line that uses a name (calls, imports, arguments), with the function each line is in."""
        refs = self.symbols.find_references(name)
        if not refs:
            return f"No references to {name!r} found (definition lines and comments are not counted)."
        limit = max(1, min(int(limit), 40))
        shown = refs[:limit]
        self._remember(*(r.chunk for r in shown))
        lines = [f"{r.citation}  {'call' if r.is_call else 'use '}"
                 f"{('  in ' + r.container) if r.container else ''}:  {r.text[:120]}" for r in shown]
        more = f"\n... and {len(refs) - limit} more (raise limit to see them)" if len(refs) > limit else ""
        return _clip(f"{len(refs)} reference(s) to {name!r}:\n" + "\n".join(lines) + more, MAX_OUTPUT_CHARS)

    @_safe
    def file_outline(self, path: str) -> str:
        """The functions, classes and methods defined in one file, with line ranges."""
        path = _clean_path(path)
        outline = self.symbols.outline(path)
        if not outline:
            if path in self._by_file:
                return f"{path} is indexed but defines no functions or classes."
            similar = self._similar_files(path)
            hint = f" Did you mean: {', '.join(similar)}?" if similar else ""
            return f"No file {path!r} in the index.{hint}"
        self._remember(*(d.chunk for d in outline))
        lines = [f"{d.start_line}-{d.end_line}  {d.kind} {d.qualified_name}" for d in outline]
        return _clip(f"{path} defines {len(outline)} item(s):\n" + "\n".join(lines), MAX_OUTPUT_CHARS)

    @_safe
    def read_lines(self, path: str, start_line: int = 1, end_line: Optional[int] = None) -> str:
        """Read a range of lines from a file (at most 150 at a time), with line numbers."""
        path = _clean_path(path)
        file_chunks = self._by_file.get(path)
        if not file_chunks:
            similar = self._similar_files(path)
            hint = f" Did you mean: {', '.join(similar)}?" if similar else ""
            return f"No file {path!r} in the index.{hint}"
        start = max(1, int(start_line))
        end = int(end_line) if end_line else start + MAX_READ_LINES - 1
        if end < start:
            start, end = end, start
        capped = end - start + 1 > MAX_READ_LINES
        end = min(end, start + MAX_READ_LINES - 1)

        lines: dict[int, str] = {}
        used: list[CodeChunk] = []
        for c in file_chunks:
            if c.end_line < start or c.start_line > end:
                continue
            used.append(c)
            for offset, text in enumerate(c.text.splitlines()):
                n = c.start_line + offset
                if start <= n <= end:
                    lines.setdefault(n, text)
        if not lines:
            first, last = file_chunks[0].start_line, file_chunks[-1].end_line
            return f"{path} has no indexed code in lines {start}-{end} (it has code in lines {first}-{last})."
        self._remember(*used)

        out, previous = [], None
        for n in sorted(lines):
            if previous is not None and n != previous + 1:
                out.append("      | ...")
            out.append(f"{n:>5} | {lines[n]}")
            previous = n
        header = f"{path}:{min(lines)}-{max(lines)}"
        note = f"\n(limited to {MAX_READ_LINES} lines; ask for the next range to continue)" if capped else ""
        return _clip(header + "\n" + "\n".join(out) + note, MAX_OUTPUT_CHARS)

    # ---------- as LangChain tools ----------

    def as_tools(self) -> list[StructuredTool]:
        """The same functions as LangChain tools, with descriptions the model reads to pick one."""
        specs = [
            (self.search_code, SearchCodeArgs,
             "Search the repository for code relevant to a question or keywords. Combines meaning, exact "
             "words and names. Use it first to find where something happens. Returns code excerpts with "
             "file:line citations."),
            (self.find_definition, FindDefinitionArgs,
             "Find where a function, method or class is defined, and show its code. Use it when you know "
             "the name, e.g. 'ensure_index' or 'CodeStore.sync'."),
            (self.find_references, FindReferencesArgs,
             "List every line that uses a function, class or variable name, and which function each line "
             "is in. Use it to answer 'where is X called or used?'."),
            (self.file_outline, FileOutlineArgs,
             "List the functions, classes and methods in one file with their line ranges. Use it to get "
             "your bearings in a file before reading it."),
            (self.read_lines, ReadLinesArgs,
             "Read a range of lines from a file (max 150 at a time). Use it to see the code around a "
             "search result or the rest of a long function."),
        ]
        return [StructuredTool.from_function(func=fn, name=fn.__name__, description=desc, args_schema=schema)
                for fn, schema, desc in specs]


class SearchCodeArgs(BaseModel):
    query: str = Field(description="A question or keywords, e.g. 'how are retries handled' or 'validate_token'")
    k: int = Field(default=6, description="How many results to return (1-10)")


class FindDefinitionArgs(BaseModel):
    name: str = Field(description="Function, method or class name, e.g. 'ensure_index' or 'CodeStore.sync'")


class FindReferencesArgs(BaseModel):
    name: str = Field(description="The name to look up, e.g. 'staleness_reason'")
    limit: int = Field(default=15, description="Maximum lines to list (1-40)")


class FileOutlineArgs(BaseModel):
    path: str = Field(description="File path as shown in citations, e.g. 'devpilot/indexer.py'")


class ReadLinesArgs(BaseModel):
    path: str = Field(description="File path as shown in citations, e.g. 'devpilot/indexer.py'")
    start_line: int = Field(default=1, description="First line to read (1-based)")
    end_line: Optional[int] = Field(default=None, description="Last line to read; default is 150 lines from start")