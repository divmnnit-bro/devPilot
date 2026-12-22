from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Iterable, Optional, Sequence, Union

# A pasted trace is untrusted text. These caps keep the regexes fast on hostile or accidental huge input.
MAX_INPUT_CHARS = 1_000_000   # if longer, the END is kept: that is where the error is
MAX_LINE_CHARS = 2_000


class TraceParseError(ValueError):
    """The text holds no stack trace we can read."""


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Frame:
    """One line of a call stack."""
    file: str                          # the path exactly as the trace printed it (often from another machine)
    line: int
    function: str = ""                 # "<module>", "get_user", "Object.<anonymous>" ...
    column: Optional[int] = None       # JavaScript traces have it
    code: str = ""                     # the source line, when the trace printed it (Python does)
    repo_path: Optional[str] = None    # the same file inside the indexed repo; None = not in the repo

    @property
    def is_library(self) -> bool:
        return is_library_path(self.file)

    @property
    def location(self) -> str:
        return f"{self.file}:{self.line}" + (f":{self.column}" if self.column else "")


@dataclass(frozen=True)
class ParsedError:
    """An error with its call stack. Frames are ordered outermost first, so frames[-1] is where it was raised
    (for Python and JavaScript alike)."""
    language: str                      # "python" or "javascript"
    error_type: str                    # "KeyError", "TypeError" ... ("" if the trace was cut before it)
    message: str
    frames: tuple[Frame, ...] = ()
    cause: Optional["ParsedError"] = None
    cause_kind: str = ""               # "direct" (raise ... from ...) or "context" (raised while handling the cause)

    @property
    def headline(self) -> str:
        if self.error_type and self.message:
            return f"{self.error_type}: {self.message}"
        return self.error_type or self.message or "(unknown error)"

    @property
    def origin(self) -> Optional[Frame]:
        """The frame where the error was raised."""
        return self.frames[-1] if self.frames else None

    @property
    def project_frames(self) -> list[Frame]:
        """Frames inside the repo (needs attach_repo_paths), outermost first."""
        return [f for f in self.frames if f.repo_path]

    @property
    def suspects(self) -> list[Frame]:
        """Frames inside the repo, the one nearest to the failure first. This is where to start reading."""
        return list(reversed(self.project_frames))

    @property
    def chain(self) -> list["ParsedError"]:
        """This error, then its cause, then the cause's cause ..."""
        out, node = [], self
        while node is not None:
            out.append(node)
            node = node.cause
        return out

    @property
    def root(self) -> "ParsedError":
        """The first error in the chain: usually the real problem."""
        return self.chain[-1]

    def describe(self, max_frames: int = 10, _indent: str = "") -> str:
        """A short readable summary (used in prompts and in the CLI). '*' marks a frame inside the repo."""
        lines = [f"{_indent}{self.headline}"]
        shown = self.frames[-max_frames:]
        if len(self.frames) > len(shown):
            lines.append(f"{_indent}  ... {len(self.frames) - len(shown)} earlier frames not shown")
        for f in shown:
            mark = "*" if f.repo_path else " "
            where = f.repo_path or f.file
            lines.append(f"{_indent} {mark} {where}:{f.line}" + (f" in {f.function}" if f.function else ""))
            if f.code:
                lines.append(f"{_indent}       {f.code}")
        if self.cause:
            how = {"direct": "caused by", "context": "raised while handling"}.get(self.cause_kind, "after")
            lines.append(f"{_indent}  {how}:")
            lines.append(self.cause.describe(max_frames, _indent + "    "))
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Which frames are library code
# ---------------------------------------------------------------------------

_LIBRARY_DIRS = ("/site-packages/", "/dist-packages/", "/node_modules/")
_STDLIB = re.compile(r"(?i)(^|/)lib/python\d|/python\d+/lib/")   # /usr/lib/python3.12/..., ...\Python312\Lib\...


def is_library_path(path: str) -> bool:
    """True for code that is not the project's: installed packages, the standard library, runtime internals."""
    p = path.replace("\\", "/")
    if p.startswith(("<", "node:", "internal/")):   # <frozen importlib...>, <string>, node:internal/...
        return True
    padded = "/" + p.lstrip("/")
    return any(marker in padded for marker in _LIBRARY_DIRS) or bool(_STDLIB.search(p))


# ---------------------------------------------------------------------------
# Python tracebacks
# ---------------------------------------------------------------------------

_PY_HEADER = "Traceback (most recent call last):"
_PY_FILE = re.compile(r'^\s*File "(?P<file>.+?)", line (?P<line>\d+)(?:, in (?P<func>.+?))?\s*$')
_PY_EXC = re.compile(r"^(?P<type>[A-Za-z_][\w.]*)(?::(?:\s(?P<msg>.*))?)?$")
_CARET = re.compile(r"^[\^~+\s-]+$")       # the ^^^^ and ~~~^~~~ markers of Python 3.11+
_CHAINS = {
    "The above exception was the direct cause of the following exception:": "direct",
    "During handling of the above exception, another exception occurred:": "context",
}


def _parse_python(lines: Sequence[str]) -> list[ParsedError]:
    blocks: list[tuple[list[Frame], str, str, str]] = []   # frames, type, message, link to the previous block
    i, n = 0, len(lines)
    pending_link = ""
    while i < n:
        stripped = lines[i].strip()
        if stripped in _CHAINS:
            pending_link = _CHAINS[stripped]
            i += 1
            continue
        has_header = stripped == _PY_HEADER
        if not has_header and not _PY_FILE.match(lines[i]):
            i += 1
            continue
        if has_header:
            i += 1

        frames: list[Frame] = []
        while i < n:
            m = _PY_FILE.match(lines[i])
            if m:
                i += 1
                code = ""
                while i < n and lines[i][:1] in (" ", "\t") and not _PY_FILE.match(lines[i]):
                    text = lines[i].strip()
                    if not code and text and not _CARET.match(text) and not text.startswith("[Previous line repeated"):
                        code = text
                    i += 1
                frames.append(Frame(m["file"], int(m["line"]), (m["func"] or "").strip(), code=code))
            elif not lines[i].strip() or lines[i][:1] in (" ", "\t"):
                i += 1                       # blank or stray indented line inside the trace
            else:
                break

        etype = msg = ""
        if i < n and lines[i].strip() not in _CHAINS:
            m = _PY_EXC.match(lines[i])
            if m:
                etype, msg = m["type"], (m["msg"] or "")
                i += 1
                extra = []                   # a message can continue on the next lines, up to a blank line
                while i < n and lines[i].strip() and lines[i].strip() not in _CHAINS and lines[i].strip() != _PY_HEADER:
                    extra.append(lines[i].rstrip())
                    i += 1
                if extra:
                    msg = "\n".join([msg, *extra]).strip()
        if frames and (has_header or etype):
            blocks.append((frames, etype, msg, pending_link))
        pending_link = ""

    # Text order is: cause first, then the error it led to. A block with a link belongs to the previous chain.
    finals: list[ParsedError] = []
    current: Optional[ParsedError] = None
    for frames, etype, msg, link in blocks:
        if link and current is not None:
            current = ParsedError("python", etype, msg, tuple(frames), cause=current, cause_kind=link)
            finals[-1] = current
        else:
            current = ParsedError("python", etype, msg, tuple(frames))
            finals.append(current)
    return finals


# ---------------------------------------------------------------------------
# JavaScript (Node / V8 / browsers)
# ---------------------------------------------------------------------------

_JS_AT = re.compile(r"^\s+at\s")
_JS_FRAME = re.compile(r"^\s*at\s+(?:(?P<func>.+?)\s+\()?(?P<loc>.+?):(?P<line>\d+):(?P<col>\d+)\)?(?:\s*\{)?\s*$")
_JS_HEADER = re.compile(r"^(?:Uncaught\s+)?(?P<type>[A-Za-z_$][\w$.]*)(?:\s\[(?P<code>[^\]]+)\])?(?P<colon>:\s?(?P<msg>.*))?$")
_JS_CAUSE_PREFIX = re.compile(r"^\[cause\]:\s*")


def _clean_js_location(loc: str) -> str:
    loc = loc.strip()
    if loc.startswith("webpack-internal:///") or loc.startswith("webpack://"):
        loc = re.sub(r"^webpack(?:-internal)?:///?", "", loc)
    elif re.match(r"^https?://", loc):
        loc = re.sub(r"^https?://[^/]+", "", loc)
    else:
        loc = re.sub(r"^file://", "", loc)
        loc = re.sub(r"^/([A-Za-z]:/)", r"\1", loc)    # file:///C:/x -> C:/x
    return loc.split("?", 1)[0]


def _parse_js_frame(line: str) -> Optional[Frame]:
    m = _JS_FRAME.match(line)
    if not m:
        return None                                    # e.g. "at new Promise (<anonymous>)": no file, no line
    func = (m["func"] or "").strip()
    if func.startswith("async "):
        func = func[len("async "):]
    return Frame(_clean_js_location(m["loc"]), int(m["line"]), func, column=int(m["col"]))


def _parse_js_header(block: Sequence[str]) -> tuple[str, str, bool]:
    """From the lines just above a run of 'at' lines: (error type, message, is a [cause] of the previous error)."""
    for idx, raw in enumerate(block):
        text = raw.strip()
        is_cause = bool(_JS_CAUSE_PREFIX.match(text))
        text = _JS_CAUSE_PREFIX.sub("", text)
        m = _JS_HEADER.match(text)
        if not m:
            continue
        etype = m["type"]
        if not m["colon"] and not m["code"] and not re.search(r"(Error|Exception)$", etype):
            continue                                   # a bare word that is not an error name
        msg = "\n".join([m["msg"] or "", *[b.rstrip() for b in block[idx + 1:]]]).strip()
        return etype, msg, is_cause
    return "", (block[-1].strip() if block else ""), False


def _parse_javascript(lines: Sequence[str]) -> list[ParsedError]:
    groups: list[list[ParsedError]] = []               # each group: [outer error, its cause, the cause's cause ...]
    i, n = 0, len(lines)
    while i < n:
        if not _JS_AT.match(lines[i]):
            i += 1
            continue
        start = i
        frames = []
        while i < n and _JS_AT.match(lines[i]):
            frame = _parse_js_frame(lines[i])
            if frame:
                frames.append(frame)
            i += 1
        j = start - 1
        while j >= 0 and lines[j].strip() and not _JS_AT.match(lines[j]):
            j -= 1
        etype, msg, is_cause = _parse_js_header(lines[j + 1:start])
        if not frames and not etype:
            continue
        err = ParsedError("javascript", etype, msg, tuple(reversed(frames)))   # V8 prints innermost first
        if is_cause and groups:
            groups[-1].append(err)
        else:
            groups.append([err])

    finals = []
    for group in groups:
        node = group[-1]
        for outer in reversed(group[:-1]):             # fold: outer.cause = next, from the inside out
            node = replace(outer, cause=node, cause_kind="direct")
        finals.append(node)
    return finals


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _prepare(text: str) -> list[str]:
    if len(text) > MAX_INPUT_CHARS:
        text = text[-MAX_INPUT_CHARS:]
    text = _ANSI.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    return [line[:MAX_LINE_CHARS] for line in text.split("\n")]


def parse_all(text: str, language: Optional[str] = None) -> list[ParsedError]:
    """Every error in the text, in order. Chained errors (a cause and what it led to) count as one.
    language: "python" or "javascript" to force one; by default Python is tried first, then JavaScript."""
    lines = _prepare(text)
    if language in (None, "python"):
        found = _parse_python(lines)
        if found or language == "python":
            return found
    if language in (None, "javascript", "js", "node"):
        return _parse_javascript(lines)
    raise ValueError(f"Unsupported language {language!r}. Use 'python' or 'javascript'.")


def parse_stacktrace(text: str, language: Optional[str] = None) -> ParsedError:
    """The error in the text. If there are several (a log with repeated failures), the last one."""
    errors = parse_all(text, language)
    if not errors:
        raise TraceParseError(
            "No stack trace found. Paste the full error output, starting from the 'Traceback (most recent call last):' "
            "line (Python) or the 'Error: ...' line with the 'at ...' lines under it (Node/JavaScript)."
        )
    return errors[-1]


# ---------------------------------------------------------------------------
# Mapping frames onto files of the indexed repo
# ---------------------------------------------------------------------------

def _norm_path(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def _is_absolute(path: str) -> bool:
    return path.startswith("/") or bool(re.match(r"^[A-Za-z]:/", path))


class RepoFiles:
    """The file paths of the indexed repo, for matching trace paths to them."""

    def __init__(self, paths: Iterable[str]):
        self.paths = sorted({_norm_path(p) for p in paths})
        self._by_name: dict[str, list[str]] = defaultdict(list)
        for p in self.paths:
            self._by_name[p.rsplit("/", 1)[-1]].append(p)

    def locate(self, trace_path: str, roots: Iterable[str] = ()) -> Optional[str]:
        """The repo file this trace path points at, or None.

        The trace comes from another machine (/app/src/users.py), so paths are compared by their tail:
        the repo path 'src/users.py' matches '/app/src/users.py'. The longest tail wins. A match on the
        bare file name alone counts only if that name is unique in the repo (a stray utils.py in some
        other folder must not be claimed by the repo's own utils.py). Library code never matches.
        `roots` are folders known to hold the repo on that machine ('/app/'): '/app/utils.py' is then
        exactly the repo's 'utils.py', even though the name alone is ambiguous.
        """
        if is_library_path(trace_path):
            return None
        p = _norm_path(trace_path)
        candidates = self._by_name.get(p.rsplit("/", 1)[-1], [])
        for root in roots:
            if root and p.startswith(root) and p[len(root):] in candidates:
                return p[len(root):]
        best, best_depth = None, 0
        for repo_path in candidates:
            depth = repo_path.count("/") + 1
            if p == repo_path or p.endswith("/" + repo_path):
                match_depth = depth                    # the repo path is the tail of the trace path
            elif not _is_absolute(p) and repo_path.endswith("/" + p):
                match_depth = p.count("/") + 1         # a relative trace path is the tail of the repo path
            else:
                continue
            if match_depth > best_depth:
                best, best_depth = repo_path, match_depth
        if best is not None and best_depth == 1 and len(candidates) > 1 and "/" in p:
            return None                                # only the file name matched, and the name is not unique
        return best


def attach_repo_paths(error: ParsedError, repo_files: Union[RepoFiles, Iterable[str]]) -> ParsedError:
    """A copy of the error where each frame inside the repo carries its repo path (also for its causes)."""
    files = repo_files if isinstance(repo_files, RepoFiles) else RepoFiles(repo_files)
    # First learn where the repo lives on the machine that produced the trace ('/app/'), from the frames
    # that match without doubt; then use that to place the frames whose file name alone is ambiguous.
    roots: set[str] = set()
    for err in error.chain:
        for f in err.frames:
            found = files.locate(f.file)
            p = _norm_path(f.file)
            if found and p.endswith("/" + found):
                roots.add(p[: -len(found)])
    return _attach(error, files, sorted(roots, key=len, reverse=True))


def _attach(error: ParsedError, files: RepoFiles, roots: Sequence[str]) -> ParsedError:
    frames = tuple(replace(f, repo_path=files.locate(f.file, roots)) for f in error.frames)
    cause = _attach(error.cause, files, roots) if error.cause else None
    return replace(error, frames=frames, cause=cause)