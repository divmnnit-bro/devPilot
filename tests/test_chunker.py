from devpilot.ingestion import chunker
from devpilot.ingestion.chunker import chunk_file


def run(text, language="python", path="app/mod.py"):
    chunks = chunk_file(text, path, language, repo="demo", commit_sha="abc123")
    # Invariant for EVERY test: a chunk's text is exactly the file lines it claims to cover.
    original = text.replace("\r\n", "\n").split("\n")
    for c in chunks:
        assert "\n".join(original[c.start_line - 1:c.end_line]) == c.text, c.citation()
    return chunks


def summary(chunks):
    return [(c.kind, c.symbol_name, c.parent_symbol, c.start_line, c.end_line) for c in chunks]


PY_SOURCE = '''\
import os

LIMIT = 10


class Greeter:
    def hello(self):
        return "hi"

    def bye(self):
        return "bye"


def add(a, b):
    return a + b


if __name__ == "__main__":
    print(add(1, 2))
'''


def test_python_functions_classes_and_module_code():
    got = summary(run(PY_SOURCE))
    assert got == [
        ("module", None, None, 1, 3),            # import os / LIMIT = 10
        ("class", "Greeter", None, 6, 11),       # small class stays in one chunk
        ("function", "add", None, 14, 15),
        ("module", None, None, 18, 19),          # the __main__ block
    ]


def test_decorated_function_starts_at_decorator():
    src = "import x\n\n@cache\n@retry(3)\ndef load():\n    return 1\n"
    chunks = run(src)
    fn = [c for c in chunks if c.kind == "function"][0]
    assert fn.symbol_name == "load"
    assert (fn.start_line, fn.end_line) == (3, 6)
    assert fn.text.startswith("@cache")


def test_big_class_splits_into_header_and_methods(monkeypatch):
    monkeypatch.setattr(chunker, "MAX_CHUNK_CHARS", 90)
    src = (
        "class Big:\n"
        '    """Doc."""\n'
        "    flag = True\n"
        "\n"
        "    def one(self):\n"
        "        return 1\n"
        "\n"
        "    def two(self):\n"
        "        return 2\n"
    )
    got = summary(run(src))
    assert ("class", "Big", None, 1, 3) in got                 # header + class attribute
    assert ("method", "one", "Big", 5, 6) in got
    assert ("method", "two", "Big", 8, 9) in got


def test_huge_function_is_split_into_pieces(monkeypatch):
    monkeypatch.setattr(chunker, "MAX_CHUNK_CHARS", 60)
    body = "".join(f"    x{i} = {i}\n" for i in range(12))
    chunks = run("def long():\n" + body)
    assert len(chunks) > 1
    assert all(c.symbol_name == "long" and c.kind == "function" for c in chunks)
    assert all(len(c.text) <= 60 for c in chunks)


def test_non_ascii_text_is_not_corrupted():
    src = 'GREETING = "नमस्ते 🌍"\n\ndef shout(msg):\n    return msg + "é"\n'
    chunks = run(src)
    fn = [c for c in chunks if c.kind == "function"][0]
    assert fn.start_line == 3 and "é" in fn.text


def test_windows_line_endings():
    src = "def a():\r\n    return 1\r\n\r\ndef b():\r\n    return 2\r\n"
    got = summary(run(src))
    assert got == [("function", "a", None, 1, 2), ("function", "b", None, 4, 5)]


def test_empty_and_whitespace_files():
    assert chunk_file("", "a.py", "python", "r", "c") == []
    assert chunk_file("\n\n   \n", "a.py", "python", "r", "c") == []


def test_syntax_error_does_not_crash():
    chunks = run("def ok():\n    return 1\n\ndef broken(:\n    pass\n")
    assert chunks  # tree-sitter still gives us something usable
    assert any(c.symbol_name == "ok" for c in chunks)


def test_javascript():
    src = (
        "import fs from 'fs';\n"
        "\n"
        "export function load(path) {\n"
        "  return fs.readFileSync(path);\n"
        "}\n"
        "\n"
        "const handler = (req) => {\n"
        "  return req.id;\n"
        "};\n"
        "\n"
        "class Store {\n"
        "  get(key) { return key; }\n"
        "}\n"
    )
    got = summary(run(src, "javascript", "src/app.js"))
    assert ("function", "load", None, 3, 5) in got
    assert ("function", "handler", None, 7, 9) in got
    assert ("class", "Store", None, 11, 13) in got
    assert ("module", None, None, 1, 1) in got


def test_typescript_interface_and_tsx():
    ts = "export interface User {\n  id: number;\n}\n\nexport const get = (id: number): User => ({ id });\n"
    got = summary(run(ts, "typescript", "src/user.ts"))
    assert ("other", "User", None, 1, 3) in got
    assert ("function", "get", None, 5, 5) in got

    tsx = "export function App() {\n  return <div>hi</div>;\n}\n"
    got = summary(run(tsx, "tsx", "src/App.tsx"))
    assert got == [("function", "App", None, 1, 3)]


def test_fallback_windows_for_other_languages():
    text = "\n".join(f"line {i}" for i in range(1, 131))
    chunks = run(text, "markdown", "docs/guide.md")
    assert all(c.kind == "other" for c in chunks)
    assert (chunks[0].start_line, chunks[0].end_line) == (1, 60)
    assert chunks[1].start_line == 51          # 10 lines of overlap
    assert chunks[-1].end_line == 130          # nothing is lost at the end