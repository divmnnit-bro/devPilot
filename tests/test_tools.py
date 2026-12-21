from devpilot.ingestion.models import CodeChunk
from devpilot.qa.chain import check_citations
from devpilot.retrieval import tools as tools_module
from devpilot.retrieval.hybrid import HybridSearch
from devpilot.retrieval.keyword_search import KeywordIndex
from devpilot.retrieval.symbol_index import SymbolIndex
from devpilot.retrieval.tools import CodeToolkit
from devpilot.retrieval.vector_search import VectorSearch
from devpilot.store.embeddings import HashingEmbeddings
from devpilot.store.vectorstore import CodeStore, SearchHit


def chunk(path, name, text, start=1, kind="function", parent=None):
    return CodeChunk(repo="demo", commit_sha="abc123", file_path=path, start_line=start,
                     end_line=start + text.count("\n"), language="python", kind=kind,
                     symbol_name=name, parent_symbol=parent, text=text)


DEFINE = chunk("auth/tokens.py", "validate_token", "def validate_token(token):\n    return token.is_valid()")
LOGIN = chunk("api/views.py", "login",
              "def login(request):\n    if validate_token(request.token):\n        return ok()\n    return deny()", start=10)
CLASS = chunk("auth/session.py", "Session", "class Session:\n    pass", kind="class")
METHOD = chunk("auth/session.py", "refresh", "    def refresh(self):\n        return validate_token(self.token)",
               start=5, kind="method", parent="Session")
ALL = [DEFINE, LOGIN, CLASS, METHOD]


class StubSearch:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, k=8):
        return [SearchHit(c, 1.0 - i / 10) for i, c in enumerate(self.chunks[:k])]


def kit(chunks=ALL, found=None):
    return CodeToolkit(StubSearch(chunks if found is None else found), SymbolIndex(chunks), chunks)


# ---------- find_definition ----------

def test_find_definition_shows_location_and_code_and_remembers_it():
    tk = kit()
    out = tk.find_definition("validate_token")
    assert "auth/tokens.py:1-2" in out and "def validate_token(token):" in out and "function validate_token" in out
    assert tk.retrieved == [DEFINE]


def test_find_definition_qualified_rough_and_missing():
    tk = kit()
    assert "Session.refresh" in tk.find_definition("Session.refresh")
    assert "[normalized match" in tk.find_definition("validateToken")
    out = tk.find_definition("kubernetes")
    assert "No definition" in out and "search_code" in out


# ---------- find_references ----------

def test_find_references_lists_lines_callers_and_limits():
    out = kit().find_references("validate_token")
    assert "2 reference(s)" in out
    assert "api/views.py:11  call  in login" in out and "auth/session.py:6  call  in Session.refresh" in out
    limited = kit().find_references("validate_token", limit=1)
    assert "and 1 more" in limited
    assert "No references" in kit().find_references("nothing_here")


def test_find_references_remembers_only_the_shown_chunks():
    tk = kit()
    tk.find_references("validate_token", limit=1)
    assert tk.retrieved == [LOGIN]


# ---------- file_outline ----------

def test_file_outline_and_unknown_file_suggestion():
    tk = kit()
    out = tk.file_outline("./auth/session.py")
    assert "1-2  class Session" in out and "5-6  method Session.refresh" in out
    bad = tk.file_outline("tokens.py")
    assert "No file" in bad and "auth/tokens.py" in bad
    assert "defines no functions" in kit([chunk("x.py", None, "a = 1", kind="module")]).file_outline("x.py")


# ---------- read_lines ----------

def test_read_lines_numbers_lines_and_stays_in_range():
    out = kit().read_lines("api/views.py", 11, 12)
    assert out.startswith("api/views.py:11-12")
    assert "   11 |     if validate_token(request.token):" in out and "   12 |         return ok()" in out
    assert "def login" not in out and "deny" not in out


def test_read_lines_swaps_reversed_range_and_defaults_the_end():
    tk = kit()
    assert tk.read_lines("auth/tokens.py", 2, 1).startswith("auth/tokens.py:1-2")
    assert "    2 |     return token.is_valid()" in tk.read_lines("auth/tokens.py")     # no end_line: reads on from the start


def test_read_lines_marks_gaps_and_reports_empty_ranges():
    far = chunk("big.py", "later", "def later():\n    pass", start=50)
    near = chunk("big.py", "first", "def first():\n    pass", start=1)
    tk = kit([near, far])
    assert "| ..." in tk.read_lines("big.py", 1, 60)
    assert "no indexed code in lines 20-30" in tk.read_lines("big.py", 20, 30)
    assert "No file" in tk.read_lines("nope.py", 1, 5)


def test_read_lines_is_capped():
    big = chunk("long.py", "f", "\n".join(f"x{i} = {i}" for i in range(400)))
    out = kit([big]).read_lines("long.py", 1, 400)
    assert "limited to 150 lines" in out and "  150 |" in out and "  151 |" not in out


# ---------- search_code ----------

def test_search_code_returns_cited_excerpts_and_remembers_them():
    tk = kit(found=[LOGIN, DEFINE])
    out = tk.search_code("how is a token validated")
    assert "2 result(s)" in out and "[1] api/views.py:10-13 (function login)" in out
    assert "```python" in out and {c.file_path for c in tk.retrieved} == {"api/views.py", "auth/tokens.py"}


def test_search_code_edge_cases():
    assert "Give a question" in kit().search_code("   ")
    assert "No code found" in kit(found=[]).search_code("anything")
    assert "1 result(s)" in kit().search_code("x", k=-5)                  # k is clamped to at least 1


def test_long_results_are_truncated_and_budgeted(monkeypatch):
    huge = [chunk(f"f{i}.py", f"fn{i}", "def f():\n" + "    x = 1\n" * 400) for i in range(10)]
    out = kit(huge).search_code("x", k=10)
    assert len(out) <= tools_module.MAX_OUTPUT_CHARS + 200
    assert "(truncated)" in out and "more not shown" in out


def test_tools_never_raise():
    class Broken:
        def search(self, query, k=8):
            raise RuntimeError("index exploded")

    out = CodeToolkit(Broken(), SymbolIndex(ALL), ALL).search_code("q")
    assert out.startswith("Tool error (RuntimeError)") and "index exploded" in out


# ---------- as LangChain tools ----------

def test_as_tools_have_names_descriptions_and_run():
    tools = {t.name: t for t in kit().as_tools()}
    assert set(tools) == {"search_code", "find_definition", "find_references", "file_outline", "read_lines"}
    assert all(len(t.description) > 40 for t in tools.values())
    assert "validate_token" in tools["find_definition"].invoke({"name": "validate_token"})
    assert tools["read_lines"].invoke({"path": "auth/tokens.py", "start_line": 1, "end_line": 1}).startswith("auth/tokens.py:1-1")
    assert list(tools["read_lines"].args_schema.model_fields) == ["path", "start_line", "end_line"]


def test_citations_from_tool_output_verify_against_what_the_agent_saw():
    tk = kit()
    tk.find_definition("validate_token")
    tk.read_lines("api/views.py", 11, 12)
    ok, bad = check_citations("See `auth/tokens.py:1-2` and `api/views.py:11`, not `ghost.py:5`.", tk.retrieved)
    assert ok == ["auth/tokens.py:1-2", "api/views.py:11"] and bad == ["ghost.py:5"]


# ---------- from the real store ----------

def test_from_store_end_to_end(tmp_path):
    store = CodeStore("demo", HashingEmbeddings(), tmp_path)
    store.sync(ALL)
    tk = CodeToolkit.from_store(store)
    assert "auth/tokens.py:1-2" in tk.find_definition("validate_token")
    assert "login" in tk.search_code("validate_token request")
    assert "2 reference(s)" in tk.find_references("validate_token")