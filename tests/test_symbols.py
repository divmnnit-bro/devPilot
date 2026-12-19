from devpilot.ingestion.models import CodeChunk
from devpilot.retrieval.symbol_index import SymbolIndex
from devpilot.store.embeddings import HashingEmbeddings
from devpilot.store.vectorstore import CodeStore


def chunk(path, name, text, start=1, kind="function", parent=None):
    return CodeChunk(repo="demo", commit_sha="abc123", file_path=path, start_line=start,
                     end_line=start + text.count("\n"), language="python", kind=kind,
                     symbol_name=name, parent_symbol=parent, text=text)


DEFINE = chunk("auth/tokens.py", "validate_token",
               "def validate_token(token):\n    return token.is_valid()")
CALLER = chunk("api/views.py", "login",
               "def login(request):\n    # validate_token is checked here\n"
               "    if validate_token(request.token):\n        return ok()\n    return deny(validate_token_cache)",
               start=10)
CLASS = chunk("auth/session.py", "Session", "class Session:\n    pass", kind="class")
METHOD = chunk("auth/session.py", "refresh", "    def refresh(self):\n        return validate_token(self.token)",
               start=5, kind="method", parent="Session")
ALL = [DEFINE, CALLER, CLASS, METHOD]


# ---------- definitions ----------

def test_exact_definition_with_location():
    d = SymbolIndex(ALL).find_definitions("validate_token")
    assert len(d) == 1 and d[0].match == "exact"
    assert d[0].citation == "auth/tokens.py:1-2" and d[0].kind == "function"


def test_qualified_method_name_and_parent_filter():
    idx = SymbolIndex(ALL)
    d = idx.find_definitions("Session.refresh")
    assert [x.qualified_name for x in d] == ["Session.refresh"]
    assert idx.find_definitions("Other.refresh") == []


def test_rough_spelling_falls_back_and_says_so():
    idx = SymbolIndex(ALL)
    d = idx.find_definitions("validateToken")
    assert d[0].name == "validate_token" and d[0].match == "normalized"
    d = idx.find_definitions("validate")
    assert d[0].name == "validate_token" and d[0].match == "partial"
    assert idx.find_definitions("kubernetes") == [] and idx.find_definitions("  ") == []


def test_long_definition_split_in_chunks_is_merged_but_separate_ones_are_not():
    first = chunk("big.py", "huge", "def huge():\n    a = 1", start=1)           # lines 1-2
    second = chunk("big.py", "huge", "    b = 2\n    c = 3", start=3)            # lines 3-4, touches the first
    other = chunk("big.py", "huge", "def huge():\n    pass", start=20)           # a second function, same name
    d = SymbolIndex([first, second, other]).find_definitions("huge")
    assert [x.citation for x in d] == ["big.py:1-4", "big.py:20-21"]


def test_outline_is_ordered_and_includes_methods():
    out = SymbolIndex(ALL).outline("./auth/session.py")
    assert [(d.qualified_name, d.kind) for d in out] == [("Session", "class"), ("Session.refresh", "method")]
    assert SymbolIndex(ALL).outline("nope.py") == []


# ---------- references ----------

def test_references_have_exact_lines_and_containers():
    refs = SymbolIndex(ALL).find_references("validate_token")
    assert [(r.citation, r.container, r.is_call) for r in refs] == [
        ("api/views.py:12", "login", True),            # the comment on line 11 is ignored
        ("auth/session.py:6", "Session.refresh", True),
    ]
    assert refs[0].text == "if validate_token(request.token):"


def test_definition_lines_and_longer_names_are_not_references():
    refs = SymbolIndex(ALL).find_references("validate_token")
    assert all("def validate_token" not in r.text for r in refs)
    assert all("validate_token_cache" not in r.text.replace("validate_token(", "") for r in refs)
    assert [r.citation for r in SymbolIndex(ALL).find_references("validate_token_cache")] == ["api/views.py:14"]


def test_non_call_reference_and_qualified_name():
    refs = SymbolIndex(ALL).find_references("Session.refresh")       # uses the last part
    assert refs == []
    ref = SymbolIndex(ALL).find_references("validate_token_cache")[0]
    assert ref.is_call is False


def test_overlapping_chunks_do_not_count_a_line_twice():
    a = chunk("m.py", None, "x = helper()\ny = 2", start=1, kind="module")
    b = chunk("m.py", None, "y = 2\nz = helper()", start=2, kind="module")   # line 2 is in both
    refs = SymbolIndex([a, b]).find_references("helper")
    assert [r.line for r in refs] == [1, 3]


def test_empty_index():
    idx = SymbolIndex([])
    assert idx.find_definitions("x") == [] and idx.find_references("x") == [] and idx.outline("a.py") == []


# ---------- from the real store ----------

def test_from_store_round_trip(tmp_path):
    store = CodeStore("demo", HashingEmbeddings(), tmp_path)
    store.sync(ALL)
    idx = SymbolIndex.from_store(store)
    assert idx.find_definitions("Session")[0].kind == "class"
    assert len(idx.find_references("validate_token")) == 2