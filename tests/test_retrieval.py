from devpilot.ingestion.models import CodeChunk
from devpilot.retrieval.keyword_search import KeywordIndex, query_tokens, tokenize
from devpilot.store.embeddings import HashingEmbeddings
from devpilot.store.vectorstore import CodeStore


def chunk(path, name, text, start=1):
    return CodeChunk(repo="demo", commit_sha="abc123", file_path=path, start_line=start,
                     end_line=start + text.count("\n"), language="python", kind="function",
                     symbol_name=name, text=text)


CHUNKS = [
    chunk("auth/tokens.py", "validate_token", "def validate_token(token):\n    return token.is_valid()"),
    chunk("math/ops.py", "add_numbers", "def add_numbers(a, b):\n    return a + b"),
    chunk("io/files.py", "read_file", "def read_file(path):\n    return open(path).read()"),
    chunk("store/manifest.py", "staleness_reason",
          "def staleness_reason(manifest, repo):\n    return 'moved' if manifest.sha != repo.sha else None"),
]


# ---------- tokenizer ----------

def test_tokenize_keeps_identifiers_whole_and_split():
    assert tokenize("ensure_index") == ["ensure_index", "ensure", "index"]
    assert tokenize("getHTTPResponse") == ["gethttpresponse", "get", "http", "response"]
    assert tokenize("Token") == ["token"]                 # no duplicate when there is nothing to split


def test_tokenize_drops_single_characters_and_punctuation():
    assert tokenize("def f(a, b): return a+b") == ["def", "return"]
    assert tokenize("__init__") == ["init"]


# ---------- BM25 ----------

def test_exact_identifier_ranks_first():
    hits = KeywordIndex(CHUNKS).search("staleness_reason")
    assert hits and hits[0].chunk.symbol_name == "staleness_reason"


def test_camel_case_query_matches_snake_case_code():
    hits = KeywordIndex(CHUNKS).search("validateToken")
    assert hits[0].chunk.symbol_name == "validate_token"


def test_file_path_words_are_searchable():
    hits = KeywordIndex(CHUNKS).search("manifest.py")
    assert hits[0].chunk.file_path == "store/manifest.py"


def test_no_match_and_empty_inputs():
    assert KeywordIndex(CHUNKS).search("kubernetes") == []
    assert KeywordIndex(CHUNKS).search("") == []
    assert KeywordIndex([]).search("anything") == []
    assert len(KeywordIndex([])) == 0


def test_k_limit_and_descending_scores():
    hits = KeywordIndex(CHUNKS).search("return def", k=2)
    assert len(hits) == 2
    assert hits[0].score >= hits[1].score


def test_rarer_terms_count_more():
    # "return" is in every chunk, "token" in one: the token chunk must win for "return token"
    assert KeywordIndex(CHUNKS).search("return token")[0].chunk.symbol_name == "validate_token"


def test_results_are_deterministic_for_ties():
    twins = [chunk("a.py", "f", "def f():\n    pass"), chunk("b.py", "f", "def f():\n    pass")]
    first = KeywordIndex(twins).search("pass")
    assert [h.chunk.file_path for h in first][0] == "a.py"
    assert first == KeywordIndex(twins).search("pass")


def test_definition_beats_chunks_that_only_mention_the_name():
    mentions = chunk("tests/test_m.py", "test_it",
                     "def test_it():\n    staleness_reason(m, r)\n    staleness_reason(m, r)\n    staleness_reason(m, r)")
    hits = KeywordIndex([mentions, *CHUNKS]).search("staleness_reason")
    assert hits[0].chunk.symbol_name == "staleness_reason"


def test_question_filler_is_ignored_in_queries():
    assert query_tokens("where is the validate_token function?") == ["validate_token", "validate", "token", "function"]
    assert KeywordIndex(CHUNKS).search("where is the") == []     # nothing but filler


# ---------- from the real store ----------

def test_all_chunks_round_trip_and_from_store(tmp_path):
    store = CodeStore("demo", HashingEmbeddings(), tmp_path)
    assert store.all_chunks() == []
    store.sync(CHUNKS)
    stored = store.all_chunks()
    assert sorted(stored, key=lambda c: c.chunk_id) == sorted(CHUNKS, key=lambda c: c.chunk_id)
    assert [c.file_path for c in stored] == sorted(c.file_path for c in CHUNKS)   # ordered by file

    index = KeywordIndex.from_store(store)
    assert len(index) == 4
    assert index.search("read_file")[0].chunk.symbol_name == "read_file"