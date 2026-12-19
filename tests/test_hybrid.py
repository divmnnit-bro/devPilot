from langchain_core.language_models.fake_chat_models import FakeListChatModel

from devpilot.ingestion.models import CodeChunk
from devpilot.qa.chain import answer_question
from devpilot.retrieval.hybrid import HybridHit, HybridSearch, fuse
from devpilot.retrieval.keyword_search import KeywordIndex
from devpilot.retrieval.symbol_index import SymbolIndex
from devpilot.retrieval.vector_search import VectorSearch
from devpilot.store.embeddings import HashingEmbeddings
from devpilot.store.vectorstore import CodeStore, SearchHit


def chunk(path, name, text, start=1, kind="function", parent=None):
    return CodeChunk(repo="demo", commit_sha="abc123", file_path=path, start_line=start,
                     end_line=start + text.count("\n"), language="python", kind=kind,
                     symbol_name=name, parent_symbol=parent, text=text)


A = chunk("auth/tokens.py", "validate_token", "def validate_token(token):\n    return token.is_valid()")
B = chunk("math/ops.py", "add_numbers", "def add_numbers(a, b):\n    return a + b")
C = chunk("io/files.py", "read_file", "def read_file(path):\n    return open(path).read()")
D = chunk("auth/session.py", "refresh", "    def refresh(self):\n        return self.token", kind="method", parent="Session")
ALL = [A, B, C, D]


class StubVector:
    """A vector retriever with a fixed answer, so fusion is tested without embeddings."""

    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, k=8):
        return [SearchHit(c, 1.0 - i / 10) for i, c in enumerate(self.chunks[:k])]


def hybrid(vector_chunks, chunks=ALL, **kw):
    return HybridSearch(StubVector(vector_chunks), KeywordIndex(chunks), SymbolIndex(chunks), **kw)


# ---------- fuse ----------

def test_chunk_found_by_two_retrievers_beats_chunks_found_by_one():
    hits = fuse({"vector": [B, A], "keyword": [A, C]})
    assert [h.chunk for h in hits] == [A, B, C]            # A is in both lists
    assert dict(hits[0].ranks) == {"vector": 2, "keyword": 1}
    assert hits[0].found_by == "vector#2 keyword#1"
    assert hits[0].score > hits[1].score


def test_weights_change_the_winner():
    lists = {"vector": [B], "symbol": [A]}
    assert fuse(lists)[0].chunk == A                        # equal weights tie: broken by file path
    assert fuse(lists, {"vector": 3.0})[0].chunk == B       # a heavier vector weight wins


def test_ties_are_deterministic_and_duplicates_count_once():
    first = fuse({"vector": [B, A]})
    assert first == fuse({"vector": [B, A]})
    dup = fuse({"vector": [A, A, B]})
    assert [h.chunk for h in dup] == [A, B] and dict(dup[0].ranks) == {"vector": 1}


def test_fuse_empty():
    assert fuse({}) == [] and fuse({"vector": [], "keyword": []}) == []


# ---------- symbol candidates ----------

def test_named_function_is_found_by_symbol_search():
    h = hybrid([])
    assert h.symbol_candidates("how does validate_token decide?") == [A]
    assert h.symbol_candidates("what does Session.refresh do") == [D]


def test_loose_symbol_matching_rules():
    h = hybrid([])
    assert h.symbol_candidates("explain validateToken") == [A]          # code-like spelling: accepted
    assert h.symbol_candidates("why is it called refresh") == [D]       # exact name of a method
    assert h.symbol_candidates("validate") == []                        # partial match: too loose
    assert h.symbol_candidates("where is the") == []                    # only filler


# ---------- HybridSearch ----------

def test_named_definition_rises_to_the_top_even_if_vector_search_misses_it():
    h = hybrid([B, C, D])                                               # vector search never returns A
    hits = h.search("how does validate_token work", k=3)
    assert hits[0].chunk == A
    assert dict(hits[0].ranks).keys() >= {"symbol", "keyword"} and "vector" not in dict(hits[0].ranks)


def test_k_limit_empty_query_and_result_type():
    h = hybrid([A, B, C])
    assert len(h.search("def return", k=2)) == 2
    assert h.search("   ") == []
    assert all(isinstance(x, HybridHit) for x in h.search("read_file"))


def test_works_with_real_store(tmp_path):
    store = CodeStore("demo", HashingEmbeddings(), tmp_path)
    assert HybridSearch.from_store(store).search("anything") == []      # empty index
    store.sync(ALL)
    hits = HybridSearch.from_store(store).search("read the file path", k=3)
    assert hits and hits[0].chunk == C and "vector" in hits[0].found_by


def test_vector_search_min_score_filter(tmp_path):
    store = CodeStore("demo", HashingEmbeddings(), tmp_path)
    store.sync(ALL)
    assert VectorSearch(store).search("validate token", k=4)
    assert VectorSearch(store, min_score=1.1).search("validate token", k=4) == []


def test_answer_question_accepts_a_hybrid_retriever(tmp_path):
    store = CodeStore("demo", HashingEmbeddings(), tmp_path)
    store.sync(ALL)
    fake = FakeListChatModel(responses=["It checks `auth/tokens.py:1-2`."])
    ans = answer_question("how does validate_token work", HybridSearch.from_store(store), fake,
                          "demo", "abc12345", k=3)
    assert ans.cited == ["auth/tokens.py:1-2"] and ans.hits[0].chunk == A