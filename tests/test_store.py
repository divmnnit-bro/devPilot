import math
import shutil
import subprocess

import pytest


from devpilot.indexer import ensure_index
from devpilot.ingestion.models import CodeChunk
from devpilot.ingestion.repo import RepoInfo
from devpilot.store import embeddings as emb
from devpilot.store.embeddings import HashingEmbeddings
from devpilot.store.manifest import (
    load_manifest, new_manifest, repo_key, save_manifest, staleness_reason,
)
from devpilot.store.vectorstore import CodeStore

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def make_chunk(path, name, text, start=1):
    return CodeChunk(
        repo="demo", commit_sha="abc123", file_path=path, start_line=start,
        end_line=start + text.count("\n"), language="python", kind="function",
        symbol_name=name, text=text,
    )


CHUNKS = [
    make_chunk("auth/tokens.py", "validate_token", "def validate_token(token):\n    return token.is_valid()"),
    make_chunk("math/ops.py", "add_numbers", "def add_numbers(a, b):\n    return a + b"),
    make_chunk("io/files.py", "read_file", "def read_file(path):\n    return open(path).read()"),
]


# ---------- embeddings ----------

def test_hashing_embeddings_are_deterministic_and_normalized():
    e = HashingEmbeddings()
    v1, v2 = e.embed_query("validate_token"), e.embed_query("validate_token")
    assert v1 == v2
    assert math.isclose(sum(x * x for x in v1), 1.0, rel_tol=1e-9)
    assert e.embed_query("") != [0.0] * e.dim      # never an all-zero vector


def test_hashing_embeddings_reward_shared_words():
    e = HashingEmbeddings()
    q = e.embed_query("validate token")
    assert cos(q, e.embed_query("def validate_token(token)")) > cos(q, e.embed_query("def add_numbers(a, b)"))


def test_resolve_defaults_and_errors():
    assert emb.resolve("fake") == ("fake", "hashing-384")
    assert emb.resolve("OpenAI", "my-model") == ("openai", "my-model")
    with pytest.raises(ValueError):
        emb.resolve("nonsense")


# ---------- manifest ----------

def test_repo_key_is_safe_and_distinct():
    a, b = repo_key("pallets/click"), repo_key("pallets_click")
    assert a != b
    assert all(ch.isalnum() or ch in "_-" for ch in a)
    assert 3 <= len(repo_key("x")) <= 512


def info(sha="abc", dirty=False):
    return RepoInfo(name="demo", path=None, commit_sha=sha, source="x", dirty=dirty)


def test_manifest_round_trip(tmp_path):
    m = new_manifest(info(), "fake", "hashing-384", files_indexed=3, chunks=9)
    save_manifest(m, tmp_path)
    assert load_manifest(tmp_path, "demo") == m
    assert load_manifest(tmp_path, "other") is None


def test_staleness_reasons():
    m = new_manifest(info("abc"), "fake", "m1", 1, 1)
    assert staleness_reason(m, info("abc"), "fake", "m1") is None
    assert "not indexed" in staleness_reason(None, info(), "fake", "m1")
    assert "moved" in staleness_reason(m, info("def"), "fake", "m1")
    assert "embedding model" in staleness_reason(m, info("abc"), "fake", "m2")
    assert "uncommitted" in staleness_reason(m, info("abc", dirty=True), "fake", "m1")
    assert "git" in staleness_reason(m, info("local"), "fake", "m1")
    dirty_manifest = new_manifest(info("abc", dirty=True), "fake", "m1", 1, 1)
    assert "uncommitted" in staleness_reason(dirty_manifest, info("abc"), "fake", "m1")


# ---------- vector store ----------

def test_store_search_finds_the_right_chunk_and_round_trips(tmp_path):
    store = CodeStore("demo", HashingEmbeddings(), tmp_path)
    assert store.rebuild(CHUNKS) == 3

    hits = store.search("how are tokens validated? validate token", k=2)
    assert len(hits) == 2
    best = hits[0]
    assert best.chunk == CHUNKS[0]                 # identical, including raw text WITHOUT the header
    assert best.chunk.citation() == "auth/tokens.py:1-2"
    assert best.score > hits[1].score


def test_rebuild_replaces_old_content(tmp_path):
    store = CodeStore("demo", HashingEmbeddings(), tmp_path)
    store.rebuild(CHUNKS)
    store.rebuild(CHUNKS[:1])
    assert store.count() == 1
    assert store.search("add numbers")[0].chunk.symbol_name == "validate_token"


def test_search_empty_store_and_k_larger_than_count(tmp_path):
    store = CodeStore("demo", HashingEmbeddings(), tmp_path)
    assert store.search("anything") == []
    store.rebuild(CHUNKS)
    assert len(store.search("anything", k=50)) == 3


def test_rebuild_reports_progress(tmp_path):
    seen = []
    CodeStore("demo", HashingEmbeddings(), tmp_path).rebuild(CHUNKS, lambda done, total: seen.append((done, total)))
    assert seen == [(3, 3)]


# ---------- ensure_index (everything together) ----------

def git(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   cwd=repo, check=True, capture_output=True)


def make_repo(tmp_path):
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "app.py").write_text("def greet(name):\n    return 'hi ' + name\n", encoding="utf-8")
    git(repo, "init")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "init")
    return repo


@needs_git
def test_ensure_index_reuses_fresh_and_rebuilds_stale(tmp_path):
    repo, data = make_repo(tmp_path), tmp_path / "data"
    run = lambda **kw: ensure_index(str(repo), data, provider="fake", **kw)

    first = run()
    assert first.reindexed_because == "not indexed yet"
    assert first.manifest.chunks >= 1 and first.ingest.files_indexed == 1

    second = run()                                  # nothing changed
    assert second.reindexed_because is None
    assert second.store.search("greet name")[0].chunk.symbol_name == "greet"

    (repo / "app.py").write_text("def greet(name):\n    return 'hello ' + name\n", encoding="utf-8")
    third = run()                                   # edited but not committed
    assert "uncommitted" in third.reindexed_because

    git(repo, "add", ".")
    git(repo, "commit", "-m", "change")
    fourth = run()                                  # clean again, but the manifest was dirty
    assert fourth.reindexed_because == "last index included uncommitted changes"

    fifth = run()
    assert fifth.reindexed_because is None
    assert run(force=True).reindexed_because == "forced re-index"


@needs_git
def test_ensure_index_detects_deleted_index_data(tmp_path):
    repo, data = make_repo(tmp_path), tmp_path / "data"
    first = ensure_index(str(repo), data, provider="fake")
    # Remove the index data through Chroma itself. (Deleting the folder with rmtree fails on
    # Windows, because Chroma keeps its index files open while the process is running.)
    first.store._client.delete_collection(first.store.name)
    again = ensure_index(str(repo), data, provider="fake")
    assert again.reindexed_because == "index data is missing"
    assert again.store.count() == again.manifest.chunks


def test_non_git_folder_is_always_reindexed(tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    (folder / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    data = tmp_path / "data"
    ensure_index(str(folder), data, provider="fake")
    assert "git" in ensure_index(str(folder), data, provider="fake").reindexed_because