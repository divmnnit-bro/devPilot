import json

import pytest

from devpilot.evals.retrieval import (
    CachedRetriever, Question, WithoutEvalFiles, aggregate, build_strategies, evaluate, file_matches,
    format_misses, format_report, is_eval_file, load_questions, score_question, validate_questions,
)
from devpilot.indexer import ensure_index
from devpilot.ingestion.models import CodeChunk
from devpilot.store.vectorstore import SearchHit


def chunk(path):
    return CodeChunk(repo="r", commit_sha="c", file_path=path, start_line=1, end_line=2,
                     language="python", kind="function", symbol_name="f", text="x")


def q(expected, id_="q", category="concept"):
    return Question(id_, "question?", tuple(expected), category)


# ---------- matching ----------

def test_file_matches_accepts_tails_and_both_slashes():
    assert file_matches("devpilot/store/manifest.py", "store/manifest.py")
    assert file_matches("a\\b\\c.py", "b/c.py")
    assert file_matches("./x.py", "x.py")
    assert not file_matches("devpilot/store/xmanifest.py", "manifest.py")   # a tail must start at a folder
    assert not file_matches("manifest.py.bak", "manifest.py")


def test_eval_folder_is_recognised():
    assert is_eval_file("evals/qa_questions.json") and is_eval_file("devpilot/evals/retrieval.py")
    assert not is_eval_file("devpilot/retrieval/evals.py")     # only a FOLDER named evals counts


# ---------- scoring ----------

def test_score_question_hit_recall_and_rank():
    out = score_question(q(["a.py", "b.py"]), ["x.py", "a.py", "a.py", "y.py", "b.py"], [1, 3, 5])
    assert out.first_rank == 2
    assert out.hit == {1: False, 3: True, 5: True}
    assert out.recall == {1: 0.0, 3: 0.5, 5: 1.0}
    assert out.top_files == ["x.py", "a.py", "y.py", "b.py"]     # distinct, in order


def test_score_question_miss():
    out = score_question(q(["a.py"]), ["x.py", "y.py"], [1, 3])
    assert out.first_rank is None and out.hit == {1: False, 3: False} and out.recall[3] == 0.0


def test_aggregate_and_mrr():
    outs = [score_question(q(["a.py"]), ["a.py"], [1]),            # rr 1
            score_question(q(["a.py"]), ["x.py", "a.py"], [1]),    # rr 1/2
            score_question(q(["a.py"]), ["x.py"], [1])]            # rr 0
    s = aggregate(outs, [1])
    assert s.n == 3 and s.hit[1] == pytest.approx(1 / 3) and s.mrr == pytest.approx(0.5)
    assert aggregate([], [1]).mrr == 0.0


# ---------- question file ----------

def test_load_questions_ok_and_defaults(tmp_path):
    f = tmp_path / "q.json"
    f.write_text(json.dumps([{"question": "a?", "expected": ["x.py"]},
                             {"id": "two", "question": "b?", "expected": ["y.py"], "category": "identifier"}]))
    qs = load_questions(f)
    assert [x.id for x in qs] == ["q1", "two"] and qs[0].category == "general" and qs[1].category == "identifier"


@pytest.mark.parametrize("bad", [
    [],                                                             # empty
    [{"question": "a?"}],                                           # no expected
    [{"question": "a?", "expected": []}],                           # empty expected
    [{"question": "a?", "expected": "x.py"}],                       # expected is not a list
    [{"expected": ["x.py"]}],                                       # no question
    [{"id": "d", "question": "a", "expected": ["x"]}, {"id": "d", "question": "b", "expected": ["y"]}],
])
def test_load_questions_rejects_mistakes(tmp_path, bad):
    f = tmp_path / "q.json"
    f.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        load_questions(f)


def test_the_real_question_file_is_valid():
    from devpilot import config
    qs = load_questions(config.PROJECT_ROOT / "evals" / "qa_questions.json")
    assert len(qs) >= 20 and {x.category for x in qs} == {"concept", "identifier"}


def test_validate_questions_finds_unknown_files():
    chunks = [chunk("devpilot/a.py"), chunk("evals/q.json")]
    problems = validate_questions([q(["a.py"], "ok"), q(["missing.py"], "bad"), q(["q.json"], "inevals")], chunks)
    assert len(problems) == 2 and "bad" in problems[0] and "inevals" in problems[1]   # the evals folder is not searchable


# ---------- wrappers ----------

class Counting:
    def __init__(self, hits):
        self.hits, self.calls = hits, []

    def search(self, query, k=8):
        self.calls.append((query, k))
        return self.hits[:k]


def hits(*paths):
    return [SearchHit(chunk(p), 1.0) for p in paths]


def test_cache_embeds_each_question_once():
    inner = Counting(hits(*[f"f{i}.py" for i in range(100)]))
    cached = CachedRetriever(inner, fetch_k=30)
    assert len(cached.search("q", k=5)) == 5
    assert len(cached.search("q", k=30)) == 30
    assert len(inner.calls) == 1
    assert len(cached.search("q", k=50)) == 50 and len(inner.calls) == 2     # bigger than cached: fetched again
    cached.search("other", k=3)
    assert len(inner.calls) == 3


def test_cache_does_not_refetch_when_the_store_has_fewer_results():
    inner = Counting(hits("a.py", "b.py"))
    cached = CachedRetriever(inner, fetch_k=30)
    cached.search("q", k=5)
    cached.search("q", k=50)
    assert len(inner.calls) == 1


def test_eval_files_are_filtered_out_of_results():
    inner = Counting(hits("evals/q.json", "a.py", "devpilot/evals/x.py", "b.py"))
    got = [h.chunk.file_path for h in WithoutEvalFiles(inner).search("q", k=2)]
    assert got == ["a.py", "b.py"]


# ---------- end to end (offline embeddings) ----------

@pytest.fixture
def indexed(tmp_path):
    repo = tmp_path / "proj"
    (repo / "evals").mkdir(parents=True)
    (repo / "app.py").write_text("def compute_total(items):\n    return sum(items)\n", encoding="utf-8")
    (repo / "mail.py").write_text("def send_email(to):\n    return 'sent to ' + to\n", encoding="utf-8")
    # the answer sheet lives in the repo, as in real use: it must not be searchable
    (repo / "evals" / "q.json").write_text('[{"question": "where is compute_total", "expected": ["app.py"]}]', encoding="utf-8")
    return ensure_index(str(repo), tmp_path / "data", provider="fake")


def test_full_run_and_report(indexed):
    questions = [Question("t", "where is compute_total defined?", ("app.py",), "identifier"),
                 Question("m", "how is send_email implemented?", ("mail.py",), "identifier")]
    strategies = build_strategies(indexed.store)
    assert list(strategies) == ["vector", "keyword", "hybrid", "hybrid+rerank"]

    reports = [evaluate(name, s, questions, [1, 3]) for name, s in strategies.items()]
    by_name = {r.name: r for r in reports}
    assert by_name["keyword"].overall.recall[1] == 1.0 and by_name["hybrid+rerank"].overall.mrr == 1.0
    for r in reports:                                                     # the answer sheet never shows up
        assert all("evals" not in f for o in r.outcomes for f in o.top_files)

    text = format_report(reports, [1, 3])
    assert "| hybrid+rerank | 100% | 100% | 1.00 |" in text and "identifier questions (2)" in text
    assert "every question found" in format_misses(by_name["hybrid"], 3)


def test_misses_report_names_the_question(indexed):
    questions = [Question("nope", "zzzz qqqq", ("app.py",), "concept")]
    report = evaluate("keyword", build_strategies(indexed.store)["keyword"], questions, [1, 3])
    text = format_misses(report, 3)
    assert "[nope]" in text and "expected: app.py" in text and "not found at all" in text